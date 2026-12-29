"""Optimize with several loads, limits, gravity, rules for the shape or your own goal.

The loop in optimizer.py makes one compliance small under one volume. This one hands any
goal and any number of limits to the method of moving asymptotes. MMA uses NumPy with CPU or CUDA elasticity.
"""

import hashlib
import logging
from collections import deque
from numbers import Real

import numpy as np

from ..utils.assembly import incident_nodes
from ._matrix_free_cpu import Cone
from ._timing import current, measure
from .connectivity import _connectivity, _interfaces
from .mma import MMA
from .optimizer import OptimizationError, _boundary, _evaluator, _resolve_backend, _warn
from .physical import DensityMap, _physical_density, initial_value, stages
from .printing import AXES, unsupported
from .shaping import Shaping, weights_with_void_outside

logger = logging.getLogger(__name__)

MET = 1e-3  # a limit counts as met up to this part of its bound
GAIN = 1e-3  # stop on this gain over gain_steps unless the settings say otherwise
# A minimum thickness comes from a thinned design, projected at a higher threshold. A branch
# too thin to survive that adds no stiffness (F. Wang, B. S. Lazarov, O. Sigmund, Struct.
# Multidisc. Optim. 43 (2011) 767-784). With a threshold of 0.75 the filter radius is the
# thickness. The margin in cells makes up for the steps of the grid, see
# docs/verification/printing.md.
THIN, MARGIN = 0.75, 0.25
# Without a minimum thickness a slightly thinned design does. A projection alone can end in
# webs of cells that touch only along edges. They look stiff on the grid and fall apart in
# the saved part. Thinned by this much they add nothing and disappear, see
# docs/verification/general.md.
FIRM = 0.65
RENEW = 5  # updates between two comparisons of the thinned design with the design itself
NEAR = 3e-3  # in between, a design estimated beyond a limit by up to this part of its bound may meet it
SOFTER = 4.0  # a thinned design softer than this many times the design itself holds it back
SLOWEST = 0.05  # smallest step of the comparison, see Limit
TORN = 30.0  # a thinned design this many times softer than the design itself has come apart
SHARP = 12  # power of the mean that stands in for the largest displacement
CUDA_SOLVER = "CuPy CG + Galerkin multigrid (GPU), matrix-free H8, CPU shaping and MMA"


class State:
    """One design and its displacements, as a goal or a limit sees it.

    density is the physical density [y, x, z]. Nodal fields are [y, x, z, component]. All
    of them are copies that a function may change.
    """

    def __init__(self, model, density, power, starts, design=None):
        self._model, self._starts = model, starts
        # Corners of the solid cells. A thinned copy is measured where the design itself is.
        # A loaded point always counts, or a design could leave its load behind to meet a limit.
        self._corners = incident_nodes((density if design is None else design) >= 0.5) | model.problem._loaded
        if not self._corners.any():  # an even start under nothing but its own weight
            self._corners = incident_nodes(model.available > 0)
        self._density = density
        ev = model.ev
        self._modulus = ev.Emin + (ev.E0 - ev.Emin) * density**power
        self._slope = power * (ev.E0 - ev.Emin) * density ** (power - 1)
        weight = model.weight(density)
        self._forces = [f + weight for f in model.forces]
        self._prepared = None
        self._load_residuals = {}
        self._residual, self._count = 0.0, 0
        keys = [("load", k) for k in model.names]
        self._u = self._solve(self._forces, keys) if model.basis is None else self._combine(keys)

    def _combine(self, keys):
        """Only fixed forces on this exact design may share a load basis."""
        model = self._model
        basis, combinations = model.basis
        fields = [None] * len(keys)
        solved = self._solve([self._forces[i] for i in basis], [keys[i] for i in basis], basis=True)
        for i, u in zip(basis, solved):
            fields[i] = u
        verify = model.ev.load_checker(self._modulus)
        rejected = []
        pending = []
        for i, weights in combinations.items():
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                u = sum(a * field for a, field in zip(weights, solved))
            model.saved["checked"] += 1
            if np.isfinite(u).all():
                fields[i] = u
                pending.append(i)
            else:
                rejected.append(i)
        if hasattr(verify, "batch") and len(pending) > 1:
            residuals = measure("check_load", verify.batch, [self._forces[i] for i in pending],
                                [fields[i] for i in pending])
        else:
            residuals = [measure("check_load", verify, self._forces[i], fields[i]) for i in pending]
        for i, res in zip(pending, residuals, strict=True):
            if res is None:
                rejected.append(i)
                continue
            self._starts[keys[i]] = fields[i]
            self._load_residuals[keys[i][1]] = res
            self._residual = max(self._residual, res)
            model.saved["load"] += 1
        if rejected:
            model.saved["rejected"] += len(rejected)
            fresh = self._solve([self._forces[i] for i in rejected], [keys[i] for i in rejected])
            for i, u in zip(rejected, fresh):
                fields[i] = u
        return fields

    def _solve(self, loads, keys, cases=None, *, basis=False):
        ev = self._model.ev
        if self._prepared is None:
            self._prepared = measure("prepare", ev.prepare, self._modulus)
            self._model.counts["preparations"] += 1
        starts = [self._starts.get(k) for k in keys]
        role = keys[0][0]
        options = {"role": role} if self._model.fused_cg else {}
        if basis and self._model.fused_cg:
            options["basis"] = True
        fields = measure(role, self._prepared, loads, starts, **options)
        profile = current.get()
        if profile is not None:
            names = (self._model.problem._case_name(k) for k in cases) if cases else (k[1] for k in keys)
            profile.right_hand_sides(keys, names, loads, starts, ev.residuals)
            profile.arrays(keys[0][0] + "_fields", fields)
            profile.arrays("cached_starts", self._starts.values())
        for key, residual in zip(keys, ev.residuals, strict=True):
            self._model.counts[key[0]] += 1
            if key[0] == "load":
                self._load_residuals[key[1]] = float(residual)
        self._starts.update(zip(keys, fields))
        self._residual = max(self._residual, ev.residual)
        return fields

    @property
    def density(self):
        return self._density.copy()

    @property
    def cases(self):
        return list(self._model.names)

    def _index(self, case):
        return self._model.names.index(self._model.problem._case_name(case))

    def displacement(self, case=None):
        """Displacement of every node [y, x, z, component] in domain units."""
        return self._u[self._index(case)].transpose(2, 3, 1, 0).copy()

    def forces(self, case=None):
        """Forces on every node [y, x, z, component], with gravity."""
        return self._forces[self._index(case)].transpose(2, 3, 1, 0).copy()

    def _pull(self, adjoint, u):
        """Derivative in the density of a response with this adjoint field."""
        gradient = -self._slope * measure("energy", self._model.ev.mutual_energy, adjoint, u)
        return gradient + self._model.sink(adjoint)

    def derivative(self, slope, case=None):
        """Derivative in the density of a function of the displacements.

        slope is the derivative of the function in the displacements, [y, x, z, component].
        This costs one more solve.
        """
        return self._derivatives([slope], [case])[0]

    def _derivatives(self, slopes, cases):
        """The same for several functions, whose solves then share the processors."""
        loads = [np.asarray(slope, float).transpose(3, 2, 0, 1) * self._model.moves for slope in slopes]
        gradients = [np.zeros_like(self._density) for _ in loads]  # of a function at its flat bottom
        keys = [("adjoint", self._count + i) for i in range(len(loads))]
        self._count += len(loads)
        moving = [i for i, load in enumerate(loads) if load.any()]
        if not moving:
            return gradients
        fields = self._solve([loads[i] for i in moving], [keys[i] for i in moving], [cases[i] for i in moving])
        for i, field in zip(moving, fields):
            gradients[i] = self._pull(field, self._u[self._index(cases[i])])
        return gradients

    def _work(self, k):
        return float((self._forces[k] * self._u[k]).sum())

    def _load_size(self, k):
        return self._model.sizes[k] + self._model.heaviness * float(self._density.sum())

    def compliance(self, case=None):
        """Work of the forces of a case and its derivative in the density."""
        k = self._index(case)
        u, model = self._u[k], self._model
        value = self._work(k)
        gradient = -self._slope * measure("energy", model.ev.mutual_energy, u, u) + 2 * model.sink(u)
        return value, gradient

    def deflection(self, case=None):
        """Mean displacement along the load of a case and its derivative in the density."""
        k, model = self._index(case), self._model
        value, gradient = self.compliance(self.cases[k])
        size = self._load_size(k)
        return value / size, gradient / size - value / size**2 * model.heaviness * model.available

    def largest_displacement(self, case=None):
        """Nearly the largest displacement of any point of the design, and its derivative in the density.

        A power sum over the corners of all cells with a density of at least 0.5 and the
        loaded points takes its place. A limit measures it against _farthest() and makes up
        for the difference.
        """
        value, slope = self._largest(case)
        return value, self.derivative(slope, case)

    def _largest(self, case):
        """The power sum and its derivative in the displacements."""
        u = self._u[self._index(case)].transpose(2, 3, 1, 0)
        size = np.linalg.norm(u, axis=-1) * self._corners
        top = float(size.max())
        if top == 0:  # the forces cancel
            return 0.0, np.zeros_like(u)
        value = top * float(((size / top) ** SHARP).sum()) ** (1 / SHARP)
        # Of size^(SHARP - 1) one factor turns the displacement into its direction.
        return value, ((size / value) ** (SHARP - 2) / value)[..., None] * u * self._corners[..., None]

    def _farthest(self, case=None):
        """The largest displacement of any corner of a cell with a density of at least 0.5, or under a load."""
        size = np.linalg.norm(self._u[self._index(case)], axis=0).transpose(1, 2, 0)
        return float((size * self._corners).max())

    def _surface(self, share, direction, case):
        """Mean displacement of a surface, or its part along a direction, and the way it goes."""
        mean = np.einsum("czyx,yxz->c", self._u[self._index(case)], share)
        if direction is None:
            value = float(np.linalg.norm(mean))
            return value, mean / max(value, 1e-300)
        along = float(mean @ np.asarray(direction))
        return abs(along), np.asarray(direction) * (1.0 if along >= 0 else -1.0)

    def _surface_displacement(self, share, direction=None, case=None):
        """Mean displacement of a surface, or its part along a direction, and the derivative."""
        value, way = self._surface(share, direction, case)
        return value, self.derivative(share[..., None] * way, case)


class Limit:
    """A bound. smooth gives the optimizer a value and its gradient, exact is the value that counts.

    The optimizer sees the smooth value of a thinned design. margin says how much larger that
    is than the exact value of the design itself. It follows the design in smaller steps
    whenever it has gone up and down, or the two would chase each other without end. ratio is
    what the last comparison found. It tells where a design is, also while the margin lags behind.

    slope gives the smooth value with its derivative in the displacements and the case, for a
    limit whose gradient takes a solve. All of these can then be solved at once.
    """

    def __init__(self, name, at_most, smooth, exact=None, slope=None):
        self.name, self.at_most, self.smooth, self.slope = name, at_most, smooth, slope
        self.same_value = exact is None
        self.exact = exact or (lambda state: float(smooth(state)[0]))
        self.margin, self.ratio, self.steady = 1.0, 1.0, True
        self.restart()

    def restart(self):
        """Follow at once again, after a sharper projection moved the two apart."""
        self.pace, self.last = 1.0, 0.0

    def renew(self, state, value, *, same_state=False):
        """Compare the two values, and return how far the exact one is above the bound."""
        own = value if same_state and self.same_value else self.exact(state)
        if own > 1e-6 * self.at_most and value > 0:
            self.ratio = value / own
            gap = float(np.log(np.clip(self.ratio, 1e-3, SOFTER) / self.margin))
            if gap * self.last < 0:
                self.pace = max(0.6 * self.pace, SLOWEST)
            self.last, self.steady = gap, abs(gap) < 3e-3
            self.margin *= float(np.exp(self.pace * gap))
        return own / self.at_most - 1


class Model:
    """Everything about a problem that stays the same while the design changes."""

    def __init__(self, problem, settings, *, reuse=False):
        self.reuse = reuse
        self.saved = dict(load=0, adjoint=0, checked=0, rejected=0)
        d = problem.domain
        ny, nx, nz = d.shape
        self.problem, self.pitch = problem, d.pitch
        self.fused_cg = settings.cuda_fused_cg
        self.available = (~problem.obstacle_mask).astype(float)
        self.count = int(self.available.sum())
        self.names = list(problem.cases)
        weight = problem._weight_per_volume
        self.cell_weight = None if weight is None else weight * d.pitch**3
        self.heaviness = 0.0 if weight is None else float(np.linalg.norm(self.cell_weight))
        self.moves = ~problem.fixed_dofs.transpose(3, 2, 0, 1)
        self.forces = [f.transpose(3, 2, 0, 1) * self.moves for f in problem.cases.values()]
        self.sizes = [problem._load_size(name) for name in self.names]
        full = problem._own_weight(self.available)
        interfaces = []
        for f in problem.cases.values():
            obstacle, _, ndof, F, free, fixed = _boundary(
                nx, ny, nz, problem.obstacle_mask, None, None, problem.solid_mask,
                nodal_forces=f + full, fixed_dofs=problem.fixed_dofs,
            )
            interfaces.append(np.abs(F))
        self.interfaces = _interfaces(d.shape, free, fixed, sum(interfaces), nodal_support=True)
        if weight is not None:  # its own weight does not have to be carried where nothing is
            own = [np.abs(_boundary_order(f)) for f in self.forces]
            self.interfaces = _interfaces(d.shape, free, fixed, sum(own), nodal_support=True)
        solid = problem.solid_mask
        radius = float(settings.rmin)
        if problem._thickness:
            radius = max(radius, problem._thickness / d.pitch + MARGIN)
        self.cut = THIN if problem._thickness else FIRM if settings.projection else 0.5
        if settings.use_gpu:
            if not _resolve_backend(True, settings.matrix_free):
                raise ValueError("MMA on CUDA requires the matrix-free solver")
            from ._cuda_cases import CudaResponses

            elastic = problem.material._elastic
            scale = elastic["young_modulus"] * d.pitch
            if not (np.isfinite(scale) and scale * 1e-9 >= np.finfo(float).tiny):
                raise ValueError("Rescale young_modulus or pitch to fit float64 stiffness")
            self.ev = CudaResponses(
                d.shape, radius, solid, self.moves, scale, elastic["poisson_ratio"], settings.cuda_devices,
                fused_cg=self.fused_cg, fallback=settings.cuda_solver_fallback,
            )
            for worker in self.ev.workers:
                worker.system.use_graph = settings.cuda_graph
                worker.system.allow_graph_fallback = settings.cuda_graph_fallback
            self.solver = CUDA_SOLVER
            if self.fused_cg:
                self.solver = "CuPy fused CG + Galerkin multigrid (GPU), matrix-free H8, CPU shaping and MMA"
        else:
            self.ev, self.solver = _evaluator(
                d.shape, radius, obstacle, solid if solid.any() else None, ndof, F, free, False,
                **problem.material._elastic, pitch=d.pitch, matrix_free=settings.matrix_free,
            )
            if settings.metal_preconditioner:
                from ._metal import smoother

                self.ev.system.metal = smoother(self.ev.system)
                self.solver += " + Metal fine-grid smoothing"
            if settings.matrix_free is not None and not settings.matrix_free:
                self.solver = "SciPy SuperLU (CPU, assembled, shared factorization)"
        if problem._thickness:
            # Along an axis with less room than the thickness the rule can only shape the others.
            thinner = [axis for axis, n in enumerate(d.shape) if n * d.pitch < problem._thickness]
            self.ev.Hs = weights_with_void_outside(
                Cone, radius, problem.obstacle_mask, solid, problem.fixed_dofs.any(-1) | problem._loaded,
                skip=[*thinner, *(AXES[a] for a in problem._extruded)],
            )
        self.shaping = Shaping(
            self.ev.H, self.ev.Hs, problem.obstacle_mask, solid,
            mirrored=problem._mirrored, extruded=problem._extruded, upward=problem._upward,
        )
        # Whether the optimizer sees the very design that is returned. A thinned copy is not it,
        # and with a printing direction the reserved cells give way until something carries them.
        self.plain = self.cut == 0.5 and not (self.shaping.layers and solid.any())
        # Only built-in multi-load problems tested with the checked fused
        # solver. A user derivative can be sensitive to small field changes.
        self.reuse_coarse = bool(
            reuse and self.fused_cg and settings.cuda_solver_fallback
            and len(self.names) > 1 and not (problem._own_goal or problem._own_limits)
            and self.ev.workers[0].system.N <= 65536
        )
        if self.reuse_coarse:
            for worker in self.ev.workers:
                worker.reuse_coarse = True
        self.starts, self.nominal_starts = {}, {}
        self.basis = None
        if reuse and weight is None and hasattr(self.ev, "load_checker"):
            from ._load_basis import independent

            self.basis = independent(self.forces)
        self.counts = dict(preparations=0, load=0, adjoint=0)
        self._terms()

    def weight(self, density):
        """Nodal forces (component, z, y, x) of the own weight."""
        if self.cell_weight is None:
            return 0.0
        return self.problem._own_weight(density).transpose(3, 2, 0, 1) * self.moves

    def sink(self, u):
        """Work of the weight of a full cell on a nodal field, for every cell [y, x, z]."""
        if self.cell_weight is None:
            return 0.0
        total = np.zeros(np.array(u.shape[1:]) - 1)
        for c in np.flatnonzero(self.cell_weight):
            for view in CORNERS:
                total += self.cell_weight[c] / 8 * u[(c, *view)]
        return total.transpose(1, 2, 0) * self.available

    def _terms(self):
        """Collect the goal and the limits as functions of a state."""
        p = self.problem
        self.limits = []
        if p.volume_fraction is not None:
            # A closure over self would keep the model and its device buffers
            # alive until the next cyclic garbage collection in a batch run.
            self.limits.append(Limit(
                "volume", p.volume_fraction, None, lambda state: state._model.volume(state._density)
            ))
        for limit in p._limits:
            for case in [limit["case"]] if limit["case"] else self.names:
                self.limits.append(_built_in(limit, case, len(self.names) > 1))
        self.limits += [Limit(name, at_most, function) for function, name, at_most in p._own_limits]
        if p._own_goal:
            self.goal, self.parts = p._own_goal[1], [p._own_goal[0]]
        elif p.volume_fraction is None:
            self.goal, self.parts = "volume", []
        elif p._combine == "sum" and len(self.names) > 1:
            self.goal, self.parts = "weighted compliance", [self._weighted]
        else:
            self.goal = "deflection under load" if len(self.names) == 1 else "largest deflection of any case"
            self.parts = [lambda s, k=k: s.deflection(k) for k in self.names]
        # The volume is known without a second look. So is everything if the optimizer sees the design.
        self.sure = self.plain or all(li.smooth is None for li in self.limits)

    @staticmethod
    def _weighted(state):
        total, gradient = 0.0, 0.0
        for name in state.cases:
            w = state._model.problem._case_weights.get(name, 1.0)
            c, dc = state.compliance(name)
            total, gradient = total + w * c, gradient + w * dc
        return total, gradient

    def volume(self, rho):
        """Share of the material. Reserved cells count in full, also while nothing carries them."""
        return float((self.shaping.finish(rho) * self.available).sum()) / self.count

    def __call__(self, x, beta, power, fresh=True):
        """Evaluate a design. fresh compares what the optimizer sees with the design itself.

        The limits hold for the design itself. What the optimizer sees only gives the direction.
        """
        rho, tape = self.shaping(x, beta)
        thin, thin_tape = (rho, tape) if self.cut == 0.5 else self.shaping(x, beta, self.cut)
        whole = self.shaping.finish(rho)  # reserved cells count, also while nothing carries them
        state = State(self, thin, power, self.starts, whole)
        back = lambda g: self.shaping.pull_back(np.broadcast_to(np.asarray(g, float), rho.shape), thin_tape)
        volume, dv = self.volume(rho), self.shaping.pull_back(self.shaping.free / self.count, tape)
        parts = [(v, back(g)) for v, g in (_checked(f(state), f) for f in self.parts)]
        limits = [(volume / li.at_most - 1, dv / li.at_most) for li in self.limits if li.smooth is None]
        others = [li for li in self.limits if li.smooth is not None]
        found = _evaluate(state, others)
        over = [value for value, _ in limits]
        if others and (fresh or self.plain):
            # Release the hierarchy before preparing a different design.
            # On the same design, a user limit may request another adjoint.
            if not self.plain:
                state._prepared = None
            itself = state if self.plain else State(self, whole, power, self.nominal_starts, whole)
            over += [li.renew(itself, value, same_state=self.reuse and self.plain)
                     for li, (value, _) in zip(others, found)]
        else:  # an estimate
            over += [value / (li.at_most * li.ratio) - 1 for li, (value, _) in zip(others, found)]
        state._prepared = None
        for li, (value, gradient) in zip(others, found):
            bound = li.at_most * li.margin
            limits.append((value / bound - 1, back(gradient) / bound))
        steady = all(li.steady for li in others)
        return Evaluation(rho, state, volume, dv, parts, limits, max(over, default=0.0), steady)

    def excess(self, rho, power):
        """How far a design itself is above its worst limit. Leaves the starts of the search alone."""
        whole = self.shaping.finish(rho)
        state = State(self, whole, power, dict(self.nominal_starts), whole)
        return max((li.exact(state) / li.at_most - 1 for li in self.limits), default=0.0)

    def report(self, rho, power):
        """Values of a finished design itself. The thinned design only served the search."""
        state = State(self, rho, power, dict(self.starts))  # leaves the starts of the search alone
        # Built-in outputs need values only. Keep the full public response
        # contract for user functions, which may ask for arbitrary derivatives.
        cases = {}
        weight = self.problem._own_weight(rho)
        for k, (name, forces) in enumerate(self.problem.cases.items()):
            work = state._work(k)
            cases[name] = {
                "residual": state._load_residuals[name],
                "compliance": work,
                "deflection": work / state._load_size(k),
                "largest_displacement": state._farthest(name),
                "force": (forces + weight).sum((0, 1, 2)).tolist(),
            }
        limits = []
        for li in self.limits:
            value = li.exact(state)
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite value for limit {li.name!r}")
            limits.append(dict(name=li.name, value=value, at_most=li.at_most, met=bool(value <= li.at_most * (1 + MET))))
        if self.problem._own_goal:
            goal = float(self.parts[0](state)[0])
        elif not self.parts:
            goal = self.volume(rho)
        elif self.problem._combine == "sum" and len(cases) > 1:
            goal = sum(self.problem._case_weights.get(name, 1.0) * c["compliance"] for name, c in cases.items())
        else:
            goal = max(c["deflection"] for c in cases.values())
        if not np.isfinite(goal):
            raise ValueError("Nonfinite objective in a finished design")
        return goal, cases, limits, state._residual


class Evaluation:
    """What the loop knows about one design. violation is that of the worst limit."""

    def __init__(self, rho, state, volume, dv, parts, limits, violation, steady):
        self.rho, self.state, self.volume, self.dv = rho, state, volume, dv
        self.parts, self.limits, self.violation, self.steady = parts, limits, violation, steady

    @property
    def goal(self):
        return max((v for v, _ in self.parts), default=self.volume)

    def step(self, mma, x, free, scale):
        """The next free variables."""
        f = [v for v, _ in self.limits]
        df = [g[free] for _, g in self.limits]
        if len(self.parts) > 1:  # the worst of several
            f = [v / scale for v, _ in self.parts] + f
            df = [g[free] / scale for _, g in self.parts] + df
            return mma.step(x[free], np.zeros(x[free].size), f, df, worst=range(len(self.parts)))
        goal = self.parts[0][1] / scale if self.parts else self.dv
        return mma.step(x[free], goal[free], f, np.array(df))


# View of a nodal array (z, y, x) that holds, for every cell, its value at one corner.
CORNERS = [tuple(slice(i, None if i else -1) for i in corner) for corner in np.ndindex(2, 2, 2)]


def _boundary_order(f):
    """A nodal field (component, z, y, x) in the order of the degrees of freedom."""
    return f.transpose(1, 3, 2, 0).ravel()


def _built_in(limit, case, several):
    """A limit from Problem.limit_displacement in one load case."""
    at_most, end = limit["at_most"], f", {case}" if several else ""
    if limit["kind"] == "deflection":
        return Limit("deflection under load" + end, at_most, lambda s: s.deflection(case))
    if limit["kind"] == "largest":
        return Limit(
            "largest displacement" + end, at_most, lambda s: s.largest_displacement(case), lambda s: s._farthest(case),
            lambda s: (*s._largest(case), case),
        )
    share, direction = limit["share"], limit.get("direction")

    def slope(state):
        value, way = state._surface(share, direction, case)
        return value, share[..., None] * way, case

    return Limit(
        "displacement of a surface" + end, at_most, lambda s: s._surface_displacement(share, direction, case),
        lambda s: s._surface(share, direction, case)[0], slope,
    )


def _evaluate(state, limits):
    """Smooth values of the limits and their gradients."""
    waiting = [(li, *li.slope(state)) for li in limits if li.slope]
    gradients = state._derivatives([w[2] for w in waiting], [w[3] for w in waiting]) if waiting else []
    solved = {li: (w[0], gradient) for (li, *w), gradient in zip(waiting, gradients)}
    result = []
    for li in limits:
        before = state._model.counts["adjoint"]
        result.append(solved[li] if li in solved else _checked(li.smooth(state), li.smooth))
        if state._model.reuse and state._model.plain and li.same_value:
            state._model.saved["adjoint"] += state._model.counts["adjoint"] - before
    return result


def _checked(pair, function):
    """A value and a gradient of a response. Your own functions can return anything."""
    name = getattr(function, "__name__", "function")
    try:
        value, gradient = pair
        value, gradient = float(value), np.asarray(gradient, float)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must return its value and its gradient in the density") from None
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise RuntimeError(f"{name} returned values that are not finite")
    return value, gradient


def _check_settings(settings):
    """The same bounds that top3d sets."""
    for name in ("maxloop", "convergence_steps", "gain_steps", "history_frequency"):
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    bounds = {"rmin": lambda v: v > 0, "penal": lambda v: v >= 1, "tolx": lambda v: v >= 0}
    if settings.gain_tolerance is not None:
        bounds["gain_tolerance"] = lambda v: 0 <= v < 1
    for name, fits in bounds.items():
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or not fits(value):
            raise ValueError(f"{name} is out of range: {value!r}")


def optimize_general(problem, settings, *, initial_guess=None, callback=None, reuse=False, auto_method=False,
                     standard_after=None):
    """Solve a problem that top3d cannot express. Returns the density and the info of a Result."""
    _check_settings(settings)
    if settings.use_gpu and settings.matrix_free is not None and not settings.matrix_free:
        raise ValueError("MMA on CUDA requires the matrix-free solver")
    _resolve_backend(settings.use_gpu, settings.matrix_free)
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    schedule = stages(
        settings.penal, settings.projection or problem._thickness is not None, settings.projection_beta,
        settings.beta_continuation, settings.penal_continuation, settings.continuation_interval,
    )
    model = measure("setup", Model, problem, settings, reuse=reuse)
    free = model.shaping.free
    fixed_design = not free.any()
    if fixed_design:  # nothing to wait for
        schedule = [(0, *schedule[-1][1:])]
    count = int(problem.solid_mask.sum())
    x, start = _first(problem, model, initial_guess, schedule[0][1])
    gain_tolerance = GAIN if settings.gain_tolerance is None else settings.gain_tolerance
    mma = MMA(np.zeros(int(free.sum())), np.ones(int(free.sum())))
    history = _History(settings, model)
    stage, (_, beta, power) = 0, schedule[0]
    mma.restart(*_pace(beta))
    recent, least, scale = deque(maxlen=settings.gain_steps + 1), float("inf"), None
    # Goal, update, variables and record of the best design measured within all limits in the final stage.
    best = None
    stable_steps, change, reason, calling_user = 0, float("inf"), None, False
    step = kept = 0
    trial = None
    try:
        for step in range(settings.maxloop + 1):
            kept = step
            final_stage = stage == len(schedule) - 1
            fresh = model.sure or (step - schedule[stage][0]) % RENEW == 0
            # Snapshot after the previous history entry. Optional reporting
            # solves must never determine the solver on a subsequent design.
            before_batch = model.ev.fused_totals() if step and model.fused_cg and auto_method else None
            now = model(x, beta, power, fresh)
            # A goal can begin at zero, but not its gradient.
            scale = scale or max((float(np.abs(g).sum()) for _, g in now.parts), default=0.0) or abs(now.goal) or 1.0
            eligible = final_stage and step > schedule[stage][0]
            stable_steps = stable_steps + 1 if eligible and change <= settings.tolx else 0
            # The stopping rules follow the optimizer and the bounds it sees. Before a run ends
            # the design itself is measured again.
            seen = now.violation if fresh else max(v for v, _ in now.limits)
            met = seen <= MET
            if fixed_design:
                reason = "converged" if met else "infeasible"
            elif stable_steps >= settings.convergence_steps and met:
                reason = "converged"
            elif final_stage:
                recent.append((now.goal, seen))
                least = min(least, now.goal) if met else least
                if len(recent) > settings.gain_steps:
                    then, before = recent[0]
                    goals = [g for g, _ in recent]
                    if met and before <= 10 * MET and max(then - now.goal, now.goal - least) <= gain_tolerance * abs(now.goal):
                        reason = "settled"
                    elif (
                        min(v for _, v in recent) > MET and before - seen <= 0.01 * seen
                        and max(goals) - min(goals) <= 0.01 * abs(now.goal)
                    ):
                        reason = "infeasible"
            if (reason or step == settings.maxloop) and not fresh:
                # Look again with the design itself before the run ends.
                now, fresh = model(x, beta, power), True
            measured = fresh
            if final_stage and not fresh and (
                best is None or now.violation <= NEAR and now.goal < best[0] - GAIN * abs(best[0])
            ):
                # Until a design has been measured within its limits, every design is measured. After
                # that, those that look better and seem to meet the limits or nearly so.
                now.violation, measured = model.excess(now.rho, power), True
            if model.fused_cg and (auto_method or standard_after is not None):
                trial = model.ev.finish_fused_trial(step, replay=standard_after, before=before_batch)
                if trial is not None:
                    model.fused_cg = False
                    if step == 0:
                        # A run that rejected every initial solve replays as
                        # standard CUDA, including its history measurements.
                        model.reuse_coarse = False
                    model.solver = CUDA_SOLVER if step == 0 else f"{CUDA_SOLVER}, fused CG through update {step}"
            met = now.violation <= MET
            # An estimate is not enough to come back to.
            better = final_stage and measured and met and (best is None or now.goal < best[0])
            if reason == "infeasible" and (best or better) and not fixed_design:
                reason = "settled"  # it had met them before
            elif reason in ("converged", "settled") and not fixed_design and not (met and now.steady):
                reason = None
            if reason is None and step == settings.maxloop:
                reason = "maxloop"
            logger.info(
                "State %d: Obj=%.8g, Vol=%.6f, limits %s", step, now.goal, now.volume,
                "met" if met else f"exceeded by up to {now.violation:.2%}",
            )
            record = dict(
                iteration=step, objective=now.goal, compliance=_largest_compliance(now.state),
                volume_fraction=now.volume, violation=now.violation,
                change=float(change) if np.isfinite(change) else None, stable_steps=stable_steps,
                penal=power, projection_beta=beta,
            )
            if better:
                best = now.goal, step, x.copy(), record
            if callback is not None:
                calling_user = True
                callback(dict(
                    record, density=now.rho.copy(), convergence_steps=settings.convergence_steps,
                    fixed_design=fixed_design,
                ))
                calling_user = False
            history.add(record, now.rho, reason is not None or step == schedule[stage][0])
            if reason is not None:
                if best and not met:  # the last design breaks a limit that an earlier one met
                    kept, now = best[1], model(best[2], beta, power)
                    logger.info("Going back to update %d, the best one within all limits", kept)
                    history.add(best[3], now.rho, True)
                break
            following = x.copy()
            following[free] = measure("update", now.step, mma, x, free, scale)
            change = float(np.abs(following - x).max(initial=0.0))
            if not final_stage and step + 1 == schedule[stage + 1][0]:
                stage += 1
                _, beta, power = schedule[stage]
                mma.restart(*_pace(beta))
                for limit in model.limits:
                    limit.restart()
                scale = None
            if beta:
                change = max(change, float(np.abs(model.shaping(following, beta)[0] - now.rho).max()))
            x = following
        now.rho = model.shaping.finish(now.rho)
        hanging = 0
        if problem._upward:
            hanging = int(unsupported(now.rho >= 0.5, problem._upward, problem.obstacle_mask)[problem.solid_mask].sum())
        goal, cases, limits, residual = measure("report", model.report, now.rho, power)
    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        if calling_user:
            raise
        raise OptimizationError(exc, step, history.kept) from exc
    logger.info("Stopped at update %d (%s), change=%.6g", step, reason, change)
    broken = [limit for limit in limits if not limit["met"]]
    if broken:
        _warn("The design does not meet " + ", ".join(
            f"{b['name']} ({b['value']:.4g}, at most {b['at_most']:.4g})" for b in broken
        ))
    if hanging:
        _warn(f"Nothing carries {hanging:,} of the reserved cells. They need supports when printed along {problem._upward}")
    contact = _connectivity(now.rho >= 0.5, model.interfaces)
    torn = model.parts and problem._own_goal is None and now.goal > TORN * goal
    if problem._thickness and (torn or not contact["load_path"]):
        _warn(
            f"The volume is too small for branches of {problem._thickness:g} {problem.domain.unit} from the loads to the "
            "supports. The design has thinner places or gaps. Allow more volume or a smaller thickness"
        )
    if not contact["load_path"] or contact["components"] != 1 or contact["lost_support_patches"]:
        logger.warning(
            "Connectivity at density 0.5: %d components, %d missing loaded nodes, %d lost support patches, load path: %s",
            contact["components"], contact["missing_load_nodes"], contact["lost_support_patches"], contact["load_path"],
        )
    graph_info = {}
    if model.reuse_coarse:
        model.saved["coarse"] = sum(w.coarse_uses for w in model.ev.workers)
        model.saved["coarse_retries"] = sum(w.coarse_retries for w in model.ev.workers)
    if trial is not None:
        graph_info["cuda_fused_cg" if "standard_after" in trial else "cuda_fused_cg_trial"] = trial
    if model.fused_cg:
        graph_info["cuda_fused_cg"] = model.ev.fused_cg_summary()
    if settings.cuda_graph:
        workers = model.ev.workers
        graph_info["cuda_graph"] = sum(w.system.graph.calls for w in workers if w.system.graph)
        reasons = {w.device: w.system.graph_unavailable for w in workers if w.system.graph_unavailable}
        if trial is not None and "standard_after" in trial:
            graph_info["cuda_graph"] += trial["graph_calls"]
            reasons.update(trial["graph_fallback"])
        if model.fused_cg:
            graph_info["cuda_graph"] += sum(w.fast.calls for w in workers)
            reasons.update({w.device: w.fast.graph_unavailable for w in workers if w.fast.graph_unavailable})
        if reasons:
            graph_info["cuda_graph_fallback"] = reasons
    return now.rho, dict(
        history.kept,
        stop_reason=reason,
        iterations=step,
        returned_update=kept,
        change=0.0 if fixed_design else change,
        stable_steps=stable_steps,
        convergence_steps=settings.convergence_steps,
        gain_tolerance=gain_tolerance,
        gain_steps=settings.gain_steps,
        fixed_design=fixed_design,
        solver=model.solver,
        update="MMA",
        analysis_counts=dict(model.counts),
        reuse_counts=dict(model.saved),
        **graph_info,
        **(dict(cuda_devices=list(model.ev.devices), rhs_by_device=model.ev.loads_by_device)
           if settings.use_gpu else {}),
        goal=model.goal,
        objective=goal,
        cases=cases,
        limits=limits,
        volume_fraction=now.volume,
        compliance=max(c["compliance"] for c in cases.values()),
        residual=residual,
        projection_beta=beta,
        penal=power,
        final_stage=final_stage,
        solid_elements=count,
        free_material_volume=now.volume * model.count - count,
        initial_guess=start,
        preserve_loads=False,
        preserve_supports=False,
        **problem.material._elastic,
        pitch=model.pitch,
        connectivity=contact,
    )


def _pace(beta):
    """Longest step and most distant asymptote. A sharp projection turns small changes into large ones."""
    return (min(0.2, 1 / beta), 1.0) if beta else (0.2, 10.0)


def _largest_compliance(state):
    return max(float((f * u).sum()) for f, u in zip(state._forces, state._u))


class _History:
    """The states that save_history keeps, under the names that top3d uses."""

    def __init__(self, settings, model):
        self.settings, self.model, self.kept = settings, model, {}
        self.observer = None
        if settings.save_history:
            names = ("density", "iteration", "compliance", "objective", "beta", "penal", "volume", "change", "stable_steps")
            self.kept = {f"{name}_history": [] for name in names}

    def add(self, record, rho, always):
        if not self.kept or not (always or record["iteration"] % self.settings.history_frequency == 0):
            return
        rho = self.model.shaping.finish(rho)
        if self.model.cut != 0.5 or self.model.shaping.layers:  # the loop saw another density
            # Saving an intermediate shape must not advance the age or
            # change the reference field of the optimization hierarchy.
            if not (self.model.reuse_coarse and self.model.fused_cg):
                self.observer = self.model
            elif self.observer is None:
                self.observer = Model(self.model.problem, self.settings)
            goal, cases, *_ = self.observer.report(rho, record["penal"])
            record = record | dict(objective=goal, compliance=max(c["compliance"] for c in cases.values()))
        values = dict(
            density=rho.copy(), iteration=record["iteration"], compliance=record["compliance"],
            objective=record["objective"], beta=record["projection_beta"], penal=record["penal"],
            volume=record["volume_fraction"], change=record["change"], stable_steps=record["stable_steps"],
        )
        for name, value in values.items():
            self.kept[f"{name}_history"].append(value)


def _first(problem, model, initial_guess, beta):
    """Variables to begin with: an even layout, or one near the initial guess."""
    free, count = model.shaping.free, int(problem.solid_mask.sum())
    fraction = 0.5
    if problem.volume_fraction is not None:
        fraction = (problem.budget - count) / max(int(free.sum()), 1)
    else:
        _check_full(problem, model)
    x = np.where(free, float(initial_value(min(max(fraction, 0.0), 1.0), beta)), 0.0)
    if initial_guess is None:
        return x, None
    if np.shape(initial_guess) != free.shape:
        raise ValueError(f"initial_guess must be a density array [y, x, z] of shape {free.shape}")
    layout = np.array(_physical_density(initial_guess), dtype=float)
    record = dict(
        sha256=hashlib.sha256(np.asarray(initial_guess).tobytes()).hexdigest(),
        input_volume_fraction=float(layout[~problem.obstacle_mask].mean()),
        obstacle_intrusions=int(np.count_nonzero(layout[problem.obstacle_mask])),
        missing_solid_cells=int(np.count_nonzero(layout[problem.solid_mask] != 1)),
    )
    mapping = DensityMap(model.ev.H, model.ev.Hs, ~free, problem.solid_mask, np)
    x = np.where(free, 0.95 * mapping.unfilter(np.where(free, layout, 0.0)) + 0.05 * fraction, 0.0)
    return x, dict(record, volume_fraction=model.volume(model.shaping(x, beta)[0]), scale=1.0)


def _check_full(problem, model):
    """Say so at once if even the full part moves too far.

    No design of the same space deflects less along a load, unless its own weight is one. Another
    place can move less with less material. The largest displacement is never below the work of
    the load divided by the sum of its nodal forces.
    """
    limits = [limit for limit in problem._limits if limit["kind"] != "surface"]
    if not limits or problem._weight_per_volume is not None:
        return
    state, unit = State(model, model.available, 1.0, model.starts), problem.domain.unit
    for limit in limits:
        for case in [limit["case"]] if limit["case"] else model.names:
            value = state.deflection(case)[0]
            if limit["kind"] == "largest":  # a slanted face can pull on some nodes and push on others
                forces = state.forces(case)
                value = float((forces * state.displacement(case)).sum() / np.linalg.norm(forces, axis=-1).sum())
            if value > limit["at_most"] * (1 + MET):
                where = f" in case {case}" if len(model.names) > 1 else ""
                raise ValueError(
                    f"Even the full part deflects by {value:.4g} {unit} along the load{where}. "
                    f"The limit is {limit['at_most']:.4g} {unit}"
                )
