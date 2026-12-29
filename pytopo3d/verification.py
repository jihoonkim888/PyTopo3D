"""Reanalyse one saved surface on successively finer physical grids."""

import hashlib
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import ndimage

from .core.feasibility import interfaces
from .core.general import MET, Model
from .core.printing import AXES, extent, unsupported
from .core.quality import _geometry, _geometry_flags
from .research import OptimizationSettings
from .utils.assembly import incident_nodes
from .utils.stl_sampling import sample_stl


def _positions(problem, where):
    indices = np.argwhere(where)[:, [1, 0, 2]]
    if not indices.size:
        return np.zeros((2, 3))
    xyz = problem.domain.origin + problem.domain.pitch * indices
    return np.array([xyz.min(axis=0), xyz.max(axis=0)])


def _records(problem, case):
    """Include the loads common to all cases."""
    names = (None, case) if case in problem._load_cases else (None,)
    return [problem._record(name) for name in names]


def _conditions(problem):
    """Physical conditions independent of the grid's node numbering."""
    d = problem.domain
    values = [d.bounds.ravel()]
    patches = []
    for axis in range(3):
        fixed = problem.fixed_dofs[..., axis]
        patches.append(ndimage.label(fixed)[1])
        values.extend(([fixed.any()], _positions(problem, fixed).ravel()))
    counts = []
    sizes = []
    for case, forces in problem.cases.items():
        torques = [t for _, _, turns in _records(problem, case) for t in turns.values() if t.moment.any()]
        counts.append(len(torques))
        if torques:
            # The sum of the nodal push magnitudes depends on the discrete
            # inertia of the face. Keep it as a separate check below.
            sizes.append(problem._load_size(case))
            for torque in torques:
                points = d.origin + d.pitch * torque.nodes
                values.extend((torque.moment, d.origin + d.pitch * torque.centre,
                               points.min(axis=0), points.max(axis=0)))
        else:
            values.append([problem._load_size(case)])
        values.append(_positions(problem, forces.any(axis=-1)).ravel())
    for limit in problem._limits:
        if "share" in limit:
            share = limit["share"]
            values.append(_positions(problem, share != 0).ravel())
            idx = np.argwhere(share != 0)
            values.append(share[tuple(idx.T)] @ (d.origin + d.pitch * idx[:, [1, 0, 2]]))
    rules = problem._extras()
    rules.pop("load_sizes", None)
    # Keep the kind, name, order and cap in the strict comparison. A function
    # rebuilt with an array of nodal weights can have a new fingerprint.
    functions = [entry.pop() for entry in rules.get("functions", [])]
    spec = d.unit, problem.material, problem.volume_fraction, tuple(problem.cases), counts, rules
    return spec, np.concatenate(values), sizes, dict(support_components=patches, custom_functions=functions)


def _check_resultants(coarse, fine):
    """Keep ambiguous cancellation separate from both a match and a changed load."""
    matched = True
    for name in coarse._load_cases or ("load",):
        a = np.asarray(coarse.resultant(case=name))
        b = np.asarray(fine.resultant(case=name))
        if not np.isfinite([a, b]).all():
            raise ValueError("Nonfinite load resultant or moment")
        if np.allclose(b, a, rtol=1e-9, atol=1e-9):
            continue
        # Even with accurate sums, coordinate times force rounds before
        # cancellation. Estimate its scale separately for each case.
        force = sum(np.abs(p.cases[name]).sum() for p in (coarse, fine))
        arm = max(np.abs(p.domain.bounds).max() for p in (coarse, fine))
        noise = 8 * np.finfo(float).eps * force * np.array([[1.], [arm]])
        if not np.isfinite(noise).all() or not np.allclose(b, a, rtol=1e-9, atol=np.maximum(1e-9, noise)):
            raise ValueError("Physical load resultant or moment changed")
        matched = False
    return matched


def _check_nested(coarse, fine):
    """At shared nodes, compare restraints and the work of all trilinear test fields."""
    ratio = coarse.domain.pitch / fine.domain.pitch
    n = round(ratio)
    if not np.isclose(n, ratio, rtol=1e-12, atol=0):
        return True
    if not np.array_equal(coarse.fixed_dofs, fine.fixed_dofs[::n, ::n, ::n]):
        raise ValueError("Physical supports changed at shared nodes")

    def same_load(a, b):
        # Transpose of trilinear interpolation. Restrict only nonzero loads.
        points = np.argwhere(b.any(axis=-1))
        base, frac = points // n, (points % n) / n
        projected = np.zeros_like(a)
        for corner in np.ndindex(2, 2, 2):
            weights = np.prod(np.where(corner, frac, 1 - frac), axis=1)
            use = weights > 0
            np.add.at(projected, tuple((base[use] + corner).T), weights[use, None] * b[tuple(points[use].T)])
        return np.max(np.abs(a - projected)) <= 1e-9 * np.max(np.abs(a))

    matched = True
    for (case, a), b in zip(coarse.cases.items(), fine.cases.values(), strict=True):
        if same_load(a, b):
            continue
        # Only to diagnose an inconclusive comparison. The saved forces
        # in front of the surfaces already exclude the recorded couples.
        # Subtracting overlapping couples here would leave roundoff.
        left, right = _records(coarse, case), _records(fine, case)
        has_turns = any(t.moment.any() for _, _, turns in left for t in turns.values())
        if not has_turns or not same_load(sum(r[1] for r in left), sum(r[1] for r in right)):
            raise ValueError("Physical load distribution changed on refinement")
        matched = False
    for a, b in zip(coarse._limits, fine._limits, strict=True):
        if "share" in a and not same_load(a["share"][..., None], b["share"][..., None]):
            raise ValueError("Physical measurement surface changed on refinement")
    return matched


def _independent(problem, cells, cases, limits):
    """Assemble Q1 elasticity from shape functions using scikit-fem on the same cells."""
    try:
        import skfem as fem
        from skfem.models.elasticity import lame_parameters, linear_elasticity
    except ImportError as exc:
        raise ImportError("Install scikit-fem to run the independent coarse-grid check") from exc
    from scipy.sparse.linalg import splu

    d, mat = problem.domain, problem.material
    mesh = fem.MeshHex.init_tensor(*(np.arange(n + 1) * d.pitch for n in d.dimensions))
    basis = fem.Basis(mesh, fem.ElementVector(mesh.elem()), intorder=2)
    x, y, z = np.rint(mesh.p / d.pitch).astype(int)
    i, j, k = np.floor(mesh.p[:, mesh.t].mean(axis=1) / d.pitch).astype(int)
    e = mat.young_modulus * np.where(cells[j, i, k, None], 1., 1e-9)
    matrix = fem.asm(linear_elasticity(*lame_parameters(e, mat.poisson_ratio)), basis)
    dofs = basis.nodal_dofs.T
    free = dofs[~problem.fixed_dofs[y, x, z]]
    operator = matrix[free][:, free].tocsc()
    factor = splu(operator, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
    nodes = (incident_nodes(cells) | problem._loaded)[y, x, z]
    weight = problem._own_weight(cells.astype(float))
    size = problem._weight_per_volume
    own_load = 0. if size is None else float(np.linalg.norm(size * d.pitch**3) * cells.sum())
    built_in = [(spec, case) for spec in problem._limits
                for case in problem.cases if not spec["case"] or case == spec["case"]]
    offset = int(problem.volume_fraction is not None)
    results = {}
    for name, forces in problem.cases.items():
        rhs = np.zeros(basis.N)
        rhs[dofs] = (forces + weight)[y, x, z]
        force = rhs[free]
        field = np.zeros_like(rhs)
        field[free] = u = factor.solve(force)
        internal = operator @ u
        work = float(force @ u)
        deflection = work / (problem._load_size(name) + own_load)
        residual = float(np.linalg.norm(internal - force) / max(np.linalg.norm(force), np.finfo(float).tiny))
        maximum = float(np.linalg.norm(field[dofs[nodes]], axis=1).max())
        agreement = np.allclose(
            [work, deflection, maximum],
            [cases[name]["compliance"], cases[name]["deflection"], cases[name]["largest_displacement"]],
            rtol=1e-4, atol=0,
        )
        checked = []
        for i, (spec, case) in enumerate(built_in):
            if case != name:
                continue
            if spec["kind"] == "largest":
                value = maximum
            elif spec["kind"] == "deflection":
                value = deflection
            else:
                mean = spec["share"][y, x, z] @ field[dofs]
                direction = spec.get("direction")
                value = float(np.linalg.norm(mean) if direction is None else abs(mean @ direction))
            ref = limits[offset + i]
            margin = spec["at_most"] - value
            # A nominally zero component can have roundoff on the scale
            # of the full displacement. Never waive a cap crossing.
            close = np.isclose(value, ref["value"], rtol=1e-4, atol=1e-12 * maximum)
            same = (margin >= 0) == (ref["margin"] >= 0)
            checked.append(dict(name=ref["name"], value=value, margin=margin, passed=bool(close and same)))
        results[name] = dict(
            compliance=work, deflection=deflection, largest_displacement=maximum, residual=residual, limits=checked,
            passed=bool(agreement and residual < 1e-8 and np.isclose(u @ internal, work, rtol=1e-8, atol=0)
                        and all(item["passed"] for item in checked)),
        )
    return results


def _sample(problem, path, settings, independent):
    d = problem.domain
    cells, mesh = sample_stl(path, d.shape, pitch=d.pitch, stl_origin=d.origin)
    geometry = _geometry(cells, interfaces(problem), problem.obstacle_mask, problem.solid_mask)
    geometry.update(mesh)
    flags = _geometry_flags(geometry)
    filled = int(cells.sum())
    if problem._upward:
        geometry["unsupported_cells"] = int(unsupported(cells, problem._upward, problem.obstacle_mask).sum())
        if geometry["unsupported_cells"]:
            flags.append("unsupported_cells")
    if problem._thickness and filled:
        from .printing import printability

        geometry["thin_share"] = printability(problem, cells, thickness=problem._thickness)["thin_share"]
        if geometry["thin_share"] > 0:
            flags.append("thickness")
    for name in problem._mirrored:
        axis = AXES[name]
        part = cells[extent(~problem.obstacle_mask, axis)]
        if not np.array_equal(part, np.flip(part, axis)):
            flags.append(f"mirror_{name}")
    if problem._extruded:
        axis = AXES[problem._extruded]
        if np.diff(cells[extent(~problem.obstacle_mask, axis)], axis=axis).any():
            flags.append("extrusion")
    row = dict(
        pitch=float(d.pitch), problem_id=problem.fingerprint(), geometry=geometry, flags=flags,
        sampled_volume=filled * d.pitch**3, mesh_volume=mesh["mesh_volume"] * d.pitch**3,
        volume_error=filled / mesh["mesh_volume"] - 1,
        fixed_components=int(problem.fixed_dofs.sum()), loaded_nodes=int(problem._loaded.sum()),
        cases={}, limits=[],
    )
    if flags or geometry["unanchored_cells"]:
        return row
    model = Model(problem, settings)
    _, cases, limits, residual = model.report(cells.astype(float), 3.0)
    if problem.volume_fraction is not None:
        fraction = mesh["mesh_volume"] / int((~problem.obstacle_mask).sum())
        cap = float(problem.volume_fraction)
        limits.append(dict(name="enclosed volume fraction", value=fraction, at_most=cap,
                           met=bool(fraction <= cap * (1 + MET))))
    for item in limits:
        item["margin"] = item["at_most"] - item["value"]
    row.update(solver=model.solver, cases=cases, limits=limits, residual=residual)
    if independent:
        row["independent"] = _independent(problem, cells, cases, limits)
    if problem.fingerprint() != row["problem_id"]:
        raise ValueError("Problem changed during mesh study")
    return row


def _verdict(rows, rtol):
    if any(not row["cases"] for row in rows):
        return "invalid_geometry"
    if any(not c["passed"] for c in rows[0].get("independent", {}).values()):
        return "disagreement"
    if any(abs(row["volume_error"]) > 0.02 for row in rows):
        return "inconclusive"
    # Include every case, even when only one displacement is constrained.
    series = [[row["sampled_volume"] for row in rows]]
    for name in rows[0]["cases"]:
        for key in ("largest_displacement", "compliance", "deflection"):
            series.append([row["cases"][name][key] for row in rows])
    failed = False
    for column in zip(*(r["limits"] for r in rows), strict=True):
        values = [li["value"] for li in column]
        series.append(values)
        margins = [li["margin"] for li in column]
        if len({li["met"] for li in column}) != 1 or min(map(abs, margins)) < np.ptp(values):
            return "inconclusive"
        if min(margins) < 0 <= max(margins):
            return "inconclusive"
        if min(margins) < 0 and all(li["value"] <= li["at_most"] * (1 + MET) for li in column):
            # In particular, float32 STL coordinates can move an exactly
            # full cell boundary slightly above the cap on every grid.
            # Keep the raw margins and do not certify a negative one.
            return "inconclusive"
        failed |= min(margins) < 0
    for values in series:
        if not np.isfinite(values).all() or np.ptp(values) > rtol * max(map(abs, values)):
            return "inconclusive"
    return "failed" if failed else "consistent"


def mesh_study(path, problems, *, rtol=MET, independent=False, use_gpu=False, matrix_free=None):
    """Compare the same STL on two or more grids, coarsest first.

    Supply problems rebuilt in physical coordinates for each pitch. The
    spread test uses every grid. Set independent=True for a scikit-fem
    comparison on the first grid. This directly factors a sparse matrix.
    Inspect unverified for differences in supports, loads or custom
    functions that prevent a conclusion across grids.
    """
    if isinstance(rtol, bool) or not isinstance(rtol, Real) or not 0 < rtol <= 1:
        raise ValueError("rtol must be in (0, 1]")
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    unverified = set()
    settings = OptimizationSettings(rmin=1.0, use_gpu=use_gpu, matrix_free=matrix_free)
    for problem in problems:
        problem.validate()
        spec, values, sizes, checks = _conditions(problem)
        if not rows:
            reference, expected = spec, values
            base_sizes, base_checks = sizes, checks
            coarse = problem
        elif problem.domain.pitch >= rows[-1]["pitch"]:
            raise ValueError("Supply strictly decreasing grid pitches")
        elif spec != reference or not np.allclose(values, expected, rtol=1e-9, atol=1e-9):
            raise ValueError("Physical frame, material, supports, load cases or limits changed")
        else:
            if not _check_resultants(coarse, problem):
                unverified.add("resultant_roundoff")
            if not _check_nested(coarse, problem) or not np.allclose(sizes, base_sizes, rtol=1e-9, atol=1e-9):
                unverified.add("torque_distribution")
            unverified.update(key for key, value in checks.items() if value != base_checks[key])
        rows.append(_sample(problem, path, settings, independent and not rows))
    if len(rows) < 2:
        raise ValueError("Supply at least two physical grids")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("STL changed during mesh study")
    status = _verdict(rows, rtol)
    if unverified and status in ("consistent", "failed"):
        status = "inconclusive"
    return dict(status=status, sha256=digest, unit=reference[0], rtol=float(rtol), grids=rows,
                unverified=sorted(unverified))
