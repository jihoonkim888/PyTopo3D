"""A resolved problem shared by optimizers and evaluators."""

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .core.connectivity import restrains_rigid_motion
from .core.printing import AXES, extent
from .geometry import Grid, Surface, _positive, _xyz
from .utils.assembly import body_forces, build_force_vector, build_supports, incident_nodes
from .utils.describe import describe

SIDES = ("+x", "-x", "+y", "-y", "+z", "-z")
METRES = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
# What a problem file can hold, and the choices that some entries have.
ENTRIES = {
    "": ("unit", "pitch", "origin", "material", "volume_fraction", "rules", "applied"),
    "material": ("young_modulus", "poisson_ratio", "density", "strength", "unit"),
    "rules": (
        "cases", "combine", "case_weights", "gravity", "limits", "mirrored", "extruded", "upward", "thickness", "load_sizes",
    ),
    "limits": ("kind", "at_most", "case", "direction"),
}
CHOICES = {"combine": ("worst", "sum"), "kind": ("largest", "deflection", "surface")}


@dataclass(frozen=True)
class Material:
    """Isotropic solid. Young's modulus and strength use force per squared domain unit.

    density in g/cm³ is needed for gravity, strength for a safety factor. unit names the
    length unit of both, such as "mm" for MPa. A problem on a grid in another unit then
    converts them. Without it the values count as they are.
    """

    young_modulus: float = 1.0
    poisson_ratio: float = 0.3
    density: float | None = None
    strength: float | None = None
    unit: str | None = None

    def __post_init__(self):
        for name in ("density", "strength"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else _positive(value, name))
        object.__setattr__(self, "young_modulus", _positive(self.young_modulus, "young_modulus"))
        nu = self.poisson_ratio
        if not np.isscalar(nu) or np.asarray(nu).dtype.kind not in "iuf" or not -1 < nu < 0.5:
            raise ValueError("poisson_ratio must be between -1 and 0.5")
        object.__setattr__(self, "poisson_ratio", float(nu))
        if self.unit is not None and self.unit not in METRES:
            raise ValueError("unit must be mm, cm or m")

    def _in_unit(self, unit):
        """The same material with force per squared length in this unit."""
        if self.unit in (None, unit):
            return self
        scale = (METRES[unit] / METRES[self.unit]) ** 2
        strength = None if self.strength is None else self.strength * scale
        return replace(self, young_modulus=self.young_modulus * scale, strength=strength, unit=unit)

    @property
    def _elastic(self):
        return {"young_modulus": self.young_modulus, "poisson_ratio": self.poisson_ratio}

    @property
    def _known(self):
        """All values that were given."""
        extra = {"density": self.density, "strength": self.strength, "unit": self.unit}
        return self._elastic | {k: v for k, v in extra.items() if v is not None}


class _Torque(NamedTuple):
    """One torque for a picture. Points are x, y, z in cells."""

    centre: np.ndarray  # of the surface. The axis runs through it
    moment: np.ndarray
    nodes: np.ndarray  # of the surface, each once
    forces: np.ndarray  # on these nodes


class Problem:
    """Resolved constraints in [y,x,z] order. Nodal arrays end with x,y,z components.

    With a volume_fraction the design is as stiff as this much material allows. Without
    one it is as light as the limits allow. nodal_forces act in every load case, and cases
    gives the forces of each case by name.
    """

    _arrays = ("excluded", "solid_mask", "fixed_dofs", "nodal_forces")

    def __init__(self, domain, *, volume_fraction=None, material=Material()):
        if not isinstance(domain, Grid):
            domain = Grid(domain)
        self.domain = domain
        self.material = material
        self.volume_fraction = None
        if volume_fraction is not None:
            self.volume_fraction = _positive(volume_fraction, "volume_fraction")
            if self.volume_fraction > 1:
                raise ValueError("volume_fraction cannot exceed one")
        nodal = tuple(i + 1 for i in domain.shape) + (3,)
        self.fixed_dofs = np.zeros(nodal, bool)
        self.nodal_forces = np.zeros(nodal)
        self.solid_mask = np.zeros(domain.shape, bool)
        self.excluded = np.zeros(domain.shape, bool)
        self._load_cases = {}
        self._always = False  # nodal_forces were declared to act in every case
        self._unnamed = False  # a load came without a case
        self._applied = {}  # what the methods below applied in each case, see _load_size
        self._combine, self._case_weights = "worst", {}
        self._pull = None  # acceleration vector, from gravity()
        self._limits = []
        self._mirrored, self._extruded, self._upward = "", "", None
        self._thickness = None
        self._own_goal, self._own_limits, self._sources = None, [], {}

    @property
    def material(self):
        return self._material

    @material.setter
    def material(self, material):
        if not isinstance(material, Material):
            raise TypeError("material must be a Material")
        self._material = material._in_unit(self.domain.unit)

    @property
    def obstacle_mask(self):
        return ~self.domain.inside | self.excluded

    @property
    def budget(self):
        """Material budget in equivalent full cells, including prescribed material."""
        fraction = 1.0 if self.volume_fraction is None else self.volume_fraction
        return fraction * int(np.count_nonzero(~self.obstacle_mask))

    @property
    def _classic(self):
        """One load and one volume, without limits or rules for the shape."""
        return not self._extras() and self.volume_fraction is not None

    @property
    def cases(self):
        """Nodal forces of every load case by name, without gravity."""
        if not self._load_cases:
            return {"load": self.nodal_forces}
        return {name: self.nodal_forces + f for name, f in self._load_cases.items()}

    @property
    def _loaded(self):
        """Nodes [y, x, z] that a force acts on in any case, without gravity."""
        return np.any([f.any(-1) for f in self.cases.values()], axis=0)

    def _load_size(self, case):
        """Sum of the forces of a case, each by its magnitude.

        The nodal forces alone would count too much. Behind a curved or slanted face some
        of them point the other way so that the others add up to the right moment.
        """
        total = {}
        for name in (None, case) if case in self._load_cases else (None,):
            for key, size in self._record(name)[0].items():
                total[key] = total.get(key, 0.0) + np.asarray(size, float)
        return sum(float(np.linalg.norm(v)) for v in total.values())

    @property
    def _shown(self):
        """Loads for a picture, those of every case first and then of each case: nodal forces, the
        torques apart from them, and whether somebody wrote some of the forces into the array.

        What acts behind a curved or slanted face stands at the node in front of it.
        """
        out = []
        for name in (None, *self._load_cases):
            applied, front, torques = self._record(name)
            # Files of 0.8.0 and before do not keep torques apart.
            others = [k for k in applied if not k.startswith(("force", "pressure")) and k not in torques]
            by_hand = any(_matters(applied[k], *applied.values()) for k in others)
            out.append((front, [t for t in torques.values() if t.moment.any()], by_hand))
        return out

    @property
    def _arrows(self):
        """The same with the torques among the nodal forces."""
        out = []
        for front, torques, _ in self._shown:
            front = front.copy() if torques else front
            for torque in torques:
                front[tuple(torque.nodes[:, [1, 0, 2]].T)] += torque.forces
            out.append(front)
        return out

    def _record(self, name):
        """What the methods applied, by surface, the forces and pressures at the nodes in front,
        and the torques.

        Forces written into the array directly count node by node.
        """
        forces = self.nodal_forces if name is None else self._load_cases[name]
        applied, front, *torques, known = self._applied.get(name, ({}, None, None))
        if known == _mark(forces):
            return applied, front, torques[0] if torques else {}  # 0.8.0 pickled none
        spread = float(np.linalg.norm(forces, axis=-1).sum())
        return ({f"nodes of {name}": spread} if spread else {}), forces, {}

    def _apply(self, case, surface, forces, kind, size, moment=None):
        """Add nodal forces to a case and remember how much was applied, and where.

        On one surface forces add up as vectors, pressures with their sign and torques about
        their axes.
        """
        array = self._loads(case)
        name = None if case == "all" else case
        applied, front, torques = self._record(name)
        applied, front, torques = dict(applied), front.copy(), dict(torques)
        np.add.at(array, tuple(surface.nodes[:, [1, 0, 2]].T), forces)
        key = f"{kind} on {hashlib.sha256(surface.nodes.tobytes() + surface.weights.tobytes()).hexdigest()}"
        # In a file of 0.8.0 or before, an earlier torque on this surface is among the forces.
        mixed = key not in torques and _matters(applied.get(key, 0.0), size)
        applied[key] = np.asarray(applied.get(key, 0.0), float) + size
        if moment is None or mixed:
            np.add.at(front, tuple(surface._front[:, [1, 0, 2]].T), forces)
        else:
            torque = self._in_front(surface, forces, moment)
            if key in torques:
                before = torques[key]
                torque = torque._replace(moment=before.moment + moment, forces=before.forces + torque.forces)
                if not _matters(torque.moment, moment):  # both cancel out
                    torque = torque._replace(moment=0 * moment, forces=0 * torque.forces)
            torques[key] = torque
        self._applied[name] = applied, front, torques, _mark(array)

    def _in_front(self, surface, forces, moment):
        """A torque with its forces added up at the nodes in front of its surface."""
        size = np.array(self.domain.dimensions) + 1
        ids, at = np.unique(np.ravel_multi_index(surface._front.T, size), return_inverse=True)
        total = np.stack([np.bincount(at.ravel(), forces[:, i], len(ids)) for i in range(3)], 1)
        centre = (surface.centroid - self.domain.origin) / self.domain.pitch
        return _Torque(centre, moment, np.stack(np.unravel_index(ids, size), 1), total)

    def _own_weight(self, density):
        """Nodal forces of the weight of a density field."""
        if self._weight_per_volume is None:
            return np.zeros_like(self.nodal_forces)
        return body_forces(density, self._weight_per_volume, self.domain.pitch)

    def _case_name(self, case=None):
        """The name of a case, or of the only one. Raises ValueError for any other."""
        names = list(self.cases)
        if case is None and len(names) == 1:
            return names[0]
        if case not in names:
            raise ValueError(f"Name one of the cases: {', '.join(names)}")
        return case

    def _loads(self, case):
        """The nodal array that a load of this case goes to."""
        if case is None:
            if self._load_cases:
                raise ValueError("Other loads name a case. Name this one, or pass case='all' if it always acts")
            self._unnamed = True
            return self.nodal_forces
        if not isinstance(case, str) or not case:
            raise ValueError("case must be a name")
        if case == "all":
            self._always = True
            return self.nodal_forces
        if case not in self._load_cases:
            if self.nodal_forces.any() and (self._unnamed or not self._always):
                raise ValueError("An earlier load has no case. Name every case, or pass case='all' to a load that always acts")
            self._load_cases[case] = np.zeros_like(self.nodal_forces)
        return self._load_cases[case]

    def _check_surface(self, surface):
        d = self.domain
        if not isinstance(surface, Surface):
            raise TypeError("Expected a domain surface")
        if (surface.pitch, surface.origin, surface.unit, surface.cells.shape) != (
            d.pitch,
            d.origin,
            d.unit,
            d.shape,
        ):
            raise ValueError("The surface belongs to another domain")
        if (self.obstacle_mask & surface.cells).any():
            raise ValueError("The surface touches cells that are excluded. Leave them out, for example with where=")
        return tuple(surface.nodes[:, [1, 0, 2]].T)

    def fix(self, surface, axes="xyz", *, preserve=False):
        """Clamp selected world translations. Set preserve=True to keep the mounting surface."""
        self._check_surface(surface)
        if not isinstance(axes, str) or not axes or not set(axes) <= set("xyz"):
            raise ValueError("axes must name one or more of x, y and z")
        idx = tuple(surface._front[:, [1, 0, 2]].T)
        for axis in axes:
            self.fixed_dofs[idx + ("xyz".index(axis),)] = True
        if preserve:
            self.solid_mask |= surface._layer

    def force(self, surface, *, total, preserve=True, case=None):
        """Distribute a single total force by area. Forces of the same case superpose.

        Forces that act at different times belong to different cases. case="all" acts always.
        """
        self._check_surface(surface)
        total = _xyz(total, "total")
        if not total.any():
            raise ValueError("A force cannot be zero")
        share = (surface.weights / surface.area)[:, None]
        self._apply(case, surface, share * total, "force", total)
        if preserve:
            self.solid_mask |= surface._layer

    def torque(self, surface, moment, *, preserve=True, case=None):
        """Turn a surface about its centroid with a moment (x, y, z) in force times domain unit.

        Every point is pushed sideways in proportion to its distance from the axis. The
        pushes add up to the moment and to no net force.
        """
        self._check_surface(surface)
        moment = _xyz(moment, "moment")
        if not moment.any():
            raise ValueError("A torque cannot be zero")
        arm, w = surface._spots - surface.centroid, surface.weights
        inertia = w @ (arm**2).sum(axis=1) * np.eye(3) - arm.T @ (w[:, None] * arm)
        size = np.linalg.eigvalsh(inertia)
        if size[0] <= 1e-9 * size[-1]:
            raise ValueError("A torque needs a surface that is more than a line. Refine the grid")
        push = np.cross(np.linalg.solve(inertia, moment), arm)
        size = float(w @ np.linalg.norm(push, axis=1))
        self._apply(case, surface, w[:, None] * push, "torque", size * moment / np.linalg.norm(moment), moment)
        if preserve:
            self.solid_mask |= surface._layer

    def gravity(self, direction="-z", *, acceleration=9.80665):
        """Let the design carry its own weight in every case. Forces must be in newtons.

        Set Material(density=...) in g/cm³. direction is a side such as "-z" or a vector.
        """
        if self.material.density is None:
            raise ValueError("Gravity needs Material(density=...) in g/cm³")
        if isinstance(direction, str):
            direction = self._side(direction)
        way = _xyz(direction, "direction")
        size = _positive(np.linalg.norm(way), "length of direction")
        self._pull = way / size * _positive(acceleration, "acceleration")

    @property
    def _weight_per_volume(self):
        """Force vector on a unit of volume."""
        if self._pull is None:
            return None
        if self.material.density is None:
            raise ValueError("Gravity needs Material(density=...) in g/cm³")
        return self._pull * 1000 * self.material.density * METRES[self.domain.unit] ** 3

    @staticmethod
    def _side(name):
        if name not in SIDES:
            raise ValueError(f"Choose one of {', '.join(SIDES)}")
        return np.eye(3)["xyz".index(name[1])] * (1 if name[0] == "+" else -1)

    def pressure(self, surface, value, *, preserve=True, case=None):
        """Positive pressure acts inward. The resultant depends on the face normals."""
        self._check_surface(surface)
        if (
            not np.isscalar(value)
            or np.asarray(value).dtype.kind not in "iuf"
            or not np.isfinite(value)
            or not value
        ):
            raise ValueError("pressure must be finite and nonzero")
        forces = -float(value) * surface.normals * surface.weights[:, None]
        self._apply(case, surface, forces, "pressure", float(value) * surface.area)
        if preserve:
            self.solid_mask |= surface._layer

    def combine_cases(self, how="worst", **weights):
        """Choose what a stiff design means under several loads.

        "worst" makes the largest deflection of any case as small as possible, the mean displacement
        along its load. "sum" adds up the compliances, each times its weight, for example
        combine_cases("sum", lift=2, crash=1). A case without a weight counts once.
        """
        if how not in ("worst", "sum") or (weights and how == "worst"):
            raise ValueError('Use combine_cases("worst") or combine_cases("sum", name=weight)')
        self._combine = how
        self._case_weights = {name: _positive(w, f"weight of {name}") for name, w in weights.items()}

    def limit_displacement(self, at_most, *, where=None, direction=None, case=None, preserve=True):
        """Let the design move at most this far, in domain units, in every case or in one.

        No point of the design moves further. where="load" bounds the deflection instead, which is
        the mean displacement along the load and takes half the time. With a surface it is the
        mean displacement of that surface, along direction if given. Its cells are then reserved,
        as those under a force are, unless preserve is False.
        """
        kind = "largest" if where is None else "deflection" if isinstance(where, str) and where == "load" else "surface"
        limit = {"kind": kind, "at_most": _positive(at_most, "at_most"), "case": case}
        if kind == "surface":
            idx = self._check_surface(where)
            share = np.zeros(self.fixed_dofs.shape[:3])
            np.add.at(share, idx, where.weights / where.area)
            limit["share"] = share
            if preserve:
                self.solid_mask |= where._layer
            if direction is not None:
                way = _xyz(self._side(direction) if isinstance(direction, str) else direction, "direction")
                limit["direction"] = (way / _positive(np.linalg.norm(way), "length of direction")).tolist()
        elif direction is not None:
            raise ValueError("direction needs a surface in where")
        self._limits.append(limit)

    def mirror(self, axes):
        """Make the design the same on both sides of the middle, for example mirror("x"). Calls add up."""
        self._mirrored = "".join(a for a in "xyz" if a in self._mirrored + self._axes(axes))

    def extrude(self, axis):
        """Keep the same section all along one axis, as in a sheet or a profile."""
        if len(self._axes(axis)) != 1:
            raise ValueError("Choose one axis to extrude along")
        self._extruded = axis

    @staticmethod
    def _axes(axes):
        if not isinstance(axes, str) or not axes or not set(axes) <= set("xyz") or len(set(axes)) < len(axes):
            raise ValueError("Name one or more of the axes x, y and z")
        return axes

    def self_supporting(self, up="+z"):
        """Keep every part of the design on material below it, for printing along up without supports.

        A cell stays only if the cell below it or one of that cell's four neighbours is
        solid. This is a slope of 45 degrees. The first layer rests on the plate.
        """
        self._side(up)
        self._upward = up

    def min_thickness(self, length):
        """Leave out branches and walls thinner than this length in domain units."""
        length = _positive(length, "length")
        if length < 2 * self.domain.pitch:
            raise ValueError("A thickness takes at least two cells. Choose a smaller pitch")
        self._thickness = length

    def minimize(self, function, *, name=None):
        """Use your own goal instead of stiffness or volume. See docs/own-goals.md."""
        self._own_goal = self._own(function, name)

    def limit(self, function, at_most, *, name=None):
        """Keep the value of your own function at or below a positive bound."""
        self._own_limits.append((*self._own(function, name), _positive(at_most, "at_most")))

    def _own(self, function, name):
        if not callable(function):
            raise TypeError("Expected a function of a design state")
        name = str(name or getattr(function, "__name__", "function"))
        if name == "volume":
            raise ValueError("volume is the name of the built-in limit. Choose another")
        # As it is now, for it may note things down while it runs.
        self._sources[id(function)] = describe(function)
        return function, name

    def _cells(self, region, depth):
        face = isinstance(region, Surface)
        if face:
            self._check_surface(region)
            region = region.cells
        mask = np.asarray(region)
        if mask.shape != self.domain.shape or mask.dtype != bool or not mask.any():
            raise ValueError("Expected a nonempty boolean cell mask or surface")
        if depth is not None:
            depth = _positive(depth, "depth")
            distance = distance_transform_edt(~mask, sampling=self.domain.pitch)
            # A surface already includes the first layer. For masks,
            # depth is a dilation radius measured between cell centres. Three cells of
            # 1.4 mm are no more and no less than 4.2 mm, whatever the rounding says.
            near = 1e-9 * self.domain.pitch
            mask = distance < depth - near if face else distance <= depth + near
        mask = mask & self.domain.inside
        if not mask.any():
            raise ValueError("Region misses the domain")
        return mask

    def preserve(self, region, *, depth=None):
        """Reserve cells in the total budget. Depth grows the region in world units."""
        mask = self._cells(region, depth)
        if (mask & self.excluded).any():
            raise ValueError("Preserved and excluded cells overlap")
        self.solid_mask |= mask

    def exclude(self, region, *, depth=None):
        mask = self._cells(region, depth)
        if (mask & self.solid_mask).any():
            raise ValueError("Preserved and excluded cells overlap")
        self.excluded |= mask

    def resultant(self, about=(0, 0, 0), *, free_only=False, case=None):
        """Return applied force and moment about a specified xyz point, without gravity.

        With several cases name one of them.
        """
        loads = self.cases[self._case_name(case)]
        if free_only:
            loads = np.where(self.fixed_dofs, 0.0, loads)
        idx = np.nonzero(loads.any(axis=-1))
        points = self.domain.origin + np.stack(idx, axis=-1)[:, [1, 0, 2]] * self.domain.pitch
        f = loads[idx]

        # Large opposing contributions can leave a spurious moment when
        # accumulated in node order. Keep the small terms across cancellation.
        def total(vectors):
            return np.array([math.fsum(component) for component in vectors.T])

        return total(f), total(np.cross(points - _xyz(about, "about"), f))

    @classmethod
    def from_cells(
        cls,
        domain,
        *,
        volume_fraction,
        material=Material(),
        force_field=None,
        support_mask=None,
        solid_mask=None,
        preserve_loads=True,
        preserve_supports=False,
    ):
        """Resolve the version 0.5 element convention, including implicit clamp and edge load."""
        from .core.preservation import resolve_solid_mask

        p = cls(domain, volume_fraction=volume_fraction, material=material)
        d = p.domain
        p.solid_mask = resolve_solid_mask(
            d.shape,
            obstacle_mask=p.obstacle_mask,
            solid_mask=solid_mask,
            force_field=force_field,
            support_mask=support_mask,
            preserve_loads=preserve_loads,
            preserve_supports=preserve_supports,
        )
        for mask, tail, kinds in ((support_mask, (), "b"), (force_field, (3,), "iuf")):
            if mask is not None:
                a = np.asarray(mask)
                if (
                    a.shape != d.shape + tail
                    or a.dtype.kind not in kinds
                    or not np.isfinite(a).all()
                    or a[p.obstacle_mask].any()
                ):
                    raise ValueError("Invalid or excluded force or support cells")
        n = p.nodal_forces.size
        f = build_force_vector(*d.dimensions, n, force_field)
        _, fixed = build_supports(*d.dimensions, n, support_mask)
        p.nodal_forces[:] = f.reshape(-1, 3).reshape(p.nodal_forces.shape, order="F")
        bc = np.zeros(n, bool)
        bc[fixed] = True
        p.fixed_dofs[:] = bc.reshape(-1, 3).reshape(p.fixed_dofs.shape, order="F")
        if support_mask is None:
            # Clamp the available part of the plane, leaving void-only nodes free.
            p.fixed_dofs[~incident_nodes(~p.obstacle_mask)] = False
        return p

    def validate(self):
        shape = self.domain.shape
        nodes = tuple(i + 1 for i in shape) + (3,)
        named = {f"load case {name}": f for name, f in self._load_cases.items()}
        for name, a in {**{k: getattr(self, k) for k in self._arrays}, **named}.items():
            nodal = name in ("nodal_forces", "fixed_dofs") or name in named
            dtype = float if name == "nodal_forces" or name in named else bool
            if not isinstance(a, np.ndarray) or a.shape != (nodes if nodal else shape) or a.dtype != dtype:
                raise ValueError(f"Invalid {name} array")
        available = incident_nodes(~self.obstacle_mask)
        for name, forces in self.cases.items():
            where = f" in case {name}" if self._load_cases else ""
            if not np.isfinite(forces).all() or not (
                forces[~self.fixed_dofs].any() or self._weight_per_volume is not None
            ):
                raise ValueError(f"Expected finite forces with at least one nonzero free component{where}")
            if forces[~available].any():
                raise ValueError("Load or support outside available cells")
        if not self.fixed_dofs.any():
            raise ValueError("Expected nonempty restraints")
        if not restrains_rigid_motion(np.argwhere(self.fixed_dofs)):
            raise ValueError("fixed_dofs must restrain all six rigid motions")
        if self.fixed_dofs[~available].any():
            raise ValueError("Load or support outside available cells")
        if (self.obstacle_mask & self.solid_mask).any():
            raise ValueError("Prescribed material overlaps excluded cells")
        fraction = self.volume_fraction
        if (fraction is not None and not 0 < fraction <= 1) or self.solid_mask.sum() > self.budget + 1e-12:
            raise ValueError("Invalid or insufficient material budget")
        self._validate_rules()

    def _check_goal(self):
        """An optimization needs something to aim for. Evaluating a design does not."""
        if self.volume_fraction is None and self._own_goal is None and not (self._limits or self._own_limits):
            raise ValueError("Give a volume_fraction, or limits that the lightest design has to meet")
        if (
            self.volume_fraction is None and self._own_goal is None and not self._own_limits
            and not self.solid_mask.any() and not any(f.any() for f in self.cases.values())
        ):
            raise ValueError(
                "Under nothing but its own weight the lightest design is an empty one. "
                "Reserve what has to be there with preserve, or add a load"
            )

    def _validate_rules(self):
        for name in [*self._case_weights, *(limit["case"] for limit in self._limits)]:
            if name is not None and name not in self.cases:
                raise ValueError(f"There is no load case {name!r}. The cases are {', '.join(self.cases)}")
        for name in self._mirrored:
            axis = AXES[name]
            part = extent(~self.obstacle_mask, axis)
            for mask in (self.obstacle_mask[part], self.solid_mask[part]):
                if (mask != np.flip(mask, axis)).any():
                    raise ValueError(
                        f"Cannot mirror {name}: the available or the reserved cells differ between the sides. "
                        "A drawn part needs a pitch that divides its size along this axis"
                    )
        if self._upward and self._upward[1] in self._mirrored:
            raise ValueError(f"A design printed along {self._upward} cannot be mirrored along the same axis")
        if self._extruded:
            axis = AXES[self._extruded]
            part = extent(~self.obstacle_mask, axis)
            for mask in (self.obstacle_mask[part], self.solid_mask[part]):
                if (mask != mask.any(axis=axis, keepdims=True)).any():
                    raise ValueError(
                        f"Cannot extrude along {self._extruded}: the available or the reserved cells change on the way"
                    )

    def _extras(self):
        """Everything beyond one load and one volume, in a form for JSON. Empty for a classic problem."""
        extras = {}
        if self._load_cases:
            extras.update(cases=list(self._load_cases), combine=self._combine, case_weights=self._case_weights)
        if self._weight_per_volume is not None:
            extras["gravity"] = self._pull.tolist()
        if self._limits:
            extras["limits"] = [{k: v for k, v in limit.items() if k != "share"} for limit in self._limits]
        for name in ("mirrored", "extruded", "upward", "thickness"):
            if getattr(self, "_" + name):
                extras[name] = getattr(self, "_" + name)
        own = [("minimize", *self._own_goal, None)] if self._own_goal else []
        own += [("limit", *limit) for limit in self._own_limits]
        if own:
            extras["functions"] = [
                [kind, name, at_most, self._sources.get(id(f)) or describe(f)] for kind, f, name, at_most in own
            ]
        if extras:
            extras["load_sizes"] = [self._load_size(name) for name in self.cases]
        return extras

    def _metadata(self):
        d = self.domain
        extras, material = self._extras(), self.material._known
        # Files of classic problems stay readable by versions before load cases.
        plain = self._classic and material == self.material._elastic
        return {
            "schema": f"pytopo3d.problem/{1 if plain else 2}",
            "unit": d.unit,
            "pitch": d.pitch,
            "origin": d.origin,
            "material": material,
            "volume_fraction": self.volume_fraction,
            **({} if plain else {"rules": extras}),
        }

    def _data(self):
        data = dict(inside=self.domain.inside, **{k: getattr(self, k) for k in self._arrays})
        data.update({f"case{i}": f for i, f in enumerate(self._load_cases.values())})
        data.update({f"share{i}": limit["share"] for i, limit in enumerate(self._limits) if "share" in limit})
        return data

    def fingerprint(self):
        digest = hashlib.sha256(json.dumps(self._metadata(), sort_keys=True).encode())
        for name, a in self._data().items():
            digest.update(f"{name}:{a.shape}:{a.dtype}".encode())
            digest.update(a.tobytes())
        return digest.hexdigest()

    def save(self, path):
        """Write a JSON manifest and content-addressed arrays without pickling CAD objects."""
        self.validate()
        if self._own_goal or self._own_limits:
            raise ValueError("Your own functions cannot be saved. Save the problem before you add them")
        path = Path(path)
        ident = self.fingerprint()
        data = path.with_name(f"{path.stem}-{ident}.npz")
        if path.exists():
            raise FileExistsError(path)
        picture = self._picture_data()
        if data.exists():
            with np.load(data, allow_pickle=False) as arrays:
                for k, a in self._data().items():
                    if not _same(arrays[k], a):
                        raise ValueError("Existing array archive does not match the problem")
                kept = {k: arrays[k] for k in arrays.files if k.startswith(("arrows", "front", "torque"))}
            if kept.keys() != picture.keys() or not all(_same(kept[k], a) for k, a in picture.items()):
                data.unlink()  # an earlier version wrote it, or the same forces came in another way
        if not data.exists():
            with data.open("xb") as f:
                np.savez_compressed(f, **self._data(), **picture)
        # How much each surface was loaded with. Versions that do not know this key ignore it.
        applied = {
            name or "": {k: np.asarray(v, float).tolist() for k, v in self._record(name)[0].items()}
            for name in (None, *self._load_cases)
        }
        with path.open("x", encoding="utf-8") as f:
            json.dump(dict(**self._metadata(), fingerprint=ident, applied=applied), f, indent=2, allow_nan=False)
            f.write("\n")

    def _picture_data(self):
        """Arrays that only a picture needs. Versions up to 0.8.0 read no more than the arrows."""
        data = {f"arrows{i}": f for i, f in enumerate(self._arrows)}
        for i, (_, front, torques) in enumerate(map(self._record, (None, *self._load_cases))):
            if torques:
                data.update({f"front{i}": front, f"torques{i}": np.array(list(torques))})
            for j, (centre, moment, nodes, forces) in enumerate(torques.values()):
                data[f"torque{i}_{j}"] = np.r_[[np.r_[centre, moment]], np.c_[nodes, forces]]
        return data

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.pop("schema") not in ("pytopo3d.problem/1", "pytopo3d.problem/2"):
            raise ValueError("Unsupported problem version")
        ident = meta.pop("fingerprint")
        if not isinstance(ident, str) or len(ident) != 64 or set(ident) - set("0123456789abcdef"):
            raise ValueError("Invalid problem fingerprint")
        data = path.with_name(f"{path.stem}-{ident}.npz")
        rules = meta.get("rules", {})
        _check_entries(meta)
        with np.load(data, allow_pickle=False) as arrays:
            grid = Grid(
                arrays["inside"], origin=meta["origin"], pitch=meta["pitch"], unit=meta["unit"]
            )
            p = cls(
                grid, volume_fraction=meta["volume_fraction"], material=Material(**meta["material"])
            )
            for k in cls._arrays:
                setattr(p, k, arrays[k])
            p._load_cases = {name: arrays[f"case{i}"] for i, name in enumerate(rules.get("cases", []))}
            for i, (name, record) in enumerate(meta.get("applied", {}).items()):
                forces = p._load_cases[name] if name else p.nodal_forces
                front, torques = arrays[f"arrows{i}"] if f"arrows{i}" in arrays else forces, {}
                if f"front{i}" in arrays:
                    front = arrays[f"front{i}"]
                    for j, key in enumerate(arrays[f"torques{i}"].tolist()):
                        a = arrays[f"torque{i}_{j}"]
                        torques[key] = _Torque(a[0, :3], a[0, 3:], a[1:, :3].astype(int), a[1:, 3:])
                p._applied[name or None] = record, front, torques, _mark(forces)
            p._limits = [
                limit | ({"share": arrays[f"share{i}"]} if f"share{i}" in arrays else {})
                for i, limit in enumerate(rules.get("limits", []))
            ]
        p._always = bool(p._load_cases)
        if "gravity" in rules:
            p._pull = np.array(rules["gravity"])
        for name in ("combine", "case_weights", "mirrored", "extruded", "upward", "thickness"):
            if name in rules:
                setattr(p, "_" + name, rules[name])
        p.validate()
        if p.fingerprint() != ident:
            raise ValueError("Problem data does not match its fingerprint")
        return p


def _check_entries(meta):
    """Refuse what this version would leave out of the problem. A later one may have written it."""
    rules = meta.get("rules", {})
    parts = [("", meta), ("material", meta["material"]), ("rules", rules)]
    parts += [("limits", limit) for limit in rules.get("limits", [])]
    for part, entries in parts:
        for name, value in entries.items():
            if name not in ENTRIES[part]:
                found = f"entry {name!r}"
            elif name in CHOICES and value not in CHOICES[name]:
                found = f"{name} {value!r}"
            else:
                continue
            where = f"the {part} of the problem file" if part else "the problem file"
            raise ValueError(f"Unknown {found} in {where}. A later version of PyTopo3D may have written it")


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _matters(size, *others):
    """Whether it is more than what rounding leaves of these."""
    return np.abs(size).max() > 1e-9 * max(np.abs(other).max() for other in others)


def _mark(array):
    """Tells whether an array has changed since."""
    return hashlib.blake2b(array.tobytes()).digest()
