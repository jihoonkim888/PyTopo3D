"""A resolved single-load problem shared by optimizers and evaluators."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .core.connectivity import restrains_rigid_motion
from .geometry import Grid, Surface, _positive, _xyz
from .utils.assembly import build_force_vector, build_supports, incident_nodes


@dataclass(frozen=True)
class Material:
    """Isotropic solid. Young's modulus uses force per squared domain unit."""

    young_modulus: float = 1.0
    poisson_ratio: float = 0.3

    def __post_init__(self):
        object.__setattr__(self, "young_modulus", _positive(self.young_modulus, "young_modulus"))
        nu = self.poisson_ratio
        if not np.isscalar(nu) or np.asarray(nu).dtype.kind not in "iuf" or not -1 < nu < 0.5:
            raise ValueError("poisson_ratio must be between -1 and 0.5")
        object.__setattr__(self, "poisson_ratio", float(nu))


class Problem:
    """Resolved constraints in [y,x,z] order. Nodal arrays end with x,y,z components."""

    _arrays = ("excluded", "solid_mask", "fixed_dofs", "nodal_forces")

    def __init__(self, domain, *, volume_fraction, material=Material()):
        if not isinstance(domain, Grid):
            domain = Grid(domain)
        if not isinstance(material, Material):
            raise TypeError("material must be a Material")
        self.domain = domain
        self.material = material
        self.volume_fraction = _positive(volume_fraction, "volume_fraction")
        if self.volume_fraction > 1:
            raise ValueError("volume_fraction cannot exceed one")
        nodal = tuple(i + 1 for i in domain.shape) + (3,)
        self.fixed_dofs = np.zeros(nodal, bool)
        self.nodal_forces = np.zeros(nodal)
        self.solid_mask = np.zeros(domain.shape, bool)
        self.excluded = np.zeros(domain.shape, bool)

    @property
    def obstacle_mask(self):
        return ~self.domain.inside | self.excluded

    @property
    def budget(self):
        """Material budget in equivalent full cells, including prescribed material."""
        return self.volume_fraction * int(np.count_nonzero(~self.obstacle_mask))

    def _check_surface(self, surface):
        d = self.domain
        if not isinstance(surface, Surface):
            raise TypeError("Expected a domain surface")
        if (surface.pitch, surface.origin, surface.unit, surface.cells.shape) != (
            d.pitch,
            d.origin,
            d.unit,
            d.shape,
        ) or (self.obstacle_mask & surface.cells).any():
            raise ValueError("Surface is incompatible with this domain")
        return tuple(surface.nodes[:, [1, 0, 2]].T)

    def fix(self, surface, axes="xyz"):
        """Clamp selected world translations at surface nodes."""
        idx = self._check_surface(surface)
        if not isinstance(axes, str) or not axes or not set(axes) <= set("xyz"):
            raise ValueError("axes must name one or more of x, y and z")
        for axis in axes:
            self.fixed_dofs[idx + ("xyz".index(axis),)] = True

    def force(self, surface, *, total, preserve=True):
        """Distribute a single total force by area. Repeated calls superpose."""
        idx = self._check_surface(surface)
        total = _xyz(total, "total")
        if not total.any():
            raise ValueError("A force cannot be zero")
        np.add.at(self.nodal_forces, idx, (surface.weights / surface.area)[:, None] * total)
        if preserve:
            self.solid_mask |= surface.cells

    def pressure(self, surface, value, *, preserve=True):
        """Positive pressure acts inward. The resultant depends on the face normals."""
        idx = self._check_surface(surface)
        if (
            not np.isscalar(value)
            or np.asarray(value).dtype.kind not in "iuf"
            or not np.isfinite(value)
            or not value
        ):
            raise ValueError("pressure must be finite and nonzero")
        np.add.at(
            self.nodal_forces, idx, -float(value) * surface.normals * surface.weights[:, None]
        )
        if preserve:
            self.solid_mask |= surface.cells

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
            # depth is a dilation radius measured between cell centres.
            mask = distance < depth if face else distance <= depth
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

    def resultant(self, about=(0, 0, 0), *, free_only=False):
        """Return applied force and moment about a specified xyz point."""
        loads = (
            np.where(self.fixed_dofs, 0.0, self.nodal_forces) if free_only else self.nodal_forces
        )
        idx = np.nonzero(loads.any(axis=-1))
        points = self.domain.origin + np.stack(idx, axis=-1)[:, [1, 0, 2]] * self.domain.pitch
        f = loads[idx]
        return f.sum(axis=0), np.cross(points - _xyz(about, "about"), f).sum(axis=0)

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
        for name in self._arrays:
            a = getattr(self, name)
            expected = nodes if name in ("nodal_forces", "fixed_dofs") else shape
            dtype = float if name == "nodal_forces" else bool
            if not isinstance(a, np.ndarray) or a.shape != expected or a.dtype != dtype:
                raise ValueError(f"Invalid {name} array")
        if (
            not np.isfinite(self.nodal_forces).all()
            or not self.nodal_forces[~self.fixed_dofs].any()
        ):
            raise ValueError("Expected finite forces with at least one nonzero free component")
        if not self.fixed_dofs.any():
            raise ValueError("Expected nonempty restraints")
        if not restrains_rigid_motion(np.argwhere(self.fixed_dofs)):
            raise ValueError("fixed_dofs must restrain all six rigid motions")
        if (self.obstacle_mask & self.solid_mask).any():
            raise ValueError("Prescribed material overlaps excluded cells")
        if not 0 < self.volume_fraction <= 1 or self.solid_mask.sum() > self.budget + 1e-12:
            raise ValueError("Invalid or insufficient material budget")
        available = incident_nodes(~self.obstacle_mask)
        if self.nodal_forces[~available].any() or self.fixed_dofs[~available].any():
            raise ValueError("Load or support outside available cells")

    def _metadata(self):
        d = self.domain
        return {
            "schema": "pytopo3d.problem/1",
            "unit": d.unit,
            "pitch": d.pitch,
            "origin": d.origin,
            "material": asdict(self.material),
            "volume_fraction": self.volume_fraction,
        }

    def _data(self):
        return dict(inside=self.domain.inside, **{k: getattr(self, k) for k in self._arrays})

    def fingerprint(self):
        digest = hashlib.sha256(json.dumps(self._metadata(), sort_keys=True).encode())
        for name, a in self._data().items():
            digest.update(f"{name}:{a.shape}:{a.dtype}".encode())
            digest.update(a.tobytes())
        return digest.hexdigest()

    def save(self, path):
        """Write a JSON manifest and content-addressed arrays without pickling CAD objects."""
        self.validate()
        path = Path(path)
        ident = self.fingerprint()
        data = path.with_name(f"{path.stem}-{ident}.npz")
        if path.exists():
            raise FileExistsError(path)
        if data.exists():
            with np.load(data, allow_pickle=False) as arrays:
                for k, a in self._data().items():
                    b = arrays[k]
                    if b.dtype != a.dtype or b.shape != a.shape or b.tobytes() != a.tobytes():
                        raise ValueError("Existing array archive does not match the problem")
        else:
            with data.open("xb") as f:
                np.savez_compressed(f, **self._data())
        with path.open("x", encoding="utf-8") as f:
            json.dump(dict(**self._metadata(), fingerprint=ident), f, indent=2, allow_nan=False)
            f.write("\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.pop("schema") != "pytopo3d.problem/1":
            raise ValueError("Unsupported problem version")
        ident = meta.pop("fingerprint")
        if not isinstance(ident, str) or len(ident) != 64 or set(ident) - set("0123456789abcdef"):
            raise ValueError("Invalid problem fingerprint")
        data = path.with_name(f"{path.stem}-{ident}.npz")
        with np.load(data, allow_pickle=False) as arrays:
            grid = Grid(
                arrays["inside"], origin=meta["origin"], pitch=meta["pitch"], unit=meta["unit"]
            )
            p = cls(
                grid, volume_fraction=meta["volume_fraction"], material=Material(**meta["material"])
            )
            for k in cls._arrays:
                setattr(p, k, arrays[k])
        p.validate()
        if p.fingerprint() != ident:
            raise ValueError("Problem data does not match its fingerprint")
        return p
