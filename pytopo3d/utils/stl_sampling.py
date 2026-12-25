"""Sample an exported, closed STL on its original unit FE grid."""

from numbers import Real
from pathlib import Path

import numpy as np

from .later import Later

trimesh = Later("trimesh")
SHIFTS = 1e-8, 1.7e-8, 2.9e-8, 4.3e-8  # a ray through an edge can miss both of its triangles


def windings(triangles, shape, shift):
    """Count signed crossings along z below every centre, using each triangle's projected bounds.

    The array is [x, y, z]. One more entry along z counts all crossings of a line, which add
    up to zero unless it passes an opening in the surface.
    """
    nx, ny, nz = shape
    offset = np.array([0.5 + shift, 0.5 + shift * 0.61803398875])
    crossings = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    for start in range(0, len(triangles), 8192):
        tri = triangles[start : start + 8192]
        # A face parallel to the ray can't contribute a signed crossing.
        # Skip it before expanding bounds and dividing by the projected area.
        u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        areas = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        low = np.maximum(0, np.ceil(tri[:, :, :2].min(1) - offset).astype(int))
        high = np.minimum([nx, ny], np.floor(tri[:, :, :2].max(1) - offset).astype(int) + 1)
        width = np.maximum(0, high - low)
        counts = width.prod(axis=1)
        counts[areas == 0] = 0
        ids = np.repeat(np.arange(len(tri)), counts)
        if not len(ids):
            continue
        index = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
        ix = low[ids, 0] + index // width[ids, 1]
        iy = low[ids, 1] + index % width[ids, 1]
        a, u, v, det = tri[ids, 0], u[ids], v[ids], areas[ids]
        dx, dy = ix + offset[0] - a[:, 0], iy + offset[1] - a[:, 1]
        r = (dx * v[:, 1] - dy * v[:, 0]) / det
        s = (dy * u[:, 0] - dx * u[:, 1]) / det
        hit = (r >= 0) & (s >= 0) & (r + s <= 1)
        z = a[hit, 2] + r[hit] * u[hit, 2] + s[hit] * v[hit, 2]
        iz = np.clip(np.ceil(z - 0.5 - shift).astype(int), 0, nz)
        np.add.at(crossings, (ix[hit], iy[hit], iz), -np.sign(det[hit]).astype(int))
    return crossings.cumsum(axis=2)


def _scan(triangles, shape, shift, *, overlap=False):
    """Cells [y, x, z] whose centre lies in a closed surface.

    With overlap, bodies that lie in one another count as one, and a body may be
    inside out.
    """
    winding = windings(triangles, shape, shift)
    if np.any(winding[:, :, -1]) or not overlap and (winding.min() < 0 or winding.max() > 1):
        raise ValueError("Inconsistent STL crossings on the sampling grid")
    return (winding[:, :, :-1] != 0).swapaxes(0, 1)


def occupied(triangles, shape):
    """Cells [y, x, z] whose centre lies in a closed surface given in cells."""
    for shift in SHIFTS:
        try:
            return _scan(triangles, shape, shift, overlap=True)
        except ValueError as exc:
            error = exc
    raise error


def drop_collapsed(mesh):
    """Take out triangles with two corners in one place and return the mesh.

    CAD programs write them at the pole of a sphere, the tip of a cone and the corner of
    a filleted box. The surface is closed without them.
    """
    mesh.update_faces((mesh.faces != np.roll(mesh.faces, 1, axis=1)).all(axis=1))
    return mesh


def _to_grid(mesh, stl_origin, pitch, xyz, padding):
    """Invert world scaling before welding triangles or computing volume."""
    origin = np.asarray(stl_origin)
    if origin.shape != (3,) or origin.dtype.kind not in "fiu" or not np.isfinite(origin).all():
        raise ValueError("stl_origin must be a finite (x,y,z) triple")
    if isinstance(pitch, bool) or not isinstance(pitch, Real) or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch must be a finite positive scalar")
    origin = origin.astype(float)
    # Binary STL rounds each coordinate to float32. At each grid boundary
    # allow half a local spacing, but never accept a grid that loses whole cells.
    bounds = np.array([origin - padding * pitch, origin + (np.array(xyz) + padding) * pitch])
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.spacing(np.abs(bounds).astype(np.float32)).astype(float) / pitch
    if not np.isfinite(spacing).all() or np.any(spacing >= 1):
        raise ValueError("Grid pitch is too small for float32 STL coordinates at this origin")
    mesh.vertices = (mesh.vertices - origin) / pitch
    mesh.process()
    return spacing / 2


def sample_stl(path, shape, *, threshold=0.5, stl_origin=None, pitch=1.0):
    """Read actual STL bytes, keeping empty margins. Volumes are in grid units.

    Use stl_origin=(x,y,z) at the lower grid corner and pitch for world STLs.
    With stl_origin=None the file is already in unit grid coordinates.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ny, nx, nz = shape
    xyz = (nx, ny, nz)
    if not 0 < threshold < 1:
        raise ValueError("STL threshold must be in (0, 1)")
    mesh = trimesh.load_mesh(path, file_type="stl", process=stl_origin is None)
    padding = max(0.0, 0.5 - threshold)
    rounding = 0.0 if stl_origin is None else _to_grid(mesh, stl_origin, pitch, xyz, padding)
    drop_collapsed(mesh)
    if mesh.is_empty or not mesh.is_volume or not np.isfinite(mesh.vertices).all():
        raise ValueError("Expected a closed, consistently oriented STL volume")
    # From an exterior zero at -0.5 to a cell centre at 0.5 with density
    # rho <= 1, a crossing is at -0.5 + threshold/rho, at least threshold - 0.5.
    overhang = np.array([-mesh.bounds[0], mesh.bounds[1] - xyz])
    extension = max(0.0, float(overhang.max()))
    if np.any(overhang > padding + 1e-5 + rounding):
        raise ValueError("STL lies outside the grid and its threshold padding")
    # Offset rays away from shared triangle edges. Check both sides of a
    # centre that might coincide with the surface instead of silently trusting it.
    cells = _scan(mesh.triangles, xyz, 1e-8)
    other = _scan(mesh.triangles, xyz, -1e-8)
    shells = mesh.split(only_watertight=False, repair=False)
    if not all(part.is_watertight for part in shells):
        raise ValueError("Open STL shell")
    return cells, dict(
        mesh_volume=float(mesh.volume),
        exterior_extension=extension,
        shell_volumes=sorted((float(s.volume) for s in shells), reverse=True),
        ambiguous_centres=int(np.count_nonzero(cells != other)),
    )
