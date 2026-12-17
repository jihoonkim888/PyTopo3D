"""Sample an exported, closed STL on its original unit FE grid."""

from pathlib import Path

import numpy as np
import trimesh


def _scan(triangles, shape, shift):
    """Count signed crossings along z, using each triangle's projected bounds."""
    nx, ny, nz = shape
    offset = np.array([0.5 + shift, 0.5 + shift * 0.61803398875])
    crossings = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    for start in range(0, len(triangles), 8192):
        tri = triangles[start : start + 8192]
        low = np.maximum(0, np.ceil(tri[:, :, :2].min(1) - offset).astype(int))
        high = np.minimum([nx, ny], np.floor(tri[:, :, :2].max(1) - offset).astype(int) + 1)
        width = np.maximum(0, high - low)
        counts = width.prod(axis=1)
        ids = np.repeat(np.arange(len(tri)), counts)
        if not len(ids):
            continue
        index = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
        ix = low[ids, 0] + index // width[ids, 1]
        iy = low[ids, 1] + index % width[ids, 1]
        a, b, c = tri[ids].transpose(1, 0, 2)
        u, v = b - a, c - a
        dx, dy = ix + offset[0] - a[:, 0], iy + offset[1] - a[:, 1]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (dx * v[:, 1] - dy * v[:, 0]) / det
            s = (dy * u[:, 0] - dx * u[:, 1]) / det
        hit = (det != 0) & (r >= 0) & (s >= 0) & (r + s <= 1)
        z = a[hit, 2] + r[hit] * u[hit, 2] + s[hit] * v[hit, 2]
        iz = np.clip(np.ceil(z - 0.5 - shift).astype(int), 0, nz)
        np.add.at(crossings, (ix[hit], iy[hit], iz), -np.sign(det[hit]).astype(int))
    winding = crossings.cumsum(axis=2)
    if np.any(winding[:, :, -1]) or winding.min() < 0 or winding.max() > 1:
        raise ValueError("Inconsistent STL crossings on the sampling grid")
    return (winding[:, :, :-1] == 1).swapaxes(0, 1)


def sample_stl(path, shape, *, threshold=0.5):
    """Read actual STL bytes. Keep the origin, units, axis order and empty margins."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = trimesh.load_mesh(path, file_type="stl")
    if mesh.is_empty or not mesh.is_volume or not np.isfinite(mesh.vertices).all():
        raise ValueError("Expected a closed, consistently oriented STL volume")
    ny, nx, nz = shape
    xyz = (nx, ny, nz)
    if not 0 < threshold < 1:
        raise ValueError("STL threshold must be in (0, 1)")
    # From an exterior zero at -0.5 to a cell centre at 0.5 with density
    # rho <= 1, a crossing is at -0.5 + threshold/rho, at least threshold - 0.5.
    extension = max(0.0, float(-mesh.bounds[0].min()), float((mesh.bounds[1] - xyz).max()))
    if extension > max(0.0, 0.5 - threshold) + 1e-5:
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
