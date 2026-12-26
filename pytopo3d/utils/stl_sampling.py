"""Sample an exported, closed STL on its original unit FE grid."""

from numbers import Real
from pathlib import Path

import numpy as np

from .later import Later

trimesh = Later("trimesh")
SHIFTS = 1e-8, 1.7e-8, 2.9e-8, 4.3e-8  # a ray through an edge can miss both of its triangles
BLOCK = 2**21  # lines in the projected bounds of the triangles that are read at a time


def _crossings(triangles, nx, ny, shift):
    """Where lines along z through the centres of nx x ny squares cross a surface.

    Yields the place, the height and a sign, 1 where a line enters the body and -1 where it
    leaves it.
    """
    offset = np.array([0.5 + shift, 0.5 + shift * 0.61803398875])
    corners = triangles[:, :, :2] - offset
    u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    areas = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    low = np.maximum(0, np.ceil(corners.min(1)).astype(np.int64))
    high = np.minimum([nx, ny], np.floor(corners.max(1)).astype(np.int64) + 1)
    width = np.maximum(0, high - low)
    # A face parallel to the ray can't contribute a signed crossing, and one that lies
    # between two rows or columns of lines meets none.
    width[(areas == 0) | (width == 0).any(axis=1)] = 0
    work = np.concatenate([[0], width.prod(axis=1).cumsum()])
    start = 0
    while work[start] < work[-1]:
        stop = max(start + 1, int(np.searchsorted(work, work[start] + BLOCK, side="right")) - 1)
        # Rows of lines that a triangle meets, and the part of each row between its sides.
        ids, iy = _ranges(low[start:stop, 1], low[start:stop, 1] + width[start:stop, 1])
        ids += start
        left, right = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
        for k in range(3):
            a, b = corners[ids, k], corners[ids, k - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                along = (iy - a[:, 1]) / (b[:, 1] - a[:, 1])
                x = a[:, 0] + along * (b[:, 0] - a[:, 0])
            cut = (along >= -1e-9) & (along <= 1 + 1e-9)
            left, right = np.where(cut & (x < left), x, left), np.where(cut & (x > right), x, right)
        first = np.clip(np.ceil(left - 1e-6), low[ids, 0], high[ids, 0]).astype(np.int64)
        after = np.clip(np.floor(right + 1e-6) + 1, first, high[ids, 0]).astype(np.int64)
        row, ix = _ranges(first, after)
        ids, iy = ids[row], iy[row]
        # The sides above are rounded. This test is the same for both triangles of an edge.
        a, p, q, det = triangles[ids, 0], u[ids], v[ids], areas[ids]
        dx, dy = ix + offset[0] - a[:, 0], iy + offset[1] - a[:, 1]
        r = (dx * q[:, 1] - dy * q[:, 0]) / det
        s = (dy * p[:, 0] - dx * p[:, 1]) / det
        hit = (r >= 0) & (s >= 0) & (r + s <= 1)
        z = a[hit, 2] + r[hit] * p[hit, 2] + s[hit] * q[hit, 2]
        yield ix[hit], iy[hit], z, -np.sign(det[hit]).astype(int)
        start = stop


def _ranges(first, after):
    """All whole numbers of many ranges one after another, and the range each belongs to."""
    count = after - first
    ids = np.repeat(np.arange(len(count)), count)
    return ids, np.arange(len(ids)) + (first - count.cumsum() + count)[ids]


def windings(triangles, shape, shift):
    """Count signed crossings along z below every centre.

    The array is [x, y, z]. One more entry along z counts all crossings of a line, which add
    up to zero unless it passes an opening in the surface.
    """
    nx, ny, nz = shape
    count = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    for ix, iy, z, sign in _crossings(triangles, nx, ny, shift):
        iz = np.clip(np.ceil(z - 0.5 - shift).astype(int), 0, nz)
        np.add.at(count, (ix, iy, iz), sign)
    return count.cumsum(axis=2)


def reached(triangles, shape, lines, least):
    """Cells [x, y, z] in which a line along z runs through a body, and the columns that can be read.

    lines x lines of them pass through every cell. Runs through material shorter than least do
    not count, and neither do lines that pass an opening. A column needs one line without.
    """
    nx, ny, nz = shape
    parts = list(_crossings(triangles * [lines, lines, 1], lines * nx, lines * ny, SHIFTS[0]))
    ix, iy, z, sign = (np.concatenate(p) for p in zip(*parts or [np.zeros((4, 0), int)]))
    line = ix * lines * ny + iy
    order = np.lexsort((z, line))
    line, z, sign = line[order], z[order], sign[order]
    total = np.bincount(line, sign, lines**2 * nx * ny).astype(int)
    # In how many bodies a line runs after each crossing. It starts and ends in none.
    depth = sign.cumsum() - (total.cumsum() - total)[line]
    closed = total[line] == 0
    enters, leaves = closed & (depth == sign), closed & (depth == 0)
    line, low, high = line[enters], z[enters], z[leaves]
    long = high - low > least
    line, low, high = line[long], low[long], high[long]
    # The first cell of a run and the one after its last.
    first = np.clip(np.floor(low + least).astype(int), 0, nz)
    after = np.clip(np.ceil(high - least).astype(int), first, nz)
    x, y = line // (lines * ny) // lines, line % (lines * ny) // lines
    count = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    np.add.at(count, (x, y, first), 1)
    np.add.at(count, (x, y, after), -1)
    readable = (total == 0).reshape(nx, lines, ny, lines).any(axis=(1, 3))
    return count.cumsum(axis=2)[:, :, :-1] > 0, readable


def _scan(triangles, shape, shift, least=0, most=1):
    """Cells [y, x, z] whose centre lies in a closed surface.

    A centre may lie in as many bodies at once as most says. A negative least allows bodies
    that are inside out.
    """
    winding = windings(triangles, shape, shift)
    if np.any(winding[:, :, -1]) or winding.min() < least or winding.max() > most:
        raise ValueError("Inconsistent STL crossings on the sampling grid")
    return (winding[:, :, :-1] != 0).swapaxes(0, 1)


def occupied(triangles, shape):
    """Cells [y, x, z] whose centre lies in a closed surface given in cells."""
    for shift in SHIFTS:
        try:
            return _scan(triangles, shape, shift, -np.inf, np.inf)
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


def sample_stl(path, shape, *, threshold=0.5, stl_origin=None, pitch=1.0, overlap=False):
    """Read actual STL bytes, keeping empty margins. Volumes are in grid units.

    Use stl_origin=(x,y,z) at the lower grid corner and pitch for world STLs.
    With stl_origin=None the file is already in unit grid coordinates.
    With overlap, bodies that lie in one another count as one.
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
        message = "Expected a closed, consistently oriented STL volume"
        if np.unique(mesh.edges_sorted, axis=0, return_counts=True)[1].max(initial=0) > 2:
            message += (
                ". Some edges join more than two triangles, as where bodies touch. "
                "Join them in a CAD program"
            )
        raise ValueError(message)
    # From an exterior zero at -0.5 to a cell centre at 0.5 with density
    # rho <= 1, a crossing is at -0.5 + threshold/rho, at least threshold - 0.5.
    overhang = np.array([-mesh.bounds[0], mesh.bounds[1] - xyz])
    extension = max(0.0, float(overhang.max()))
    if np.any(overhang > padding + 1e-5 + rounding):
        raise ValueError("STL lies outside the grid and its threshold padding")
    # Offset rays away from shared triangle edges. Check both sides of a
    # centre that might coincide with the surface instead of silently trusting it.
    most = np.inf if overlap else 1
    cells = _scan(mesh.triangles, xyz, 1e-8, most=most)
    other = _scan(mesh.triangles, xyz, -1e-8, most=most)
    shells = mesh.split(only_watertight=False, repair=False)
    if not all(part.is_watertight for part in shells):
        raise ValueError("Open STL shell")
    return cells, dict(
        mesh_volume=float(mesh.volume),
        exterior_extension=extension,
        shell_volumes=sorted((float(s.volume) for s in shells), reverse=True),
        ambiguous_centres=int(np.count_nonzero(cells != other)),
    )
