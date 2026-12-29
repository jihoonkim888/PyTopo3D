"""Smooth outlines for regions given as cells.

Cells turn a circle or a slope into steps. The drawing evens those steps out within
one cell and leaves true corners and flat faces alone. The solver keeps the cells.
Arrays are indexed [x, y, z] here and lengths are in cells.
"""

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_erosion, binary_opening, label
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay
from skimage.measure import points_in_poly

SIDES = [(axis, end) for axis in range(3) for end in (0, 1)]
REACH = 0.7  # how far evening out may move a corner, in cells


def unit(a):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def others(axis):
    return [i for i in range(3) if i != axis]


def exposed(cells):
    """Marked cells with a face towards an unmarked one, for every (axis, end)."""
    padded = np.pad(cells, 1)
    return {
        (axis, end): cells & ~np.roll(padded, -1 if end else 1, axis)[1:-1, 1:-1, 1:-1]
        for axis, end in SIDES
    }


def coarser(rho, longest, most=np.inf):
    """Average over equal blocks so that no side has more than this many, and all no more than most."""
    size, shrink = np.array(rho.shape), min(1, longest / max(rho.shape), (most / rho.size) ** (1 / 3))
    while (blocks := np.maximum(1, np.ceil(size * shrink - 1e-9))).prod() > most:
        shrink *= 0.99
    for axis, (n, m) in enumerate(zip(rho.shape, blocks.astype(int))):
        if m < n:
            # The sum from the first cell up to every edge between two blocks, which may cut a cell.
            total = np.cumsum(np.moveaxis(rho, axis, 0), axis=0)
            total = np.concatenate([np.zeros_like(total[:1]), total])
            edges = np.linspace(0, n, m + 1)
            i = np.minimum(edges.astype(int), n - 1)
            total = total[i] + (edges - i)[:, None, None] * (total[i + 1] - total[i])
            rho = np.moveaxis(np.diff(total, axis=0) * m / n, 0, axis)
    return rho


def lift(flat, axis, at):
    """Put points of a plane back into space."""
    points = np.empty((len(flat), 3))
    points[:, others(axis)] = flat
    points[:, axis] = at
    return points


# Outlines in a plane ----------------------------------------------------------------


def loops(flat):
    """Outline of a set of unit squares as closed corner paths, squares on the left."""
    padded = np.pad(flat, 1)
    a, b = np.nonzero(flat)
    after = {}
    for (da, db), start, stop in (
        ((0, -1), (0, 0), (1, 0)),
        ((1, 0), (1, 0), (1, 1)),
        ((0, 1), (1, 1), (0, 1)),
        ((-1, 0), (0, 1), (0, 0)),
    ):
        edge = ~padded[a + 1 + da, b + 1 + db]
        p, q = a[edge].tolist(), b[edge].tolist()
        for i, j in zip(p, q):
            after.setdefault((i + start[0], j + start[1]), []).append((i + stop[0], j + stop[1]))
    out = []
    while after:
        start = next(iter(after))
        path = [start]
        while True:
            here = path[-1]
            ways = after[here]
            if len(ways) > 1 and len(path) > 1:
                # Two squares touch at this corner. Turn left to stay with the first.
                da, db = here[0] - path[-2][0], here[1] - path[-2][1]
                ways.sort(key=lambda t: db * (t[0] - here[0]) - da * (t[1] - here[1]))
            step = ways.pop(0)
            if not ways:
                del after[here]
            if step == start:
                break
            path.append(step)
        path = np.array(path, float)
        before, behind = path - np.roll(path, 1, 0), np.roll(path, -1, 0) - path
        out.append(path[before[:, 0] * behind[:, 1] != before[:, 1] * behind[:, 0]])
    return out


def area(path):
    """Signed area. Outer loops are positive and the edges of holes negative."""
    x, y = path.T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def smooth(path):
    """The curve a stepped loop stands for. A loop with few or long steps stays as it is."""
    if not _stepped(path):
        return path
    circle = _circle(path)
    if circle is not None:
        return circle
    points, side = _steps(path)
    here = np.arange(len(points))
    held = _held(path, side, _true(path))
    return _even(points, held, np.r_[here, here], np.r_[np.roll(here, -1), np.roll(here, 1)])


def together(paths):
    """The same for loops in one plane. Two loops on both sides of a border share its curve."""
    if not paths:
        return []
    steps = [_steps(path) for path in paths]
    size = np.array([len(points) for points, _ in steps])
    places, at = np.unique(np.concatenate([points for points, _ in steps]), axis=0, return_inverse=True)
    at = np.split(at.ravel(), np.cumsum(size)[:-1])
    here, after = np.concatenate(at), np.concatenate([np.roll(own, -1) for own in at])
    # Squares lie on the left of a loop, so the other side of a border runs the other way.
    way, back, ring = here * len(places) + after, after * len(places) + here, np.repeat(np.arange(len(paths)), size)
    order = np.argsort(way, kind="stable")
    other = order[np.minimum(np.searchsorted(way[order], back), len(way) - 1)]
    meet = way[other] == back
    links = sparse.csr_matrix((np.ones(meet.sum()), (ring[meet], ring[other[meet]])), shape=(len(paths),) * 2)
    group, out = connected_components(links, directed=False)[1], [None] * len(paths)
    for own in (np.flatnonzero(group == name) for name in np.unique(group)):
        some, group_paths = np.isin(ring, own), [(paths[i], steps[i][1], at[i], ~meet[ring == i]) for i in own]
        for i, curve in zip(own, _meeting(group_paths, places, here[some], after[some])):
            out[i] = curve
    return out


def _meeting(loops, places, here, after):
    """Curves for loops that share borders. Each comes with the side and the place of its corners,
    and whether nothing lies on the other side after them. The places are given by number, those
    side by side as here and after."""
    paths, sides, at, bare = zip(*loops)
    if len(paths) == 1:
        return [smooth(paths[0])]
    free, stays, moved = np.zeros(len(places), bool), np.zeros(places.shape, bool), places.copy()
    circles, curved = [_circle(path) if _stepped(path) else None for path in paths], np.zeros(len(places), bool)
    for path, circle, own in zip(paths, circles, at):
        free[own] |= _stepped(path)
        curved[own] |= circle is not None
    # Where a straight side of one loop goes on in the next one, both are true.
    true, ends = [_true(path) for path in paths], {}
    for i, (path, own, side, free_) in enumerate(zip(paths, at, sides, bare)):
        first, across = own[_first(side)], (path == np.roll(path, -1, 0)).argmax(1)
        for j in np.flatnonzero(np.bincount(side, ~free_, len(path)) == 0):
            for place in (first[j], first[(j + 1) % len(path)]):
                ends.setdefault((place, across[j]), []).append((i, j))
    for i, j in (one for both in ends.values() if len(both) > 1 for one in both):
        true[i][j] = True
    for path, circle, own, side, straight in zip(paths, circles, at, sides, true):
        if circle is None:
            # A side that lies on a circle from end to end is a part of it.
            off = np.bincount(side, ~curved[own], len(path)) + ~curved[np.roll(own[_first(side)], -1)]
            stays[own] |= _held(path, side, straight & (off > 0))
    pulled = free & ~stays.any(1)
    edges = np.unique(np.sort(np.stack([here, after], 1), 1), axis=0)
    stays |= ~free[:, None] | (np.bincount(edges.ravel(), minlength=len(places)) > 2)[:, None]  # where borders meet
    for own, circle in zip(at, circles):
        if circle is not None:
            centre, some = circle.mean(0), own[pulled[own]]
            moved[some] = centre + np.linalg.norm(circle[0] - centre) * unit(places[some] - centre)
            stays[some] = True
    moved = _even(moved, stays, edges.T.ravel(), edges[:, ::-1].T.ravel())
    out = []
    for path, circle, own in zip(paths, circles, at):
        if circle is None:
            circle = moved[own] if (moved[own] != places[own]).any() else path
        out.append(circle)
    return out


def _stepped(path):
    return len(path) >= 8 and (np.abs(np.roll(path, -1, 0) - path).sum(1) <= 1).mean() >= 0.4


def _circle(path, slack=0.95):
    """The circle that passes within a cell of every corner, if there is one."""
    if np.ptp(np.ptp(path, axis=0)) > 1:
        return None
    size = area(path)
    x, y = path.T
    w = x * np.roll(y, -1) - np.roll(x, -1) * y
    centre = np.array([((x + np.roll(x, -1)) * w).sum(), ((y + np.roll(y, -1)) * w).sum()]) / (6 * size)
    radius = np.sqrt(abs(size) / np.pi)
    if np.abs(np.linalg.norm(path - centre, axis=1) - radius).max() > slack:
        return None
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False) * np.sign(size)
    return centre + radius * np.stack([np.cos(t), np.sin(t)], 1)


def _even(points, held, i, j):
    """Straighten the lines from points i to their neighbours j where nothing holds them."""
    free = ~held.all(1)[i]
    bend = away_from_mean(i[free], j[free], len(points))
    return least_bending(points, bend, np.where(held, 0.0, REACH), rounds=600)


def _steps(path):
    """The corners of the squares along a loop, and the side of the loop on which each of them lies."""
    along = np.roll(path, -1, 0) - path
    pieces = np.maximum(1, np.ceil(np.abs(along).sum(1))).astype(int)
    side = np.repeat(np.arange(len(path)), pieces)
    step = np.arange(len(side)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    return path[side] + along[side] * step[:, None] / pieces[side][:, None], side


def _true(path):
    """Which sides of a loop are straight, and no steps of a curve."""
    n, side = len(path), np.abs(np.roll(path, -1, 0) - path).sum(1)
    # The longest run on an arc is at most 4.8 times the next one. A longer one is a true side.
    nearby = [
        max(side[(i + 2 * s) % n] if side[(i + s) % n] <= 1 else 0 for s in (-1, 1)) for i in range(n)
    ]
    return (side >= 3) & (side >= 5.5 * np.array(nearby))


def _first(side):
    """The places of the first corner on every side."""
    return np.flatnonzero(np.diff(side, prepend=-1))


def _held(path, side, true):
    """The directions in which each corner stays, across these true sides."""
    hold = (path == np.roll(path, -1, 0)) & true[:, None]
    held = hold[side]
    held[_first(side)] |= np.roll(hold, 1, 0)
    return held


def away_from_mean(i, j, count):
    """Rows that measure how far a point lies from the mean of its neighbours, i to j."""
    share = np.bincount(i, minlength=count)
    mean = sparse.csr_matrix((1 / share[i], (i, j)), shape=(count, count))
    return (sparse.diags((share > 0).astype(float)) - mean).tocsr()


def least_bending(points, bend, reach, rounds=250):
    """Move points as little out of line as possible, each within its own reach.

    The sum of |bend p|^2 falls by accelerated gradient steps, clipped to the box
    around every starting point.
    """
    if not bend.nnz:
        return points
    back = bend.T.tocsr()
    rate = 1 / (np.abs(bend).sum(0).max() * np.abs(bend).sum(1).max())
    low, high = points - reach, points + reach
    here, ahead, t = points, points, 1.0
    for _ in range(rounds):
        step = np.clip(ahead - rate * (back @ (bend @ ahead)), low, high)
        grown = (1 + np.sqrt(1 + 4 * t * t)) / 2
        ahead = step + (t - 1) / grown * (step - here)
        here, t = step, grown
    return here


# Regions in space -------------------------------------------------------------------


class Region:
    """A set of cells as a closed surface to draw. low is the place of cells[0, 0, 0].

    vertices, normals, faces  triangles that face outwards
    edges   sharp edges as (start, stop, normal, normal), for a region with few corners
    curves  outlines of the two ends of a flat figure pulled along an axis, in pairs
    inner   triangles on the wall of a hole through such a figure
    creases sharp edges of any other region, as chains of points
    """

    def __init__(self, cells, low=(0, 0, 0)):
        self.cells, self.low = cells, np.asarray(low)
        self.edges, self.curves, self.creases, self.axis, self.inner = [], [], [], None, None
        self.axes = "xyz"  # the translations it holds as a support
        starts, stops, *normals = _creases(cells)
        count, short = len(starts), (np.abs(stops - starts).sum(1) <= 1).mean()
        self.plain = count <= 18 or (count <= 72 and short < 0.35)
        pulled = None if self.plain else _pulled(cells)
        if self.plain:
            self.edges = list(zip(starts + self.low, stops + self.low, *normals))
            self.vertices, self.normals, self.faces = _blocks(cells)
        elif pulled is not None:
            self.axis, low, high, flat = pulled
            rings = [smooth(path) for path in loops(flat)]
            self.vertices, self.normals, self.faces, self.inner = _prism(self.axis, low, high, rings)
            self.curves = [lift(ring, self.axis, at) + self.low for ring in rings for at in (low, high)]
        else:
            self.vertices, self.faces, sharp = _taut(cells)
            self.normals = corner_normals(self.vertices, self.faces)
            # Short pieces come from steps that are nearly walls. They say nothing about the region.
            lines = [self.vertices[chain] for chain in linked(sharp) if len(chain) > 0.15 * max(cells.shape)]
            self.creases = [line[bends(line, 0.02)] + self.low for line in lines]
        self.vertices = self.vertices + self.low
        if self.inner is None:
            self.inner = np.zeros(len(self.faces), bool)

    def sides(self, eye=None):
        """Lines along the walls of a pulled figure: at its sharp corners and where the walls
        turn away from the viewer. Those the figure hides are left out if there is a viewer."""
        lines = []
        for low, high in zip(self.curves[::2], self.curves[1::2]):
            along = unit(np.roll(low, -1, 0) - low)
            at = (along * np.roll(along, 1, 0)).sum(1) < 0.82  # more than 35 degrees
            if eye is not None:
                seen = (np.cross(along, high[0] - low[0]) @ eye > 0) != (self.axis == 1)
                at = (at & seen) | (seen != np.roll(seen, 1))
            lines += [np.array([low[i], high[i]]) for i in np.flatnonzero(at)]
        return lines

    @property
    def box(self):
        return tuple(slice(a, a + n) for a, n in zip(self.low.tolist(), self.cells.shape))

    @property
    def middle(self):
        return np.argwhere(self.cells).mean(0) + 0.5 + self.low


def corner_normals(vertices, faces):
    p = vertices[faces]
    across = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = np.stack(
        [np.bincount(faces.ravel(), np.repeat(across[:, i], 3), len(vertices)) for i in range(3)], 1
    )
    return unit(out)


def _creases(cells):
    """Edges where two faces of the region meet, in long pieces: starts, stops and both normals."""
    padded = np.pad(cells, 1).astype(int)
    out = []
    for a in range(3):
        b, c = others(a)
        q = np.moveaxis(padded, a, 0)[1:-1]
        code = q[:, :-1, :-1] + 2 * q[:, 1:, :-1] + 4 * q[:, :-1, 1:] + 8 * q[:, 1:, 1:]
        for v in (1, 2, 4, 8, 14, 13, 11, 7, 6, 9):
            step = np.diff(np.pad(code == v, ((1, 1), (0, 0), (0, 0))).astype(np.int8), axis=0)
            at = np.argwhere(np.moveaxis(step == 1, 0, -1))
            ends = np.zeros((2, len(at), 3))
            ends[:, :, [b, c]] = at[:, :2]
            ends[0, :, a], ends[1, :, a] = at[:, 2], np.argwhere(np.moveaxis(step == -1, 0, -1))[:, 2]
            # The normals point away from one full cell of four and towards one empty cell.
            full = v in (1, 2, 4, 8, 6, 9)
            single = {6: 1, 9: 1}.get(v, v if full else 15 - v)
            normals = np.zeros((2, len(at), 3))
            normals[0, :, b] = (1 if full else -1) * (1 - 2 * (single in (2, 8)))
            normals[1, :, c] = (1 if full else -1) * (1 - 2 * (single in (4, 8)))
            out.append(np.concatenate([ends, normals]))
    return np.concatenate(out, axis=1)


def _rectangles(flat):
    """A set of unit squares as few rectangles: runs along b, equal neighbours joined along a."""
    going, out = {}, []
    for i, row in enumerate(np.vstack([flat, np.zeros(flat.shape[1], bool)])):
        turns = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        runs = set(zip(turns[::2].tolist(), turns[1::2].tolist()))
        for run in [r for r in going if r not in runs]:
            out.append((going.pop(run), i, *run))
        for run in runs:
            going.setdefault(run, i)
    return out


def _blocks(cells):
    """The cell faces themselves as few triangles."""
    vertices, normals, faces = [], [], []
    for (axis, end), marked in exposed(cells).items():
        q = np.moveaxis(marked, axis, 0)
        normal = np.eye(3)[axis] * (2 * end - 1)
        order = [0, 1, 2, 3] if (end == 1) == (axis != 1) else [3, 2, 1, 0]
        for i in np.flatnonzero(q.any((1, 2))):
            for b0, b1, c0, c1 in _rectangles(q[i]):
                flat = np.array([[b0, c0], [b1, c0], [b1, c1], [b0, c1]], float)[order]
                faces.append(np.array([[0, 1, 2], [0, 2, 3]]) + 4 * len(vertices))
                vertices.append(lift(flat, axis, i + end))
                normals.append(np.tile(normal, (4, 1)))
    return np.concatenate(vertices), np.concatenate(normals), np.concatenate(faces)


def _pulled(cells):
    """(axis, first and last layer, figure) for one flat figure pulled along an axis."""
    for axis in (2, 1, 0):
        q = np.moveaxis(cells, axis, 0)
        on = np.flatnonzero(q.any((1, 2)))
        low, high = int(on[0]), int(on[-1]) + 1
        if (q[low:high] == q[low]).all():
            return axis, low, high, q[low]
    return None


def _prism(axis, low, high, rings):
    """Closed surface over smooth rings: walls between the two ends and a flat cap on each."""
    vertices, normals, faces, inner, count = [], [], [], [], 0
    flip = axis == 1  # x and z are in the opposite order around y

    def add(v, n, f, hole=False):
        nonlocal count
        vertices.append(v), normals.append(n), faces.append((f[:, ::-1] if flip else f) + count)
        inner.append(np.full(len(f), hole))
        count += len(v)

    # Points at most a cell apart keep the triangulation from cutting across an edge.
    rings = [split(ring) for ring in rings]
    for ring in rings:
        m = len(ring)
        i, j = np.arange(m), (np.arange(m) + 1) % m
        along = np.roll(ring, -1, 0) - np.roll(ring, 1, 0)
        out = lift(unit(np.stack([along[:, 1], -along[:, 0]], 1)), axis, 0)
        walls = np.r_[np.c_[i, j, j + m], np.c_[i, j + m, i + m]]
        add(np.r_[lift(ring, axis, low), lift(ring, axis, high)], np.r_[out, out], walls, area(ring) < 0)
    points = np.concatenate(rings)
    triangles = Delaunay(points).simplices
    triangles = triangles[_within(points[triangles].mean(1), rings)]
    p = points[triangles]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    wrong = u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0]
    triangles[wrong] = triangles[wrong][:, ::-1]
    for at, way in ((high, 1), (low, -1)):
        normal = np.eye(3)[axis] * way
        add(lift(points, axis, at), np.tile(normal, (len(points), 1)), triangles[:, ::way])
    return tuple(np.concatenate(a) for a in (vertices, normals, faces, inner))


def _within(points, rings):
    """Whether points lie inside an odd number of rings. Each looks only at those in its box."""
    order, inside = np.argsort(points[:, 0]), np.zeros(len(points), bool)
    x = points[order, 0]
    for ring in rings:
        low, high = ring.min(0), ring.max(0)
        near = order[slice(*np.searchsorted(x, [low[0], high[0]]))]
        near = near[(points[near, 1] >= low[1]) & (points[near, 1] <= high[1])]
        inside[near] ^= points_in_poly(points[near], ring)
    return inside


def split(ring):
    """The same closed line with points at most a cell apart."""
    after = np.roll(ring, -1, 0)
    pieces = np.maximum(1, np.ceil(np.linalg.norm(after - ring, axis=1))).astype(int)
    return np.concatenate([a + (b - a) * np.arange(k)[:, None] / k for a, b, k in zip(ring, after, pieces)])


def _flats(cells, corner):
    """True flat faces and their sharp edges. Every other exposed face is part of a step.

    On a slope either the treads or the risers are one cell wide. A true flat is wider
    than that and has taller walls around at least half of it, or has room for a square
    of 13 cells. Its edge is sharp at a tall wall and next to another true flat. It is
    soft where the surface goes on in steps.
    """
    padded = np.pad(cells, 2)
    true, edges = {}, []
    for (axis, end), marked in exposed(cells).items():
        true[axis, end] = core = np.pad(marked, 2)
        if not marked.any():
            continue
        out = 2 * end - 1
        rim, tall = np.zeros(core.shape), np.zeros(core.shape)
        for b in others(axis):
            for s in (0, 1):
                beside = lambda k: np.roll(np.roll(padded, -k * out, axis), 1 - 2 * s, b)
                edge = core & ~np.roll(core, 1 - 2 * s, b)
                up, down = edge & beside(0) & beside(1), edge & ~beside(0)
                wall = (up & beside(2)) | (down & ~beside(-1))
                rim += edge
                tall += wall
                edges.append((axis, end, b, s, wall, up & ~wall, down & ~wall))
        near = np.abs(np.indices((3, 3, 3)) - 1)
        names, count = label(core, (near.sum(0) <= 1) & (near[axis] == 0))
        total = lambda a: np.bincount(names.ravel(), a.ravel(), count + 1)
        room = lambda n: total(binary_erosion(core, np.ones([1 if i == axis else n for i in range(3)]))) > 0
        good = (room(2) & (total(tall) >= 0.5 * total(rim))) | room(13)
        good[0] = False
        true[axis, end] = good[names]
    sharp, soft = [], []
    for axis, end, b, s, wall, up, down in edges:
        flat, out = true[axis, end], 2 * end - 1
        next_to = lambda k: np.roll(np.roll(flat, -k * out, axis), 1 - 2 * s, b)
        hard = wall | (up & next_to(1)) | (down & next_to(-1))
        for kind, which in ((sharp, hard), (soft, (up | down) & ~hard)):
            at = np.argwhere(flat & which) - 2
            at[:, axis] += end
            at[:, b] += s
            kind.append(np.c_[corner(at), corner(at + np.eye(3, dtype=int)[3 - axis - b])])
    true = {side: flat[2:-2, 2:-2, 2:-2] for side, flat in true.items()}
    return true, np.concatenate(sharp), np.concatenate(soft)


def _taut(cells):
    """Surface of the cells with its steps drawn tight. True flat faces stay in their planes."""
    size = np.array(cells.shape) + 1
    corner = lambda at: np.ravel_multi_index(np.moveaxis(at, -1, 0), size)
    flats, sharp, soft = _flats(cells, corner)
    quads, planes, bare = [], [], exposed(cells)
    for (axis, end), marked in bare.items():
        at = np.argwhere(marked)
        at[:, axis] += end
        b, c = np.eye(3, dtype=int)[others(axis)]
        around = np.stack([at, at + b, at + b + c, at + c], 1)
        quads.append(corner(around if (end == 1) == (axis != 1) else around[:, ::-1]))
        planes.append(np.where(flats[axis, end][marked], axis, -1))
    quads, planes = np.concatenate(quads), np.concatenate(planes)
    ids, quads = np.unique(quads, return_inverse=True)
    quads, n = quads.reshape(-1, 4), len(ids)
    ways = lambda pairs: np.unique(np.r_[pairs, pairs[:, ::-1]], axis=0).T
    held, inside = np.zeros((n, 3), bool), np.ones(n, bool)
    for axis in range(3):
        held[quads[planes == axis], axis] = True
    inside[quads[planes < 0]] = False
    # A corner on a sharp edge follows that edge. Any other blends with all around it, and
    # with the edge of its flat face if it lies on one. The inside of a flat face stays, so
    # that it does not hold back its own edge.
    i, j = ways(np.searchsorted(ids, sharp))
    follows = np.bincount(i, minlength=n) > 1
    held[inside & (held.sum(1) == 1) & ~follows] = True
    rows = [away_from_mean(i[follows[i]], j[follows[i]], n)]
    free = ~follows & ~held.all(1)
    i, j = ways(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]))
    rows.append(away_from_mean(i[free[i]], j[free[i]], n))
    i, j = ways(np.searchsorted(ids, np.r_[sharp, soft]))
    chain = free & (np.bincount(i, minlength=n) == 2)
    rows.append(away_from_mean(i[chain[i]], j[chain[i]], n))
    reach = np.where(held, 0.0, REACH)
    for axis in range(3):
        # A bar one cell wide would be drawn together to a line. It keeps its width.
        narrow = bare[axis, 0] & bare[axis, 1]
        narrow &= ~binary_opening(narrow, np.ones([1 if i == axis else 2 for i in range(3)]))
        at = np.argwhere(narrow)[:, None] + np.array(list(np.ndindex(2, 2, 2)))
        reach[np.searchsorted(ids, corner(at)), axis] = 0
    vertices = np.stack(np.unravel_index(ids, size), 1).astype(float)
    vertices = least_bending(vertices, sparse.vstack(rows).tocsr(), reach)
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return vertices, faces, np.unique(np.sort(np.searchsorted(ids, sharp), 1), axis=0)


def linked(sides):
    """Sides, as pairs of points, in chains. A chain ends where other than two of them meet."""
    ways = {}
    for a, b in sides.tolist():
        ways.setdefault(a, []).append(b)
        ways.setdefault(b, []).append(a)
    ends = [p for p in ways if len(ways[p]) != 2]
    stops, chains = set(ends), []
    for start in ends + list(ways):
        while ways[start]:
            chain = [start]
            while len(chain) == 1 or (ways[chain[-1]] and chain[-1] not in stops):
                here, step = chain[-1], ways[chain[-1]].pop()
                ways[step].remove(here)
                chain.append(step)
            chains.append(chain)
    return chains


def bends(points, slack):
    """The points of a chain that no straight piece between others passes within the slack."""
    points = np.asarray(points, float)
    keep, parts = np.zeros(len(points), bool), [(0, len(points) - 1)]
    keep[[0, -1]] = True
    while parts:
        a, b = parts.pop()
        if b - a < 2:
            continue
        way, off = points[b] - points[a], points[a + 1 : b] - points[a]
        t = np.clip(off @ way / max(way @ way, 1e-24), 0, 1)  # the nearest place on the piece
        away = ((off - t[:, None] * way) ** 2).sum(1)
        i = int(away.argmax())
        if away[i] > slack * slack:
            keep[a + 1 + i] = True
            parts += [(a, a + 1 + i), (a + 1 + i, b)]
    return np.flatnonzero(keep)
