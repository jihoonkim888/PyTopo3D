"""Read what a Problem prescribes as symbols to draw.

Only the resolved arrays are read, so it does not matter how the problem was written. A torque
is the exception. Its forces point another way at every node and would fall into many loads.
The problem remembers its surface and its axis as long as nobody changes the array by hand.
Points are x, y, z in cells. Arrays are indexed [x, y, z] here.
"""

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label
from scipy.optimize import nnls
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..utils.assembly import incident_nodes
from .outline import Region, area, bends, coarser, exposed, lift, linked, loops, others, smooth, split, unit

TOUCHING = np.ones((3, 3, 3), bool)
LENGTH = 0.115  # of an arrow of size 1, as a share of the longest side
SPACING = 0.06  # least distance between two arrows, as a share of the longest side
THIN = 0.05  # held cells in a thinner layer than this are drawn as a face
MOST = 200  # of each kind of mark no more than this are drawn, the largest ones
ARC = 270  # degrees that the curved arrow of a torque goes around its axis
LEAST = 0.06  # least radius of such an arrow, as a share of the longest side
BITS = np.array([1, 2, 4], np.uint8)  # held translations x, y, z as one number for each node
# Sides from the one that shows best in the usual view to the one that shows least.
SIDES = [(2, 1), (1, 0), (0, 1), (1, 1), (0, 0), (2, 0)]
# Sides from the one where a support is expected first to the one where it is expected last.
BELOW = [(2, 0), (0, 0), (1, 0), (0, 1), (1, 1), (2, 1)]


@dataclass
class Support:
    """A held flat face, given by its outline, or a held line or point, given by its points."""

    points: np.ndarray
    ways: np.ndarray  # directions out of the material. A line may have several, the best one first
    axes: str = "xyz"  # the translations it holds
    loop: bool = True
    holes: list = field(default_factory=list)  # outlines of what the face leaves out
    named: bool = True  # it tells its translations, if they are not all three
    busy: np.ndarray | None = None  # pieces of the outline under a row of arrows

    def rolls(self, way):
        """It lets the part slide, and one held direction points to the ground."""
        return self.axes != "xyz" and "xyz"[int(np.abs(way).argmax())] in self.axes


@dataclass
class Load:
    """Arrows for one load. They end at their points when they push and start there when they pull."""

    points: np.ndarray
    directions: np.ndarray
    push: bool
    size: float = 1.0
    line: np.ndarray | None = None  # the edge or the strip under a row of arrows
    outlines: list = field(default_factory=list)  # of the loaded face
    nodes: np.ndarray | None = None  # for which they stand


@dataclass
class Turn:
    """A curved arrow for one torque, around its axis by the right-hand rule. The viewer has a say
    in where it begins and at which end of a hole it lies, see Stage.arc."""

    centre: np.ndarray
    axis: np.ndarray
    radius: float
    normal: np.ndarray | None = None  # of the face on which it stands as an arch, if the torque tilts the face
    start: np.ndarray | None = None  # the direction in which it begins, if only there it stays on its cells
    ends: tuple | None = None  # how far a hole goes along the axis, to both sides
    size: float = 1.0
    outlines: list = field(default_factory=list)  # of the turned face


@dataclass
class Conditions:
    """Everything that was given, in cells."""

    size: np.ndarray
    space: Region  # available cells and passages
    openings: list  # (outline, normal) of holes in its flat faces, when it does not fill the box
    blocks: list  # regions held all over and the walls of held holes
    supports: list
    loads: list
    reserved: list  # regions that stay solid
    passages: list  # regions that stay empty
    counts: tuple  # loads, supports and passages, also those that are not drawn
    available: int  # cells
    weighs: bool = False  # it carries its own weight, which has no arrows
    case: str = ""  # the only load case that is shown
    turns: list = field(default_factory=list)  # torques

    @property
    def boxed(self):
        """The space is the whole box."""
        return bool(self.space.cells.all())

    @cached_property
    def solid(self):
        """The space as at most 64 cells along a side, to find what lies behind it."""
        return coarser(self.space.cells.astype(float), 64) >= 0.5 - 1e-9

    def open(self, points, eye):
        """Whether the space leaves these points in sight. To graze a step of its cells does not count."""
        cell = self.size / self.solid.shape
        steps = np.arange(1, 2.5 * sum(self.solid.shape)) * 0.5 * cell.min() + 0.5 * cell.min()
        at = np.floor((np.asarray(points, float)[:, None] + steps[:, None] * eye) / cell).astype(int)
        within = ((at >= 0) & (at < self.solid.shape)).all(2)
        at = np.where(within[..., None], at, 0)
        return (within & self.solid[tuple(np.moveaxis(at, 2, 0))]).sum(1) < 3

    def held(self):
        """Cells of the blocks, and those that a block covers wholly. None without a block."""
        if not self.blocks:
            return None, None
        held, covered = np.zeros((2, *self.size.astype(int)), bool)
        for b in self.blocks:
            held[b.box] |= b.cells
            # A rounded block leaves out corners of its outer cells.
            covered[b.box] |= b.cells if b.plain else binary_erosion(b.cells)
        return held, covered

    @property
    def caption(self):
        named = zip(self.counts, ("load", "support", "passage"))
        said = [f"{n:,} {name}{'s' * (n != 1)}" for n, name in named if n or name != "passage"]
        if self.weighs:
            said = ["own weight", *said[not self.counts[0] :]]
        return f"case {self.case}: " * bool(self.case) + " + ".join(said)


def read(problem, case=None):
    """Turn the arrays of a Problem into symbols, with the loads of one case or of all. The problem is not changed."""
    turn = lambda a: np.moveaxis(np.asarray(a), 0, 1)
    inside, excluded = turn(problem.domain.inside), turn(problem.excluded)
    fixed = turn(problem.fixed_dofs)
    solid = inside & ~excluded
    # A force on a held translation goes straight into the support. A node with no other is left out.
    # What acts in every case is drawn once.
    given = problem._shown
    if case is not None:
        name = problem._case_name(case)
        given = given[:1] + [g for n, g in zip(problem._load_cases, given[1:]) if n == name]
    cases = [turn(f) for f, *_ in given]
    acting = [np.where(((f != 0) & ~fixed).any(-1, keepdims=True), f, 0.0) for f in cases]
    torques = [[t for t in some if ((t.forces != 0) & ~fixed[tuple(t.nodes.T)]).any()] for _, some, _ in given]
    cases = [np.any([f.any(-1) for f in kind], axis=0) for kind in (cases, acting)]
    for marked, kind in zip(cases, ([some for _, some, _ in given], torques)):
        for torque in (torque for some in kind for torque in some):
            marked[tuple(torque.nodes.T)] = True
    holes, inner = _passages(~inside), _parts(excluded & inside)
    space, empty = inside.copy(), excluded & inside
    for box, part in holes:
        space[box] |= part
        empty[box] |= part
    blocks, supports, held = _supports(fixed, solid, empty)
    loads, applied = [], 0
    for f, some, (*_, by_hand) in zip(acting, torques, given):
        found, count = _loads(f, solid, empty, by_hand) if f.any() else ([], 0)
        loads, applied = loads + found, applied + (_together(f.any(-1), some) if some else count)
    turns = _turns([torque for some in torques for torque in some], loads, fixed, solid, empty)
    for support in supports:
        support.busy = _under_arrows(support, loads, SPACING * max(solid.shape))
    return Conditions(
        size=np.array(solid.shape, float),
        space=Region(space),
        openings=[] if space.all() else _openings(space),
        blocks=blocks,
        supports=supports,
        loads=loads,
        reserved=_reserved(turn(problem.solid_mask), *cases, blocks),
        passages=[Region(part, _low(box)) for box, part in _largest(holes + inner)],
        counts=(applied, held, len(holes) + len(inner)),
        available=int(solid.sum()),
        weighs=problem._weight_per_volume is not None,
        case=case or "",
        turns=turns,
    )


# Cells and nodes --------------------------------------------------------------------


def _parts(marked, structure=TOUCHING):
    """Connected parts, each as its box and the marks in it."""
    names, _ = label(marked, structure)
    return [(box, names[box] == i) for i, box in enumerate(find_objects(names), 1)]


def _largest(parts, size=lambda x: x[1].sum()):
    return parts if len(parts) <= MOST else sorted(parts, key=size, reverse=True)[:MOST]


def _low(box):
    return np.array([s.start for s in box])


def _corners(cells):
    """The nodes of marked cells."""
    out = np.zeros(np.array(cells.shape) + 1, bool)
    for i, j, k in np.ndindex(2, 2, 2):
        out[i : i + cells.shape[0], j : j + cells.shape[1], k : k + cells.shape[2]] |= cells
    return out


def _beside(nodes):
    """The cells with a marked corner."""
    out = np.zeros(np.array(nodes.shape) - 1, bool)
    for i, j, k in np.ndindex(2, 2, 2):
        out |= nodes[i : i + out.shape[0], j : j + out.shape[1], k : k + out.shape[2]]
    return out


def _normals(nodes, padded):
    """Direction out of the material at every node, zero inside it. The cells have a layer around them."""
    i, j, k = nodes.T
    out = np.zeros((len(nodes), 3))
    for corner in np.ndindex(2, 2, 2):
        solid = padded[i + corner[0], j + corner[1], k + corner[2]]
        out -= solid[:, None] * (2 * np.array(corner) - 1)
    return unit(out)


def _lines(nodes):
    """Nodes that fill no face, as chains of neighbours. A closed chain ends where it began."""
    place = {tuple(p): i for i, p in enumerate(nodes.tolist())}
    steps = [d for d in product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]
    # A diagonal counts only where no other node leads around it.
    between = {d: [e for e in product(*({0, a} for a in d)) if any(e) and e != d] for d in steps}
    sides = []
    for (x, y, z), i in place.items():
        for d in steps:
            j = place.get((x + d[0], y + d[1], z + d[2]))
            if j is not None and not any((x + a, y + b, z + c) in place for a, b, c in between[d]):
                sides.append((i, j))
    chains = linked(np.array(sides)) if sides else []
    return chains + [[i] for i in sorted(set(range(len(nodes))).difference(*chains))]


# Regions ----------------------------------------------------------------------------


def _passages(void):
    """Empty parts that reach no edge of the box. The rest shapes the outline of the space."""
    names, _ = label(void)
    outside = set()
    for a in range(3):
        b, c = others(a)
        for i in (0, -1):
            for j in (0, -1):
                at = [slice(None)] * 3
                at[b], at[c] = i, j
                outside |= set(np.unique(names[tuple(at)]).tolist())
    return [(box, names[box] == i) for i, box in enumerate(find_objects(names), 1) if i not in outside]


def _openings(space):
    """Outlines of holes in the flat faces of a space."""
    out = []
    for (axis, end), marked in exposed(space).items():
        layers = np.moveaxis(marked, axis, 0)
        for i in np.flatnonzero(layers.any((1, 2))):
            normal = np.eye(3)[axis] * (2 * end - 1)
            out += [
                (lift(smooth(path), axis, i + end), normal) for path in loops(layers[i]) if area(path) < 0
            ]
    return out


def _reserved(kept, loaded, acting, blocks):
    """Regions to keep solid. Arrows tell the cells under a load, and a held block covers its own."""
    names, count = label(loaded, TOUCHING)
    arrows = np.zeros(count + 1, bool)
    arrows[names[acting]] = True  # not where all of a load goes straight into a support
    told, block = _beside(arrows[names]), np.zeros(kept.shape, bool)
    for held in blocks:
        block[held.box] |= held.cells
    near, out = binary_dilation(block, TOUCHING), []
    for box, part in _largest([(box, part) for box, part in _parts(kept) if (part & ~told[box]).any()]):
        if (part & block[box]).sum() <= 0.8 * part.sum():
            out.append(Region(part, _low(box)))
            continue
        for inner, rest in _parts(part & ~block[box]):
            # What stands out of the block, or lies on it as a layer. A ragged rim says nothing.
            out_of_it = (rest & ~near[box][inner]).any()
            if out_of_it or rest.sum() >= 0.1 * part.sum():
                region = Region(rest, _low(box) + _low(inner))
                if out_of_it or region.plain:
                    out.append(region)
    return out


# Supports ---------------------------------------------------------------------------


@dataclass
class _Flat:
    """Cell faces side by side in one plane whose corners all hold the same translations."""

    axis: int
    end: int  # 1 if the material lies below and 0 if it lies above
    at: int
    low: np.ndarray
    squares: np.ndarray
    empty: np.ndarray  # squares beside a passage
    held: int
    inner: bool = False  # a plane inside the material

    @cached_property
    def nodes(self):
        """The corners, as an index."""
        flat = np.argwhere(_corners(self.squares[None])[0]) + self.low
        return tuple(lift(flat, self.axis, self.at).astype(int).T)

    def rings(self):
        """Its outlines, first those around it and then those of its holes. The end of a passage
        is left out, for it has dashes of its own."""
        out = []
        for path in sorted(loops(self.squares), key=lambda path: area(path) < 0):
            if area(path) < 0:
                step = split(path)
                along = np.roll(step, -1, 0) - step
                hole = step + (along + np.stack([along[:, 1], -along[:, 0]], 1)) / 2  # its outer squares
                if self.empty[tuple(np.floor(hole).astype(int).T)].mean() > 0.9:
                    continue
            out.append((area(path) > 0, lift(smooth(path) + self.low, self.axis, self.at)))
        return out

    def supports(self):
        rings, way = self.rings(), np.eye(3)[[self.axis]] * (2 * self.end - 1)
        out = [Support(ring, way, _names(self.held)) for around, ring in rings if around]
        out[0].holes = [ring for around, ring in rings if not around]
        return out


def _names(held):
    return "".join(name for name, bit in zip("xyz", BITS) if held & bit)


def _supports(fixed, solid, empty):
    """Held blocks, faces and lines, and the number of connected groups of held nodes."""
    usable = fixed & incident_nodes(solid)[..., None]
    held = (usable * BITS).sum(-1, dtype=np.uint8)
    if not held.any():
        return [], [], 0
    longest, padded = max(solid.shape), np.pad(solid, 1)
    # Translations that a symbol shows at each node, and those at the ragged edge of what it shows.
    told, edge = np.zeros_like(held), np.zeros_like(held)
    cells = np.full(solid.shape, 7, np.uint8)  # translations held at all corners
    for i, j, k in np.ndindex(2, 2, 2):
        cells &= held[i : i + solid.shape[0], j : j + solid.shape[1], k : k + solid.shape[2]]
    cells[~solid] = 0
    blocks, supports = _held_cells(cells, solid, empty, told, edge, longest)
    flats = _flats(held, padded, np.pad(empty, 1))
    walls = _walls(flats, solid)
    for bits in sorted({f.held for f in flats if id(f) in walls}):
        marked = np.zeros(held.shape, bool)
        for f in flats:
            if id(f) in walls and f.held == bits:
                marked[f.nodes] = True
        for box, part in _parts(marked):
            if (bits & ~(told | edge)[box][part]).any():
                around = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
                nodes = np.zeros(told[around].shape, bool)
                nodes[tuple(slice(s.start - a.start, s.stop - a.start) for s, a in zip(box, around))] = part
                # Thick enough to be seen, but no thicker than a quarter of the hole and one cell.
                grow = min(max(0, round(THIN * longest) - 1), sorted(np.ptp(np.argwhere(part), axis=0))[1] // 4)
                blocks.append(_skin(nodes, _low(around), solid, grow, bits))
                _tell(told, edge, box, part, bits)
    for f in sorted(flats, key=lambda f: (-int(f.squares.sum()), BELOW.index((f.axis, f.end)))):
        if id(f) not in walls and (f.held & ~told[f.nodes] & ~edge[f.nodes]).any():
            _tell_face(f, cells, told, edge, max(1, int(np.ceil(THIN * longest))))
            supports += f.supports()
    left = held & ~told
    left[(left & ~edge) == 0] = 0  # no more than the ragged edge of what is shown
    supports += _held_lines(left, held, padded)
    if len(supports) > MOST:
        supports = sorted(supports, key=lambda s: -np.linalg.norm(np.ptp(s.points, axis=0)))[:MOST]
    return blocks, supports, _groups(usable)


def _groups(usable):
    """The number of connected groups of held nodes. Nodes held alike in two directions are one
    group. Where larger groups cross they hold more, and that is no group of its own."""
    wider = [label(usable[..., a], TOUCHING)[0] for a in range(3)]
    sizes = [np.bincount(names.ravel()) for names in wider]
    clamped, count, partial = np.zeros(usable.shape[:3], bool), 0, set()
    for box, part in _parts(usable.all(-1)):
        here = tuple(_low(box) + np.argwhere(part)[0])
        if min(n[names[here]] for n, names in zip(sizes, wider)) <= 1.5 * part.sum():
            clamped[box] |= part
            count += 1
    for axis in range(3):
        for box, part in _parts(usable[..., axis] & ~clamped):
            partial.add((*((s.start, s.stop) for s in box), part.tobytes()))
    return count + len(partial)


def _tell(told, edge, box, nodes, bits):
    """Mark nodes as shown, and those next to them as the edge of what is shown."""
    around = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
    marked = np.zeros(told[around].shape, bool)
    marked[tuple(slice(s.start - a.start, s.stop - a.start) for s, a in zip(box, around))] = nodes
    for array, where in ((told, marked), (edge, binary_dilation(marked, TOUCHING))):
        view = array[around]
        view[where] |= bits


def _held_cells(cells, solid, empty, told, edge, longest):
    """Symbols for cells held at every corner. A thick piece is a block, and so is one that goes
    through the part. A layer is left to the faces."""
    blocks, supports, padded = [], [], np.pad(solid, 1)
    core = np.ones([2 if THIN * longest > 1 else 1] * 3, bool)
    for bits in np.unique(cells[cells > 0]).tolist():
        everywhere = ((cells & bits) == bits)[solid].all()
        for box, piece in _largest(_parts(cells == bits)):
            around = padded[tuple(slice(s.start, s.stop + 2) for s in box)]
            free = {}
            for axis, end in BELOW:
                beyond = [slice(1, -1)] * 3
                beyond[axis] = slice(2, None) if end else slice(None, -2)
                free[axis, end] = piece & ~around[tuple(beyond)]
            count = {side: int(marked.sum()) for side, marked in free.items()}
            most, nodes = max(count.values()), _corners(piece)
            node_box = tuple(slice(s.start, s.stop + 1) for s in box)
            if bits < 7 and most and everywhere:
                # All of the space is held in one direction, as in a plane problem. One face tells it.
                names = _names(bits)
                axis, end = max(BELOW, key=lambda s: (count[s] > 0, "xyz"[s[0]] in names, count[s]))
                plane, void = np.moveaxis(free[axis, end], axis, 0), np.moveaxis(empty[box], axis, 0)
                low = _low(box)
                flats = [
                    _Flat(axis, end, low[axis] + i + end, low[others(axis)] + _low(at), part, void[i][at], bits)
                    for i in np.flatnonzero(plane.any((1, 2)))
                    for at, part in _parts(plane[i], None)
                ]
                largest = max(f.squares.sum() for f in flats)
                supports += [s for f in flats if f.squares.sum() >= 0.5 * largest for s in f.supports()]
            else:
                # It goes through if two large sides look away from each other. In a hole they face.
                level = {s: np.nonzero(free[s])[s[0]].mean() for s, n in count.items() if n and n >= 0.6 * most}
                through = any(level.get((a, 1), -1) >= level.get((a, 0), np.inf) for a in range(3))
                thick = min(piece.shape) >= THIN * longest and binary_erosion(piece, core).any()
                if most and not thick and not through:
                    continue
                blocks.append(Region(piece, _low(box)))
                blocks[-1].axes = _names(bits)
            _tell(told, edge, node_box, nodes, bits)
    return blocks, supports


def _flats(held, padded, empty):
    """Faces of the material, and planes inside it, by the translations that their corners share.
    Both kinds of cells, solid and of passages, have a layer around them."""
    out, plane = [], np.zeros((3, 3, 3), bool)
    plane[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    for axis in range(3):
        m = np.moveaxis(held, axis, 0)
        q = m[:, :-1, :-1] & m[:, 1:, :-1] & m[:, :-1, 1:] & m[:, 1:, 1:]
        if not q.any():
            continue
        solid, void = (np.moveaxis(a, axis, 0)[:, 1:-1, 1:-1] for a in (padded, empty))
        below, above, near = solid[:-1], solid[1:], np.pad(q, ((1, 1), (0, 0), (0, 0)))
        for end, inner, bits in (
            (1, False, np.where(below & ~above, q, 0)),
            (0, False, np.where(above & ~below, q, 0)),
            (0, True, np.where(below & above, q & ~near[:-2] & ~near[2:], 0)),  # not beside held cells
        ):
            for b in np.unique(bits[bits > 0]).tolist():
                for (level, *flat), part in _parts(bits == b, plane):
                    at = level.start
                    beside = void[(at, *flat)] | void[(at + 1, *flat)]
                    out.append(_Flat(axis, end, at, _low(flat), part[0], beside, b, inner))
    return out


def _tiles(flat, grow=0):
    """Tiles of its plane that a flat touches, to find others near it."""
    low, high = (flat.low - grow) // 8, (flat.low + flat.squares.shape + grow - 1) // 8
    return product(range(low[0], high[0] + 1), range(low[1], high[1] + 1))


def _walls(flats, solid):
    """Flats that belong to a round or sloped wall, whose steps are one cell high, or to a hole.
    One flat outline cannot show those."""
    group, rows = list(range(len(flats))), {}

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, f in enumerate(flats):
        for tile in _tiles(f):
            rows.setdefault((f.axis, f.end, f.held, f.at, *tile), []).append(i)
    for i, f in enumerate(flats):
        beside = (rows.get((f.axis, f.end, f.held, f.at + 1, *tile), ()) for tile in _tiles(f, 1))
        for j in set().union(*beside):
            if root(i) != root(j) and _shared(f, flats[j], 1) is not None:
                group[root(i)] = root(j)
    size = Counter(root(i) for i in range(len(flats)))
    walls = {id(f) for i, f in enumerate(flats) if size[root(i)] > 2}
    # Two sides with nothing between them, and at least three sides in all.
    rest, across, facing = [f for f in flats if id(f) not in walls and not f.inner], {}, {}
    for g in rest:
        if not g.end:
            for tile in _tiles(g):
                across.setdefault((g.axis, g.held, *tile), {})[id(g)] = g
    for f in rest:
        if f.end:
            found = {k: g for tile in _tiles(f) for k, g in across.get((f.axis, f.held, *tile), {}).items()}
            for g in sorted((g for g in found.values() if g.at > f.at), key=lambda g: g.at):
                both = _shared(f, g)
                if both is not None:
                    squares, box = both
                    if not np.moveaxis(solid, f.axis, 0)[(slice(f.at, g.at), *box)][:, squares].any():
                        facing[id(f)], facing[id(g)] = f, g
                    break
    marked = np.zeros(np.array(solid.shape) + 1, bool)
    for f in facing.values():
        marked[f.nodes] = True
    names, _ = label(marked, TOUCHING)
    sides = {}
    for f in facing.values():
        sides.setdefault(names[tuple(a[0] for a in f.nodes)], []).append(f)
    for hole in sides.values():
        if len({(f.axis, f.end) for f in hole}) > 2:
            walls |= {id(f) for f in hole}
    return walls


def _shared(f, g, grow=0):
    """The squares of g over those of f, or next to them, with their box. None if there are none."""
    low = np.maximum(f.low - grow, g.low)
    high = np.minimum(f.low + f.squares.shape + grow, g.low + g.squares.shape)
    if (high <= low).any():
        return None
    first = np.pad(f.squares, grow)
    if grow:
        first = binary_dilation(first)
    cut = lambda m, start: m[tuple(slice(a - s, b - s) for a, b, s in zip(low, high, start))]
    both = cut(first, f.low - grow) & cut(g.squares, g.low)
    return (both, tuple(slice(a, b) for a, b in zip(low, high))) if both.any() else None


def _tell_face(flat, cells, told, edge, depth):
    """Mark the nodes of a face as shown. A layer of held cells behind it belongs to it, with its
    thin sides. Around it in its plane lies the ragged edge of a face that is not a rectangle."""
    squares = flat.squares
    box = tuple(slice(a, a + n) for a, n in zip(flat.low, squares.shape))
    nodes = tuple(slice(s.start, s.stop + 1) for s in box)
    around = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in nodes)
    layers, levels, edges = (np.moveaxis(a, flat.axis, 0) for a in (cells, told, edge))

    def tell(level, marked):
        view = levels[level][nodes]
        view[marked] |= flat.held
        view = edges[level][around]
        grown = np.zeros(view.shape, bool)
        grown[tuple(slice(s.start - a.start, s.stop - a.start) for s, a in zip(nodes, around))] = marked
        view[binary_dilation(grown, np.ones((3, 3)))] |= flat.held

    tell(flat.at, _corners(squares[None])[0])
    for n in range(depth):
        at = flat.at - 1 - n if flat.end else flat.at + n
        if not 0 <= at < len(layers):
            return
        squares = squares & (layers[at][box] & flat.held == flat.held)
        if not squares.any():
            return
        for level in (at, at + 1):
            tell(level, _corners(squares[None])[0])


def _skin(nodes, low, solid, grow, bits):
    """The material beside the nodes of a wall, a cell deep and grown further on a fine grid."""
    cells = np.argwhere(_beside(nodes)) + low
    cells = cells[solid[tuple(cells.T)]]
    first, last = np.maximum(cells.min(0) - grow, 0), np.minimum(cells.max(0) + grow + 1, solid.shape)
    marked = np.zeros(last - first, bool)
    marked[tuple((cells - first).T)] = True
    if grow:
        around = solid[tuple(slice(a, b) for a, b in zip(first, last))]
        marked = binary_dilation(marked, TOUCHING, grow, around)
    region = Region(marked, first)
    region.axes = _names(bits)
    return region


def _held_lines(left, held, padded):
    """Supports for held nodes that no face or block shows."""
    out = []
    for bits in np.unique(left[left > 0]).tolist():
        for box, part in _parts(left == bits):
            pieces, nodes = [], np.argwhere(part)
            for chain in _lines(nodes):
                pieces += _line(nodes[chain] + _low(box), held, bits, padded)
            pieces.sort(key=lambda s: -np.linalg.norm(np.diff(s.points, axis=0), axis=1).sum())
            for piece in pieces[1:]:
                piece.named = False
            out += pieces
    return out


def _line(path, held, bits, padded):
    """An edge, a bent line or a point, as one support for each piece without a sharp bend."""

    def holds(node):
        return (node >= 0).all() and (node < held.shape).all() and held[tuple(node)] & bits == bits

    # Up to the faces from which it comes. A single node may lie between two of them.
    if len(path) > 1:
        ends = 2 * path[0] - path[1], 2 * path[-1] - path[-2]
    else:
        pairs = [(path[0] - step, path[0] + step) for step in np.eye(3, dtype=int)]
        ends = next((pair for pair in pairs if all(map(holds, pair))), [])
    ends = [[end] if holds(end) else [] for end in ends] or [[], []]
    path = np.array([*ends[0], *path, *ends[1]])
    at = bends(path.astype(float), 0.6) if len(path) > 1 else np.zeros(2, int)
    points = path[at].astype(float)
    along, out, start = unit(np.diff(points, axis=0)), [], 0
    for i in range(1, len(along) + 1):
        if i == len(along) or along[i] @ along[i - 1] < 0.4:
            nodes = path[at[start] : at[i] + 1]
            ways = _ways(_normals(nodes, padded).sum(0), points[i] - points[start], _names(bits))
            out.append(Support(points[start : i + 1], ways, _names(bits), loop=False))
            start = i
    return out


def _ways(normal, along, names):
    """Directions in which the ground of a line may lie: out of the material and not along the
    line. A held direction comes first, and below before beside."""
    along = np.abs(unit(along))
    ways = [(axis, end) for axis, end in BELOW if along[axis] < 0.9]
    free = [(axis, end) for axis, end in ways if normal[axis] * (2 * end - 1) > 1e-9] or ways
    if names != "xyz":
        free.sort(key=lambda way: "xyz"[way[0]] not in names)
    return np.array([np.eye(3)[axis] * (2 * end - 1) for axis, end in free])


def _under_arrows(support, loads, room):
    """Pieces of the outline that lie along a row of arrows. The ground goes to another side."""
    p = support.points
    busy = np.zeros(len(p), bool)
    rows = [load.line for load in loads if load.line is not None]
    if not support.loop or not rows:
        return busy
    for i, (a, b) in enumerate(zip(p, np.roll(p, -1, 0))):
        spots = a + (b - a) * np.linspace(0, 1, 9)[:, None]
        for row in rows:
            start, along = row[:-1], np.diff(row, axis=0)
            t = ((spots[:, None] - start) * along).sum(2) / np.maximum((along**2).sum(1), 1e-12)
            nearest = start + np.clip(t, 0, 1)[..., None] * along
            near = np.linalg.norm(spots[:, None] - nearest, axis=2).min(1)
            busy[i] |= (near <= room).mean() > 0.6
    return busy if not busy.all() else np.zeros(len(p), bool)


# Loads ------------------------------------------------------------------------------


def _loads(force, solid, empty, by_hand):
    """Arrows for every direction of every connected group of loaded nodes, and the number of groups."""
    room, loads, found, pieces = SPACING * max(solid.shape), [], _parts(force.any(-1)), []
    solid, empty = np.pad(solid, 1), np.pad(empty, 1)
    for box, marked in _largest(found):
        nodes, box = np.argwhere(marked), tuple(slice(s.start, s.stop + 1) for s in box)
        cells = solid[box], empty[box]  # with a layer around the nodes
        f = force[tuple((nodes + _low(box)).T)]
        size = np.abs(f).max(1, keepdims=True)
        # A force keeps its direction even where it vanishes beside a larger one.
        f = np.where(size > 1e-300 * size.max(), f / size.max(), 1e-300 * (f / size))
        flats, normals = _flats(marked.astype(np.uint8), *cells), _normals(nodes, cells[0])
        parts = _directions(f, nodes)
        # Not for forces in the volume, such as those of a turning part
        if by_hand and len(parts) > 1 and normals.any(1).mean() > 0.9:
            swirls, rest = _swirls(f, nodes, cells, room)
            for load in swirls:
                load.points, load.nodes = load.points + _low(box), load.nodes + _low(box)
                load.outlines = [ring + _low(box) for ring in load.outlines]
            if swirls:
                loads, parts, marked = loads + swirls, [], np.zeros(marked.shape, bool)
                marked[tuple(nodes[rest].T)] = True
                flats, names = _flats(marked.astype(np.uint8), *cells), label(marked, TOUCHING)[0][tuple(nodes.T)]
                for own in (np.flatnonzero(names == i) for i in range(1, names.max() + 1)):
                    parts += [own[part] for part in _directions(f[own], nodes[own])]
        most = 12 if len(parts) == 1 else 6 if len(parts) < 6 else 3
        pieces += [(_low(box), part, nodes, f, normals, flats, marked.shape, cells, most) for part in parts]
    loads = _largest(loads, lambda load: len(load.nodes))
    pieces = _largest(pieces, lambda x: len(x[1]))[: MOST - len(loads)]
    for low, part, nodes, f, normals, flats, shape, cells, most in pieces:

        def faces(own=nodes[part]):
            """Flat faces of all loads that touch this one, and then those of this one alone."""
            yield flats
            alone = np.zeros(shape, np.uint8)
            alone[tuple(own.T)] = 1
            yield _flats(alone, *cells)

        beside = np.delete(nodes, part, axis=0)
        for load in _arrows(nodes[part], f[part], normals[part], room, most, beside, faces()):
            load.points = load.points + low
            load.line = None if load.line is None else load.line + low
            load.outlines = [ring + low for ring in load.outlines]
            load.nodes = nodes[part] + low
            loads.append(load)
    if len(loads) > 4:
        for load in loads:
            load.size = 0.75
    return loads, len(found)


def _swirls(f, nodes, cells, room):
    """Forces on a flat face that turn from node to node, such as a torque that somebody wrote
    into the array. They are one load. Gives the other nodes as well."""
    way, size, place = _way(f), np.linalg.norm(f, axis=1), np.full(nodes.max(0) + 4, -1)
    place[tuple(nodes.T + 1)] = np.arange(len(nodes))  # with room on all sides
    even, rows, found = np.zeros((3, len(nodes)), bool), [], []
    for axis, step in enumerate(np.eye(3, dtype=int)):
        row = np.stack([place[tuple((nodes + 1 + i * step).T)] for i in (-1, 0, 1, 2)], 1)
        rows.append(row[row[:, 2] >= 0])
        a, b = rows[-1][:, 1:3].T
        even[axis, rows[-1][(way[a] * way[b]).sum(1) > 1 - 1e-9, 1:3]] = True
    for axis in range(3):
        b, c = others(axis)
        # A node of an even load has the same force beside it in both directions of its face. Those
        # next to it may carry a part of it.
        calm = np.zeros(place.shape, bool)
        calm[tuple(nodes[even[b] & even[c]].T + 1)] = True
        out = np.append(binary_dilation(calm, TOUCHING)[tuple(nodes.T + 1)], True)
        links = np.concatenate([_steady(f, way, size, np.where(out[row], -1, row)) for row in (rows[b], rows[c])])
        links = csr_matrix((np.ones(len(links)), links.T), shape=(len(nodes), len(nodes)))
        names = connected_components(links, directed=False)[1]
        order = np.argsort(names, kind="stable")
        pieces = np.split(order, np.flatnonzero(np.diff(names[order])) + 1)
        found += [(axis, own) for own in pieces if len(own) >= 8]
    swirls, used = [], np.zeros(len(nodes), bool)
    idle, near = place < 0, np.zeros(place.shape, bool)
    for axis, own in sorted(found, key=lambda x: -len(x[1])):
        own = own[~used[own]]
        if len(own) >= 8 and _level(nodes[own], idle, cells, axis):
            swirls.append((axis, own))
            used[own] = True
            low = nodes[own].min(0)
            box = tuple(slice(a, b + 3) for a, b in zip(low, nodes[own].max(0)))
            marked = np.zeros(place[box].shape, bool)
            marked[tuple((nodes[own] + 1 - low).T)] = True
            near[box] |= binary_dilation(marked, TOUCHING)
    # Where two loads meet, a node carries a part of both. It is no load of its own. Neither is
    # one that has hardly any force beside those around it.
    known, mixed = used | (even.sum(0) > 1), []
    for n in np.flatnonzero(near[tuple(nodes.T + 1)] & ~known):
        around = place[tuple(slice(a, a + 3) for a in nodes[n])]
        around = around[around >= 0]
        around = around[known[around]]
        parts, off = nnls(f[around].T, f[n])
        weak = len(around) > 3 and size[n] < 0.1 * size[around].max()
        if weak or (off < 0.3 * size[n] and parts.sum() < 2.2):
            mixed.append(n)
    used[mixed] = idle[tuple(nodes[mixed].T + 1)] = True
    loads = [_spread_out(nodes[own], f[own], _level(nodes[own], idle, cells, axis), room) for axis, own in swirls]
    return sum(loads, []), np.flatnonzero(~used)


def _steady(f, way, size, row):
    """Pairs of nodes, the second and the third of rows of four, where the force goes on as it does
    before or behind them, in equal steps or by equal factors. At the edge of a face it may be
    smaller, since a node there has fewer cells. A single step across a narrow face may turn it by
    37 degrees."""
    row = row[(row[:, 1:3] >= 0).all(1)]
    alike = (way[row[:, 1]] * way[row[:, 2]]).sum(1)
    fine, miss = np.zeros(len(row), bool), np.full(len(row), np.inf)
    for a, b, c in (row[:, :3].T, row[:, :0:-1].T):
        factor = np.minimum(size[b] / np.maximum(size[a], 1e-300), 1e9)
        for ahead in (2 * f[b] - f[a], (2 * way[b] - way[a]) * (size[b] * factor)[:, None]):
            share = size[c] / np.maximum(np.linalg.norm(ahead, axis=1), 1e-300)
            fine |= (a >= 0) & ((way[c] * _way(ahead)).sum(1) > 0.966) & (share > 0.3) & (share < 1.5)
            miss = np.where(a >= 0, np.minimum(miss, np.linalg.norm(f[c] - ahead, axis=1)), miss)
    turning = np.isfinite(miss) & (alike < 1 - 1e-9)
    if turning.any():  # with room for noise in all of them, but not for another load
        fine |= miss < min(4 * np.median(miss[turning]), 0.5 * np.median(size[row[turning, 1]]))
    return row[np.where(np.isfinite(miss), fine, alike > 0.8), 1:3]


def _level(own, idle, cells, axis):
    """The flat faces in one plane across this axis that hold most of these nodes, if there are
    any. A single node between them that has no load of its own belongs to them."""
    low, high = own.min(0), own.max(0)
    marked = np.zeros(high - low + 1, np.uint8)
    marked[tuple((own - low).T)] = 1
    padded = np.pad(marked, 1)
    beside = [np.roll(padded, step, i)[1:-1, 1:-1, 1:-1] for i in others(axis) for step in (1, -1)]
    marked[idle[tuple(slice(a + 1, b + 2) for a, b in zip(low, high))] & np.all(beside, axis=0)] = 1
    cells, planes = [a[tuple(slice(i, j + 2) for i, j in zip(low, high))] for a in cells], {}
    for flat in _flats(marked, *cells):
        if flat.axis == axis and not flat.inner:
            flat = replace(flat, at=flat.at + low[axis], low=flat.low + low[others(axis)])
            planes.setdefault((flat.end, flat.at), []).append(flat)
    flats = max(planes.values(), key=lambda flats: sum(f.squares.sum() for f in flats), default=[])
    if not flats or min(np.ptp(np.concatenate([np.argwhere(f.squares) + f.low for f in flats]), axis=0)) < 1:
        return []
    return flats if sum(len(f.nodes[0]) for f in flats) >= 0.6 * len(own) else []


def _spread_out(nodes, f, flats, room):
    """Evenly spread arrows on a face, each with the direction of the force at its own node."""
    axis, size = flats[0].axis, np.linalg.norm(f, axis=1)
    # Next to the middle of a turned face the forces are small and turn fast. Others fade to nothing.
    some = (nodes[:, axis] == flats[0].at) & (size > max(0.3 * np.median(size), 1e-3 * size.max()))
    own, way = nodes[some], _way(f[some])
    at = own[:, others(axis)]
    low, long = at.min(0), np.ptp(at, axis=0)
    # Two to four on a side, and not on neighbouring nodes. Across a narrow face one will do.
    number = np.minimum(2 + np.digitize(long, [5 * room, 10 * room]), np.maximum(2, long // 2))
    number[long < 0.4 * long.max()] = 1
    spots = low + long * (np.argwhere(np.ones(number)) + 0.5) / number
    off, near = cKDTree(at).query(spots)
    near = np.unique(near[off < 0.75])
    if len(near) < max(0.4 * len(spots), min(4, len(spots))):
        near = np.array(_spread(own.astype(float), 1.8 * room, 12))  # a ring or a frame
    push = way[near, axis] * (2 * flats[0].end - 1) < -0.45
    outlines, loads = [ring for flat in flats for _, ring in flat.rings()], []
    for kind in np.unique(push):
        chosen = near[push == kind]
        loads.append(Load(own[chosen].astype(float), way[chosen], bool(kind), 0.75, None, outlines, nodes))
        outlines = []
    return loads


def _way(f):
    """The direction of a force of any size."""
    f = np.asarray(f, float)
    largest = np.abs(f).max(-1, keepdims=True)
    return unit(f / np.where(largest > 0, largest, 1))


def _directions(f, nodes):
    """The nodes that share a direction. Pressure around a corner or in a bore has several."""
    way, size = _way(f), np.linalg.norm(f, axis=1) + 1e-9
    if (way @ _way(f.sum(0)) > 0.95).all():
        return [np.arange(len(f))]
    # Begin with the direction that most of the force follows closely, and leave out all near it.
    kinds, kind = np.unique(np.round(way, 2), axis=0, return_inverse=True)
    share = np.bincount(kind.ravel(), size)
    grid = unit(np.array([d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)]) - 1)
    tried = np.concatenate([grid, unit(kinds[np.argsort(-share)[:200]])])
    near = np.clip((unit(kinds) @ tried.T - 0.85) / 0.15, 0, 1)
    left, seeds = np.ones(len(f), bool), []
    while left.any() and len(seeds) < 12:
        follows = np.bincount(kind.ravel()[left], size[left], len(kinds)) @ near
        d = tried[int(np.argmax(follows > follows.max() * (1 - 1e-6)))]
        seeds.append(_way(f[left & (way @ d > 0.85)].sum(0)))
        left &= way @ seeds[-1] <= 0.85
    # An edge between two loaded faces carries both loads. Its nodes are no load of their own.
    place = np.full(nodes.max(0) + 3, -1)
    place[tuple(nodes.T + 1)] = np.arange(len(nodes))
    i = 0
    while i < len(seeds) and len(seeds) > 2:
        if _explained(way, np.array(seeds[:i] + seeds[i + 1 :]), place, nodes):
            del seeds[i]
        else:
            i += 1
    follows = way @ np.array(seeds).T
    own, parts = follows.argmax(1), []
    for i in range(len(seeds)):
        # Separate pieces are loads of their own, if they are more than the edge of others.
        marked = np.zeros(nodes.max(0) + 1, np.int64)
        marked[tuple(nodes[own == i].T)] = 1
        at = np.flatnonzero(own == i)
        names = label(marked, TOUCHING)[0][tuple(nodes[at].T)]
        order = np.argsort(names, kind="stable")
        pieces = np.split(at[order], np.flatnonzero(np.diff(names[order])) + 1)
        parts += [part for part in pieces if len(part) and follows[part, i].max() > 0.85]
    return parts


def _explained(way, seeds, place, nodes):
    """Whether every force follows one of these directions, or is a sum of some on its sides."""
    follows = way @ seeds.T
    own = np.where(follows.max(1) > 0.85, follows.argmax(1), -1)
    for n in np.flatnonzero(own < 0):
        around = place[tuple(slice(a, a + 3) for a in nodes[n])]
        beside = np.unique(own[around[around >= 0]])
        beside = beside[beside >= 0]
        if len(beside) < 2:
            return False
        parts, off = nnls(seeds[beside].T, way[n])
        if off > 0.3 or (parts > 0.1).sum() < 2 or parts.sum() > 2:  # two opposite ones add up to anything
            return False
    return True


def _contact(way, normals):
    """How a force meets the material: whether it pushes, on which side and at which nodes."""
    facing = normals @ way
    pushes, pulls = facing <= -0.45, facing >= 0.45
    against, along = -facing[pushes].sum(), facing[pulls].sum()
    beside = np.sqrt(np.clip(1 - facing**2, 0, None))[normals.any(1)].sum()
    fair = 0.3 * (against + along + beside)
    pushing = bool(pushes.any() and against >= max(along, fair))
    if pushing or (pulls.any() and along >= fair):
        chosen = pushes if pushing else pulls
        # The side its nodes look to, and of two the one along the force.
        side = normals[chosen].mean(0)
        axis = int((np.abs(side) + 0.01 * np.abs(way)).argmax())
        return pushing, axis, int(side[axis] > 0), chosen
    # Along a face, or inside. Take the first face in sight with a fair share of the nodes.
    axis = int(np.abs(way).argmax())
    on = {side: normals[:, side[0]] * (2 * side[1] - 1) >= 0.45 for side in SIDES if side[0] != axis}
    most = max(nodes.sum() for nodes in on.values())
    axis, end = next(side for side in on if on[side].sum() >= 0.3 * most)
    return False, axis, end, on[axis, end] if most else np.ones(len(normals), bool)


def _sag(points, i, axis):
    """How far the middle of a loaded face lies off the line between its ends, for its length."""
    _, line = np.unique(points[:, i], return_inverse=True)
    height = np.bincount(line, points[:, axis]) / np.bincount(line)
    middle = height[(len(height) - 1) // 2 : len(height) // 2 + 1].mean()
    return abs(middle - (height[0] + height[-1]) / 2) / max(1.0, np.ptp(points[:, i]))


def _numbers(at, normals, way, push, axis, room, most):
    """The number of arrows along both directions of a face, and the nodes they may stand on."""
    b, c = others(axis)
    keep, number = np.ones(len(at), bool), {}
    for i in (b, c):
        length = np.ptp(at[:, i])
        apart = room * max(1, 1.8 * abs(way[i]))  # one behind another needs room for its length
        fits = int(min(7, length // apart + 1, len(np.unique(at[:, i]))))
        number[i] = 1 if length < 1.5 * apart else fits
    if push:
        # The wall of a bore is round across its axis. Arrows along its middle will do.
        sag = {i: _sag(at, i, axis) for i in (b, c)}
        across = max((b, c), key=sag.get)
        if number[across] > 1 and sag[across] > max(0.1, 3 * sag[b + c - across]):
            off = np.abs(at[:, across] - (at[:, across].min() + at[:, across].max()) / 2)
            keep, number[across] = off <= off.min() + 0.5, 1
    elif 1 in number.values() and sum(number.values()) > 2:
        # A narrow strip that pulls: along its open edge, on the side one sees.
        i = b if number[b] == 1 else c
        for way in (2 * end - 1 for side, end in SIDES if side == i):
            edge = at[:, i] == (at[:, i].max() if way > 0 else at[:, i].min())
            if (normals[edge, i] * way).mean() > 0.45:
                keep = edge
                break
    while number[b] * number[c] > most:
        number[max((b, c), key=number.get)] -= 1
    return number, keep


def _filled(flat):
    """Whether nodes in a plane hold a whole square."""
    m = np.zeros(np.ptp(flat, axis=0) + 1, bool)
    m[tuple((flat - flat.min(0)).T)] = True
    return bool((m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]).any())


def _arrows(nodes, f, normals, room, most, others_at, faces):
    """One load as arrows on the face where they meet the material. A bent line makes several rows."""
    way = _way(f.sum(0))
    push, axis, end, chosen = _contact(way, normals)
    at = nodes[chosen]
    b, c = others(axis)
    number, keep = _numbers(at, normals[chosen], way, push, axis, room, most)
    filled = _filled(at[:, [b, c]])
    if 1 not in number.values() and not filled:
        return _rows(at, f[chosen], way, push, room, most, others_at)
    at = at[keep].astype(float)
    low, high, row = at.min(0), at.max(0), 1 in number.values()

    def stations(i):
        if number[i] == 1:
            return [at[:, i].mean()]
        if row:
            return np.linspace(low[i], high[i], number[i])
        # Set in from the edge, clear of the arrows on the next face.
        return low[i] + (high[i] - low[i]) * (np.arange(number[i]) + 0.5) / number[i]

    spots = np.array([[s, t] for s in stations(b) for t in stations(c)])
    apart = np.linalg.norm(spots[:, None] - at[None][:, :, [b, c]], axis=2)
    near, off = at[apart.argmin(1)], apart.min(1)
    fits = off <= max(0.75 * room, 0.75)
    if fits.sum() < 0.5 * len(spots):
        # The face is a ring or a frame. Take nodes of it, far from each other.
        points, row = at[_spread(at, room * max(1.5, 1.8 * np.abs(way[[b, c]]).max()), most)], False
    else:
        # On the face, and beside it at its nearest node.
        points = np.where(off[:, None] <= 0.75, lift(spots, axis, near[:, axis]), near)[fits]
    points = _on_its_own(points, at, others_at)
    # An arrow speaks for all nodes near it, also for those on another side of the material.
    load = Load(points, _local(points, nodes, f, way), push, 1.0 if len(points) == 1 else 0.75)
    if row and len(points) > 1:
        # A step at an end of a row means nothing, but a slope does.
        height, few = load.points[:, axis], max(2, 0.1 * np.ptp(load.points, axis=0).max())
        level = (np.abs(height - np.median(height)) < 0.5).mean() >= 0.5
        if not len(others_at) and (np.ptp(height) <= 1 or (level and np.ptp(height) <= few)):
            height[:] = np.median(height)
        load.line = load.points
        return [load]
    if not filled:
        return [load]
    # The outline of the loaded face, unless the arrows stand on much more than this one face.
    size, own = len(np.unique(at[:, [b, c]], axis=0)), np.zeros(np.r_[nodes, others_at].max(0) + 1, bool)
    own[tuple(at.astype(int).T)] = True
    for flats in faces:
        same = [x for x in flats if (x.axis, x.end, x.inner) == (axis, end, False) and min(x.squares.shape) > 1]
        main = max(same, key=lambda x: own[x.nodes].sum(), default=None)
        if main and own[main.nodes].sum() >= 0.6 * size and len(main.nodes[0]) <= 1.6 * size:
            load.outlines = [ring for _, ring in main.rings()]
            break
    return [load]


def _local(points, at, f, way):
    """The direction of the forces nearest to every arrow."""
    nearest = np.linalg.norm(at[:, None] - points, axis=2).argmin(1)
    total = np.stack([np.bincount(nearest, f[:, i], len(points)) for i in range(3)], 1)
    return np.array([_way(g) if g.any() else way for g in total])


def _on_its_own(points, at, others_at):
    """Where another load lies between the nodes of a load, its arrow moves to the nearest of them."""
    if not len(others_at):
        return points
    gap = lambda to: np.linalg.norm(points[:, None] - to, axis=2)
    own = gap(at)
    away = gap(others_at).min(1) < own.min(1) - 1e-9
    return np.where(away[:, None], at[own.argmin(1)], points)


def _spread(at, apart, most):
    """Nodes far from each other. The first lies at an end, and each next one farthest from the others."""
    chosen = [int(np.lexsort(at.T)[0])]
    gap = np.linalg.norm(at - at[chosen[0]], axis=1)
    while len(chosen) < most and gap.max() >= apart:
        chosen.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(at - at[chosen[-1]], axis=1))
    return chosen


def _rows(at, f, way, push, room, most, others_at):
    """Arrows along lines with bends, such as the rim of a face."""
    lines = []
    for chain in _lines(at):
        points = at[chain].astype(float)
        line = points[bends(points, 0.6)]
        lines.append((np.linalg.norm(np.diff(line, axis=0), axis=1), line, chain))
    lines = sorted(lines, key=lambda x: -x[0].sum())[:most]
    total, loads = sum(x[0].sum() for x in lines), []
    for sizes, line, chain in lines:
        if len(sizes) > most:
            # Too many bends for an arrow at each.
            along = np.r_[0, np.cumsum(sizes)]
            t = np.linspace(0, along[-1], max(2, int(along[-1] / max(total / most, room)) + 1))
            arrows, row = np.stack([np.interp(t, along, line[:, i]) for i in range(3)], 1), line
        else:
            points = [line[:1]]
            for size, a, b in zip(sizes, line[:-1], line[1:]):
                apart = max(total / most, room * max(1, 1.8 * abs(unit(b - a) @ way)))
                steps = max(1, round(size / apart))
                points.append(a + (b - a) * np.arange(1, steps + 1)[:, None] / steps)
            arrows = row = np.concatenate(points)
        if len(arrows) > 2 and np.allclose(arrows[0], arrows[-1]):
            arrows = arrows[:-1]
        own = at[chain].astype(float)
        arrows = _on_its_own(arrows, own, others_at)
        loads.append(Load(arrows, _local(arrows, own, f[chain], way), push, 0.75, row if len(row) > 1 else None))
    return loads


# Torques ----------------------------------------------------------------------------


def _together(marked, torques):
    """The number of connected groups of loaded nodes. The nodes of one torque are one group."""
    for torque in torques:
        marked[tuple(torque.nodes.T)] = True
    names, count = label(marked, TOUCHING)
    group = np.arange(count + 1)
    for torque in torques:
        found = np.unique(group[names[tuple(torque.nodes.T)]])
        group[np.isin(group, found)] = found[0]
    return len(np.unique(group)) - 1


def _turns(torques, loads, fixed, solid, empty):
    """A curved arrow for every torque. The straight arrows of other loads make room for it."""
    longest, turns = max(solid.shape), []
    solid, empty = np.pad(solid, 1), np.pad(empty, 1)
    for torque in sorted(torques, key=lambda t: (-len(t.nodes), -np.abs(t.moment).max())):
        turn, on = _turn(torque, solid, empty, longest)
        for other in turns:
            # Of two that turn the same place in opposite ways, one goes inside the other.
            apart = np.linalg.norm(other.centre - turn.centre) + abs(other.radius - turn.radius)
            if apart < 0.2 * other.radius and other.axis @ turn.axis < -0.99:
                turn.radius *= 0.62
                break
        if on is not None:
            # A held node takes no other load either.
            _make_room(turn, on, torque.nodes[~fixed[tuple(torque.nodes.T)].all(1)], loads, turns, longest)
        turns.append(turn)
    if turns and len(loads) + len(turns) > 4:
        for mark in [*loads, *turns]:
            mark.size = min(mark.size, 0.75)
    return sorted(turns, key=lambda turn: -turn.radius)[:MOST]


def _turn(torque, solid, empty, longest):
    """The arrow of a torque, and a test for points on its cells if they make a flat face."""
    low = torque.nodes.min(0)
    nodes, centre, axis = torque.nodes - low, torque.centre - low, _way(torque.moment)
    box = tuple(slice(a, b + 2) for a, b in zip(low, torque.nodes.max(0)))
    cells = solid[box], empty[box]  # with a layer around the nodes
    marked, planes = np.zeros(nodes.max(0) + 1, np.uint8), {}
    marked[tuple(nodes.T)] = 1
    for flat in _flats(marked, *cells):
        if not flat.inner:
            planes.setdefault((flat.axis, flat.end, flat.at), []).append(flat)
    face = max(planes.values(), key=lambda flats: sum(f.squares.sum() for f in flats), default=[])
    if sum(len(f.nodes[0]) for f in face) < 0.6 * len(nodes):
        face = []  # it is round or slanted
    else:
        centre[face[0].axis] = face[0].at  # a CAD face may lie a little behind its cells
    off = nodes - centre
    along, across = off @ axis, off - np.outer(off @ axis, axis)
    away = np.linalg.norm(across, axis=1)
    turn, normal = Turn(centre + low, axis, away.mean()), None
    if face:
        normal = np.eye(3)[face[0].axis] * (2 * face[0].end - 1)
        turn.outlines = [ring + low for flat in _largest(face, lambda f: f.squares.sum()) for _, ring in flat.rings()]
        on = _on_squares(face, np.delete(marked.shape, face[0].axis))
    else:
        near, normals, lift = cKDTree(nodes), _normals(nodes, cells[0]), 0
        if np.linalg.norm(normals.mean(0)) > 0.6:
            normal = unit(normals.mean(0))
            lift = normal * (off @ normal).max()  # to the top of the steps of its cells
            centre, turn.centre = centre + lift, turn.centre + lift
        elif np.abs(normals @ axis).mean() < 0.3:  # walls along the axis
            if (normals * unit(across)).sum(1).mean() > 0.6:
                turn.radius = min(away.max(), 1.25 * away.mean())  # around a shaft
            else:
                turn.ends, turn.radius = (along.min(), along.max()), 0.74 * away.min()  # in a hole or between several
        on = lambda points: near.query(points - lift)[0] < 1.2
    if normal is not None:
        flat = abs(axis @ normal) > 0.966  # within 15 degrees
        if flat and face:
            turn.axis = normal * np.sign(axis @ normal)
        elif not flat:
            turn.normal = normal
        turn.radius, turn.start = _fit(turn, centre, on, away)
    least, around = LEAST * longest, 1.3 * away.max()
    if turn.radius < least:
        turn.radius, turn.start = max(least, around) if around < 2 * least else least, None
    return turn, None if normal is None else (lambda points: on(points - low))


def _on_squares(flats, size):
    """A test whether points in the plane of these flats lie on their squares."""
    marked, plane = np.zeros(size, bool), others(flats[0].axis)
    for flat in flats:
        marked[tuple(slice(a, a + n) for a, n in zip(flat.low, flat.squares.shape))] |= flat.squares

    def on(points):
        at = np.floor(points[..., plane]).astype(int)
        within = ((at >= 0) & (at < marked.shape)).all(-1)
        at = np.where(within[..., None], at, 0)
        return within & marked[at[..., 0], at[..., 1]]

    return on


def _fit(turn, centre, on, away):
    """The radius with which an arrow stays on its cells, and where it then has to begin. If there
    is none, it stays in the free middle between them."""
    radii = np.linspace(0, 1.1 * away.max(), 200)[1:]
    if turn.normal is not None:  # an arch needs cells under both feet
        foot = unit(np.cross(turn.normal, turn.axis))
        fits = on(centre + radii[:, None, None] * np.array([foot, -foot])).all(1)
        return (_between(radii, fits, 0.55) if fits.any() else away.mean()), None
    first = unit(np.cross(turn.axis, np.eye(3)[np.abs(turn.axis).argmin()]))
    angles = np.radians(np.arange(2.5, 360, 5))
    ways = np.outer(np.cos(angles), first) + np.outer(np.sin(angles), np.cross(turn.axis, first))
    under = on(centre + radii[:, None, None] * ways)
    n, twice = ARC // 5, np.cumsum(np.c_[np.zeros(len(radii)), under, under], axis=1)
    share = (twice[:, n : n + len(ways)] - twice[:, : len(ways)]) / n  # for every place to begin
    fits = share.max(1) > 0.985
    if not fits.any():
        free = under.any(1).argmax()
        return 0.74 * radii[free - 1] if free else 0.0, None
    radius = _between(radii, fits, 0.74)
    i = np.abs(radii - radius).argmin()
    if under[i].mean() > 0.985:
        return radius, None
    begin = np.flatnonzero(share[i] > share[i].max() - 1e-9)  # neighbours. Take the middle one
    turned = np.exp(1j * angles[begin]).sum()
    begin = begin[np.abs(np.exp(1j * angles[begin]) - turned / max(abs(turned), 1e-9)).argmin()]
    return radius, ways[begin]


def _between(radii, fits, share):
    """A radius from the widest range that fits: this share of a full face, or the middle of a ring."""
    steps = np.flatnonzero(np.diff(np.r_[0, fits, 0]))
    ranges = [(radii[a] if a else 0.0, radii[b - 1]) for a, b in zip(steps[::2], steps[1::2])]
    low, high = max(ranges, key=lambda r: r[1] - r[0])
    return max(share * high, (low + high) / 2)


def _make_room(turn, on, nodes, loads, larger, longest):
    """Straight arrows on a turned face. If their load acts on all of its cells, one arrow at
    their middle stands for those. The others step aside from the curved arrow."""
    normal, room = turn.axis if turn.normal is None else turn.normal, SPACING * longest
    low, high, turned = nodes.min(0), nodes.max(0), cKDTree(nodes)
    middles = np.array([other.centre for other in larger]).reshape(-1, 3)
    for load in loads:
        # An arrow in the middle of a larger turned face stays there.
        inside = turned.query(load.points)[0] < 0.75
        inside &= ~(load.points[:, None] == middles).all(2).any(1)
        if not inside.any():
            continue
        marked = np.zeros(high - low + 1, bool)
        marked[tuple((load.nodes[((load.nodes >= low) & (load.nodes <= high)).all(1)] - low).T)] = True
        way, alike = _way(load.directions.sum(0)), (load.directions @ load.directions[0]).min() > 0.9
        if marked[tuple((nodes - low).T)].mean() > 0.9 and on(turn.centre[None])[0] and alike:
            if inside.all():
                load.line, load.size = None, 1.0
                # Along the face it ends before the curved arrow, or before the foot of an arch.
                foot = way if turn.normal is None else unit(np.cross(normal, turn.axis))
                if abs(way @ normal) < 0.9 and abs(way @ foot) > 0.5:
                    load.size = min(1.0, 0.8 * turn.radius / (LENGTH * longest))
            load.points = np.r_[load.points[~inside], turn.centre[None]]
            load.directions = np.r_[load.directions[~inside], way[None]]
        elif turn.normal is None and load.line is None and alike:
            gap = lambda points: np.abs(np.linalg.norm(points - turn.centre, axis=1) - turn.radius)
            free = load.nodes[(np.abs((load.nodes - turn.centre) @ normal) < 1.5) & (gap(load.nodes) >= 0.5 * room)]
            near = inside & (gap(load.points) < 0.5 * room)
            if near.any() and len(free):
                load.points[near] = free[cKDTree(free).query(load.points[near])[1]]
