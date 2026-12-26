"""From a density to what a drawing needs: a surface, its light, its cut edges and the states of a run.

Arrays are indexed [x, y, z] here and lengths are in cells of the problem. The surface
runs between the cell centres and is cut by the faces of the box. The exported STL is
closed towards empty cells around the box instead, up to half a cell inside those faces,
so the two enclose different volumes.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import label, map_coordinates, maximum_filter
from skimage.measure import marching_cubes

from .outline import SIDES, bends, coarser, unit

# How much light a surface returns, and the grey drawn for it on white and on dark paper.
# The brightest grey stays darker than white paper, so a flat face is never taken for a hole.
LIGHT = (0, 0.08, 0.22, 0.45, 0.75, 1.1)
DAY = (0.07, 0.18, 0.40, 0.66, 0.85, 0.96)
NIGHT = (0.08, 0.11, 0.20, 0.36, 0.55, 0.68)


@dataclass
class Shape:
    """A surface to draw. light and edges are None and empty while a run goes on."""

    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    light: np.ndarray
    edges: list  # (points, normal) where the box cuts the shape, and with no normal where a block does
    name: str = ""


def camera(azimuth, elevation):
    """Unit vectors to the right, upwards and towards the viewer."""
    a, e = np.radians([azimuth, elevation])
    eye = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(eye, right), eye])


def contour_step(scale, elevation=28.0, apart=13.0):
    """A round height between two contour lines, about 13 pixels on the page. scale is pixels to a cell."""
    wanted = apart / (scale * np.cos(np.radians(min(abs(elevation), 60))))
    steps = [a * 10.0**e for e in range(-2, 5) for a in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5)]
    return min(steps, key=lambda q: abs(np.log(q / wanted)))


# Sampling ---------------------------------------------------------------------------


def fineness(shape):
    """Samples to a cell and their order: fine for a few cells, plain for many."""
    k = 4 if max(shape) <= 40 else 2 if max(shape) <= 80 else 1  # the middle of a cell is a sample
    return k, 3 if k > 1 else 1


def samples(rho, k, order, size):
    """The density from face to face of the box, and the places of the samples along each axis.
    There are k to a cell, or one in the middle of each. The outer cells reach the faces."""
    if k == 1:
        at = [np.r_[0, np.arange(n) + 0.5, n] for n in rho.shape]
        field = np.pad(np.asarray(rho, float), 1, mode="edge")
    else:
        at = [np.arange(n * k + 1) / k for n in rho.shape]
        where = [np.clip(a - 0.5, 0, n - 1) for a, n in zip(at, rho.shape)]
        grid = np.stack(np.meshgrid(*where, indexing="ij"))
        field, least, most = map_coordinates(np.asarray(rho, float), grid, order=order, mode="nearest"), rho, rho
        if order > 1:
            # A spline swings beyond its data. Between two cells the density stays between theirs.
            for axis, w in enumerate(where):
                a, b = np.floor(w).astype(int), np.ceil(w).astype(int)
                least = np.minimum(least.take(a, axis), least.take(b, axis))
                most = np.maximum(most.take(a, axis), most.take(b, axis))
            field = np.clip(field, least, most)
    return np.clip(field, 0, 1), [a * s / n for a, s, n in zip(at, size, rho.shape)]


def _placed(index, places):
    """Points between the samples, given by their index, as points in space."""
    return np.stack([np.interp(i, np.arange(len(p)), p) for i, p in zip(index.T, places)], 1)


def surface(field, level, places, covered=None, held=None):
    """Where the sampled density passes the level, as (vertices, normals, faces, edges).

    covered cells lie inside a block and the surface ends there. edges are curves with a
    direction. Those with the direction of a face of the box run around the triangles on it and
    end at held cells, which are drawn as blocks in front. Those with none run around blocks.
    """
    count = np.array(field.shape) - 1
    vertices, faces, *_ = marching_cubes(np.pad(field, 1), level, allow_degenerate=False)
    # The empty layer around the samples lies on the face itself.
    at = np.clip(vertices - 1, 0, count)
    key = np.round(at * 1024).astype(np.int64)
    span = key.max(0) + 1
    key = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
    _, first, same = np.unique(key, return_index=True, return_inverse=True)
    at, faces = at[first], same[faces]
    faces = faces[(faces != np.roll(faces, 1, 1)).all(1)]
    points, edges = _placed(at, places), []
    p = points[faces]
    if (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * p.mean(1)).sum() < 0:
        faces = faces[:, ::-1]
    for axis, end in SIDES:
        flat = (at[:, axis] == end * count[axis])[faces].all(1)
        for path in _borders(faces[flat]):
            curve = points[path]
            curve = curve[bends(curve, 0.006)]
            normal = np.eye(3)[axis] * (2 * end - 1)
            edges += [(part, normal) for part in ([curve] if held is None else _outside(held, curve))]
    if covered is not None:
        cell = points[faces].mean(1).astype(int)
        faces = faces[~covered[tuple(np.minimum(cell, np.array(covered.shape) - 1).T)]]
        edges += [(points[path], np.zeros(3)) for path in _borders(faces)]
    # Out of the shape along the slope of the density. On a cut, out of the box.
    normals = unit(-_slope(field, places, at))[faces]
    for axis in range(3):
        for end, way in ((0, -1.0), (count[axis], 1.0)):
            normals[(at[faces][..., axis] == end).all(1)] = way * np.eye(3)[axis]
    # One corner for every direction that meets there.
    normals = normals.reshape(-1, 3)
    turn = np.round(normals * 24).astype(np.int64) + 24
    key = ((faces.ravel() * 49 + turn[:, 0]) * 49 + turn[:, 1]) * 49 + turn[:, 2]
    _, first, corner = np.unique(key, return_index=True, return_inverse=True)
    return points[faces.ravel()[first]], normals[first], corner.reshape(-1, 3), edges


def _slope(field, places, at):
    """The slope of the density at corners of the surface, given by their index."""
    slope = np.stack([map_coordinates(g, at.T, order=1) for g in np.gradient(field, *places)], 1)
    # Most corners lie between two samples. Where a wall or a gap is one sample wide the difference
    # across it is lost or has the wrong sign. It is at least half of that between the two.
    aside = at - np.floor(at + 1e-6) > 1e-6
    for axis in range(3):
        on = np.flatnonzero(aside[:, axis] & (aside.sum(1) == 1))
        low = np.floor(at[on] + 1e-6).astype(int)
        high = low + np.eye(3, dtype=int)[axis]
        rise = (field[tuple(high.T)] - field[tuple(low.T)]) / np.diff(places[axis])[low[:, axis]]
        here = slope[on, axis]
        slope[on, axis] = np.where(here * np.sign(rise) < 0.5 * np.abs(rise), 0.5 * rise, here)
    return slope


def _borders(faces):
    """Chains of sides that belong to one triangle only."""
    if not len(faces):
        return []
    sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    low, high = sides.min(1), sides.max(1)
    _, first, count = np.unique(low * (high.max() + 1) + high, return_index=True, return_counts=True)
    after = {}
    for a, b in sides[first[count == 1]].tolist():
        after.setdefault(a, []).append(b)
    chains = []
    while after:
        chain = [next(iter(after))]
        while chain[-1] in after:
            ways = after[chain[-1]]
            step = ways.pop()
            if not ways:
                del after[chain[-1]]
            chain.append(step)
        chains.append(chain)
    return chains


def split_long(vertices, values, faces, longest):
    """Halve every side longer than this until none is left. The surface does not move."""
    while True:
        sides = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        long = np.linalg.norm(vertices[sides[:, 0]] - vertices[sides[:, 1]], axis=1) > longest
        if not long.any():
            return vertices, values, faces
        count = len(vertices)
        keys, same = np.unique(sides[long, 0] * count + sides[long, 1], return_inverse=True)
        middle = np.full(len(sides), -1)
        middle[long] = same + count
        a, b = keys // count, keys % count
        vertices = np.concatenate([vertices, (vertices[a] + vertices[b]) / 2])
        values = np.concatenate([values, (values[a] + values[b]) / 2])
        m = middle.reshape(3, -1).T
        halved = (m >= 0).sum(1)
        out = [faces[halved == 0]]
        f, h = faces[halved == 3], m[halved == 3]
        out += [np.c_[f[:, 0], h[:, 0], h[:, 2]], np.c_[h[:, 0], f[:, 1], h[:, 1]]]
        out += [np.c_[h[:, 2], h[:, 1], f[:, 2]], h]
        f, h = faces[halved == 1], m[halved == 1]
        f, h = _turned(f, h, h.argmax(1))
        out += [np.c_[f[:, 0], h[:, 0], f[:, 2]], np.c_[h[:, 0], f[:, 1], f[:, 2]]]
        f, h = faces[halved == 2], m[halved == 2]
        f, h = _turned(f, h, (h < 0).argmax(1))
        out += [np.c_[f[:, 0], f[:, 1], h[:, 1]], np.c_[f[:, 0], h[:, 1], h[:, 2]]]
        out += [np.c_[h[:, 2], h[:, 1], f[:, 2]]]
        faces = np.concatenate(out)


def _turned(faces, middles, first):
    turn = (first[:, None] + np.arange(3)) % 3
    return np.take_along_axis(faces, turn, 1), np.take_along_axis(middles, turn, 1)


def _outside(held, points):
    """The parts of a curve that do not run over held cells."""
    apart = np.linalg.norm(np.diff(points, axis=0), axis=1)
    l = np.r_[0, np.cumsum(apart)]
    t = np.unique(np.r_[l, np.arange(0, l[-1], 0.05)])
    dense = np.stack([np.interp(t, l, points[:, i]) for i in range(3)], 1)
    last = np.array(held.shape) - 1
    free = ~held[tuple(np.clip(dense.astype(int), 0, last).T)]
    if free.all():
        return [points]
    turns = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    parts = []
    for a, b in zip(turns[::2], turns[1::2]):
        inner = points[(l > t[a]) & (l < t[b - 1])]
        parts.append(np.r_[dense[a : a + 1], inner, dense[b - 1 : b]])
    return parts


# Light ------------------------------------------------------------------------------


RAYS, LAMPS = 40, 5  # to every corner from the sky and from the lamp


def _turns(count):
    """Rotations spread at random over all there are, always the same ones."""
    w, x, y, z = unit(np.random.default_rng(1).normal(size=(count, 4))).T
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)


def _around(faces, count):
    """A matrix that gives every corner the mean of itself and the corners next to it."""
    sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = np.r_[sides, sides[:, ::-1]].T
    near = sparse.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(count, count))
    near.data[:] = 1  # once, also for a side of two triangles
    near = near + sparse.identity(count, np.float32, format="csr")
    return sparse.diags(1 / np.asarray(near.sum(1)).ravel()).astype(np.float32) @ near


def _shine(vertices, normals, faces, rho, size, view, level):
    """Light on every corner: a lamp from the upper left with its shadow, a weak one from the
    right, and the sky, brighter above than below.

    Neighbouring corners look in other directions, and what they find is averaged over a few
    of them. With the same directions everywhere each ray would draw the edge of a shadow of
    its own, and faces that are partly covered would come out in patches."""
    cells, count, groups = coarser(rho, 64), len(vertices), 16
    n = np.array(cells.shape)
    start = ((vertices * n / size + 1.5).astype(np.float32) + normals.astype(np.float32) * 0.35).T
    padded = np.pad(np.asarray(cells, np.float32), 2)
    far, last = 0.6 * max(padded.shape), np.array(padded.shape)[:, None] - 1
    steep = max(4, 0.5 / max(level, 1e-9))  # empty cells hold back no light, also below a low level
    # Nor does a place between samples that are all thin.
    holds = maximum_filter(padded, 2, origin=-1).ravel() > level - 0.5 / steep
    stride = np.array([padded.shape[1] * padded.shape[2], padded.shape[2], 1])

    def stops(longest):
        """Places along a ray, further apart as it goes on but too close to miss a wall."""
        t = [0.45]
        while t[-1] < far:
            t.append(t[-1] + min(0.5 + 0.25 * t[-1], longest))
        return np.array(t), np.r_[np.diff(t), longest]

    def reaches(way, facing, stops):
        """Share of the light from a direction for each corner that arrives where it faces it."""
        on = np.flatnonzero(facing > 0)
        way = way[:, on]
        # How long the way out of the cells is. The corners with the longest come first.
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(way > 0, last - start[:, on], -start[:, on]) / way
        out = np.where(way == 0, np.inf, out).min(0)
        order = np.argsort(-out)
        here, way, passed = start[:, on[order]], way[:, order], np.zeros(len(on), np.float32)
        for a, b, inside in zip(*stops, np.searchsorted(-out[order], -stops[0])):
            at = here[:, :inside] + way[:, :inside] * np.float32(a)
            hit = np.flatnonzero(holds[stride @ at.astype(np.int32)])
            there = map_coordinates(padded, at[:, hit], order=1)
            passed[hit] += np.clip((there - level) * steep + 0.5, 0, 1) * b
        light = np.zeros(count, np.float32)
        light[on[order]] = np.exp(-2.2 * passed)
        return light

    right, up, eye = camera(*view)
    lamp = unit(-0.56 * right + 0.86 * up + 0.67 * eye)
    second = unit(0.9 * right + 0.2 * up + 0.5 * eye)
    x = unit(np.cross(lamp, [0, 0, 1.0]))
    y = np.cross(lamp, x)
    front = np.clip(normals @ lamp, 0, 1)
    i = np.arange(RAYS) + 0.5
    z, around = 1 - 2 * i / RAYS, np.pi * (1 + 5**0.5) * i
    sky = np.stack([np.sqrt(1 - z * z) * np.cos(around), np.sqrt(1 - z * z) * np.sin(around), z], 1)
    group = np.random.default_rng(0).integers(0, groups, count)
    sky, facing = (sky @ _turns(groups)).astype(np.float32), normals.T.astype(np.float32)
    near, further = stops(1.0), stops(1.6)

    def part(k):
        if k < LAMPS:  # a place on the lamp, which is a disc
            away = 0.155 * np.sqrt((k + (np.arange(groups) + 0.5) / groups) / LAMPS)
            turn = np.pi * (1 + 5**0.5) * (k * groups + np.arange(groups))
            way = unit(lamp + away[:, None] * (np.cos(turn)[:, None] * x + np.sin(turn)[:, None] * y))
            return reaches(way.astype(np.float32)[group].T, front, near)
        way = sky[:, k - LAMPS][group].T
        w = np.clip((facing * way).sum(0), 0, 1)
        return w * reaches(way, w, further) * (0.45 + 0.55 * (way[2] + 1) / 2), w

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(part, range(LAMPS + RAYS)))
    found = np.stack([np.mean(parts[:LAMPS], 0), *np.sum(parts[LAMPS:], 0)], 1).astype(np.float32)
    mean = _around(faces, count)
    for _ in range(4):
        found = mean @ found
    key, ambient = found[:, 0], found[:, 1] / np.maximum(found[:, 2], 1e-9)
    side = np.clip(normals @ second, 0, 1)
    corners = np.clip(ambient / 0.72, 0, 1) ** 0.35  # deep corners stay dark
    return (0.85 * front * key + 0.10 * side + 0.34 * ambient) * corners


def tone(light):
    """The grey on white paper."""
    return PchipInterpolator(LIGHT, DAY)(np.clip(light, LIGHT[0], LIGHT[-1]))


def dusk(grey):
    """The grey on dark paper for the one on white, as in view.js."""
    return np.interp(grey, DAY, NIGHT).astype(np.float32)


# Shapes -----------------------------------------------------------------------------


def _beside(held, rho, level):
    """Let the shape end inside held cells, whose material does no work and may be missing.

    Just under the level it closes the gap to a neighbour that is full and adds nothing
    next to one that is not. A block is drawn over the cells themselves.
    """
    return rho if held is None else np.where(held, 0.98 * level, rho)


def _passes(field, level):
    """Whether there is a surface at all. The search for it counts in single precision."""
    return np.float32(field.max()) > np.float32(level)


def _nothing(name):
    return Shape(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0), [], name)


def shape(rho, view, *, level=0.5, held=(None, None), longest=256, lit=True, name=""):
    """The design as a surface, with light unless it is only wanted as lines. It has no
    triangles if the density stays below the level."""
    size, (held, covered) = np.array(rho.shape, float), held
    opaque = rho if held is None else np.where(held, 1.0, rho)
    rho = coarser(_beside(held, np.asarray(rho, float), level), longest)
    k, order = fineness(rho.shape)
    field, places = samples(rho, k, order, size)
    if not _passes(field, level):
        return _nothing(name)
    vertices, normals, faces, edges = surface(field, level, places, covered, held)
    if lit:
        # Large cells need more corners for the light to change between them.
        vertices, normals, faces = split_long(vertices, normals, faces, max(size) / 60)
        normals = unit(normals)
    light = _shine(vertices, normals, faces, opaque, size, view, level) if lit else np.full(len(vertices), 1.1)
    return Shape(vertices, normals, faces, light, edges, name)


class Run:
    """The states of a solve, to show how the design came about.

    An even start holds the same small density everywhere. Its surface is taken at half
    of that density, on the faces of the available cells, and the level rises to the one
    of the final design. Early on the level also stays low enough for the material to
    leave the full space little by little. A start from another design needs neither.
    """

    def __init__(self, states, iterations, level=0.5, even=True):
        if len(states) != len(iterations) or len(states) < 2:
            raise ValueError("A replay needs at least two saved states")
        self.states, self.iterations, self.level, self.even = states, np.asarray(iterations), level, even
        first = np.asarray(states[0], float)
        self.filled = first >= 1 - 1e-9
        self.kept = float((np.asarray(states[-1]) > level).mean())
        self.space = float((first > 0).mean())

    def at(self, update):
        """The density between two saved states, each averaged with its neighbours."""
        last = len(self.states) - 1
        i = int(np.clip(np.searchsorted(self.iterations, update, side="right") - 1, 0, last - 1))
        w = (update - self.iterations[i]) / (self.iterations[i + 1] - self.iterations[i])

        def calm(j):
            near = [np.asarray(self.states[k], float) for k in (max(j - 1, 0), j, min(j + 1, last))]
            return near[1] if j in (0, last) else 0.25 * near[0] + 0.5 * near[1] + 0.25 * near[2]

        return (1 - w) * calm(i) + w * calm(i + 1), int(self.iterations[i if w < 1 else i + 1])

    def shape(self, update, progress, *, held=(None, None), exact=False):
        """The state at an update. progress runs from 0 at the first to 1 at the last.

        A page keeps forty of them and shows each for less than a tenth of a second, so those
        of a large problem have at most 24,000 cells. exact takes a saved state as it is, at
        full detail and without its neighbours.
        """
        (held, covered), (rho, shown) = held, self.at(update)
        if exact:
            rho = np.asarray(self.states[int(np.searchsorted(self.iterations, update))], float)
        ease = min(1.0, progress / 0.62)
        level = self.level
        if self.even:
            start = np.asarray(self.states[0], float)
            # Measured against the start at first and as it is later on.
            against = np.where(self.filled | (start <= 0), 1.0, (1 - ease) * start + ease)
            rho = np.clip(rho / against, 0, 1)
        size, full = np.array(rho.shape, float), rho >= 1 - 1e-6
        limits = (256, np.inf) if exact else (np.inf, 24_000)
        rho = coarser(_beside(held, rho, level), *limits)
        k = 2 if max(rho.shape) <= 64 and (exact or rho.size < 3000) else 1
        field, places = samples(rho, k, 1, size)
        if self.even and ease < 1:
            share = self.kept + (self.space - self.kept) * (1 - ease) ** 1.5
            level = float(np.clip(np.quantile(rho, 1 - share, method="higher") - 1e-3, 0.02, self.level))
            middle = slice(1, -1) if k == 1 else slice(1, None, 2)  # samples in the middle of a cell
            field = _without_crumbs(field, level, (middle,) * 3, coarser(full.astype(float), *limits) > 1e-9)
        if not _passes(field, level):
            return _nothing(f"{shown:,}")
        vertices, normals, faces, edges = surface(field, level, places, covered, held)
        return Shape(vertices, normals, faces, np.zeros(len(vertices)), edges, f"{shown:,}")

    def moments(self, count=40):
        """Updates for a film. The first sixteen take four fifths of the time."""
        last = float(self.iterations[-1])
        early = min(16.0, last)
        t = np.linspace(0, 1, count)
        slow, fast = early * (t / 0.8) ** 1.25, early + (last - early) * (np.clip(t - 0.8, 0, None) / 0.2) ** 1.6
        updates = np.where(t < 0.8, slow, fast)
        updates[-1] = last
        return list(zip(updates.tolist(), t.tolist()))


def _without_crumbs(field, level, middles, full, least=0.03):
    """Drop the small loose pieces that a moving level leaves behind, but none with a full cell.
    middles are the samples of the cells, and full tells which of these hold one."""
    names, count = label(field > level)
    if count < 2:
        return field
    sizes = np.bincount(names.ravel())
    small = sizes < least * sizes[1:].max()
    small[names[middles][full]] = False
    small[0] = False
    return np.where(small[names], 0.0, field)
