"""Draw conditions and a design as pixels, without a browser.

What was given is drawn as lines, what was found as shade with contour lines. view.js
draws the same picture in a notebook, so a change of a width or a rule belongs in both.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label
from scipy.spatial import cKDTree

from .conditions import ARC, LENGTH
from .outline import bends, unit
from .surface import camera, contour_step, dusk, tone

WIDTH, HEIGHT = 838, 440
FONTS = Path(__file__).with_name("fonts")

# Widths in pixels of the page.
SHAPE_OUTLINE, BLOCK_OUTLINE, CUT, CONTOUR = 1.55, 0.92, 1.15, 0.95
GROUND, TICK, DASH, THIN, ARROW = 2.0, 1.25, 1.25, 1.0, 2.0
FOLD = 30  # length of the shortest fold that is drawn on its own
LEAN = 0.3  # least width of a curved arrow seen from its side, as a share of its height


def _grey(value):
    return np.array([value], np.float32)


LIGHT = dict(paper=_grey(1), pen=_grey(0), space=_grey(0.64), far=_grey(0.86), hidden=_grey(0.45), axes=_grey(0.32))
DARK = dict(
    paper=np.array([13, 17, 23], np.float32) / 255,
    pen=np.ones(3, np.float32),
    space=np.array([110, 118, 129], np.float32) / 255,
    far=np.array([48, 54, 61], np.float32) / 255,
    hidden=np.array([153, 153, 158], np.float32) / 255,
    axes=np.array([183, 187, 192], np.float32) / 255,
)


class Stage:
    """Where a point of the box lands on the page. Every direction around the box has room."""

    def __init__(self, conditions, view, width=WIDTH, height=HEIGHT):
        self.width, self.height = width, height
        size = conditions.size
        self.middle, self.axes = size / 2, camera(*view)
        self.reach = 1.2 * np.linalg.norm(size)
        self.arrow = LENGTH * size.max()
        corners = np.array([p for p in np.ndindex(2, 2, 2)]) * size

        def around(axes):
            tips = [end for load in conditions.loads for end in self.tips(load, axes)]
            arcs = [self.arc(turn, axes)[0] for turn in conditions.turns]
            return np.concatenate([corners, *tips, *arcs]) - self.middle

        turns = [camera(a, view[1]) for a in range(0, 360, 15)]
        x, y = np.max([np.abs(around(axes) @ axes[:2].T).max(0) for axes in turns], 0)
        self.scale = min((width / 2 - 34) / x, (height / 2 - 16) / y)
        across = around(self.axes) @ self.axes[1] * self.scale
        room = max(0.0, height / 2 - 16 - y * self.scale)
        self.up = float(np.clip(-(across.min() + across.max()) / 2, -room, room))

    def tips(self, load, axes=None):
        """Tails and heads of the arrows. One that points at the viewer is drawn longer."""
        axes = self.axes if axes is None else axes
        flat = np.linalg.norm(load.directions @ axes[:2].T, axis=1, keepdims=True)
        way = load.directions * load.size * self.arrow * np.maximum(1, 0.72 / np.maximum(flat, 0.2))
        return (load.points - way, load.points) if load.push else (load.points, load.points + way)

    def arc(self, turn, axes=None):
        """Points along a curved arrow up to its tip, first as the page shows them and then where
        they are, and the direction across their plane. An arrow seen from its side would look
        straight. On the page it leans towards the viewer."""
        _, up, eye = self.axes if axes is None else axes
        centre, axis = turn.centre, turn.axis
        facing = axis @ eye
        if turn.ends is not None:
            centre = centre + axis * turn.ends[int(facing > 0)]
        if abs(facing) < LEAN:
            axis = unit(axis - facing * eye) * np.sqrt(1 - LEAN**2) + eye * (LEAN if facing >= 0 else -LEAN)
        span, first = ARC, turn.start
        if turn.normal is not None:
            span, first = 180, np.cross(turn.normal, axis)
        elif first is None:
            # The head lies next to the viewer, where the page shows it best.
            near = eye if np.linalg.norm(np.cross(axis, eye)) > 1e-3 else -up
            near, back = unit(near - (near @ axis) * axis), np.radians(15 - ARC)
            first = np.cos(back) * near + np.sin(back) * np.cross(axis, near)
        t = np.radians(np.linspace(0, span, span // 5 + 1))

        def around(axis):
            x = unit(first - (first @ axis) * axis)
            return centre + turn.radius * (np.outer(np.cos(t), x) + np.outer(np.sin(t), np.cross(axis, x)))

        # An arch leans over the face on which it stands. Any other arrow stays in its plane.
        real = axis if turn.normal is not None else turn.axis
        return around(axis), around(real), real

    def faces_us(self, normal):
        return np.dot(normal, self.axes[2]) > 1e-4


def rasterize(points, faces, width, height, most=2_000_000):
    """The nearest triangle at the middle of every pixel, as (pixels, triangles, weights, depth).

    Points are in pixels with y downwards. Depth grows towards the viewer. Every triangle
    is covered row by row, from side to side, for at most this many pixels at once.
    """
    x, y, z = np.moveaxis(points[faces].astype(np.float64), -1, 0)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    first = np.maximum(np.ceil(y.min(1) - 0.5), 0).astype(int)
    rows = np.minimum(np.floor(y.max(1) - 0.5), height - 1).astype(int) - first + 1
    t = np.flatnonzero((area < -1e-9) & (rows > 0))  # the rest look away
    t, row = np.repeat(t, rows[t]), _runs(first[t], rows[t])
    left, right = np.zeros(len(t)), np.full(len(t), float(width))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        up = (y[:, j] - y[:, i])[t]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x[t, i] + (x[:, j] - x[:, i])[t] * (row + 0.5 - y[t, i]) / up
        left, right = np.where(up > 0, np.maximum(left, at), left), np.where(up < 0, np.minimum(right, at), right)
    start = np.maximum(np.ceil(left - 0.5 - 1e-6), 0).astype(int)
    count = np.minimum(np.floor(right - 0.5 + 1e-6), width - 1).astype(int) - start + 1
    some = count > 0
    t, row, start, count = t[some], row[some], start[some], count[some]

    depth, owner = np.full(width * height, -np.inf, np.float32), np.full(width * height, -1, np.int32)
    weight = np.zeros((width * height, 2), np.float32)
    part = np.cumsum(count) // most
    for k in np.unique(part):
        on = slice(*np.searchsorted(part, [k, k + 1]))
        s, px, py = np.repeat(t[on], count[on]), _runs(start[on], count[on]), np.repeat(row[on], count[on])
        dx, dy = px + 0.5 - x[s, 0], py + 0.5 - y[s, 0]
        b = (dx * (y[s, 2] - y[s, 0]) - (x[s, 2] - x[s, 0]) * dy) / area[s]
        c = ((x[s, 1] - x[s, 0]) * dy - dx * (y[s, 1] - y[s, 0])) / area[s]
        d = (z[s, 0] + b * (z[s, 1] - z[s, 0]) + c * (z[s, 2] - z[s, 0])).astype(np.float32)
        at = py * width + px
        hit = np.flatnonzero(d > depth[at])
        hit = hit[np.argsort(d[hit])]  # of several at one pixel the nearest is written last
        at = at[hit]
        depth[at], owner[at] = d[hit], s[hit]
        weight[at, 0], weight[at, 1] = b[hit], c[hit]
    pixels = np.flatnonzero(owner >= 0)
    owner = owner[pixels]
    weight = weight[pixels]
    return pixels, owner, weight, depth[pixels]


def _runs(start, count):
    """start, start + 1 and so on, for every start as many as its count says."""
    return np.arange(count.sum()) + np.repeat(start - np.cumsum(count) + count, count)


def _whole(x):
    """The nearest whole number, a half upwards as in view.js."""
    return int(np.floor(x + 0.5))


class Picture:
    """One drawing. fine is the number of drawn pixels along one pixel of the page."""

    def __init__(self, conditions, view, *, shape=None, lit=True, night=False, step=None, fine=4, size=None):
        self.conditions, self.night, self.fine = conditions, night, fine
        self.stage = Stage(conditions, view, *(size or (WIDTH, HEIGHT)))
        self.step = step or contour_step(self.stage.scale, view[1])
        self.colour = dict(DARK if night else LIGHT)
        self.veil, self.alone = None, shape is None or not len(shape.faces)
        if night and not self.alone:
            self.colour["hidden"] = np.full(3, 0.82, np.float32)  # to stand out from the shade
        self.shown = self.stage.width * fine, self.stage.height * fine
        w, h = self.shown
        self.image = np.empty((h, w, len(self.colour["paper"])), np.float32)
        self.image[:] = self.colour["paper"]
        self.depth = np.full((h, w), -np.inf, np.float32)
        self._space()
        self._bodies(shape, lit)
        self._symbols()

    def picture(self, scale=2):
        """An image with this many pixels to a pixel of the page."""
        bands = np.array_split(self.image, 16)
        pixels = np.concatenate([(np.clip(band, 0, 1) * 255).round().astype(np.uint8) for band in bands])
        image = Image.fromarray(pixels[..., 0] if pixels.shape[2] == 1 else pixels)
        if scale == self.fine:
            return image
        return image.resize((self.stage.width * scale, self.stage.height * scale), Image.LANCZOS)

    def at(self, points):
        """Pixels from the left and from the top, and depth."""
        s, k = self.stage, self.fine
        q = (np.asarray(points, float) - s.middle) @ s.axes.T
        x, y = s.width / 2 + q[..., 0] * s.scale, s.height / 2 - q[..., 1] * s.scale - s.up
        return np.stack([x * k, y * k, q[..., 2]], -1)

    def on_page(self, direction):
        """A direction in space as a unit direction on the page, y downwards."""
        return unit((np.asarray(direction, float) @ self.stage.axes[:2].T) * [1, -1])

    # Strokes ------------------------------------------------------------------------

    def _window(self, points, margin):
        (w, h), points = self.shown, np.asarray(points)
        x0, y0 = np.maximum(np.floor(points[:, :2].min(0) - margin).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(points[:, :2].max(0) + margin).astype(int) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            return None
        return slice(y0, y1), slice(x0, x1), np.arange(x0, x1) + 0.5, np.arange(y0, y1)[:, None] + 0.5

    def stroke(self, a, b, width, colour, lift=0.0, over=False):
        """A straight stroke, hidden where something is nearer. lift brings it forward a little."""
        half = width * self.fine / 2
        found = self._window([a, b], half + 1)
        if found is None:
            return
        rows, columns, x, y = found
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = np.hypot(dx, dy) or 1e-9
        along = ((x - a[0]) * dx + (y - a[1]) * dy) / length
        across = np.abs((x - a[0]) * dy - (y - a[1]) * dx) / length
        on = (across <= half) & (along >= -0.3) & (along <= length + 0.3)
        depth = None
        if not over:
            depth = a[2] + (b[2] - a[2]) * np.clip(along / length, 0, 1) + lift * self.stage.reach
        self._paint(rows, columns, on, colour, depth)

    def _paint(self, rows, columns, on, colour, depth=None):
        """Colour pixels that are not hidden. What only the empty space hides turns grey."""
        image = self.image[rows, columns]
        if colour == "paper" and self.alone:
            on = on & ~(image == self.colour["space"]).all(-1) & ~(image == self.colour["far"]).all(-1)
        if depth is not None:
            on = on & (depth >= self.depth[rows, columns])
            if self.veil is not None and colour == "pen":
                behind = on & (depth < self.veil[rows, columns])
                image[behind] = self.colour["hidden"]
                on = on & ~behind
        image[on] = self.colour[colour]

    def chain(self, points, width, colour, lift=0.0, *, closed=False, over=False):
        after = np.roll(points, -1, 0) if closed else points[1:]
        for a, b in zip(points, after):
            self.stroke(a, b, width, colour, lift, over)

    def polygon(self, corners, depth, colour, lift):
        """A filled figure on the page. Its depth is a number, or a function of the place if it
        leans. Without one it is in front of everything."""
        found = self._window(corners, 1)
        if found is None:
            return
        rows, columns, x, y = found
        after = np.roll(corners, -1, 0)
        side = [(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) for p, q in zip(corners, after)]
        on = np.all([s >= 0 for s in side], 0) | np.all([s <= 0 for s in side], 0)
        if depth is not None:
            depth = np.full(on.shape, (depth(x, y) if callable(depth) else depth) + lift * self.stage.reach)
        self._paint(rows, columns, on, colour, depth)

    def dashes(self, points):
        """A chain as dashes, black in sight and grey behind something."""
        l = np.r_[0, np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))] / self.fine
        if l[-1] < 3:
            return
        count = max(1, _whole(l[-1] / 7))
        for i in range(count):
            a, b = (i + 0.22) / count * l[-1], (i + 0.78) / count * l[-1]
            t = np.r_[a, l[(l > a) & (l < b)], b]
            dash = np.stack([np.interp(t, l, points[:, j]) for j in range(3)], 1)
            self.chain(dash, THIN, "hidden", over=True)
            self.chain(dash, DASH, "pen", 0.003)

    # Bodies -------------------------------------------------------------------------

    def _space(self):
        """The space a design may use, below everything else. Its outline and the holes in its
        flat faces are enough around a design. Without one it shows all its edges and hides
        what lies behind it."""
        c, (w, h) = self.conditions, self.shown
        if self.alone or c.openings:
            pixels, _, _, depth = rasterize(self.at(c.space.vertices), c.space.faces, w, h)
            front = np.full(w * h, -np.inf, np.float32)
            front[pixels] = depth
            front = front.reshape(h, w)
        if self.alone:
            self.veil = front
            for line in self._edges(c.space, None):
                self.chain(line, THIN, "far", over=True)
            return
        if c.openings:
            empty, self.depth = self.depth, front  # for now, to test the edges against
            for points, normal in c.openings:
                if self.stage.faces_us(normal):
                    self.chain(self.at(points), THIN, "space", 0.012, closed=True)
            self.depth = empty
        if c.boxed:
            for a, b, m, n in c.space.edges:
                if self.stage.faces_us(m) != self.stage.faces_us(n):
                    self.stroke(*self.at([a, b]), THIN, "space", over=True)
        else:
            self._rim(c.space)

    def _rim(self, region):
        for curve in self._border(region)[0]:
            self.chain(np.c_[curve, np.zeros(len(curve))], THIN, "space", over=True)

    def _edges(self, region, eye):
        """Edges of a region as chains. With a viewer only those that it does not hide for sure."""
        for a, b, *normals in region.edges:
            if eye is None or any(map(self.stage.faces_us, normals)):
                yield self.at([a, b])
        for curve in region.curves:
            yield self.at(np.r_[curve, curve[:1]])
        for line in region.sides(eye) + region.creases:
            yield self.at(line)

    def _space_in_sight(self):
        """The edges of the empty space that it does not hide itself."""
        space, own, veil = self.conditions.space, self.depth, self.veil
        self.depth, self.veil = veil, None
        for line in self._edges(space, self.stage.axes[2]):
            self.chain(line, THIN, "space", 0.003)
        if not space.edges and not space.curves:
            self._rim(space)
        self.depth, self.veil = own, veil

    def _border(self, region):
        """The outline of a region on the page as closed curves, and its depth there."""
        from skimage.measure import find_contours  # slow to import, and most spaces are boxes

        half = self.fine / 2  # half the pixels are enough for a smooth curve
        w, h = (int(n / 2) for n in self.shown)
        pixels, _, _, depth = rasterize(self.at(region.vertices) * [0.5, 0.5, 1], region.faces, w, h)
        seen = np.zeros(w * h, np.float32)
        seen[pixels] = 1
        found = np.full(w * h, -np.inf, np.float32)
        found[pixels] = depth
        curves = []
        for curve in find_contours(gaussian_filter(seen.reshape(h, w), 0.3 * half), 0.5):
            if len(curve) > 10 * half:
                curves.append((curve[bends(curve, 0.09 * half), ::-1] + 0.5) * 2)
        return curves, found.reshape(h, w)

    def _bodies(self, shape, lit):
        """Shape and blocks. All depths come first, so that no body cuts into the outline of another."""
        w, h = self.shown
        count = w * h
        depth, slope = self.depth.ravel(), np.zeros(count, np.float32)
        weight, colour = np.zeros(count, np.float32), self.image.reshape(count, -1)
        owner = np.zeros(count, np.int8)
        bodies = [(region, True) for region in self.conditions.blocks]
        if self.alone:
            bodies += [(region, False) for region in self.conditions.reserved]
        else:
            owner[self._shape(shape, lit, depth, slope, weight, colour)] = 1
        for region, held in bodies:
            pixels, triangles, weights, z = rasterize(self.at(region.vertices), region.faces, w, h)
            # A block wins where it shares a face with the shape, and a held one over a kept one.
            z = z + (0.0025 if held else 0.0015) * self.stage.reach
            near = z > depth[pixels]
            pixels, z = pixels[near], z[near]
            corner = region.faces[triangles[near]]
            n = unit(region.normals[corner[:, 0]]) @ self.stage.axes.T
            depth[pixels], weight[pixels], owner[pixels] = z, BLOCK_OUTLINE, 2
            slope[pixels] = self._slope(n)
            colour[pixels] = self.colour["paper"]
            if held:
                x, y = pixels % w, pixels // w
                middle = self.at(region.middle)
                across = ((x - middle[0]) + (y - middle[1])) / np.sqrt(2) / self.fine
                line = np.abs((across / 5.1) % 1 - 0.5) * 5.1 < 0.5
                line &= ~region.inner[triangles[near]]  # a hole through it stays white
                colour[pixels[line]] = self._ink(z[line], pixels[line])
        if self.alone:
            self._space_in_sight()
        self._outlines(slope.reshape(h, w), weight.reshape(h, w), owner.reshape(h, w))
        if not self.alone:
            for points, _ in shape.edges:
                self.chain(self.at(points), CUT, "pen", 0.004)
        for region, _ in bodies:
            for line in self._edges(region, self.stage.axes[2]):
                self.chain(line, CUT, "pen", 0.004)

    def _ink(self, depth, pixels):
        """The pen for marks at this depth, or grey where the empty space hides them."""
        if self.veil is None:
            return self.colour["pen"]
        return np.where((depth < self.veil.ravel()[pixels])[:, None], self.colour["hidden"], self.colour["pen"])

    def _slope(self, n):
        """Change of depth from one pixel to the next on a face with this direction."""
        return np.hypot(n[:, 0], n[:, 1]) / np.maximum(n[:, 2], 0.03) / (self.stage.scale * self.fine)

    def _shape(self, shape, lit, depth, slope, weight, colour):
        """Shade and contour lines, for a part of the pixels at a time."""
        values = np.c_[shape.normals, tone(shape.light), shape.vertices[:, 2]].astype(np.float32)
        pixels, triangles, weights, z = rasterize(self.at(shape.vertices), shape.faces, *self.shown)
        depth[pixels], weight[pixels] = z, SHAPE_OUTLINE
        for i in range(0, len(pixels), 1_000_000):
            on = slice(i, i + 1_000_000)
            corner, b, c = shape.faces[triangles[on]], weights[on, :1], weights[on, 1:]
            found = values[corner[:, 0]] * (1 - b - c) + values[corner[:, 1]] * b + values[corner[:, 2]] * c
            colour[pixels[on]], slope[pixels[on]] = self._shade(found, lit)
        return pixels

    def _shade(self, found, lit):
        """The colour where a design has this normal, grey and height, and the slope of its depth."""
        k, stage = self.fine, self.stage
        normal, grey, height = unit(found[:, :3]), found[:, 3:4], found[:, 4]
        n = normal @ stage.axes.T
        facing = np.maximum(n[:, 2], 0.03)
        # Steps from one contour line to the next, over one pixel.
        up = stage.axes[:, 2]
        rise = np.hypot(up[0] - up[2] * n[:, 0] / facing, up[1] - up[2] * n[:, 1] / facing)
        rise = np.maximum(rise / (stage.scale * k * self.step), 1e-9)
        away = np.abs(height / self.step % 1 - 0.5) / rise
        line = 1 - _step(away - CONTOUR * k / 2 + 0.5)
        line *= _step((1 / rise / k - 3) / 5)  # not where lines would run together
        line *= 1 - _step((np.abs(normal[:, 2]) - 0.955) / 0.03)  # nor along a level face
        line = (line * (0.6 if lit else 1.0))[:, None]
        body = (dusk(grey) if self.night else grey) if lit else self.colour["paper"]
        return body * (1 - line) + self.colour["pen"] * line, self._slope(n)

    def _outlines(self, slope, weight, owner):
        """A line around every body, on the far side of each jump in depth, and one where two meet."""
        depth, reach = self.depth, self.stage.reach
        jump = 0.006 * reach + 2.5 * slope
        edge, seam = np.zeros(depth.shape, bool), np.zeros(depth.shape, bool)
        near = owner > 0
        for axis in (0, 1):
            for way in (1, -1):
                with np.errstate(invalid="ignore"):
                    behind = depth - np.roll(depth, way, axis) > jump
                edge |= near & behind
                seam |= (owner == 2) & (np.roll(owner, way, axis) == 1) & ~behind
        edge = self._long(edge, depth, owner == 1)
        y, x = np.nonzero(edge)
        if not len(y):
            return
        z, thick = depth[y, x], weight[y, x] * self.fine
        front = np.full(depth.shape, -np.inf, np.float32)
        r = int(np.ceil(thick.max()))
        (w, h) = self.shown
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ok = thick >= np.hypot(dx, dy)
                ok &= (y + dy >= 0) & (y + dy < h) & (x + dx >= 0) & (x + dx < w)
                if ok.any():
                    there = y[ok] + dy, x[ok] + dx
                    front[there] = np.maximum(front[there], z[ok])
        rim = np.flatnonzero((depth < front - 0.003 * reach) & ~edge)
        self.image.reshape(w * h, -1)[rim] = self._ink(front.ravel()[rim] + 0.004 * reach, rim)
        if seam.any():
            self.image[binary_dilation(seam, _disc(CUT * self.fine / 2)) & near] = self.colour["pen"]

    def _long(self, edge, depth, design):
        """Leave out folds of the design that are too short to say something. One that begins at
        its outline can be short, for it may part a thin branch from what lies behind it."""
        rim = np.zeros(edge.shape, bool)
        for axis in (0, 1):
            for way in (1, -1):
                rim |= edge & np.isneginf(np.roll(depth, way, axis))
        around = np.ones((3, 3))
        names, count = label(edge & design & ~rim, around)
        least = np.full(count + 1, float(FOLD * self.fine))
        least[np.unique(names[binary_dilation(rim, around)])] /= 4
        for i, (a, b) in enumerate(find_objects(names), 1):
            if np.hypot(a.stop - a.start, b.stop - b.start) < least[i]:
                edge[a, b] &= names[a, b] != i
        return edge

    # Symbols ------------------------------------------------------------------------

    def _symbols(self):
        c = self.conditions
        held = [path for s in c.supports if s.loop for path in (s.points, *s.holes)]
        for path in [path for load in [*c.loads, *c.turns] for path in load.outlines] + held:
            self.chain(self.at(path), THIN, "pen", 0.004, closed=True)
        for region in c.passages:
            self._passage(region)
        self.veil = None  # an arrow or a support has one tone
        for support in c.supports:
            self._support(support)
        for block in c.blocks:
            if block.axes != "xyz":
                self._names_beside(block)
        heads = [self._turn(turn) for turn in sorted(c.turns, key=lambda turn: turn.centre @ self.stage.axes[2])]
        for load in c.loads:
            self._load(load)
        for head in heads:  # above all else, for nothing but the head says which way it turns
            head()

    def _tones(self, points):
        """Black for points in sight and grey for those behind the empty space."""
        if not self.alone:
            return ["pen"] * len(points)
        return ["pen" if seen else "hidden" for seen in self.conditions.open(points, self.stage.axes[2])]

    def _support(self, support):
        best, places, away = 0.0, [], self._away(support)
        onto, ahead = self._onto(away)
        sides = list(self._sides(support, away, onto, ahead))
        # In sight if a quarter of its ground is. Look just beyond the edge, where the ground is.
        beyond = np.concatenate([middle for _, _, middle, _ in sides]) if sides else np.zeros((0, 3))
        weight = np.concatenate([length for _, _, _, length in sides]) if sides else np.zeros(0)
        seen = np.array([tone == "pen" for tone in self._tones(beyond)])
        tone = "pen" if not len(seen) or weight[seen].sum() >= 0.25 * weight.sum() else "hidden"
        for points, out, _, _ in sides:
            length = self._ground(points, out, support.rolls(away), tone)
            if length > best:
                # Beside the middle of the ground, or beyond one of its ends.
                a, b, gap = points[0, :2], points[-1, :2], 21 * self.fine
                on = unit(b - a)
                best, places = length, [((a + b) / 2 + unit(out.mean(0)) * gap, onto)]
                places += [(a - on * gap, -on), (b + on * gap, on)] if on.any() else []
        if support.axes != "xyz" and support.named and places:
            self._held_axes(support.axes, places)

    def _away(self, support):
        """The direction to the ground, one that shows on the page if there is one."""
        shown = np.linalg.norm(support.ways @ self.stage.axes[:2].T, axis=1)
        return support.ways[np.argmax(shown > min(0.35, shown.max() - 1e-9))]

    def _onto(self, away):
        """That direction on the page. If it points straight ahead it is drawn downwards."""
        ahead = np.linalg.norm(self.stage.axes[:2] @ away) < 0.05
        return (np.array([0.0, 1.0]) if ahead else self.on_page(away)), ahead

    def _names_beside(self, block):
        """Small axes to the right of a block that holds only these translations, or to its left."""
        ends = np.stack([block.vertices.min(0), block.vertices.max(0)])
        p = self.at([ends[[i, j, k], [0, 1, 2]] for i, j, k in np.ndindex(2, 2, 2)])
        (x0, y0, _), (x1, y1, _) = p.min(0), p.max(0)
        sides = (x1 + 9 * self.fine, 1.0), (x0 - 9 * self.fine, -1.0)
        self._held_axes(block.axes, [(np.array([x, (y0 + y1) / 2]), np.array([way, 0])) for x, way in sides])

    def _sides(self, support, away, onto, ahead):
        """The parts of a support beside which the ground shows: points, the way there on the
        page, and in space the middles of the pieces a little beyond the edge with their lengths."""
        beyond = 0.01 * self.stage.reach
        if not support.loop:
            points = self.at(support.points)
            if np.hypot(*np.diff(points[:, :2], axis=0).T).sum() < 5 * self.fine:
                across = np.array([-onto[1], onto[0], 0]) * 9 * self.fine
                points = points[:1] + np.array([-across, across])
            a, b, t = support.points[:-1], support.points[1:], np.linspace(0.1, 0.9, 5)[:, None, None]
            weights = np.repeat(np.linalg.norm(b - a, axis=1)[None] + 1e-9, 5, 0).ravel()
            yield points, np.tile(onto, (len(points), 1)), (a + (b - a) * t).reshape(-1, 3) + away * beyond, weights
            return
        p = support.points
        n = len(p)
        along = unit(np.roll(p, -1, 0) - p)
        out = np.cross(along, away)
        if ((p - p.mean(0)) * out).sum() < 0:
            out = -out
        # There the held face turns towards us and what lies beyond its edge away, or the other way round.
        seen = ((out @ self.stage.axes[2]) > 1e-4) != self.stage.faces_us(away)
        if ahead:
            seen[:] = True  # the ground shows all around
        if (seen & ~support.busy).any():
            seen &= ~support.busy
        if not seen.any():
            return
        start = 0 if seen.all() else int(np.flatnonzero(~seen)[0])
        i = 0
        while i < n:
            j = (start + i) % n
            if not seen[j]:
                i += 1
                continue
            run = [j]  # corners part the line, curves do not
            while i + len(run) < n:
                k = (j + len(run)) % n
                if not seen[k] or along[k] @ along[run[-1]] < 0.8:
                    break
                run.append(k)
            i += len(run)
            points = self.at(p[run + [(run[-1] + 1) % n]])
            way = np.gradient(points[:, :2], axis=0)
            side = unit(np.stack([-way[:, 1], way[:, 0]], 1))
            if (side @ (self.on_page(out[run].mean(0)) if ahead else onto)).sum() < 0:
                side = -side
            ends = p[(np.array(run) + 1) % n]
            yield points, side, (p[run] + ends) / 2 + out[run] * beyond, np.linalg.norm(ends - p[run], axis=1)

    def _ground(self, points, out, rolls, tone):
        """A line beside the support, hatching beyond it, and rollers between when it may slide."""
        k = self.fine
        l = np.r_[0, np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))]
        if l[-1] < 5 * k:
            return 0.0
        gap = 1.3 + (5.6 if rolls else 0)
        line = points + np.c_[out, np.zeros(len(out))] * gap * k
        for a, b in zip(line[:-1], line[1:]):
            on = np.r_[unit((b - a)[:2]), 0] * k * 0.5
            self.stroke(a - on, b + on, GROUND, tone, 0.002)

        def spot(t):
            return (
                np.array([np.interp(t, l, points[:, i]) for i in range(3)]),
                unit(np.array([np.interp(t, l, out[:, i]) for i in range(2)])),
            )

        if rolls:
            count = max(2, _whole(l[-1] / k / 9))
            for i in range(count):
                p, way = spot(l[-1] * (i + 0.5) / count)
                self._ring(p[:2] + way * 3.4 * k, 2.1 * k, p[2], tone)
        count = max(2, _whole(l[-1] / k / 7.2))
        for i in range(count):
            t = l[-1] * (i + 0.7) / count
            p, way = spot(t)
            on = unit((spot(min(t + 1, l[-1]))[0] - spot(max(t - 1, 0))[0])[:2])
            foot = p + np.r_[way * gap * k, 0]
            self.stroke(foot, foot + np.r_[(way - on * 0.8) * 7 * k, 0], TICK, tone, 0.002)
        return float(l[-1])

    def _ring(self, centre, radius, depth, tone):
        found = self._window([centre], radius + self.fine)
        if found is None:
            return
        rows, columns, x, y = found
        away = np.hypot(x - centre[0], y - centre[1])
        depth = np.full(away.shape, depth + 0.004 * self.stage.reach)
        self._paint(rows, columns, away < radius, "paper", depth)
        self._paint(rows, columns, np.abs(away - radius) < 0.55 * self.fine, tone, depth)

    def _passage(self, region):
        """A region to leave empty: its edges, or the ends and the sides of a round one."""
        for a, b, *_ in region.edges:
            self.dashes(self.at([a, b]))
        for curve in region.curves:
            self.dashes(self.at(np.r_[curve, curve[:1]]))
        for line in region.sides(self.stage.axes[2]):
            self.dashes(self.at(line))
        if region.plain or region.curves:
            return
        curves, depth = self._border(region)
        known = np.argwhere(np.isfinite(depth))
        for curve in curves:
            points = _dense(curve)
            _, i = cKDTree(known).query(points[:, ::-1] / 2 - 0.5)  # the depth just inside
            self.dashes(np.c_[points, depth[tuple(known[i].T)]])

    def _load(self, load):
        k, g = self.fine, load.size
        # An arrow is in sight if its middle is. Its end may lie between the steps of a slope.
        arrows, tips = [], self.stage.tips(load)
        beside = (tips[0] + tips[1]) / 2 - load.points
        for a, b, ink in zip(*map(self.at, tips), self._tones(load.points + beside)):
            length = np.hypot(*(b - a)[:2])
            if length < 5 * k:
                continue  # it points straight at the viewer
            on, head = (b - a)[:2] / length, min(11 * g * k, 0.55 * length)
            arrows.append((a, np.r_[b[:2] - on * head * 0.9, b[2]], b[2], _tip(b[:2], on, head), ink))
        if len(arrows) > 1 and not self.alone:
            # The head of an arrow alone, where it comes out of the design, is a speck.
            seen = np.array([self._in_sight(a, b) for a, b, *_ in arrows])
            arrows = [arrow for arrow, share in zip(arrows, seen) if share >= min(0.5, seen.max())]
        for a, b, z, tip, _ in arrows:
            self.stroke(a, b, ARROW * g + 2.2, "paper", 0.008)
            self.polygon(tip(1.1 * k), z, "paper", 0.008)
        if load.line is not None:
            inks = self._tones((load.line[1:] + load.line[:-1]) / 2 + beside.mean(0))
            for a, b, ink in zip(self.at(load.line[:-1]), self.at(load.line[1:]), inks):
                self.stroke(a, b, 2.4, ink, 0.009)
        for a, b, z, tip, ink in arrows:
            self.stroke(a, b, ARROW * g, ink, 0.01)
            self.polygon(tip(0.0), z, ink, 0.01)

    def _turn(self, turn):
        """The curved arrow of a torque without its head, and a function that draws the head. What is
        hidden of it is grey, since no other arrow tells this load."""
        k, g, (*_, eye) = self.fine, turn.size, self.stage.axes
        shown, real, across = self.stage.arc(turn)
        p, leans, inks = self.at(shown), np.abs(shown - real).max() > 1e-9, ["pen"] * (len(real) - 1)
        if self.alone or leans:
            # It lies on one side of its plane or on the other. One that leans is not where the page
            # shows it. The space alone tells what hides it, also if there is a design.
            middles = (real[1:] + real[:-1]) / 2
            seen = [self.conditions.open(middles + aside * across, eye) for aside in (0.01, -0.01)]
            inks = np.where(np.any(seen, axis=0), "pen", "hidden").tolist()
        if leans:
            p[:, 2], rise = self.stage.reach, (0, 0)
        else:
            # The head is as large from every side. It is as deep as the plane of the arrow at its
            # place on the page, so that a face below does not cut into it.
            n = self.stage.axes @ across
            rise = [-1, 1] * n[:2] / n[2] / (self.stage.scale * k)
        depth = lambda x, y: p[-1, 2] + rise[0] * (x - p[-1, 0]) + rise[1] * (y - p[-1, 1])
        l = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        head = min(11 * g * k, 0.4 * l[-1])
        spot = lambda t: np.array([np.interp(t, l, p[:, i]) for i in range(3)])
        on, neck = unit((p[-1] - spot(l[-1] - head))[:2]), l[-1] - 0.9 * head
        line = np.r_[p[l < neck], [spot(neck)]]
        if not self.alone:
            self.chain(line, ARROW * g, "hidden", over=True)
        parts = [part for part in zip(line[:-1], line[1:], inks) if self.alone or part[2] == "pen"]
        for a, b, _ in parts:
            self.stroke(a, b, ARROW * g + 2.2, "paper", 0.008)
        for a, b, ink in parts:
            self.stroke(a, b, ARROW * g, ink, 0.01)
        tip = _tip(p[-1, :2], on, head)

        def draw():
            if not self.alone:
                self.polygon(tip(0.0), None, "hidden", 0)
            if self.alone or inks[-2] == "pen":
                self.polygon(tip(1.1 * k), depth, "paper", 0.008)
                self.polygon(tip(0.0), depth, inks[-2], 0.01)

        return draw

    def _in_sight(self, a, b):
        """The share of a stroke that nothing hides."""
        t = np.linspace(0, 1, 12)[:, None]
        x, y, z = (np.asarray(a) + (np.asarray(b) - a) * t).T
        w, h = self.shown
        i, j = np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)
        return float((z + 0.01 * self.stage.reach >= self.depth[i, j]).mean())

    def _held_axes(self, names, places):
        """The held translations as small axes beside a support, pointing away from it, at the first
        place that leaves all letters on the page."""
        k, page = self.fine, np.array(self.shown)

        def marks(place, away):
            for name in names:
                way = self.stage.axes[:2, "xyz".index(name)] * [1, -1] * 21
                way, length = way if way @ away >= 0 else -way, np.hypot(*way)
                if length >= 7:  # else it points at the viewer
                    yield name, place + way * k, place + way * (1 + 8.5 / length) * k

        def fits(spot):
            return all((np.abs(at - page / 2) < page / 2 - 7 * k).all() for _, _, at in marks(*spot))

        place, away = next(filter(fits, places), places[0])
        for name, end, at in marks(place, away):
            self.stroke(np.r_[place, 0], np.r_[end, 0], 1.1, "axes", over=True)
            self._letter(name, at)

    def _letter(self, text, at, size=15):
        found = self._window([at], size * self.fine)
        if found is None:
            return
        rows, columns, x, y = found
        cover, here = Image.new("L", (len(x), len(y))), (at[0] - columns.start, at[1] - rows.start)
        ImageDraw.Draw(cover).text(here, text, font=_font("axes", size * self.fine), fill=255, anchor="mm")
        cover = np.asarray(cover, np.float32)[..., None] / 255
        self.image[rows, columns] = self.image[rows, columns] * (1 - cover) + self.colour["axes"] * cover


def film(path, frames, given, scale, fps, night):
    """Save (picture, words) pairs as a GIF with the caption of the notebook below. The last one stays."""
    colour = DARK if night else LIGHT
    paper, pen = (tuple((colour[c] * 255).round().astype(int).tolist()) for c in ("paper", "pen"))
    mode = "RGB" if night else "L"
    font, line = _font("caption", 17 * scale), 37 * scale
    pages = []
    for picture, words in frames:
        w, h = picture.size
        sheet = Image.new(mode, (w, h + line), paper if night else paper[0])
        sheet.paste(picture, (0, 0))
        draw = ImageDraw.Draw(sheet)
        for text, x, anchor in ((given, scale, "ls"), (words, w - scale, "rs")):
            draw.text((x, h + 27 * scale), text, font=font, fill=pen if night else pen[0], anchor=anchor)
        pages.append(sheet.quantize(48, dither=Image.Dither.NONE))
    pause = round(100 / fps) * 10
    pages[0].save(
        path, save_all=True, append_images=pages[1:], duration=[pause] * (len(pages) - 1) + [max(pause, 2000)],
        loop=0, optimize=False,
    )


def _font(name, size):
    try:
        return ImageFont.truetype(str(FONTS / f"{name}.woff"), size)
    except OSError:  # a FreeType built without WOFF
        return ImageFont.load_default(size)


def _tip(end, on, size):
    """The corners of an arrow head on the page, or of one that is larger on all sides."""

    def corners(grow):
        foot = end - on * (size + 0.9 * grow)
        side = np.array([-on[1], on[0]]) * (0.4 * size + 1.25 * grow)
        return np.array([end + on * 1.4 * grow, foot + side, foot - side])

    return corners


def _disc(radius):
    r = int(np.ceil(radius))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return np.hypot(x, y) <= radius


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _dense(points, apart=2.0):
    """More points on a chain."""
    l = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    t = np.linspace(0, l[-1], max(2, int(l[-1] / apart)))
    return np.stack([np.interp(t, l, points[:, i]) for i in range(points.shape[1])], 1)
