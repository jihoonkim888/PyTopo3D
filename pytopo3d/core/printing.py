"""Let every layer rest on the one below it.

The filter of M. Langelaar, Topology optimization of 3D self-supporting structures for
additive manufacturing, Additive Manufacturing 12 (2016) 60-70. From the plate upwards
a cell becomes the smaller of its own density and the largest density among the five
cells that can carry it. Both choices are smooth, so the filter has a gradient.
"""

import numpy as np

SHARP = 40.0  # exponent of the smooth maximum
ROUND = 1e-4  # width of the smooth minimum
# Carriers of 0.5 let at most 0.5 stand on them, also after the rounding of the minimum. A
# cell that counts as solid therefore always has one below it that does.
EXPONENT = (np.log(5) + SHARP * np.log(0.5)) / np.log(0.5 / (1 + np.sqrt(ROUND)))
AXES = {"x": 1, "y": 0, "z": 2}  # storage axis of a direction in [y, x, z] arrays


def extent(available, axis):
    """Index of the layers from the first to the last that can have material along a storage axis."""
    there = np.flatnonzero(available.any(tuple({0, 1, 2} - {axis})))
    return (slice(None),) * axis + (slice(there[0], there[-1] + 1) if there.size else slice(None),)


def _carriers(layer):
    """The densities of the cell below and its four neighbours. Nothing carries beyond the edge."""
    five = np.zeros((5, *layer.shape))
    five[0] = layer
    five[1, 1:], five[2, :-1] = layer[:-1], layer[1:]
    five[3, :, 1:], five[4, :, :-1] = layer[:, :-1], layer[:, 1:]
    return five


def _largest(layer, stacked):
    """Smooth maximum of the carriers of every cell and its derivatives in them. A stacked cell
    has only the one straight below."""
    five = _carriers(layer)
    five[1:, stacked] = 0.0
    top = np.maximum(five.max(axis=0), 1e-30)
    u = (five / top) ** (SHARP - 1)
    total = (u * five / top).sum(axis=0)
    total = np.maximum(total, 1e-30)
    value = top ** (SHARP / EXPONENT) * total ** (1 / EXPONENT)
    return value, SHARP / EXPONENT * top ** (SHARP / EXPONENT - 1) * total ** (1 / EXPONENT - 1) * u


def smaller(a, b):
    """A smooth version of the smaller of two densities, and its derivatives in both."""
    gap = a - b
    root = np.sqrt(gap * gap + ROUND)
    value = np.clip(0.5 * (a + b - root + np.sqrt(ROUND)), 0.0, 1.0)
    inside = (value > 0) & (value < 1)
    return value, 0.5 * (1 - gap / root) * inside, 0.5 * (1 + gap / root) * inside


class PrintFilter:
    """Turn densities into what a printer can build along a direction such as "+z".

    void and solid mark cells that keep a density of 0 and 1, whatever lies below them. A
    column of kept cells stands on its lowest one alone. Otherwise the upper ones could rest on
    their neighbours, and the lower edge of a thick pad would be left in mid-air. The plate is
    below the first layer that can have material. The grid of a drawn part can begin or end
    with an empty one.
    """

    def __init__(self, up, void, solid, kept=None):
        self.axis, self.down = AXES[up[1]], up[0] == "-"
        self.void, self.solid = self._turn(void), self._turn(solid)
        self.first = int(np.argmin(self.void.all((0, 1))))
        kept = np.zeros_like(self.void) if kept is None else self._turn(kept)
        self.stacked = kept & np.pad(kept, ((0, 0), (0, 0), (1, 0)))[:, :, :-1]

    def _turn(self, a):
        """View with the layers last, from the plate upwards."""
        a = np.moveaxis(a, self.axis, 2)
        return a[:, :, ::-1] if self.down else a

    def _back(self, a):
        return np.moveaxis(a[:, :, ::-1] if self.down else a, 2, self.axis)

    def __call__(self, density):
        """Return the printed density and what the gradient needs."""
        given = self._turn(density)
        printed, tape = given.copy(), {}
        for k in range(self.first + 1, given.shape[2]):
            carried, slopes = _largest(printed[:, :, k - 1], self.stacked[:, :, k])
            layer, own, below = smaller(given[:, :, k], carried)
            fixed = self.void[:, :, k] | self.solid[:, :, k]
            layer = np.where(fixed, self.solid[:, :, k], layer)
            tape[k] = np.where(fixed, 0.0, own), np.where(fixed, 0.0, below) * slopes
            printed[:, :, k] = layer
        return self._back(printed), tape

    def pull_back(self, gradient, tape):
        """Turn a gradient in the printed density into one in the given density."""
        flow = self._turn(gradient).copy()
        result = np.empty_like(flow)
        for k in range(flow.shape[2] - 1, self.first, -1):
            own, carried = tape[k]
            result[:, :, k] = flow[:, :, k] * own
            share = flow[:, :, k] * carried
            below = flow[:, :, k - 1]
            below += share[0]
            below[:-1] += share[1, 1:]
            below[1:] += share[2, :-1]
            below[:, :-1] += share[3, :, 1:]
            below[:, 1:] += share[4, :, :-1]
        result[:, :, :self.first + 1] = flow[:, :, :self.first + 1]
        return self._back(result)


def unsupported(cells, up="+z", void=None):
    """Cells of a design that would be printed in mid-air, with nothing to rest on.

    The first layer rests on the plate, or with void the first one that can have material.
    """
    cells = np.asarray(cells, bool)
    helper = PrintFilter(up, np.zeros_like(cells) if void is None else void, cells)
    layers = helper._turn(cells)
    loose = np.zeros_like(layers)
    for k in range(helper.first + 1, layers.shape[2]):
        loose[:, :, k] = layers[:, :, k] & ~_carriers(layers[:, :, k - 1]).any(axis=0)
    return helper._back(loose)


def support_cells(cells, up="+z"):
    """Empty cells below those that would be printed in mid-air, down to the next material."""
    cells = np.asarray(cells, bool)
    helper = PrintFilter(up, cells, cells)
    layers, loose = helper._turn(cells), helper._turn(unsupported(cells, up))
    fill, needed = np.zeros_like(layers), np.zeros(layers.shape[:2], bool)
    for k in range(layers.shape[2] - 1, -1, -1):
        fill[:, :, k] = needed & ~layers[:, :, k]
        needed = (needed & ~layers[:, :, k]) | loose[:, :, k]
    return helper._back(fill)
