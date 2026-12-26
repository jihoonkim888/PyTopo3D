"""From design variables to physical densities, and gradients back.

The steps are the filter, equal values for mirrored or extruded cells, the projection
towards solid and void, the prescribed cells and, for printing, the layers.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .physical import project
from .printing import AXES, PrintFilter, extent, smaller


def sharpen(field, beta, cut):
    """Push densities above cut to one and those below it to zero, with the derivative."""
    if not beta or cut == 0.5:
        return project(field, beta, np)
    low, high = np.tanh(beta * cut), np.tanh(beta * (1 - cut))
    t = np.tanh(beta * (field - cut))
    return np.clip((low + t) / (low + high), 0.0, 1.0), beta * (1 - t * t) / (low + high)


def weights_with_void_outside(cone, radius, void, solid, held, skip=()):
    """Sums of the filter weights that count what lies outside the design space as empty.

    A filter that only averages over the grid treats its faces like mirrors, and a wall along
    a face comes out half as thick as elsewhere (A. Clausen, E. Andreassen, Struct. Multidisc.
    Optim. 56 (2017) 1147-1155). Where a load or a support acts on a face, the part goes on
    into its neighbour, so the outside does not count there. The same holds along the axes to
    skip. cone makes a filter for a shape and a radius, and held marks nodes.
    """
    pads = [(0, 0) if axis in skip else (int(np.ceil(radius)),) * 2 for axis in range(3)]
    touched = np.zeros(void.shape, bool)
    for corner in np.ndindex(2, 2, 2):
        touched |= held[tuple(slice(i, i + n) for i, n in zip(corner, void.shape))]
    empty = np.pad(void, pads, constant_values=True)
    near = distance_transform_edt(empty, return_distances=False, return_indices=True)
    behind = empty & np.pad(touched, pads)[tuple(near)]
    counted = (~behind & ~np.pad(solid, pads)).astype(float)
    sums = (cone(counted.shape, radius) @ counted.ravel(order="F")).reshape(counted.shape, order="F")
    inner = sums[tuple(slice(a, a + n) for (a, _), n in zip(pads, void.shape))]
    return np.where(solid | (inner <= 0), 1.0, inner).ravel(order="F")


CARRIED = 0.6  # density that a reserved cell needs from below, a little above that of a solid cell


class Shaping:
    """H and Hs are the filter and its weights. void and solid mark prescribed cells."""

    def __init__(self, H, Hs, void, solid, *, mirrored="", extruded="", upward=None):
        self.H, self.Hs = H, Hs
        self.void, self.solid = void, solid
        self.free = ~(void | solid)
        # The grid of a drawn part can end with an empty layer. Its middle is that of the part.
        self.mirrored = [(AXES[a], extent(~void, AXES[a])) for a in mirrored]
        self.extruded = (AXES[extruded], extent(~void, AXES[extruded])) if extruded else None
        self.layers = None
        if upward:
            # Reserved cells need something to rest on as well, so that the design comes to
            # carry them. Only those that even the full part cannot carry are left alone.
            nothing = np.zeros_like(solid)
            full, _ = PrintFilter(upward, void, nothing)((~void).astype(float))
            self.layers = PrintFilter(upward, void, solid & (full < 0.5), kept=solid)

    def finish(self, rho):
        """Prescribed cells at exactly 0 and 1. The layers can leave a carried cell just below 1."""
        return np.where(self.free, rho, self.solid.astype(float))

    def _share(self, field):
        """Average over the cells that have to be alike. This step is its own adjoint."""
        if self.mirrored or self.extruded:
            field = np.array(field)
        for axis, part in self.mirrored:
            field[part] = 0.5 * (field[part] + np.flip(field[part], axis))
        if self.extruded:
            axis, part = self.extruded
            field[part] = field[part].mean(axis=axis, keepdims=True)
        return field

    def __call__(self, x, beta, cut=0.5):
        """Return densities for the variables x and what pull_back needs.

        A cut above 0.5 gives a thinned copy of the design. It rests on the design itself,
        for a copy that also rested on itself would come out far too thin.
        """
        field = (self.H @ x.ravel(order="F") / self.Hs).reshape(x.shape, order="F")
        field = np.clip(self._share(field), 0.0, 1.0)
        rho, slope = self._sharpen(field, beta, cut)
        rho = self.finish(rho)
        if not self.layers:
            return rho, lambda g: g * slope
        whole, steep = (rho, slope) if cut == 0.5 else self._sharpen(field, beta, 0.5)
        printed, tape = self.layers(self.finish(whole))
        # A reserved cell that hardly anything carries gives way under its load. So the
        # design comes to carry it.
        held, rise = self._sharpen(printed, beta, CARRIED)
        printed, rise = np.where(self.solid, held, printed), np.where(self.solid, rise, 1.0)
        back = lambda g: self.layers.pull_back(g * rise, tape) * steep
        if cut == 0.5:
            return printed, back
        rho, own, other = smaller(rho, printed)
        return rho, lambda g: g * own * slope + back(g * other)

    @staticmethod
    def _sharpen(field, beta, cut):
        rho, slope = sharpen(field, beta, cut)
        return rho, 1.0 if slope is None else slope

    def pull_back(self, gradient, tape):
        """Turn a gradient in the densities into one in the variables."""
        gradient = self._share(np.where(self.free, tape(gradient), 0.0))
        gradient = self.H.T @ (gradient.ravel(order="F") / self.Hs)
        return np.where(self.free, gradient.reshape(self.free.shape, order="F"), 0.0)
