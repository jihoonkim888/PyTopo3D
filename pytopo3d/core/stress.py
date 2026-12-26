"""Von Mises stress of a design made of full cells.

Every cell has a stress at each of its corners. A node takes the mean over the solid
cells that meet there, which is much closer to the surface value than the middle of a
cell. See docs/verification/strength.md for the error next to holes and in beams.
"""

import numpy as np
from scipy.ndimage import binary_dilation

CLEAR = 2  # nodes around supports and loads that the largest stress leaves out


def nodal_stress(u, cells, young_modulus, poisson_ratio, pitch):
    """Von Mises stress at the nodes [y, x, z] from displacements [y, x, z, component]. Zero without material."""
    nu = poisson_ratio
    lam = young_modulus * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young_modulus / (2 * (1 + nu))
    # At a corner the element changes along each axis as along the edge that leaves it.
    along = [np.diff(u, axis=a) / pitch for a in (1, 0, 2)]  # by x, y and z
    total = np.zeros((6, *u.shape[:3]))
    meet = np.zeros(u.shape[:3])
    for corner in np.ndindex(2, 2, 2):  # y, x, z
        ends = [slice(i, None if i else -1) for i in corner]
        dx = along[0][ends[0], :, ends[2]]
        dy = along[1][:, ends[1], ends[2]]
        dz = along[2][ends[0], ends[1], :]
        spread = lam * (dx[..., 0] + dy[..., 1] + dz[..., 2])
        parts = (
            spread + 2 * mu * dx[..., 0], spread + 2 * mu * dy[..., 1], spread + 2 * mu * dz[..., 2],
            mu * (dx[..., 1] + dy[..., 0]), mu * (dy[..., 2] + dz[..., 1]), mu * (dz[..., 0] + dx[..., 2]),
        )
        for sum_, part in zip(total, parts):
            sum_[tuple(ends)] += part * cells
        meet[tuple(ends)] += cells
    x, y, z, xy, yz, zx = total / np.maximum(meet, 1)
    square = 0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) + 3 * (xy**2 + yz**2 + zx**2)
    return np.sqrt(square)


def largest_stress(stress, near):
    """The largest value away from the marked nodes and its node. None if nothing is left."""
    ball = np.ones((2 * CLEAR + 1,) * 3, bool)
    rest = np.where(binary_dilation(near, ball), 0.0, stress)
    if not rest.any():
        return None
    at = np.unravel_index(rest.argmax(), rest.shape)
    return float(rest[at]), at
