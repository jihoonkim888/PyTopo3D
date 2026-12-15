"""The density filter must weight exactly the elements within ``rmin`` of each element.

Grids with ``nely == nelz`` (the golden-master case among them) cannot tell a y-fastest
element numbering from a z-fastest one, so most grids here have ``nely != nelz``.
"""

import numpy as np
import pytest

from pytopo3d.utils.filter import build_filter

# build_filter uses sqrt(DIST_EPSILON) = 1e-6, not 0, as an element's distance to itself.
ATOL = 1e-5


def _direct_filter(nelx, nely, nelz, rmin):
    """H from the definition: max(0, rmin - distance) over every pair of elements."""
    # Element (j, i, k) of an (nely, nelx, nelz) array, numbered like `x.ravel(order="F")`.
    j, i, k = np.unravel_index(
        np.arange(nelx * nely * nelz), (nely, nelx, nelz), order="F"
    )
    centers = np.column_stack((i, j, k)).astype(float)
    distance = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    return np.maximum(0.0, rmin - distance)


@pytest.mark.parametrize(
    "grid", [(6, 5, 3), (6, 3, 5), (3, 6, 5), (5, 4, 4), (4, 4, 5), (7, 4, 1)]
)
@pytest.mark.parametrize("rmin", [1.5, 2.5])
def test_filter_matches_direct_distances(grid, rmin):
    H, Hs = build_filter(*grid, rmin)
    expected = _direct_filter(*grid, rmin)
    np.testing.assert_allclose(H.toarray(), expected, rtol=0, atol=ATOL)
    np.testing.assert_allclose(Hs, expected.sum(axis=1), rtol=0, atol=ATOL)
