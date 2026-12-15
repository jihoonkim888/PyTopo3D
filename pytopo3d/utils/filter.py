"""
Filter utilities for 3D topology optimization.

This module contains functions for building spatial density filters.
"""

import warnings
from typing import Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree  # Import cKDTree

# Check if CuPy is available for GPU acceleration
try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


# Remove this transitional notice in the release after 0.3.1.
_FILTER_WARNED = False


def _warn_filter_change_once():
    global _FILTER_WARNED
    if not _FILTER_WARNED:
        warnings.warn(
            "PyTopo3D 0.3.1 corrected the density filter for unequal Y and Z counts. "
            "Results may differ from 0.1.0–0.3.0. Recheck earlier designs. "
            "See CHANGELOG.md (#35).",
            UserWarning,
            stacklevel=3,
        )
        _FILTER_WARNED = True


def build_filter(nelx: int, nely: int, nelz: int, rmin: float) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Build the symmetric linear density filter from Euclidean distances.

    Parameters
    ----------
    nelx, nely, nelz : int
        Number of elements in x, y, z directions.
    rmin : float
        Filter radius.

    Returns
    -------
    tuple
        (H, Hs) - filter matrix (CSR format) and row sums for normalization.
    """
    if not np.isfinite(rmin) or rmin <= 0:
        raise ValueError("rmin must be finite and positive")
    if nely != nelz and rmin > 1.0:
        _warn_filter_change_once()

    # Rows use the same y-fastest order as x.ravel(order="F").
    centers = np.indices((nelz, nelx, nely)).reshape(3, -1).T
    tree = cKDTree(centers)
    H = tree.sparse_distance_matrix(tree, rmin, output_type="coo_matrix")
    # Keep zero distances until after weighting, including the exact diagonal.
    H.data = rmin - H.data
    H.eliminate_zeros()
    H = H.tocsr()
    return H, np.asarray(H.sum(axis=1)).ravel()


def apply_filter(
    H: Union[sp.csr_matrix, "cusp.csr_matrix"],
    x: Union[np.ndarray, "cp.ndarray"],
    Hs: Union[np.ndarray, "cp.ndarray"],
    shape: Tuple[int, int, int],
    use_gpu: bool = False,
) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Apply density filter to an array (either on CPU or GPU).

    Parameters
    ----------
    H : scipy.sparse.csr_matrix or cupyx.scipy.sparse.csr_matrix
        Filter matrix
    x : ndarray or cupy.ndarray
        Density array to filter (3D array)
    Hs : ndarray or cupy.ndarray
        Row sums for normalization
    shape : tuple(int, int, int)
        Shape of the 3D array (nely, nelx, nelz)
    use_gpu : bool
        Whether to use GPU acceleration if available

    Returns
    -------
    ndarray or cupy.ndarray
        Filtered density array with the same shape as input, returns same type as input
    """
    gpu = HAS_CUPY and (
        use_gpu
        or isinstance(x, cp.ndarray)
        or isinstance(H, cusp.csr_matrix)
        or isinstance(Hs, cp.ndarray)
    )
    if gpu:
        matrix = H if isinstance(H, cusp.csr_matrix) else cusp.csr_matrix(H)
        result = (matrix @ cp.asarray(x).ravel(order="F")) / cp.asarray(Hs)
        if not use_gpu and not isinstance(x, cp.ndarray):
            result = cp.asnumpy(result)
    else:
        result = (H @ x.ravel(order="F")) / Hs
    return result.reshape(shape, order="F")
