"""
Optimality Criteria (OC) update scheme for 3D topology optimization.

This module contains the function for updating design variables
using the optimality criteria method.
"""

from typing import Tuple, Union

import numpy as np
import scipy.sparse as sp


# Check if CuPy is available for GPU acceleration
try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


def optimality_criteria_update(
    x: Union[np.ndarray, "cp.ndarray"],
    dc: Union[np.ndarray, "cp.ndarray"],
    dv: Union[np.ndarray, "cp.ndarray"],
    volfrac: float,
    H: Union[sp.csr_matrix, "cusp.csr_matrix"],
    Hs: Union[np.ndarray, "cp.ndarray"],
    nele: int,
    obstacle_mask: Union[np.ndarray, "cp.ndarray"],
    design_nele: int,
    use_gpu: bool = False,
    *,
    physical_volume=None,
    damping: float = 0.5,
) -> Tuple[Union[np.ndarray, "cp.ndarray"], float]:
    """
    Performs the optimality criteria (OC) update with bisection on the Lagrange
    multiplier. The volume constraint is enforced only on the design domain
    (excluding obstacle elements).

    Parameters
    ----------
    x : ndarray or cupy.ndarray
        Current design variables.
    dc : ndarray or cupy.ndarray
        Sensitivity of compliance.
    dv : ndarray or cupy.ndarray
        Exact derivative of total physical volume, zero on obstacles.
        H, Hs and nele remain in the signature for compatibility.
    volfrac : float
        Target volume fraction.
    H : scipy.sparse.csr_matrix or cupyx.scipy.sparse.csr_matrix
        Filter matrix.
    Hs : ndarray or cupy.ndarray
        Filter normalization factors.
    nele : int
        Total number of elements.
    obstacle_mask : ndarray or cupy.ndarray of bool
        Mask indicating obstacle elements.
    design_nele : int
        Number of elements in design domain (not obstacles).
    use_gpu : bool, optional
        Whether to use GPU acceleration if available. Default is False.

    physical_volume : callable, optional
        Total physical volume of a candidate, including any passive material.
    damping : float
        Exponent on the normalized gain. The legacy update uses 0.5.

    Returns
    -------
    tuple
        (updated design variables, maximum change)
    """
    gpu = HAS_CUPY and (
        use_gpu
        or isinstance(H, cusp.csr_matrix)
        or any(isinstance(a, cp.ndarray) for a in (x, dc, dv, Hs, obstacle_mask))
    )
    xp = cp if gpu else np
    return_host = gpu and not use_gpu and not isinstance(x, cp.ndarray)
    if gpu:
        x, dc, dv, obstacle_mask = map(cp.asarray, (x, dc, dv, obstacle_mask))
    active = ~obstacle_mask
    # Only the original homogeneous linear map admits V(x) = dv.T x.
    def volume(trial):
        if physical_volume is not None:
            return float(physical_volume(trial))
        return float((trial * dv).sum())

    gain = xp.where(active, -dc, 0.0) / xp.where(active, dv, 1.0)
    scale = float(gain.max())
    if not np.isfinite(scale) or scale <= 0 or not bool(xp.isfinite(gain).all()):
        raise RuntimeError("OC needs finite gradients and a positive descent direction")
    gain = xp.maximum(0.0, gain / scale)
    lower = xp.maximum(0.0, x - 0.2)
    upper = xp.minimum(1.0, x + 0.2)
    upper[obstacle_mask] = 0.0
    target = volfrac * design_nele

    def candidate(multiplier):
        if damping != 0.5:
            return xp.clip(x * gain**damping / multiplier**damping, lower, upper)
        # Split the square roots only when the quotient could overflow.
        if multiplier < np.finfo(float).tiny:
            return xp.clip(x * xp.sqrt(gain) / np.sqrt(multiplier), lower, upper)
        return xp.clip(x * xp.sqrt(gain / multiplier), lower, upper)

    # At unit normalized multiplier no variable can increase. The other
    # endpoint is the largest possible move (possibly a slack constraint).
    # A multiplicative update cannot revive an exactly zero variable.
    best = xp.where((x > 0) & (gain > 0), upper, lower)
    if volume(best) > target:
        left, right = 0.0, 1.0
        best = candidate(right)
        # A low-level caller may start above the target. Expand the
        # feasible endpoint if the move bounds still permit recovery.
        if volume(best) > target:
            if volume(lower) > target:
                raise ValueError("OC move limits cannot satisfy the volume bound")
            while volume(best) > target:
                left, right = right, 2 * right
                if not np.isfinite(right):
                    raise RuntimeError("OC multiplier exceeds the floating-point range")
                best = candidate(right)

        # Tiny positive gains can need more than 128 halvings just to
        # bracket the root. Stop at tolerance or adjacent floats.
        while right - left > 1e-6 * right:
            mid = left + (right - left) / 2
            if mid == left or mid == right:
                break
            trial = candidate(mid)
            if volume(trial) > target:
                left = mid
            else:
                right, best = mid, trial
    change = float(xp.max(xp.abs(best - x)))
    return (cp.asnumpy(best) if return_host else best), change
