"""
Optimality Criteria (OC) update scheme for 3D topology optimization.

This module contains the function for updating design variables
using the optimality criteria method.
"""

import math
from typing import Tuple, Union

import numpy as np
import scipy.sparse as sp

from pytopo3d.utils.optional import HAS_CUPY, cp, cuda_input, cusp


_RELATIVE_TOLERANCE = 1e-6
_FIRST = math.ceil(1 / _RELATIVE_TOLERANCE)
_LAST = 2 * (_FIRST - 1)


def _spacing(multiplier):
    """Largest dyadic step allowed at this multiplier by the OC tolerance."""
    return math.ldexp(1.0, math.frexp(multiplier / _FIRST)[1] - 1)


class MultiplierSearch:
    """A multiplier hint local to one optimization. Never cache a design or a volume."""

    def __init__(self):
        self.previous = None

    def find(self, candidate, volume, target):
        """Propose a bracket on the original bisection grid, or return None.

        Halving [0, 1] gives a dyadic interval of width h. The first accepted
        right endpoint i*h satisfies i >= 10**6 and ceil(i/2) < 10**6.
        Snapping proposals to these possible endpoints lets us certify the
        same feasible endpoint without repeating every previous halving.
        """
        if self.previous is None:
            return None
        low, high = 0.0, 1.0
        proposal, previous = self.previous, None
        best = None
        for _ in range(10):
            if not np.finfo(float).tiny * _FIRST < proposal <= 1:
                return None
            spacing = _spacing(proposal)
            point = min(_LAST, round(proposal / spacing)) * spacing
            if point <= low:
                # The successor of the last point of a band uses twice the spacing.
                point = low + (2 * spacing if low == _LAST * spacing else spacing)
            elif point >= high:
                point = high - spacing
            if not low < point < high:
                return None
            trial = candidate(point)
            excess = volume(trial) - target
            if excess > 0:
                low = point
            else:
                high, best = point, trial
            if best is not None and high - low <= _RELATIVE_TOLERANCE * high:
                # Reject any proposal that crossed a spacing boundary off grid.
                width = _spacing(high)
                if high - low == width and high % width == 0 and high / width <= _LAST:
                    self.previous = high
                    return best
                return None
            # Extrapolate in log space. Clipping in the OC move can make the
            # slope vanish. In that case retain the original bisection.
            slope = -0.5 * target
            if previous is not None:
                last, value = previous
                slope = (excess - value) / math.log(point / last)
            if not slope < 0:
                return None
            previous = point, excess
            proposal = point * math.exp(max(-2.0, min(2.0, -excess / slope)))
            if not low <= proposal <= high:
                proposal = (low + high) / 2
        return None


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
    search=None,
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
    search : MultiplierSearch, optional
        Hint from the previous update for a monotone physical volume map.
        Without a hint, use the full bisection.

    Returns
    -------
    tuple
        (updated design variables, maximum change)
    """
    gpu = HAS_CUPY and (use_gpu or cuda_input(x, dc, dv, H, Hs, obstacle_mask))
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
    best = _choose_step(candidate, volume, target, lower, best, search)
    change = float(xp.max(xp.abs(best - x)))
    return (cp.asnumpy(best) if return_host else best), change


def _choose_step(candidate, volume, target, lower, best, search):
    """Find the same feasible endpoint for arrays and fused CUDA trial steps."""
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
        found = search.find(candidate, volume, target) if search is not None and not left else None
        while found is None and right - left > _RELATIVE_TOLERANCE * right:
            mid = left + (right - left) / 2
            if mid == left or mid == right:
                break
            trial = candidate(mid)
            if volume(trial) > target:
                left = mid
            else:
                right, best = mid, trial
        if found is not None:
            best = found
        elif search is not None:
            search.previous = right
    return best
