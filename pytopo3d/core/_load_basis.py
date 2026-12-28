"""Linear combinations of loads on one and the same elasticity operator."""

import numpy as np
from scipy.linalg import qr, solve_triangular


def independent(loads):
    """Return a small basis of actual cases and weights, or use ordinary solves.

    Normalize each column separately. Keep the reduction conservative for
    near dependencies, rank ambiguity, extreme scales and large dense loads.
    This only proposes solutions. Every combination needs a fresh residual.
    """
    n = len(loads)
    if not 2 <= n <= 256:
        return None
    used = np.zeros_like(loads[0], dtype=bool)
    for load in loads:
        used |= load != 0
    if used.sum() * n > 2_000_000:
        return None
    a = np.column_stack([load[used] for load in loads])
    scale = np.max(np.abs(a), axis=0, initial=0)
    if not (np.all(scale > 0) and np.isfinite(scale).all()):
        return None
    a /= scale
    try:
        # Pivot columns of the original forces, so that the selected
        # right-hand sides retain their named starts and boundary data.
        _, r, piv = qr(a, mode="economic", pivoting=True)
        diag = np.abs(r.diagonal()) / abs(r[0, 0])
        rank = int(np.count_nonzero(diag > 1e-14))
        if rank == n or rank > 8 or diag[rank - 1] < 1e-6:
            return None
        w = solve_triangular(r[:rank, :rank], r[:rank, rank:])
    except np.linalg.LinAlgError:
        return None
    if np.abs(a[:, piv[:rank]] @ w - a[:, piv[rank:]]).max() > 2e-14:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        w *= scale[piv[rank:]] / scale[piv[:rank], None]
    if not np.isfinite(w).all():
        return None
    return tuple(map(int, piv[:rank])), dict(zip(map(int, piv[rank:]), w.T))


def check(load, u, applied, tolerance, diagonal=None):
    """Compare equilibrium and residual work in physical units, in FP64."""
    peak = np.max(np.abs(load))
    if not 0 < peak < np.inf:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        f = load.ravel() / peak
        r = (load.ravel() - applied.ravel()) / peak
        x = u.ravel() / np.max(np.abs(u))
        residual = np.sqrt(np.einsum("i,i", r, r) / np.einsum("i,i", f, f))
        work = np.einsum("i,i", x, f)
        error = abs(np.einsum("i,i", x, r))
        if not (residual <= tolerance and work > 0 and error <= tolerance * work):
            return None
        if diagonal is not None:
            # Keep the CPU solver's second test for weak material as well.
            if not np.sum(r * r / diagonal) <= tolerance**2 * np.sum(f * f / diagonal):
                return None
    return float(residual)
