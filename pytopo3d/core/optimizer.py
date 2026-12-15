"""3D SIMP optimization with a shared CPU/GPU physics and OC loop."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from pytopo3d.utils.release_notice import warn_040_once
import scipy.sparse as sp


from pytopo3d.core.evaluator import ComplianceEvaluator
from pytopo3d.utils.assembly import build_edof, build_force_vector, build_supports, incident_nodes
from pytopo3d.utils.filter import HAS_CUPY, apply_filter, build_filter
from pytopo3d.utils.logger import get_logger
from pytopo3d.utils.oc_update import optimality_criteria_update
from pytopo3d.utils.solver import get_solver
from pytopo3d.utils.stiffness import lk_H8

logger = get_logger(__name__)

if HAS_CUPY:
    import cupy as cp
    import cupyx.scipy.sparse as cusp


# ──────────────────────────────────────────────────────────────────────────
def _make_scatter_map(i_full, j_full, ndof):
    """Memory– and speed-optimised scatter map builder."""
    linear = i_full.astype(np.int64) * ndof + j_full  # 1-D key
    uniq_lin, dup2uniq = np.unique(linear, return_inverse=True)
    i_uniq = uniq_lin // ndof
    j_uniq = uniq_lin % ndof
    return i_uniq, j_uniq, dup2uniq


# ──────────────────────────────────────────────────────────────────────────
class OptimizationError(RuntimeError):
    """Numerical failure with the last valid saved snapshots, if requested."""

    def __init__(self, cause, step, history):
        super().__init__(f"Optimization failed at state {step}: {cause}")
        self.history = dict(history, stop_reason="failed", iterations=step)


def top3d(
    nelx: int,
    nely: int,
    nelz: int,
    volfrac: float,
    penal: float,
    rmin: float,
    disp_thres: float,
    obstacle_mask: Optional[np.ndarray] = None,
    force_field: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
    tolx: float = 0.01,
    maxloop: int = 2000,
    save_history: bool = False,
    history_frequency: int = 10,
    use_gpu: bool = False,
    *,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Solve a single load case, returning physical density indexed [y, x, z].

    disp_thres is retained for display compatibility and does not affect the solve.
    With return_info or save_history, also return a dict with stop_reason,
    iterations, change, solver, volume_fraction and compliance. Only
    save_history retains density snapshots. See docs/verification/scope.md.
    """
    for name, value in dict(
        nelx=nelx, nely=nely, nelz=nelz, maxloop=maxloop, history_frequency=history_frequency
    ).items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in dict(
        volfrac=volfrac, penal=penal, rmin=rmin, tolx=tolx, disp_thres=disp_thres
    ).items():
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if not 0 < volfrac <= 1 or penal < 1 or rmin <= 0:
        raise ValueError("Require 0 < volfrac <= 1, penal >= 1 and rmin > 0")
    if tolx < 0 or not 0 <= disp_thres <= 1:
        raise ValueError("Require tolx >= 0 and 0 <= disp_thres <= 1")

    shape = (nely, nelx, nelz)
    for name, mask in (("obstacle_mask", obstacle_mask), ("support_mask", support_mask)):
        if mask is not None and (
            not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != shape
        ):
            raise ValueError(f"{name} must be a boolean array of shape {shape}")
    if obstacle_mask is None:
        obstacle_mask = np.zeros(shape, dtype=bool)
    design_nele = int(np.count_nonzero(~obstacle_mask))
    if not design_nele:
        raise ValueError("No designable elements remain")
    if force_field is not None:
        force_field = np.asarray(force_field)
        if force_field.dtype.kind not in "fiu" or not np.isfinite(force_field).all():
            raise ValueError("force_field must contain finite real forces")

    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    F = build_force_vector(nelx, nely, nelz, ndof, force_field)
    free, fixed = build_supports(nelx, nely, nelz, ndof, support_mask)
    if not free.size or not np.any(F[free]):
        raise ValueError("At least one free degree of freedom must have a nonzero load")

    if obstacle_mask.any():
        if force_field is not None and np.any(force_field[obstacle_mask]):
            raise ValueError("force_field applies loads to excluded cells")
        available = incident_nodes(~obstacle_mask).ravel(order="F")
        if not available[fixed // 3].any():
            raise ValueError("No fixed node touches the designable region")
        if not available[np.flatnonzero(F) // 3].all():
            raise ValueError("Every loaded node must touch the designable region")

    peak = np.max(np.abs(F[free]))
    limits = np.finfo(float)
    if peak < np.sqrt(limits.tiny) or peak > np.sqrt(limits.max):
        raise ValueError("Squared force is outside normal float64 range, rescale the load")

    warn_040_once()
    gpu = HAS_CUPY and use_gpu
    if use_gpu and not gpu:
        logger.warning("GPU requested but CuPy is unavailable, falling back to CPU")
    solver, solver_name = get_solver(gpu)
    xp = cp if gpu else np
    logger.info("Linear solver: %s", solver_name)
    H, Hs = build_filter(nelx, nely, nelz, rmin)
    edof, rows, cols = build_edof(nelx, nely, nelz)
    i, j, scatter = _make_scatter_map(rows - 1, cols - 1, ndof)
    del rows, cols
    K = sp.csr_matrix((np.zeros(i.size), (i, j)), shape=(ndof, ndof))
    del i, j
    if gpu:
        K, H = cusp.csr_matrix(K), cusp.csr_matrix(H)
    Hs = xp.asarray(Hs)
    mask = xp.asarray(obstacle_mask)
    ev = ComplianceEvaluator(
        KE=xp.asarray(lk_H8(0.3)),
        dup2uniq=xp.asarray(scatter),
        K=K,
        freedofs0=xp.asarray(free),
        F=xp.asarray(F),
        ndof=ndof,
        solver_func=solver,
        edofMat=xp.asarray(edof),
        shape=shape,
        H=H,
        Hs=Hs,
        obstacle_mask=mask,
        xp=xp,
    )
    del scatter, edof
    x = xp.full(shape, float(volfrac))
    x[mask] = 0.0
    history = {}
    if save_history:
        history.update(density_history=[], iteration_history=[], compliance_history=[])

    def physical(design):
        rho = apply_filter(H, design, Hs, shape, use_gpu=gpu)
        rho[mask] = 0.0
        return rho

    rho = physical(x)
    change = float("inf")
    try:
        for step in range(maxloop + 1):
            done = change <= tolx or step == maxloop
            if done and not (save_history or return_info):
                break
            c, dc, dv = ev.evaluate(rho, penal)
            volume = float(rho.sum()) / design_nele
            logger.info("State %d: Obj=%.8g, Vol=%.6f", step, c, volume)
            if save_history and (done or step % history_frequency == 0):
                history["density_history"].append(cp.asnumpy(rho) if gpu else rho.copy())
                history["iteration_history"].append(step)
                history["compliance_history"].append(c)
            if done:
                break
            x, change = optimality_criteria_update(
                x,
                dc,
                dv,
                volfrac,
                H,
                Hs,
                x.size,
                mask,
                design_nele,
                use_gpu=gpu,
            )
            rho = physical(x)

    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        raise OptimizationError(exc, step, history) from exc

    reason = "converged" if change <= tolx else "maxloop"
    logger.info("Stopped at update %d (%s), change=%.6g", step, reason, change)
    result = cp.asnumpy(rho) if gpu else rho
    if save_history or return_info:
        history.update(
            stop_reason=reason,
            iterations=step,
            change=change,
            solver=solver_name,
            volume_fraction=volume,
            compliance=c,
        )
        return result, history
    return result
