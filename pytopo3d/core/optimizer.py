"""3D SIMP optimization with a shared CPU/GPU physics and OC loop."""

from __future__ import annotations

import hashlib
import sys
import warnings
from collections import deque
from numbers import Integral, Real
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp

from pytopo3d.core._timing import current, measure
from pytopo3d.core.connectivity import _connectivity, _interfaces, restrains_rigid_motion
from pytopo3d.core.evaluator import ComplianceEvaluator
from pytopo3d.core.physical import DensityMap, _physical_density, initial_value, stages
from pytopo3d.core.preservation import resolve_solid_mask
from pytopo3d.utils.assembly import build_edof, build_force_vector, build_supports, incident_nodes
from pytopo3d.utils.filter import build_filter
from pytopo3d.utils.optional import HAS_CUPY, cp, cusp
from pytopo3d.utils.release_notice import warn_once
from pytopo3d.utils.logger import get_logger
from pytopo3d.utils.oc_update import MultiplierSearch, optimality_criteria_update
from pytopo3d.utils.solver import get_solver
from pytopo3d.utils.stiffness import lk_H8

logger = get_logger(__name__)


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


def _boundary(
    nelx, nely, nelz, obstacle_mask, force_field, support_mask, solid_mask,
    *, nodal_forces=None, fixed_dofs=None,
):
    shape = (nely, nelx, nelz)
    for name, mask in (
        ("obstacle_mask", obstacle_mask),
        ("support_mask", support_mask),
        ("solid_mask", solid_mask),
    ):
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
    nodal_shape = (nely + 1, nelx + 1, nelz + 1, 3)
    # Nodes run y first, then x, then z. DOFs at each node are contiguous x,y,z.
    if nodal_forces is None:
        F = build_force_vector(nelx, nely, nelz, ndof, force_field)
    else:
        if force_field is not None:
            raise ValueError("Use either nodal_forces or force_field")
        forces = np.asarray(nodal_forces)
        if forces.shape != nodal_shape or forces.dtype.kind not in "fiu":
            raise ValueError(f"nodal_forces must be a real array of shape {nodal_shape}")
        F = forces.transpose(2, 1, 0, 3).astype(float, order="C").ravel()
        if not np.isfinite(F).all():
            raise ValueError("nodal_forces must contain finite forces")
    if fixed_dofs is None:
        free, fixed = build_supports(nelx, nely, nelz, ndof, support_mask)
    else:
        if support_mask is not None:
            raise ValueError("Use either fixed_dofs or support_mask")
        fixed_dofs = np.asarray(fixed_dofs)
        if fixed_dofs.shape != nodal_shape or fixed_dofs.dtype != bool:
            raise ValueError(f"fixed_dofs must be a boolean array of shape {nodal_shape}")
        if not restrains_rigid_motion(np.argwhere(fixed_dofs)):
            raise ValueError("fixed_dofs must restrain all six rigid motions")
        constrained = fixed_dofs.transpose(2, 1, 0, 3).ravel()
        free, fixed = np.flatnonzero(~constrained), np.flatnonzero(constrained)
    if not free.size or not np.any(F[free]):
        raise ValueError("At least one free degree of freedom must have a nonzero load")

    if obstacle_mask.any():
        if force_field is not None and np.any(force_field[obstacle_mask]):
            raise ValueError("force_field applies loads to excluded cells")
        available = incident_nodes(~obstacle_mask).ravel(order="F")
        if not available[fixed // 3].any():
            raise ValueError("No fixed node touches the designable region")
        if fixed_dofs is not None and not available[fixed // 3].all():
            raise ValueError("Every explicit fixed node must touch the designable region")
        if not available[np.flatnonzero(F) // 3].all():
            raise ValueError("Every loaded node must touch the designable region")

    peak = np.max(np.abs(F[free]))
    limits = np.finfo(float)
    if peak < np.sqrt(limits.tiny) or peak > np.sqrt(limits.max):
        raise ValueError("Squared force is outside normal float64 range, rescale the load")

    if solid_mask is not None and np.any(solid_mask & obstacle_mask):
        raise ValueError("solid_mask overlaps obstacle_mask")
    return obstacle_mask, design_nele, ndof, F, free, fixed


def _resolve_backend(use_gpu, matrix_free):
    """Validate the request before any solve and return whether to use matrix-free H8."""
    if not isinstance(use_gpu, (bool, np.bool_)):
        raise ValueError("use_gpu must be boolean")
    if matrix_free is not None and not isinstance(matrix_free, (bool, np.bool_)):
        raise ValueError("matrix_free must be boolean or None")
    if use_gpu:
        if not HAS_CUPY:
            raise RuntimeError(
                "GPU solver requires CuPy and a CUDA device. With an NVIDIA GPU and a driver "
                'compatible with CUDA 12, run python -m pip install "pytopo3d[gpu]". '
                "To solve on the CPU, leave out use_gpu=True or --gpu."
            )
        try:
            devices = cp.cuda.runtime.getDeviceCount()
        except (OSError, ImportError) as exc:
            raise RuntimeError("GPU solver could not load CuPy. Check the CUDA installation.") from exc
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError(
                "GPU solver could not initialize CUDA. Check the driver and device visibility."
            ) from exc
        if not devices:
            raise RuntimeError("GPU solver requires a visible CUDA device")
    return bool(matrix_free is None or matrix_free)


def _evaluator(
    shape, rmin, obstacle_mask, solid_mask, ndof, F, free, use_gpu,
    *, young_modulus=1.0, poisson_ratio=0.3, pitch=1.0, matrix_free=None, cuda_kcycle=False,
):
    if type(cuda_kcycle) is not bool or (cuda_kcycle and (
        not use_gpu or (matrix_free is not None and not matrix_free)
    )):
        raise ValueError("cuda_kcycle requires single-device matrix-free CUDA for OC")
    for name, value in (
        ("young_modulus", young_modulus), ("poisson_ratio", poisson_ratio), ("pitch", pitch)
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if not -1 < poisson_ratio < 0.5 or young_modulus <= 0 or pitch <= 0:
        raise ValueError("Require -1 < poisson_ratio < 0.5 and positive young_modulus and pitch")
    # On a cubic mesh B^T D B scales as pitch^-2 and det(J) as pitch^3.
    # Carry that net factor in both SIMP coefficients, including the floor.
    scale = float(young_modulus) * float(pitch)
    if not np.isfinite(scale) or scale * 1e-9 < np.finfo(float).tiny:
        raise ValueError("Rescale young_modulus or pitch for float64 stiffness")
    nely, nelx, nelz = shape
    if _resolve_backend(use_gpu, matrix_free):
        if cuda_kcycle:
            from ._cuda_oc import KCycleEvaluator as MatrixFreeEvaluator

            name = "CuPy guarded K-cycle (GPU), matrix-free H8, FFT cone"
        elif use_gpu:
            from ._matrix_free import MatrixFreeEvaluator

            name = "CuPy CG + Galerkin multigrid (GPU), matrix-free H8, FFT cone"
        else:
            from ._matrix_free_cpu import NAME as name
            from ._matrix_free_cpu import MatrixFreeEvaluator

        logger.info("Linear solver: %s", name)
        return MatrixFreeEvaluator(
            shape, rmin, obstacle_mask, solid_mask, ndof, F, free, scale, float(poisson_ratio)
        ), name

    solver, solver_name = get_solver(use_gpu)
    xp = cp if use_gpu else np
    logger.info("Linear solver: %s", solver_name)
    H, Hs = build_filter(nelx, nely, nelz, rmin)
    # Remove passive cells from the filter average. Obstacles retain their
    # legacy zero weights in the numerator and full weights in the denominator.
    if solid_mask is not None:
        Hs = H @ (~solid_mask).ravel(order="F").astype(float)
        Hs[solid_mask.ravel(order="F")] = 1.0
    edof, rows, cols = build_edof(nelx, nely, nelz)
    i, j, scatter = _make_scatter_map(rows - 1, cols - 1, ndof)
    del rows, cols
    K = sp.csr_matrix((np.zeros(i.size), (i, j)), shape=(ndof, ndof))
    del i, j
    if use_gpu:
        K, H = cusp.csr_matrix(K), cusp.csr_matrix(H)
    Hs = xp.asarray(Hs)
    mask = xp.asarray(obstacle_mask)
    if solid_mask is not None:
        mask = mask | xp.asarray(solid_mask)
    ev = ComplianceEvaluator(
        KE=xp.asarray(lk_H8(float(poisson_ratio))),
        E0=scale,
        Emin=scale * 1e-9,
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
    return ev, solver_name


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
    use_gpu: bool | None = None,
    *,
    return_info: bool = False,
    matrix_free: bool | None = None,
    convergence_steps: int = 3,
    solid_mask: Optional[np.ndarray] = None,
    preserve_loads: bool | None = None,
    preserve_supports: bool = False,
    projection: bool = False,
    projection_beta: float = 16.0,
    beta_continuation: bool = True,
    penal_continuation: bool = False,
    continuation_interval: int = 50,
    nodal_forces: Optional[np.ndarray] = None,
    fixed_dofs: Optional[np.ndarray] = None,
    young_modulus: float = 1.0,
    poisson_ratio: float = 0.3,
    pitch: float = 1.0,
    callback: Optional[Callable[[dict], None]] = None,
    initial_guess: Optional[np.ndarray] = None,
    gain_tolerance: float | None = None,
    gain_steps: int = 50,
    cuda_graph: bool = False,
    metal_preconditioner: bool = False,
    cuda_graph_fallback: bool = False,
    cuda_kcycle: bool = False,
    cuda_solver_fallback: bool = True,
    acceleration: str = "auto",
    solver=None,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Solve a single load case, returning physical density indexed [y, x, z].

    disp_thres is retained for display compatibility and does not affect the solve.
    With return_info or save_history, also return a dict with stop_reason,
    iterations, change, solver, volume_fraction and compliance. A free design
    must satisfy change <= tolx for convergence_steps consecutive updates
    in the final continuation stage. Use 1 for the previous stopping rule.
    stable_steps records the current streak, independent of history sampling.
    gain_tolerance=0.001 also stops a design whose compliance fell by at most
    0.1% over the last gain_steps updates of the final stage and is as close to the
    lowest of that stage. The reason is then "settled". The layout can still move.
    None, the default, never does this.
    fixed_design means the prescribed material exhausts the budget, so a
    zero-update solution has stable_steps=0 even when converged. Only
    save_history retains density snapshots. solid_mask reserves material within
    the volume budget. Element and default loads are reserved by default. Set
    preserve_loads=False for the original design space. preserve_supports
    optionally reserves supports. projection enables a smooth Heaviside with staged beta
    by default. penal_continuation independently ramps the SIMP exponent.
    Explicit nodal_forces and fixed_dofs have shape (nely+1, nelx+1, nelz+1, 3)
    with x,y,z components. Specify pads for these via solid_mask. pitch is the
    physical edge length in units consistent with forces and Young's modulus.
    acceleration="auto" selects CPU or CUDA. Set acceleration="cpu" or
    "cuda" to require one. The default solver never assembles the stiffness matrix. Set
    matrix_free=False for a direct solver. Set use_gpu=True for the matrix-free
    H8 CUDA solver, and add matrix_free=False for assembled CUDA.
    info["solver"] names the one that ran. GPU requests require CuPy and a
    visible CUDA device.
    rmin is still measured in cells. callback receives a snapshot dict at every
    state including the initial and returned states. Callback exceptions
    propagate without conversion to a numerical OptimizationError.
    initial_guess is a density array [y, x, z] in [0, 1] to start near instead
    of the even layout. With projection it is read as the density before the
    projection. The filter, masks and volume budget can change it before state
    zero, as recorded in info["initial_guess"]. The start can change the result.
    """
    from ..acceleration import select
    from ..research import OptimizationSettings

    for name, value in dict(
        nelx=nelx, nely=nely, nelz=nelz, maxloop=maxloop, history_frequency=history_frequency,
        convergence_steps=convergence_steps, gain_steps=gain_steps,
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
    if gain_tolerance is not None and not (
        isinstance(gain_tolerance, Real) and not isinstance(gain_tolerance, bool) and 0 <= gain_tolerance < 1
    ):
        raise ValueError("gain_tolerance must be None or a number from 0 to below 1")
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    request = OptimizationSettings(
        use_gpu=use_gpu, acceleration=acceleration, solver=solver, matrix_free=matrix_free,
        metal_preconditioner=metal_preconditioner, cuda_graph=cuda_graph, cuda_kcycle=cuda_kcycle,
        cuda_graph_fallback=cuda_graph_fallback, cuda_solver_fallback=cuda_solver_fallback,
    )
    choice = select(request, (nely, nelx, nelz), oc=True)
    use_gpu, metal_preconditioner = choice.device == "cuda", choice.device == "metal"
    cuda_kcycle, cuda_graph = choice.method == "kcycle", choice.graph
    cuda_solver_fallback, cuda_graph_fallback = choice.fallback, choice.graph_fallback
    if preserve_loads is None:
        preserve_loads = nodal_forces is None
    if (nodal_forces is not None and preserve_loads) or (fixed_dofs is not None and preserve_supports):
        raise ValueError("Use an explicit solid_mask to preserve nodal load or support regions")

    schedule = stages(
        penal,
        projection,
        projection_beta,
        beta_continuation,
        penal_continuation,
        continuation_interval,
    )
    shape = (nely, nelx, nelz)
    obstacle_mask, design_nele, ndof, F, free, fixed = _boundary(
        nelx, nely, nelz, obstacle_mask, force_field, support_mask, solid_mask,
        nodal_forces=nodal_forces, fixed_dofs=fixed_dofs,
    )
    if matrix_free is None and not use_gpu:
        warn_once("cpu_solver")
    solid_mask = resolve_solid_mask(
        shape, force_field=force_field, support_mask=support_mask, solid_mask=solid_mask,
        obstacle_mask=obstacle_mask, preserve_loads=preserve_loads,
        preserve_supports=preserve_supports,
    )
    count = int(np.count_nonzero(solid_mask))
    target = volfrac * design_nele
    if count > target + 1e-12:
        raise ValueError(
            f"solid_mask exceeds the volume budget ({count} cells required, {target:g} available). "
            "Check automatic load and support preservation and prescribed solids."
        )
    guess = None
    if initial_guess is not None:
        if np.shape(initial_guess) != shape:
            raise ValueError(f"initial_guess must be a density array [y, x, z] of shape {shape}")
        layout = np.array(_physical_density(initial_guess), dtype=float)
        # The two counts are those evaluate() reports for the same array.
        record = dict(
            sha256=hashlib.sha256(np.asarray(initial_guess).tobytes()).hexdigest(),
            input_volume_fraction=float(layout[~obstacle_mask].mean()),
            obstacle_intrusions=int(np.count_nonzero(layout[obstacle_mask])),
            missing_solid_cells=int(np.count_nonzero(layout[solid_mask] != 1)),
        )
        layout[obstacle_mask | solid_mask] = 0.0
        guess = layout, record
    if not count:
        solid_mask = None
    ev, solver_name = measure(
        "setup", _evaluator,
        shape, rmin, obstacle_mask, solid_mask, ndof, F, free, use_gpu,
        young_modulus=young_modulus, poisson_ratio=poisson_ratio, pitch=pitch, matrix_free=matrix_free,
        cuda_kcycle=cuda_kcycle,
    )
    if metal_preconditioner:
        from ._metal import smoother

        ev.system.metal = smoother(ev.system)
        solver_name += " + Metal fine-grid smoothing"
    if cuda_kcycle:
        ev.system.allow_fallback = cuda_solver_fallback
    if cuda_graph:
        ev.system.use_graph = True
        ev.system.allow_graph_fallback = cuda_graph_fallback
    interfaces = _interfaces(shape, free, fixed, F, nodal_support=fixed_dofs is not None)
    capacity = None
    if (projection or count) and obstacle_mask.any():
        # Upper bound at the midpoint, independent of beta. Ignore the budget
        # here so an impossible connection is never blamed on the optimizer.
        xp = ev.xp
        mapping = DensityMap(
            ev.H, ev.Hs, ev.obstacle_mask, xp.asarray(solid_mask) if count else None, xp
        )
        upper, _ = mapping((~ev.obstacle_mask).astype(float), 0.0)
        cells = (cp.asnumpy(upper) if xp is not np else upper) >= 0.5 - 1e-12
        capacity = _connectivity(cells, interfaces)
        capacity["unreachable_cells"] = int(design_nele - cells.sum())
        if not capacity["load_path"] or capacity["lost_support_patches"]:
            logger.warning(
                "At threshold 0.5 even a full design cannot preserve "
                "all interfaces. Check the filter radius, masks and solid pads."
            )
    result = _iterate(
        ev,
        solver_name,
        schedule,
        volfrac,
        design_nele,
        solid_mask,
        tolx,
        maxloop,
        save_history,
        history_frequency,
        return_info,
        callback=callback,
        convergence_steps=int(convergence_steps),
        guess=guess,
        gain_tolerance=gain_tolerance,
        gain_steps=int(gain_steps),
    )
    density = result[0] if return_info or save_history else result
    contact = _connectivity(density >= 0.5, interfaces)
    if not contact["load_path"] or contact["components"] != 1 or contact["lost_support_patches"]:
        logger.warning(
            "Connectivity at density 0.5: %d components, %d missing loaded nodes, "
            "%d lost support patches, load path: %s",
            contact["components"], contact["missing_load_nodes"],
            contact["lost_support_patches"], contact["load_path"],
        )
    if return_info or save_history:
        result[1].update(
            preserve_loads=preserve_loads, preserve_supports=preserve_supports,
            young_modulus=float(young_modulus), poisson_ratio=float(poisson_ratio), pitch=float(pitch),
            connectivity=contact,
        )
        if cuda_kcycle:
            result[1]["cuda_kcycle"] = ev.system.summary()
        if cuda_graph and cuda_kcycle:
            result[1]["cuda_graph"] = ev.system.calls
        elif cuda_graph:
            result[1]["cuda_graph"] = ev.system.graph.calls if ev.system.graph else 0
        if cuda_graph and ev.system.graph_unavailable:
            result[1]["cuda_graph_fallback"] = {int(cp.cuda.Device().id): ev.system.graph_unavailable}
        if capacity is not None:
            result[1]["filter_capacity"] = capacity
        execution = choice.to_dict()
        if result[1].get("cuda_graph_fallback") and not result[1].get("cuda_graph"):
            execution.update(graph=False, graph_fallback=False)
        result[1]["execution"] = execution
    return result


def _warn(message):
    """Attribute a warning to the first caller outside the package."""
    level, frame = 1, sys._getframe()
    while frame and frame.f_globals.get("__name__", "").startswith("pytopo3d."):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, stacklevel=level)


def _start(physical, layout, record, beta, fraction, target, count, size):
    """Return a first design near a layout of the free cells and what had to change."""
    # OC scales each variable, so an exact zero could never fill again. Mix in 5%
    # of the volume fraction available to the free cells.
    x = 0.95 * physical.unfilter(layout) + 0.05 * fraction
    x[physical.excluded] = 0.0
    first = physical.feasible(x, beta, target)
    rho = physical(first, beta)[0]
    # Compare free cells only. Prescribed material would hide the change in a total.
    free = ~physical.excluded
    budget, given = target - count, float(layout.sum())
    before, kept = float(physical(x, beta)[0][free].sum()), float(rho[free].sum())
    if not kept > 0:
        raise ValueError("The volume budget leaves too little free material for initial_guess")
    scale = float(first.max() / x.max())
    if before > 1.02 * budget:
        _warn(
            f"Before scaling, the start from initial_guess held {before / budget - 1:.1%} more free "
            f"material than the volume budget allows. Its design variables were multiplied by {scale:.3g}."
        )
    elif kept < 0.5 * min(given, budget):
        _warn(
            f"The first state keeps {kept / given:.1%} of the free material in initial_guess. "
            "The filter and projection thin out narrow members and values below 0.5."
        )
    return first, dict(record, volume_fraction=float(rho.sum()) / size, scale=scale)


def _iterate(
    ev,
    solver_name,
    schedule,
    volfrac,
    design_nele,
    solid_mask,
    tolx,
    maxloop,
    save_history,
    history_frequency,
    return_info,
    callback=None,
    *,
    convergence_steps=3,
    guess=None,
    gain_tolerance=None,
    gain_steps=50,
):
    """Run OC with a compliance evaluator, including the MBB verification fixture."""
    shape = ev.shape
    count = int(np.count_nonzero(solid_mask)) if solid_mask is not None else 0
    target = volfrac * design_nele
    xp, mask = ev.xp, ev.obstacle_mask
    gpu = xp is not np
    physical = getattr(ev, "density_map", None)
    if physical is None:
        physical = DensityMap(ev.H, ev.Hs, mask, xp.asarray(solid_mask) if count else None, xp)
    search = MultiplierSearch()
    profile = current.get()
    fixed_design = bool(count > 0 and target <= count + 1e-12)
    stage = len(schedule) - 1 if fixed_design else 0
    _, beta, power = schedule[stage]
    fraction = (
        0.0 if fixed_design else ((target - count) / (design_nele - count) if count else volfrac)
    )
    x = xp.full(shape, float(initial_value(fraction, beta)))
    x[mask] = 0.0
    start = None
    if guess is not None and fixed_design:
        _warn("Prescribed material uses the whole volume budget. initial_guess has no effect.")
    elif guess is not None and maxloop <= schedule[-1][0]:
        _warn(
            f"maxloop={maxloop} allows no update at the final projection and penalty, which start "
            f"at update {schedule[-1][0]}. To refine a finished design, turn off "
            "beta_continuation and penal_continuation."
        )
    history = {}
    if save_history:
        history.update(
            density_history=[],
            iteration_history=[],
            compliance_history=[],
            beta_history=[],
            penal_history=[],
            volume_history=[],
            change_history=[],
            stable_steps_history=[],
        )

    step = 0
    stable_steps = 0
    change = 0.0 if fixed_design else float("inf")
    settled, least = False, float("inf")
    recent = deque(maxlen=gain_steps + 1)  # compliance at the last states of the final stage
    calling_user = False
    try:
        if guess is not None and not fixed_design:
            x, start = _start(physical, *guess, beta, fraction, target, count, design_nele)
        rho, derivative = physical(x, beta)
        for step in range(maxloop + 1):
            final_stage = stage == len(schedule) - 1
            # A continuation transition is not an update at the new parameters.
            eligible = final_stage and step > schedule[stage][0]
            stable_steps = stable_steps + 1 if eligible and change <= tolx else 0
            converged = final_stage and (fixed_design or stable_steps >= convergence_steps)
            done = converged or step == maxloop
            if done and not (save_history or return_info or callback is not None):
                break
            if derivative is None:
                c, dc, dv = measure("load", ev.evaluate, rho, power)
            else:
                c, dc, dv = measure("load", ev.evaluate, rho, power, derivative)
            volume = float(rho.sum()) / design_nele
            if gain_tolerance is not None and final_stage:
                recent.append(c)
                least = min(least, c)
                settled = (
                    not converged and len(recent) > gain_steps
                    and recent[0] / c - 1 <= gain_tolerance and c / least - 1 <= gain_tolerance
                )
                done = done or settled
            logger.info("State %d: Obj=%.8g, Vol=%.6f", step, c, volume)
            if callback is not None:
                snapshot = dict(
                    iteration=step, compliance=c, volume_fraction=volume,
                    change=float(change) if np.isfinite(change) else None,
                    stable_steps=stable_steps, convergence_steps=convergence_steps,
                    fixed_design=fixed_design,
                    density=measure("to_host", cp.asnumpy, rho) if gpu else rho.copy(),
                    penal=power, projection_beta=beta,
                )
                calling_user = True
                callback(snapshot)
                calling_user = False
            if save_history and (
                done or step % history_frequency == 0 or step == schedule[stage][0]
            ):
                history["density_history"].append(measure("to_host", cp.asnumpy, rho) if gpu else rho.copy())
                history["iteration_history"].append(step)
                history["compliance_history"].append(c)
                history["beta_history"].append(beta)
                history["penal_history"].append(power)
                history["volume_history"].append(volume)
                history["change_history"].append(float(change) if np.isfinite(change) else None)
                history["stable_steps_history"].append(stable_steps)
            if done:
                break
            # Fixed material is set *after* filtering. Without projection
            # V(x) = count + dv.T @ x on the free cells. Near the budget,
            # decide with the physical map to account for FFT rounding.
            def volume_of(trial):
                if profile is not None:
                    profile.calls["volume_checks"] += 1
                if not beta and volfrac != 1.0:
                    estimate = count + float((trial * dv).sum())
                    if abs(estimate - target) > 1e-12 * design_nele:
                        return estimate
                return physical(trial, beta)[0].sum()

            damping = min(0.5, 1.5 / beta) if beta else 0.5
            if getattr(ev, "density_map", None) is not None and volfrac < 1.0:
                x, change = measure(
                    "update", physical.update, x, dc, dv, target, beta, damping, search, profile
                )
            else:
                x, change = measure(
                    "update", optimality_criteria_update,
                    x,
                    dc,
                    dv,
                    volfrac,
                    ev.H,
                    ev.Hs,
                    x.size,
                    mask,
                    design_nele,
                    use_gpu=gpu,
                    # At full volume the linear estimate can round above the
                    # number of cells and trigger a spurious OC bisection.
                    physical_volume=volume_of
                    if beta or count or volfrac == 1.0
                    else None,
                    damping=damping,
                    search=search if volfrac < 1.0 else None,
                )
            previous = rho
            if not final_stage and step + 1 == schedule[stage + 1][0]:
                stage += 1
                _, next_beta, power = schedule[stage]
                if next_beta != beta:
                    trial = physical.feasible(x, next_beta, target)
                    change = max(change, float(xp.max(xp.abs(trial - x))))
                    x = trial
                beta = next_beta
            rho, derivative = physical(x, beta)
            if beta:
                change = max(change, float(xp.max(xp.abs(previous - rho))))

    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        if calling_user:
            raise
        raise OptimizationError(exc, step, history) from exc

    reason = "converged" if converged else "settled" if settled else "maxloop"
    logger.info("Stopped at update %d (%s), change=%.6g", step, reason, change)
    result = measure("to_host", cp.asnumpy, rho) if gpu else rho
    if save_history or return_info:
        history.update(
            stop_reason=reason,
            iterations=step,
            change=change,
            stable_steps=stable_steps,
            convergence_steps=convergence_steps,
            gain_tolerance=gain_tolerance,
            gain_steps=gain_steps,
            fixed_design=fixed_design,
            solver=solver_name,
            volume_fraction=volume,
            compliance=c,
            residual=ev.residual,
            projection_beta=beta,
            penal=power,
            final_stage=final_stage,
            solid_elements=count,
            free_material_volume=volume * design_nele - count,
            initial_guess=start,
        )
        return result, history
    return result
