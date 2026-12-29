"""Resolve automatic acceleration once per run, before allocating solver state."""

from dataclasses import asdict, dataclass, field, replace
import math
import os

import numpy as np

from .utils.optional import HAS_CUPY, cp
from .utils.release_notice import warn_once


@dataclass(frozen=True)
class SolverSettings:
    """Optional controls for research runs. None lets the policy decide."""

    method: str = "auto"
    graph: bool | None = None
    fallback: bool = True
    reuse: bool | None = None
    graph_fallback: bool = False
    # Used by ExecutionRecord to replay a mixed run, including its last fast update.
    standard_after: int | None = None

    def __post_init__(self):
        if self.method not in ("auto", "standard", "kcycle", "fused_cg"):
            raise ValueError("solver.method must be auto, standard, kcycle or fused_cg")
        if self.standard_after is not None and (
            type(self.standard_after) is not int or self.standard_after < 1
            or self.method != "fused_cg" or not self.fallback
        ):
            raise ValueError("standard_after needs a positive update and fused_cg with fallback")
        if type(self.fallback) is not bool or any(
            v is not None and type(v) is not bool for v in (self.graph, self.reuse)
        ):
            raise ValueError("Expected bool for solver flags")
        if type(self.graph_fallback) is not bool or (self.graph_fallback and self.graph is not True):
            raise ValueError("solver.graph_fallback requires graph=True")


@dataclass(frozen=True)
class Execution:
    """Device and solver choices made before allocating the optimizer."""

    requested: str
    device: str
    method: str
    graph: bool
    reason: str
    reuse: bool
    fallback: bool
    graph_fallback: bool

    def to_dict(self):
        return asdict(self)


def validate(settings):
    if settings.acceleration not in ("auto", "cpu", "cuda", "metal"):
        raise ValueError("acceleration must be auto, cpu, cuda or metal")
    if settings.use_gpu is not None and not isinstance(settings.use_gpu, (bool, np.bool_)):
        raise ValueError("use_gpu must be boolean or None")
    if settings.matrix_free is not None and not isinstance(settings.matrix_free, (bool, np.bool_)):
        raise ValueError("matrix_free must be boolean or None")
    if settings.solver is not None and not isinstance(settings.solver, SolverSettings):
        raise ValueError("solver must be a SolverSettings object")
    if settings.acceleration != "auto" and settings.use_gpu is not None:
        raise ValueError("Choose acceleration or the legacy use_gpu flag, not both")
    if settings.metal_preconditioner and settings.acceleration not in ("auto", "metal"):
        raise ValueError("metal_preconditioner conflicts with acceleration")
    if settings.solver is not None and (
        settings.cuda_kcycle or settings.cuda_fused_cg or settings.cuda_graph or
        settings.cuda_graph_fallback or not settings.cuda_solver_fallback
    ):
        raise ValueError("Use SolverSettings or legacy CUDA solver flags, not both")


def _cuda_indexable(shape):
    coarse = [(int(v) + 1) // 2 for v in shape]
    return max(3 * math.prod(int(v) + 3 for v in shape), 576 * math.prod(coarse),
               243 * math.prod(v + 3 for v in coarse)) < 2**31


def _device_name(runtime, index):
    name = runtime.getDeviceProperties(index)["name"]
    return name.decode(errors="replace") if isinstance(name, bytes) else name


def _benchmarked(runtime, devices):
    return all(_device_name(runtime, i).startswith(("NVIDIA GeForce RTX 4090", "NVIDIA RTX PRO 6000"))
               for i in devices)


def _automatic(shape, loads, limits, oc):
    # Cold starts and transfers dominate tiny grids. Do not import CuPy or
    # initialize any accelerator to handle them. Metal remains opt-in.
    cells = math.prod(map(int, shape))
    if cells < 512 or (oc and cells < 1024 and loads + limits < 3):
        return "cpu", "small grid", False
    if not _cuda_indexable(shape):
        return "cpu", "grid exceeds CUDA index range", False
    if not HAS_CUPY:
        return "cpu", "CuPy unavailable", False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return "cpu", "CUDA devices hidden", False
    if os.environ.get("SLURM_JOB_ID") and not visible:
        return "cpu", "no visible GPU allocation", False
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if not count:
            return "cpu", "no CUDA device", False
        if count > 1 and visible is None:
            return "cpu", "multiple unassigned GPUs", False
        free, _ = cp.cuda.runtime.memGetInfo()
        # CuPy may be holding reusable blocks from the preceding optimization.
        pool = cp.get_default_memory_pool()
        limit = pool.get_limit()
        if limit:
            free = min(free, max(0, limit - pool.total_bytes()))
        free += pool.free_bytes()
        tested = _benchmarked(cp.cuda.runtime, [cp.cuda.runtime.getDevice()])
    except (ImportError, OSError, RuntimeError) as exc:
        return "cpu", f"CUDA probe failed ({type(exc).__name__})", False
    # This is a preflight estimate. Kernel and allocation failures after
    # selection must propagate, including when the request was automatic.
    if free < 512 * 2**20 + cells * (4096 if oc else 3072):
        return "cpu", "limited CUDA memory", False
    if not tested:
        return "cuda", "standard CUDA on an unbenchmarked device", False
    return "cuda", "visible CUDA device and sufficient estimated memory", True


def select(settings, shape, *, oc, loads=1, limits=0, restricted=False):
    """Separate old explicit choices from an omitted device or an auto request."""
    legacy = settings.use_gpu is not None or settings.metal_preconditioner
    request = settings.acceleration
    if legacy:
        request = "cuda" if settings.use_gpu else "cpu"
        if settings.metal_preconditioner:
            request = "metal"
    free = settings.matrix_free is None or bool(settings.matrix_free)
    s = settings.solver or SolverSettings()
    method = s.method
    if settings.cuda_kcycle:
        method = "kcycle"
    if settings.cuda_fused_cg:
        method = "fused_cg"
    if method == "kcycle" and not oc:
        raise ValueError("cuda_kcycle requires OC. Use fused_cg for MMA.")
    if method == "fused_cg" and oc:
        raise ValueError("cuda_fused_cg requires MMA. Use kcycle for OC.")
    if oc and settings.cuda_devices is not None:
        raise ValueError("cuda_devices distributes MMA loads. For OC select a single CuPy device instead.")
    if restricted and method == "fused_cg":
        raise ValueError("Use standard CUDA for minimum thickness combined with extrusion and symmetry")
    device, reason, tested = request, "explicit selection", None
    if device == "auto":
        if method in ("kcycle", "fused_cg") or s.graph or settings.cuda_devices is not None:
            device, reason = "cuda", "requested CUDA solver or devices"
        elif not free:
            device, reason = "cpu", "assembled CPU requested"
        else:
            device, reason, tested = _automatic(shape, loads, limits, oc)
            warn_once("automatic_device")
    if device == "metal" and not free:
        raise ValueError("Metal requires matrix_free=True")
    if (method in ("kcycle", "fused_cg") or s.graph) and (device != "cuda" or not free):
        raise ValueError("Requested solver or graph requires matrix-free CUDA")
    if device == "cuda" and not free and not oc:
        raise ValueError("MMA on CUDA requires the matrix-free solver")
    automatic = not legacy and free
    if automatic and device == "cuda" and tested is None and method == "auto" and HAS_CUPY:
        # Honor the device request and apply the same algorithm policy as auto.
        try:
            runtime = cp.cuda.runtime
            devices = settings.cuda_devices or (runtime.getDevice(),)
            if settings.cuda_devices and max(devices) >= runtime.getDeviceCount():
                raise ValueError("cuda_devices must refer to visible CUDA devices")
            tested = _benchmarked(runtime, devices)
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                "GPU solver could not initialize CuPy. Check the CUDA driver and device visibility."
            ) from exc
        if not tested:
            reason = "standard CUDA on an unbenchmarked device"
    if method == "auto":
        method = "standard"
        if automatic and device == "cuda" and tested and not restricted:
            if not oc:
                method = "fused_cg"
            elif min(shape) >= 2 and math.prod(shape) >= 4096:
                method = "kcycle"
        if restricted and device == "cuda":
            reason = "standard CUDA for combined shape rules"
    graph = settings.cuda_graph if s.graph is None else s.graph
    automatic_graph = bool(automatic and device == "cuda" and tested and s.graph is None and s.method == "auto")
    graph = bool(graph or automatic_graph)
    retry = settings.cuda_solver_fallback and s.fallback if method != "standard" else True
    reuse = (automatic and s.method == "auto") if s.reuse is None else s.reuse
    return Execution(
        request, device, method, graph, reason, bool(reuse and not oc), retry,
        bool(settings.cuda_graph_fallback or s.graph_fallback or automatic_graph),
    )


def for_problem(problem, settings):
    return select(
        settings, problem.domain.shape, oc=problem._classic, loads=len(problem.cases),
        limits=len(problem._limits) + len(problem._own_limits),
        restricted=bool(problem._thickness and problem._extruded and problem._mirrored),
    )


def effective(settings, choice):
    """The internal solvers take only fully resolved booleans."""
    return replace(
        settings, use_gpu=choice.device == "cuda", acceleration="auto", solver=None,
        metal_preconditioner=choice.device == "metal",
        cuda_graph=choice.graph, cuda_graph_fallback=choice.graph_fallback,
        cuda_kcycle=choice.method == "kcycle", cuda_fused_cg=choice.method == "fused_cg",
        cuda_solver_fallback=choice.fallback,
    )


@dataclass(frozen=True)
class ExecutionRecord(Execution):
    """Plan and resolved optimization settings for this particular run."""

    _settings: object = field(repr=False)

    def to_settings(self):
        return self._settings

    def to_dict(self):
        data = asdict(self)
        data.pop("_settings")
        data["settings"] = self._settings.to_dict()
        return data


def record(settings, plan, info):
    switch = info.get("cuda_fused_cg", {}).get("standard_after")
    if switch is not None:
        plan = replace(plan, reason=f"fused CG through update {switch}, then standard CUDA")
    if "cuda_fused_cg_trial" in info:
        plan = replace(plan, method="standard", reason="standard CUDA after all initial fused solves needed retries")
    # An unsupported graph may have run eagerly. Reflect this in the replay
    # when no worker captured a graph. Never claim a CPU solve used CUDA.
    if info.get("cuda_graph_fallback") and not info.get("cuda_graph"):
        plan = replace(plan, graph=False, graph_fallback=False)
    pinned = replace(
        settings, use_gpu=None, acceleration=plan.device, matrix_free=settings.matrix_free is None or bool(settings.matrix_free),
        cuda_graph=False, cuda_kcycle=False, cuda_fused_cg=False, cuda_graph_fallback=False,
        cuda_solver_fallback=True, metal_preconditioner=False,
        solver=SolverSettings(plan.method, plan.graph, plan.fallback, plan.reuse,
                              graph_fallback=plan.graph_fallback, standard_after=switch),
    )
    execution = ExecutionRecord(**plan.to_dict(), _settings=pinned)
    info["execution"] = execution.to_dict()
    if HAS_CUPY and plan.device == "cuda":
        runtime = cp.cuda.runtime
        devices = settings.cuda_devices or (runtime.getDevice(),)
        info["cuda_environment"] = {
            "cupy": cp.__version__, "driver": runtime.driverGetVersion(),
            "runtime": runtime.runtimeGetVersion(), "devices": [
                {"id": int(i), "name": _device_name(runtime, i)}
                for i in devices
            ],
        }
    return execution
