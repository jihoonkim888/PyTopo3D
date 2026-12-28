"""Run a named scenario through topo.optimize. One JSON record per trial.

python -m scripts.benchmark_scenarios oc worst limits --updates 5 --repeat 3
Use "all" for the standard cases, including infeasible designs.
Request "mount" or "gripper" explicitly for large industrial inputs.
Omit --updates to use each scenario's original stopping conditions.
"""

import argparse
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from dataclasses import replace
from time import perf_counter

import numpy as np

import pytopo3d as topo
from .verify_general import ARM, SHARP, arm, beam, light_arm
from ._device_memory import sample_memory
from pytopo3d.acceleration import for_problem
from pytopo3d.core._timing import Profile

SCENARIOS = (
    "oc", "named", "projection", "passive", "worst", "sum", "loads", "limits",
    "surfaces", "gravity", "shape", "thickness", "print", "custom", "derivative", "infeasible", "stl", "constraints",
    "mixed", "active",
)
INDUSTRIAL = ("mount", "gripper")


def source_id():
    """Identify the code that ran even when the checkout has uncommitted changes."""
    root = Path(topo.__file__).parent
    digest = sha256()
    scripts = [Path(__file__).with_name(f) for f in ("verify_general.py", "_device_memory.py")]
    for path in [*sorted(root.rglob("*.py")), Path(__file__), *scripts]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _compliance(state):
    return state.compliance()


def _motion(state):
    u = state.displacement()
    return float((u * u).sum()), state.derivative(2 * u)


def _tip_motion(y, z, case=None):
    """A different adjoint right-hand side for each node on the loaded face."""
    def squared_motion(state):
        u = state.displacement(case)
        slope = np.zeros_like(u)
        node = u[y, -1, z]
        slope[y, -1, z] = 2 * node
        return float(node @ node), state.derivative(slope, case)

    return squared_motion


def scenario(name, load_count=8, constraint_count=8):
    if name in INDUSTRIAL:
        directory = Path(__file__).resolve().parents[1] / "examples" / "industrial" / name
        return topo.Problem.load(directory / "problem.json"), topo.OptimizationSettings.load(
            directory / "settings.json"
        )
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {name}")
    if name == "oc":
        return topo.benchmark("cantilever")
    if name == "projection":
        return topo.benchmark("clearance")
    if name == "thickness":
        p = beam()
        p.min_thickness(3)
        return p, SHARP
    if name == "stl":
        file = Path(__file__).resolve().parents[1] / "examples" / "beam.stl"
        cells = topo.stl_to_design_space(str(file), pitch=1.0)
        return topo.Problem.from_cells(topo.Grid(cells), volume_fraction=0.4), topo.OptimizationSettings()
    if name in ("worst", "sum", "limits", "infeasible"):
        if name == "limits":
            return light_arm(), ARM
        p = arm(volume_fraction=0.3)
        if name == "sum":
            p.combine_cases("sum", flight=3, handling=1)
        if name == "infeasible":
            p.limit_displacement(1e-6)
        return p, ARM

    box = topo.Box(16, 6, 6)
    p = topo.Problem(box, material=topo.materials["PLA"], volume_fraction=0.4)
    root, tip = box.faces("xmin"), box.faces("xmax")
    p.fix(root)
    if name in ("mixed", "active"):
        # Three independent force patterns with distinct adjoint loads.
        p.force(tip, total=(0, 0, -10), case="down")
        p.force(tip, total=(0, 10, 0), case="side")
        p.torque(tip, (10, 0, 0), case="twist")
        down, side, corner = (0.28, 0.26, 0.001) if name == "active" else (0.5, 0.4, 0.25)
        p.limit_displacement(down, case="down")
        p.limit_displacement(side, where=tip, direction="+y", case="side")
        p.limit(_tip_motion(0, 0, "twist"), corner, name="corner_motion")
    elif name == "loads":
        if load_count < 1:
            raise ValueError("load_count must be positive")
        for i in range(load_count):
            angle = np.pi * i / load_count
            p.force(tip, total=(0, 10 * np.sin(angle), -10 * np.cos(angle)), case=f"load{i}")
    else:
        p.force(tip, total=(0, 0, -10), case="down" if name == "named" else None)
    if name == "passive":
        p.preserve(root)
        hole = np.zeros(box.shape, bool)
        hole[2:4, 7:9] = True
        p.exclude(hole)
    elif name == "surfaces":
        p.limit_displacement(0.4, where=tip, direction="-z")
        p.limit_displacement(0.3, where=box.faces("zmax"), preserve=False)
    elif name == "gravity":
        p.gravity("-z")
        p.torque(tip, (10, 0, 0))
    elif name == "shape":
        p.mirror("y")
        p.extrude("y")
        p.min_thickness(2.5)
    elif name == "print":
        p.self_supporting("+z")
    elif name == "custom":
        p.minimize(_compliance)
    elif name == "derivative":
        p.limit(_motion, 1e3)
        p.limit_displacement(0.5, where="load")
    elif name == "constraints":
        if not 1 <= constraint_count <= 49:
            raise ValueError("The loaded face has 49 nodes. Choose 1 to 49 constraints.")
        for i in range(constraint_count):
            y, z = divmod(i, 7)
            p.limit(_tip_motion(y, z), 0.5**2, name=f"tip_{y}_{z}")
    return p, topo.OptimizationSettings()


def peak_rss():
    """Process high-water mark, including earlier trials in the same process."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def recheck(problem, result, gpu, matrix_free):
    """Measure saving and re-evaluating the output separately from optimization."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "part.stl"
        start = perf_counter()
        result.export_stl(path)
        saved = perf_counter()
        report = topo.evaluate(problem, result, stl_path=path, use_gpu=gpu, matrix_free=matrix_free)
        checked = perf_counter()
        checks = dict(export_s=saved - start, evaluate_s=checked - saved,
                      solver=report.get("solver"), limit_solver=report.get("limit_solver"),
                      status={k: report[k].get("status") for k in ("physical", "binary", "stl") if k in report},
                      flags=report["flags"], binary_limits=report.get("limits", []))
        if problem._limits or problem._own_limits:
            # With a Result, evaluate reports limits on the thresholded density.
            # Read the saved file on its own to check the sampled solid instead.
            surface = topo.evaluate(problem, path, use_gpu=gpu, matrix_free=matrix_free)
            checks.update(stl_evaluate_s=perf_counter() - checked, stl_limits=surface.get("limits", []),
                          stl_limit_solver=surface.get("limit_solver"), stl_flags=surface["flags"])
        return checks


def run(name, *, acceleration=None, gpu=False, devices=None, updates=None, load_count=8, constraint_count=8,
        graph=False, kcycle=False, fused_cg=False, solver_fallback=True, metal=False,
        profile=False, assembled=False, check=False, observe=False, warmup=False, record=None):
    problem, settings = scenario(name, load_count, constraint_count)
    settings = replace(settings, use_gpu=gpu if acceleration is None else None,
                       acceleration=acceleration or "auto", cuda_devices=devices,
                       cuda_graph=graph, metal_preconditioner=metal,
                       cuda_kcycle=kcycle, cuda_fused_cg=fused_cg, cuda_solver_fallback=solver_fallback,
                       matrix_free=False if assembled else settings.matrix_free,
                       maxloop=settings.maxloop if updates is None else updates)
    if record is None:
        record = {}
    record.update(case=name, problem_id=problem.fingerprint(), settings=settings.to_dict(), observer=observe,
                  shape_xyz=problem.domain.dimensions, loads=len(problem.cases),
                  mode="original" if updates is None else "fixed",
                  threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    plan = for_problem(problem, settings)
    gpu, metal = plan.device == "cuda", plan.device == "metal"
    indices, sync = (), None
    if gpu:
        import cupy as cp

        indices = devices or (cp.cuda.Device().id,)

        def sync():
            cp.cuda.get_current_stream().synchronize()
    elif metal and (profile or warmup):
        import torch

        sync = torch.mps.synchronize
    observer = {"callback": lambda state: None} if observe else {}
    if warmup:
        # Start the timed optimization from scratch. Only compiled kernels,
        # memory pools and library caches can carry over from this run.
        warm = topo.optimize(problem, replace(settings, maxloop=2), **observer)
        record["warmup_updates"] = warm.info["iterations"]
        del warm
        for index in indices:
            with cp.cuda.Device(index):
                cp.cuda.Device().synchronize()
        if metal:
            sync()
    monitoring = sample_memory(indices, metal) if profile and (gpu or metal) else nullcontext()
    with monitoring as memory, (Profile(sync) if profile else nullcontext()) as timing:
        start = perf_counter()
        try:
            result = topo.optimize(problem, settings, **observer)
            for index in indices:
                with cp.cuda.Device(index):
                    cp.cuda.Device().synchronize()
        finally:
            elapsed = perf_counter() - start
            record.update(elapsed_s=elapsed, process_peak_rss_bytes=peak_rss())
            if timing is not None:
                record["profile"] = timing.result()
            if memory is not None:
                record["device_memory"] = memory
    if gpu:
        # This includes allocator caches from earlier runs. It is not peak VRAM.
        record["cupy_pool_bytes_after"] = {}
        for index in indices:
            with cp.cuda.Device(index):
                record["cupy_pool_bytes_after"][index] = cp.get_default_memory_pool().total_bytes()
    info = result.info
    if gpu != ("CuPy" in info["solver"]) or metal != ("Metal" in info["solver"]):
        raise RuntimeError("Requested backend did not execute")
    if assembled and "matrix-free" in info["solver"]:
        raise RuntimeError("The requested assembled solver did not execute")
    if graph and not info.get("cuda_graph"):
        raise RuntimeError("No multigrid cycle ran through a CUDA graph")
    if name == "constraints" and len(info["limits"]) != 1 + constraint_count:
        raise RuntimeError("A tip constraint is missing")
    if name == "loads" and len(info["cases"]) != load_count:
        raise RuntimeError("A load case is missing")
    if not problem._classic:
        if set(info["cases"]) != set(problem.cases):
            raise RuntimeError("Case names differ from the original problem")
        expected = int(problem.volume_fraction is not None) + len(problem._own_limits)
        expected += sum(1 if li["case"] else len(problem.cases) for li in problem._limits)
        if len(info["limits"]) != expected:
            raise RuntimeError("The reported limits differ in number from the input")
    # This case has a volume budget. It goes through MMA and returns unmet
    # limits, even when a short fixed budget ends before the infeasibility test.
    if name == "infeasible" and not any(
        li["at_most"] == 1e-6 and not li["met"] for li in info["limits"]
    ):
        raise RuntimeError("An impossible displacement bound was reported as met or omitted")
    status = "measured" if updates is None or info["iterations"] == updates else "early stop"
    keys = ("solver", "execution", "cuda_environment", "reuse_counts", "iterations", "returned_update", "stop_reason", "residual", "cases",
            "limits", "compliance", "volume_fraction", "analysis_counts", "rhs_by_device",
            "cuda_devices", "cuda_graph", "cuda_graph_fallback", "cuda_kcycle", "cuda_fused_cg", "cuda_fused_cg_trial",
            "connectivity", "projection_beta", "penal")
    record.update({k: info[k] for k in keys if k in info})
    record.setdefault("returned_update", info["iterations"])
    if check:
        record["recheck"] = recheck(problem, result, gpu, settings.matrix_free)
    solid = result.density >= 0.5
    met = all(li["met"] for li in info.get("limits", []))
    if problem._classic:
        met = bool(info["volume_fraction"] <= problem.volume_fraction * 1.001)
    return dict(record, status=status,
                load_path=info["connectivity"]["load_path"],
                update=info.get("update", "OC"), goal=info.get("goal", "compliance"),
                objective=info.get("objective", info["compliance"]),
                limits_met=met,
                solid_cells=int(solid.sum()), mask_sha256=sha256(np.packbits(solid).tobytes()).hexdigest())


def verify(row):
    """Check full default scenarios. The two negative controls must stay visible."""
    name = row["case"]
    if row["mode"] != "original" or name not in SCENARIOS:
        raise ValueError("Verification requires a full standard scenario")
    if not 0 <= row["residual"] <= 1e-4 or not np.isfinite(row["objective"]):
        raise RuntimeError("Invalid objective or equilibrium residual")
    if name == "infeasible":
        if row["stop_reason"] != "infeasible" or row["limits_met"]:
            raise RuntimeError("The impossible bound must be reported as infeasible")
        return "expected infeasibility"
    if row["stop_reason"] not in ("converged", "settled") or not row["limits_met"]:
        raise RuntimeError("The run did not finish within its limits")
    if name == "shape":
        if row["load_path"]:
            raise RuntimeError("The disconnected control changed. Review the thresholded design.")
        return "expected disconnection"
    if not row["load_path"]:
        raise RuntimeError("No load path at density 0.5")
    return "limits and load path checked"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", choices=(*SCENARIOS, *INDUSTRIAL, "all"), nargs="+",
                        help="all excludes the large mount and gripper inputs")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--loads", type=int, default=8)
    parser.add_argument("--constraints", type=int, default=8)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--acceleration", choices=("auto", "cpu", "cuda", "metal"),
                         help="Test the public device policy. Omit backend flags for the legacy CPU control.")
    backend.add_argument("--gpu", action="store_true")
    backend.add_argument("--metal", action="store_true")
    parser.add_argument("--devices", type=int, nargs="+")
    parser.add_argument("--graph", action="store_true")
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument("--fused-cg", action="store_true", help="Fused CUDA CG for MMA loads and adjoints")
    parser.add_argument("--no-solver-fallback", action="store_true", help="Fail on a rejected experimental solve")
    solver.add_argument("--kcycle", action="store_true", help="Guarded CUDA K-cycle for single-load OC")
    parser.add_argument("--assembled", action="store_true", help="Use the assembled reference solver")
    parser.add_argument("--profile", action="store_true", help="Synchronize phases and sample memory")
    parser.add_argument("--warmup", action="store_true", help="Run two untimed updates before each fresh solve")
    parser.add_argument("--recheck", action="store_true", help="Save STL and evaluate outside the timer")
    parser.add_argument("--verify", action="store_true", help="Check the expected outcome of each full standard case")
    parser.add_argument("--observe", action="store_true", help="Request a density copy at each callback")
    args = parser.parse_args()
    if min(args.repeat, args.loads, args.constraints) < 1 or (args.updates is not None and args.updates < 1):
        parser.error("Counts must be positive")
    if "all" in args.cases and len(args.cases) != 1:
        parser.error("Use all on its own")
    if args.verify and (args.updates or args.loads != 8 or args.constraints != 8 or set(args.cases) & set(INDUSTRIAL)):
        parser.error("--verify needs full standard cases with the original load and constraint counts")
    if (args.devices or args.graph) and not args.gpu:
        parser.error("--devices and --graph require --gpu")
    if args.kcycle and (not args.gpu or args.devices):
        parser.error("--kcycle requires --gpu on one device")
    if args.fused_cg and not args.gpu:
        parser.error("--fused-cg requires --gpu")
    if args.no_solver_fallback and not (args.kcycle or args.fused_cg):
        parser.error("--no-solver-fallback requires --kcycle or --fused-cg")
    if args.assembled and (args.graph or args.devices or args.metal or args.kcycle or args.fused_cg):
        parser.error("These accelerators need matrix-free elasticity")
    logging.disable(logging.WARNING)
    failed = False
    code = source_id()
    for case in SCENARIOS if args.cases == ["all"] else args.cases:
        for trial in range(args.repeat):
            row = dict(case=case)
            try:
                # The STL importer prints mesh dimensions. Keep stdout JSON-only.
                with redirect_stdout(sys.stderr):
                    row = run(case, acceleration=args.acceleration, gpu=args.gpu, devices=args.devices, updates=args.updates,
                              load_count=args.loads, constraint_count=args.constraints,
                              graph=args.graph, kcycle=args.kcycle, fused_cg=args.fused_cg,
                              solver_fallback=not args.no_solver_fallback, metal=args.metal, profile=args.profile,
                              assembled=args.assembled, check=args.recheck, observe=args.observe,
                              warmup=args.warmup, record=row)
                if args.verify:
                    row["verification"] = verify(row)
            except (ValueError, RuntimeError, ArithmeticError, MemoryError, ImportError, OSError) as exc:
                row.update(status="failed", error=str(exc), exception=type(exc).__name__)
                failed = True
            probe = args.gpu or row.get("execution", {}).get("device") == "cuda"
            row.update(trial=trial, source_id=code, environment=topo.show_config(probe_gpu=probe))
            print(json.dumps(row, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
