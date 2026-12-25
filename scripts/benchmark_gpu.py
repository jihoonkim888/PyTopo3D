"""Time one fixed-workload probe per fresh process. Run from a checkout on Linux."""

import argparse
import json
import logging
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

import pytopo3d as topo


def inputs(case):
    if case == "box":
        problem = topo.Problem.from_cells(topo.Box(24, 12, 12), volume_fraction=0.35)
        return problem, topo.OptimizationSettings(rmin=2.5)
    if case in ("mount", "gripper"):
        folder = Path(__file__).resolve().parents[1] / "examples" / "industrial" / case
        return topo.Problem.load(
            folder / "problem.json"
        ), topo.OptimizationSettings.load(folder / "settings.json")
    return topo.benchmark(case)


def run(case, backend, updates, output=None):
    problem, settings = inputs(case)
    gpu = not backend.startswith("cpu")
    if gpu:
        import cupy as cp

        cp.cuda.Device().synchronize()

    # A timing fixture with a fixed budget, independent of the saved study.
    config = replace(
        settings,
        use_gpu=gpu,
        matrix_free=backend.endswith("matrix-free"),
        maxloop=updates,
        tolx=0.0,
    )
    states = []

    def record(state):
        if gpu:
            cp.cuda.Device().synchronize()
        states.append((perf_counter(), state["compliance"]))

    start = perf_counter()
    result = topo.optimize(problem, config, callback=record)
    if gpu:
        cp.cuda.Device().synchronize()
    elapsed = perf_counter() - start
    info = result.info
    if (
        gpu != ("CuPy" in info["solver"])
        or ("matrix-free" in info["solver"]) != config.matrix_free
    ):
        raise RuntimeError("Requested solver unavailable")
    if info["iterations"] != updates:
        raise RuntimeError("Early stop invalidates this timing comparison")
    if output:
        with Path(output).open("xb") as f:
            np.save(f, result.density, allow_pickle=False)
    return {
        "case": case,
        "problem_id": result.problem_id,
        "solver": info["solver"],
        "cells": int(result.density.size),
        "updates": info["iterations"],
        "stop": info["stop_reason"],
        "first_state_s": states[0][0] - start,
        "elapsed_s": elapsed,
        "median_update_s": float(np.median(np.diff([t for t, _ in states]))),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "cupy_pool_reserved_mib": cp.get_default_memory_pool().total_bytes() / 2**20
        if gpu
        else None,
        "initial_compliance": states[0][1],
        "compliance": info["compliance"],
        "residual": info["residual"],
        "volume_fraction": info["volume_fraction"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("box", "clearance", "mount", "gripper"))
    parser.add_argument("backend", choices=("cpu", "cpu-matrix-free", "assembled", "matrix-free"))
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--save", type=Path, help="Save final density to a new .npy")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    print(
        json.dumps(
            run(args.case, args.backend, args.updates, args.save), allow_nan=False
        )
    )
