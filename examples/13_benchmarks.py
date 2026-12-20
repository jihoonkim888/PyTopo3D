"""Build an auditable dataset of individual optimization runs."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import pytopo3d as topo


def run(name, folder, *, use_gpu=False, matrix_free=False, convergence_steps=3):
    problem, settings = topo.benchmark(name)
    settings = replace(settings, use_gpu=use_gpu, matrix_free=matrix_free, convergence_steps=convergence_steps)
    folder.mkdir(parents=True, exist_ok=False)
    problem.save(folder / "problem.json")
    (folder / "settings.json").write_text(json.dumps(asdict(settings), indent=2))
    with (folder / "history.jsonl").open("x", encoding="utf-8") as history:

        def record(state):
            # For a trajectory dataset, save state["density"] here as well.
            state.pop("density")
            history.write(json.dumps(state, allow_nan=False) + "\n")

        result = topo.optimize(problem, settings, callback=record)
    if use_gpu and "CuPy" not in result.info["solver"]:
        raise RuntimeError("Requested GPU unavailable")
    np.save(folder / "density.npy", result.density, allow_pickle=False)
    path = folder / "design.stl"
    try:
        result.export_stl(path)
    except ValueError as error:
        # A threshold can have no isosurface. Keep the density and the reason.
        report = topo.evaluate(problem, result, use_gpu=use_gpu, matrix_free=matrix_free)
        report["flags"].append("stl.export_failed")
        report["stl"] = {"status": "invalid_mesh", "error": str(error), "compliance": None}
        report["verification"] = topo.verification_summary(
            report, result.info["stop_reason"], require_stl=True
        )
    else:
        report = topo.evaluate(problem, result, stl_path=path, use_gpu=use_gpu, matrix_free=matrix_free)
    report["updates"] = result.info["iterations"]
    report["optimization_solver"] = result.info["solver"]
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(name, report["verification"]["optimization"], report["flags"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=topo.benchmarks(), default=["cantilever", "mbb"]
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--matrix-free", action="store_true", help="Requires --gpu")
    parser.add_argument("--convergence-steps", type=int, default=3,
                        help="Consecutive final updates within tolx (1 for historical runs)")
    args = parser.parse_args()
    for case in args.cases:
        run(case, args.out / case, use_gpu=args.gpu,
            matrix_free=args.matrix_free, convergence_steps=args.convergence_steps)
