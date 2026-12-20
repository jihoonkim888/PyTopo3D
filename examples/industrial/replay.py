"""Inspect the resolved README inputs or opt in to a full CUDA solve."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import pytopo3d as topo

if __package__:
    from .probes import inspect
else:
    from probes import inspect


ROOT = Path(__file__).resolve().parent
CASES = {"mount": "actuator_mount", "gripper": "vacuum_gripper"}


def exclusions(domain, case):
    """Reconstruct the access masks from socket positions and cell centres in mm."""
    x, y, z = [
        (origin + (np.arange(n) + 0.5) * domain.pitch).reshape(shape)
        for origin, n, shape in zip(
            domain.origin, domain.dimensions, [(1, -1, 1), (-1, 1, 1), (1, 1, -1)]
        )
    ]
    empty = np.zeros_like(domain.inside)
    for path in case["paths"]:
        kind = path["kind"]
        if kind == "pin":
            u, w = path["xy"]
            angle = np.deg2rad(18)
            # Eye insertion, rod sweep and access to the pin from both sides.
            empty |= (abs(y) < 14) & (np.hypot(x - u, np.minimum(z - w, 0)) < 19)
            gap = abs(z - w) * np.cos(angle) - (u - x) * np.sin(angle)
            empty |= (abs(y) < 14) & (x <= u) & (gap < 11)
            empty |= (abs(y) > 26) & (np.hypot(x - u, z - w) < 16)
        elif kind in ("socket", "pad socket", "flange socket"):
            u, v = path["xy"]
            radius = np.hypot(x - u, y - v)
            if kind == "socket":
                empty |= (radius < 10) & (z > 10)
            elif kind == "pad socket":
                empty |= (radius < 50) & (z > 60)
            else:
                empty |= (radius < 36) & (z < 252)
    return empty & domain.inside


def load_case(name):
    directory = ROOT / name
    case = json.loads((ROOT / "study-checks.json").read_text(encoding="utf-8"))[
        "cases"
    ][CASES[name]]
    problem = topo.Problem.load(directory / "problem.json")
    settings = topo.OptimizationSettings.load(directory / "settings.json")
    if problem.fingerprint() != case["fingerprint"]:
        raise ValueError("Unexpected problem for these probe locations")
    if not np.allclose(
        problem.resultant(free_only=True)[0], case["force"], atol=1e-8, rtol=0
    ):
        raise ValueError("Load resultant does not match the reference")
    if not np.array_equal(problem.excluded, exclusions(problem.domain, case)):
        raise ValueError("Socket or motion mask does not match the reference")
    return problem, settings, case


def solve(problem, settings, output):
    output.mkdir()
    result = topo.optimize(problem, settings)
    if np.any(result.density[problem.obstacle_mask]) or np.any(
        result.density[problem.solid_mask] != 1
    ):
        raise ValueError("Density violates a prescribed void or solid")
    np.save(output / "density.npy", result.density)
    stl = output / "design.stl"
    result.export_stl(stl)
    assessment = topo.evaluate(
        problem,
        result,
        stl_path=stl,
        use_gpu=settings.use_gpu,
        matrix_free=settings.matrix_free,
    )
    return stl, {
        "settings": asdict(settings),
        "optimizer": result.info,
        "assessment": assessment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--solve",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Run full optimization on a CUDA GPU",
    )
    mode.add_argument(
        "--probe",
        type=Path,
        metavar="STL",
        help="Check an existing export in the same world frame",
    )
    args = parser.parse_args()

    problem, settings, case = load_case(args.case)
    force, moment = problem.resultant()
    report = {
        "fingerprint": case["fingerprint"],
        "force_N": force.tolist(),
        "moment_N_mm": moment.tolist(),
        "excluded_cells": int(problem.excluded.sum()),
        "preserved_cells": int(problem.solid_mask.sum()),
        "budget_mm3": problem.budget * problem.domain.pitch**3,
    }
    print(json.dumps(report, indent=2), flush=True)
    stl = args.probe
    if args.solve:
        stl, analysis = solve(problem, settings, args.solve)
        report.update(analysis)
        print("Stop reason", report["optimizer"]["stop_reason"])
        print("Verification flags", report["assessment"]["flags"])
    if stl is None:
        return 0

    report["sha256"] = hashlib.sha256(stl.read_bytes()).hexdigest()
    report["probes"] = inspect(stl, case)
    print("Identical STL bytes to reference", report["sha256"] == case["sha256"])
    passed = True
    for name, checks in report["probes"].items():
        failed = [check for check in checks if not check["pass"]]
        print(name, len(checks) - len(failed), "of", len(checks))
        if failed:
            print(json.dumps(failed, indent=2))
            passed = False
    if args.solve:
        (args.solve / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        passed &= report["assessment"]["verification"]["verified"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
