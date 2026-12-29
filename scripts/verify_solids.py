"""Run original optimizations, then test separate solid candidates and saved parts.

    python -m scripts.verify_solids all --acceleration auto
    python -m scripts.verify_solids limits --study --independent
"""

import argparse
import json
import logging
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import pytopo3d as topo

from .benchmark_scenarios import SCENARIOS, scenario
from .verify_general import arm


def constrained_arm(pitch):
    p = arm(pitch)
    p.limit_displacement(0.5, case="flight")
    p.limit_displacement(0.7, case="handling")
    return p


def run(name, acceleration="auto", study=False, independent=False):
    p, settings = scenario(name)
    result = topo.optimize(p, replace(settings, acceleration=acceleration))
    original = result.density.copy()
    gpu = result.execution.device == "cuda"
    before = topo.evaluate(p, result, use_gpu=gpu)
    candidate = topo.solid_design(p, result, use_gpu=gpu)
    report = candidate.report
    row = dict(case=name, device=result.execution.device, iterations=result.info["iterations"],
               stop=result.info["stop_reason"], binary=before.get("limits", []),
               original_flags=before["flags"], candidate=report)
    with TemporaryDirectory() as folder:
        designs = {"original": result.density}
        if candidate.density is not None:
            after = topo.evaluate(p, candidate.density, use_gpu=gpu)
            if not (after["binary"]["components"] == 1 and after["binary"]["load_path"]
                    and not after["binary"]["lost_support_patches"] and after["binary"]["status"] == "solved"
                    and all(item["met"] for item in after.get("limits", []))):
                raise AssertionError(f"{name}: a returned solid failed reanalysis")
            row["candidate_flags"] = after["flags"]
            designs["candidate"] = candidate.density
        if study and name == "limits":
            reserve = topo.solid_design(p, result, displacement_margin=.1, use_gpu=gpu)
            row["reserve"] = reserve.report
            if reserve.density is not None:
                designs["reserve"] = reserve.density
        for kind, field in designs.items():
            path = Path(folder) / f"{kind}.stl"
            export = topo.export_part if name == "limits" else topo.export_stl
            export(p, field, path)
            saved = topo.evaluate(p, path, use_gpu=gpu)
            row[kind + "_stl"] = dict(flags=saved["flags"], limits=saved.get("limits", []),
                                      mesh_limits=saved.get("mesh_limits", []), geometry=saved["stl"])
            if study and name == "limits":
                problems = (constrained_arm(2.5 / n) for n in range(1, 5))
                row[kind + "_mesh"] = topo.mesh_study(path, problems, independent=independent, use_gpu=gpu)
            if kind != "original":
                block = Path(folder) / f"{kind}-cells.stl"
                try:
                    topo.export_stl(p, field, block, cell_faces=True)
                except ValueError as exc:
                    row[kind + "_cells"] = dict(rejected=str(exc))
                else:
                    check = topo.evaluate(p, field, stl_path=block, use_gpu=gpu)
                    row[kind + "_cells"] = dict(flags=check["flags"], failed=check.failed_limits,
                                                 geometry=check["stl"])
                    if study and name == "limits":
                        problems = (constrained_arm(2.5 / n) for n in range(1, 5))
                        row[kind + "_cells_mesh"] = topo.mesh_study(
                            block, problems, independent=independent, use_gpu=gpu,
                        )
    if not np.array_equal(result.density, original):
        raise AssertionError("Original result changed")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=("all", *SCENARIOS))
    parser.add_argument("--acceleration", choices=("auto", "cpu", "cuda", "metal"), default="auto")
    parser.add_argument("--study", action="store_true")
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    for name in SCENARIOS if "all" in args.cases else args.cases:
        with redirect_stdout(sys.stderr):
            record = run(name, args.acceleration, args.study or args.independent, args.independent)
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
