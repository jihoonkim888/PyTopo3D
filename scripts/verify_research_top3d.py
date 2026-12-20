"""Evaluate two external Top3d 1.0 results with the public research API.

Run from a checkout with python -m scripts.verify_research_top3d /path/to/top3d.m.
By default this reproduces the archived one-update results, including a
failed shape check. With --current it checks the new default against the
development record. A zero exit means the selected record was reproduced.
Use scripts/compare_top3d.py for the separate acceptance test.
"""

import argparse
import json
import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pytopo3d as topo
from scripts.compare_top3d import PROBLEMS, instrument, mapped

# Top3d and Python iterations, final work and count of cells over 0.05.
# See docs/verification/top3d.md for the original protocol.
BASELINE = {
    (30, 10, 2): ((119, 67), (964.087836, 972.960024), 72),
    (12, 6, 8): ((98, 98), (4547.399297, 4547.899227), 0),
}
CURRENT = {
    (30, 10, 2): ((119, 121), (964.087836, 964.058501), 0),
    (12, 6, 8): ((98, 100), (4547.399297, 4546.846709), 0),
}


def external_run(source, octave, case):
    with tempfile.TemporaryDirectory() as work:
        Path(work, "top3d.m").write_text(source)
        expr = "top3d(" + ",".join(map(str, case)) + ")"
        subprocess.run(
            [octave, "-qf", "--eval", expr], cwd=work, check=True, stdout=subprocess.DEVNULL
        )
        return loadmat(Path(work, "ref.mat"))


def evaluate_case(case, ref, *, current=False):
    nx, ny, nz, vf, penal, radius = case
    problem = topo.Problem.from_cells(
        topo.Box(nx, nz, ny), volume_fraction=vf, preserve_loads=False
    )
    previous = topo.evaluate(problem, mapped(ref["evaluated"]), penal=penal)
    relative = abs(previous["physical"]["compliance"] / ref["c"].item() - 1)

    settings = topo.OptimizationSettings(
        rmin=radius, penal=penal, maxloop=200, tolx=0.01,
        save_history=True, history_frequency=1,
        **({} if current else {"convergence_steps": 1}),
    )
    actual = topo.optimize(problem, settings=settings)
    external = mapped(ref["xPhys"])
    reports = topo.compare(problem, {"top3d": external, "pytopo3d": actual}, penal=penal)
    work = [reports[key]["physical"]["compliance"] for key in ("top3d", "pytopo3d")]
    steps = (int(ref["loop"].item()), actual.info["iterations"])
    moved = int(np.count_nonzero(np.abs(external - actual.density) > 0.05))
    counts, compliance, cells = (CURRENT if current else BASELINE)[(nx, ny, nz)]
    matches = (
        relative < 1e-7
        and ref["change"].item() <= settings.tolx
        and actual.info["stop_reason"] == "converged"
        and np.allclose(work, compliance, rtol=1e-7, atol=0)
        and steps == counts
        and moved == cells
    )
    return {
        "case": case,
        "convergence_steps": settings.convergence_steps,
        "iterations_top3d_pytopo3d": steps,
        "same_state_relative_error": relative,
        "moved_cells": moved,
        "moved_fraction": moved / external.size,
        "original_shape_limit_passed": moved / external.size <= 0.02,
        "matches_recorded_run": bool(matches),
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--current", action="store_true", help="Replay the development default")
    args = parser.parse_args()
    logging.getLogger("pytopo3d").handlers[:] = [logging.StreamHandler()]
    logging.disable(logging.INFO)
    source = instrument(args.source)
    rows = [
        evaluate_case(case, external_run(source, args.octave, case), current=args.current)
        for case in PROBLEMS
    ]
    print(json.dumps(rows, allow_nan=False, indent=2))
    raise SystemExit(0 if all(row["matches_recorded_run"] for row in rows) else 1)


if __name__ == "__main__":
    main()
