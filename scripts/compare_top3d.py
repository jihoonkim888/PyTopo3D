"""Run from checkout with PYTHONPATH=. and the official Top3d 1.0 file.

Only the SHA256-pinned copy is run. The temporary instrumentation captures
state and replaces the final graphics call. No update or stopping rule changes.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

from pytopo3d.core.optimizer import top3d
from tests.test_gradient_check import _build

DIGEST = "60c16f15370eb0aadbabb8c438c7c8f8145a1af526839dc55b4cc370ffac947f"
PROBLEMS = [(30, 10, 2, 0.5, 3, 1.2), (12, 6, 8, 0.3, 3, 3)]


def instrument(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the original Top3d 1.0 release asset")
    source = data.decode().replace("\r\n", "\n")
    before = "    % OPTIMALITY CRITERIA UPDATE"
    after = "    % PRINT RESULTS"
    plot = "\nclf; display_3D(xPhys);"
    if any(source.count(s) != 1 for s in (before, after, plot)):
        raise ValueError("Unexpected source layout")
    return (
        source.replace(before, "    evaluated = xPhys;\n" + before)
        .replace(after, "    if loop == 1, first = xPhys; end\n" + after)
        .replace(
            plot,
            "\nsave('-mat7-binary','ref.mat','loop','c','dc','dv','evaluated','first','xPhys','change');",
        )
    )


def mapped(field):
    # MATLAB stores decreasing physical y, which becomes increasing Python z after reflection.
    return field.transpose(2, 1, 0)[:, :, ::-1]


def relative(observed, expected):
    return float(np.linalg.norm(observed - expected) / np.linalg.norm(expected))


def reference_update(x, dc, dv, volfrac, H, Hs, nele, mask, design_nele, **kwargs):
    """Diagnostic only. Replay the published OC rule on these unmasked CPU cases."""
    if mask.any() or kwargs.get("use_gpu") or nele != design_nele:
        raise ValueError("Only unmasked CPU comparisons are supported")
    lo, hi = 0.0, 1e9
    while (hi - lo) / (hi + lo) > 1e-3:
        mid = (hi + lo) / 2
        y = np.clip(x * np.sqrt(-dc / dv / mid), x - 0.2, x + 0.2).clip(0, 1)
        if ((H @ y.ravel(order="F")) / Hs).sum() > volfrac * nele:
            lo = mid
        else:
            hi = mid
    return y, np.max(abs(x - y))


def compare(source, octave, case, *, legacy_stop=False):
    nx, ny, nz, vf, p, r = case
    with tempfile.TemporaryDirectory() as work:
        Path(work, "top3d.m").write_text(source)
        expr = "top3d(" + ",".join(map(str, case)) + ")"
        subprocess.run(
            [octave, "-qf", "--eval", expr], cwd=work, check=True, stdout=subprocess.DEVNULL
        )
        ref = loadmat(Path(work, "ref.mat"))
    ev, _, _, _ = _build(nx, nz, ny, r)
    # Top3d prints the objective before its last update. Evaluate both fields
    # separately to distinguish solver agreement from differences due to OC.
    c, dc, dv = ev.evaluate(mapped(ref["evaluated"]), p)
    same = [
        relative(c, ref["c"].item()),
        relative(dc, mapped(ref["dc"])),
        relative(dv, mapped(ref["dv"])),
    ]
    final = mapped(ref["xPhys"])
    cf = ev.evaluate(final, p)[0]
    actual, history = top3d(
        nx, nz, ny, vf, p, r, 0.5, maxloop=200, tolx=0.01, save_history=True,
        history_frequency=1, preserve_loads=False, **({"convergence_steps": 1} if legacy_stop else {}),
    )
    diff = np.abs(actual - final)
    first = np.max(np.abs(history["density_history"][1] - mapped(ref["first"])))
    volume = abs(actual.mean() - final.mean())
    moved = float((diff > 0.05).mean())
    objective = relative(history["compliance"], cf)
    ok = (
        max(same) < 1e-7
        and first < 0.002
        and volume < 0.005
        and moved <= 0.02
        and objective < 0.01
        and ref["change"].item() <= 0.01
        and history["stop_reason"] == "converged"
    )
    print(
        json.dumps(
            dict(
                case=case,
                convergence_steps=history["convergence_steps"],
                same_state_relative_errors=same,
                first_max=first,
                iterations=[ref["loop"].item(), history["iterations"]],
                final_compliance=[cf, history["compliance"]],
                relative=objective,
                volume_delta=volume,
                moved_fraction=moved,
                binary_disagreement=int(np.count_nonzero((actual >= 0.5) != (final >= 0.5))),
                max_delta=diff.max(),
                passed=bool(ok),
            )
        ),
        flush=True,
    )
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument(
        "--reference-oc",
        action="store_true",
        help="Diagnostic run with the original OC rule in Python",
    )
    parser.add_argument(
        "--legacy-stop", action="store_true",
        help="Reproduce the one-update stopping rule (implied by --reference-oc)",
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    code = instrument(args.source)
    if args.reference_oc:
        print("Diagnostic only: reference OC in Python")
        with patch("pytopo3d.core.optimizer.optimality_criteria_update", reference_update):
            passed = [compare(code, args.octave, c, legacy_stop=True) for c in PROBLEMS]
    else:
        print("PyTopo3D OC", "legacy stop" if args.legacy_stop else "default stop")
        passed = [compare(code, args.octave, c, legacy_stop=args.legacy_stop) for c in PROBLEMS]
    raise SystemExit(0 if all(passed) else 1)
