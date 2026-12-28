"""Compare two complete runs of scripts.benchmark_scenarios --verify.

Example: python -m scripts.compare_scenarios reference.jsonl automatic.jsonl
Keep the timing report separate from acceptance of the numerical result.
"""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

from .benchmark_scenarios import verify


def read(path):
    results = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["case"], row["trial"]
        if key in results or row.get("status") != "measured" or row.get("verification") != verify(row):
            raise ValueError(f"Duplicate, incomplete or unverified trial {key}")
        results[key] = row
    if not results:
        raise ValueError("No measurements")
    return results


def compare(a, b):
    """Require the same problem, outcomes, binary mask and exported-part verdicts."""
    case = a["case"]

    def require(condition, field):
        if not condition:
            raise ValueError(f"{case} differs in {field}")

    def close(x, y, field):
        require(isfinite(x) and isfinite(y) and isclose(x, y, rel_tol=1e-4, abs_tol=1e-8), field)

    require(tuple(a["shape_xyz"]) == tuple(b["shape_xyz"]), "shape_xyz")
    for key in ("case", "trial", "problem_id", "mode", "update", "goal", "stop_reason",
                "limits_met", "connectivity", "mask_sha256", "verification"):
        require(a[key] == b[key], key)
    for key in ("objective", "volume_fraction", "compliance"):
        close(a[key], b[key], key)
    for key in ("rmin", "penal", "maxloop", "tolx", "projection", "projection_beta", "beta_continuation",
                "penal_continuation", "continuation_interval", "convergence_steps", "gain_tolerance", "gain_steps"):
        require(a["settings"][key] == b["settings"][key], key)
    require(a.get("cases", {}).keys() == b.get("cases", {}).keys(), "load cases")
    for name, x in a.get("cases", {}).items():
        y = b["cases"][name]
        for field in ("compliance", "deflection", "largest_displacement"):
            close(x[field], y[field], f"{name} {field}")

    def limits(left, right, key):
        require(len(left) == len(right), key)
        for x, y in zip(left, right):
            for field in ("name", "at_most", "met"):
                require(x[field] == y[field], f"{key} {x['name']} {field}")
            if x["value"] is None or y["value"] is None:
                require(x["value"] is y["value"], key)
            else:
                close(x["value"], y["value"], f"{key} {x['name']}")

    limits(a.get("limits", []), b.get("limits", []), "limits")
    x, y = a.get("recheck", {}), b.get("recheck", {})
    require(bool(x) == bool(y), "recheck")
    for key in ("status", "flags", "stl_flags"):
        require(x.get(key) == y.get(key), key)
    for key in ("binary_limits", "stl_limits"):
        require((key in x) == (key in y), key)
        limits(x.get(key, []), y.get(key, []), key)
    return {
        "case": case, "trial": a["trial"], "speedup": a["elapsed_s"] / b["elapsed_s"],
        "iteration_change": b["iterations"] - a["iterations"],
        "selected_update_change": b["returned_update"] - a["returned_update"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    a, b = read(args.reference), read(args.candidate)
    if a.keys() != b.keys():
        parser.error("Different cases or trial counts")
    for key in a:
        print(json.dumps(compare(a[key], b[key]), allow_nan=False))


if __name__ == "__main__":
    main()
