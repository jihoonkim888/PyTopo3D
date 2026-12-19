"""Compare stopping diagnostics on common, unprojected CPU trajectories.

Run with python -m scripts.verify_stopping. This is a fixed-horizon study.
Compare hypothetical stop times only. The separate Top3d script tests each rule.
"""

import json

import numpy as np

from pytopo3d.core.physical import DensityMap
from pytopo3d.utils.oc_update import optimality_criteria_update
from scripts.compare_top3d import PROBLEMS
from tests.test_gradient_check import _build
from tests.test_release_cases import beam


def stationarity(x, dc, dv, volume, budget):
    """Minimize a dimensionless box/volume KKT residual over the multiplier.

    For g = (dc + lambda * dv) / max(abs(dc)), positive g is allowed
    at x=0, negative g at x=1. Weight violations by available movement.
    Include volume complementarity. Assumes primal feasibility, dc <= 0,
    dv > 0, a linear filter, no masks, and positive compliance.
    """
    scale = float(np.max(np.abs(dc)))
    if scale <= 0 or np.any(dv <= 0) or volume > budget + 1e-9:
        raise ValueError("Expected a feasible, nondegenerate unmasked control")
    grad = dc / scale
    low, high = 0.0, float(np.max(-grad / dv))
    # The positive and negative parts are monotone in opposite directions.
    for _ in range(48):
        mid = (low + high) / 2
        g = grad + mid * dv
        inc = max(float(np.max(x * g)), mid * abs(volume - budget) / x.size)
        dec = float(np.max(-(1 - x) * g))
        if inc < dec:
            low = mid
        else:
            high = mid
    return max(inc, dec)


def trajectory(ev, vf, power=3.0, horizon=200):
    x = np.full(ev.shape, vf)
    physical = DensityMap(ev.H, ev.Hs, ev.obstacle_mask, None, np)
    change = previous = None
    rows = []
    for step in range(horizon + 1):
        rho, _ = physical(x, 0.0)
        # evaluate already applies the filter adjoint to both gradients.
        compliance, dc, dv = ev.evaluate(rho, power)
        rows.append(dict(
            step=step, change=change, compliance=compliance,
            relative=None if not step else abs(compliance / previous - 1),
            kkt=stationarity(x, dc, dv, rho.sum(), vf * x.size),
        ))
        if step < horizon:
            previous = compliance
            x, change = optimality_criteria_update(
                x, dc, dv, vf, ev.H, ev.Hs, x.size, ev.obstacle_mask, x.size
            )
    return rows


def compare_rules(rows):
    def first(test, required=1):
        count = 0
        for row in rows[1:]:
            count = count + 1 if test(row) else 0
            if count == required:
                return row["step"]
        return None

    def small_change(row):
        return row["change"] <= 0.01

    return {
        **{f"steps_{n}": first(small_change, n) for n in (1, 2, 3, 5)},
        "objective": first(lambda r: r["relative"] <= 0.001),
        "both": first(lambda r: small_change(r) and r["relative"] <= 0.001),
        "kkt": first(lambda r: r["kkt"] <= 0.01),
    }


def rebounds(rows, stops, window=20):
    """Count-specific checks on the same trajectory, only with a full window."""
    result = {}
    for rule, step in stops.items():
        if rule.startswith("steps_"):
            result[rule] = (
                None if step is None or step + window >= len(rows)
                else any(row["change"] > 0.01 for row in rows[step + 1:step + 1 + window])
            )
    return result


def cases():
    for nx, ny, nz, vf, power, radius in PROBLEMS:
        yield f"top3d-{nx}", _build(nx, nz, ny, radius)[0], vf, power
    yield "mbb", beam(True)[0], 0.45, 3.0
    yield "cantilever", _build(12, 4, 6, 1.5)[0], 0.4, 3.0
    for fraction in (0.25, 0.35, 0.45, 0.55):
        yield f"beam-{fraction}", _build(16, 3, 8, 1.6)[0], fraction, 3.0


if __name__ == "__main__":
    for name, ev, vf, p in cases():
        trace = trajectory(ev, vf, p)
        stops = compare_rules(trace)
        record = dict(name=name, stops=stops, rebounds_20=rebounds(trace, stops), trace=trace)
        print(json.dumps(record, allow_nan=False), flush=True)
