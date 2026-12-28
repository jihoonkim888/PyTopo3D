"""Stopping is based on updates, never on the history sampling rate."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core import optimizer
from scripts.verify_stopping import compare_rules, rebounds, stationarity


CASE = dict(nelx=4, nely=3, nelz=2, volfrac=0.45, penal=3., rmin=1.6, disp_thres=.5)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, np.bool_(True), np.inf, None, "3"])
def test_invalid_steps(bad):
    with pytest.raises(ValueError, match="convergence_steps"):
        topo.top3d(**CASE, convergence_steps=bad)


@pytest.mark.parametrize("cap", [6, 10])
def test_interrupted_streak_and_inclusive_threshold(monkeypatch, cap):
    # The 0.5 mm layer bracket dips below tolerance twice, then rebounds.
    changes = iter([.00968623, .00988976, .01008501, .01, .009, .008])
    original = optimizer.optimality_criteria_update

    def controlled_change(*args, **kwargs):
        return original(*args, **kwargs)[0], next(changes)

    monkeypatch.setattr(optimizer, "optimality_criteria_update", controlled_change)
    states = []
    rho, h = topo.top3d(
        **CASE, callback=states.append, save_history=True, history_frequency=5, maxloop=cap
    )
    assert [s["stable_steps"] for s in states] == [0, 1, 2, 0, 1, 2, 3]
    assert h["stable_steps"] == h["convergence_steps"] == 3
    assert h["stop_reason"] == "converged" and h["iterations"] == 6
    assert h["iteration_history"] == [0, 5, 6]
    assert h["change_history"] == [None, .009, .008]
    assert h["stable_steps_history"] == [0, 2, 3]
    assert not h["fixed_design"]
    np.testing.assert_array_equal(rho, states[-1]["density"])
    np.testing.assert_array_equal(rho, h["density_history"][-1])


@pytest.mark.parametrize("cap,reason", [(8, "maxloop"), (10, "maxloop"), (11, "converged")])
def test_streak_only_in_final_stage(cap, reason):
    states = []
    _, h = topo.top3d(
        **CASE, projection=True, penal_continuation=True, continuation_interval=2,
        tolx=2., save_history=True, history_frequency=1, maxloop=cap, callback=states.append,
    )
    assert h["iterations"] == cap and h["stop_reason"] == reason
    assert [s["stable_steps"] for s in states] == [max(0, i - 8) for i in range(cap + 1)]
    assert h["stable_steps_history"] == [s["stable_steps"] for s in states]


@pytest.mark.parametrize("last,reason", [(.010000025, "maxloop"), (.009999988, "converged")])
def test_unrounded_change_at_budget(monkeypatch, last, reason):
    changes = iter([.009799, .009901, last])
    original = optimizer.optimality_criteria_update

    def controlled_change(*args, **kwargs):
        return original(*args, **kwargs)[0], next(changes)

    monkeypatch.setattr(optimizer, "optimality_criteria_update", controlled_change)
    _, info = topo.top3d(**CASE, maxloop=3, return_info=True)
    assert info["stop_reason"] == reason
    assert info["change"] == last
    assert info["stable_steps"] == (3 if last <= .01 else 0)


def test_diagnostic_rebounds_need_full_followup():
    changes = [None, .01, .009, .011, .009, .009, .009, .01, .01]
    rows = [dict(step=i, change=c, relative=0., kkt=0.) for i, c in enumerate(changes)]
    stops = compare_rules(rows)
    assert stops["steps_3"] == 6
    assert rebounds(rows, stops, window=2) == {
        "steps_1": True, "steps_2": True, "steps_3": False, "steps_5": None,
    }


def test_partial_streak_does_not_verify():
    problem, _ = topo.benchmark("mbb")
    cfg = topo.OptimizationSettings(maxloop=2, tolx=2., convergence_steps=4)
    result = topo.optimize(problem, cfg)
    assert result.info["stable_steps"] == 2
    assert result.info["convergence_steps"] == 4
    assert result.info["stop_reason"] == "maxloop"
    report = topo.evaluate(problem, result)
    assert report["verification"]["optimization"] == "maxloop"
    assert not report["verification"]["verified"]


def test_plain_result_and_one_step_compatibility():
    # With loose tolx, three steps must still match exactly three forced updates.
    a = topo.top3d(**CASE, tolx=1.)
    b = topo.top3d(**CASE, tolx=0., maxloop=3)
    np.testing.assert_array_equal(a, b)
    old, h = topo.top3d(**CASE, tolx=1., convergence_steps=np.int64(1), return_info=True)
    np.testing.assert_array_equal(old, topo.top3d(**CASE, maxloop=1, tolx=0.))
    assert h["iterations"] == h["stable_steps"] == h["convergence_steps"] == 1
    json.dumps(h, allow_nan=False)


def test_top3d_cantilever_final_state():
    # Identical inputs to the 30 x 10 x 2 external control, with axes mapped.
    # The exact first crossing depends on the sparse solver and BLAS kernels.
    states = []
    _, info = topo.top3d(
        30, 2, 10, .5, 3., 1.2, .5, preserve_loads=False, maxloop=200,
        return_info=True, callback=states.append,
    )
    assert info["stop_reason"] == "converged"
    assert info["stable_steps"] == 3
    assert all(s["change"] <= .01 for s in states[-3:])
    # A one-step dip must not end this run. Test that exact event independently
    # of whether a particular BLAS kernel encounters it on this problem.
    for i, state in enumerate(states[1:-1], 1):
        if state["change"] <= .01 < states[i + 1]["change"]:
            assert states[i + 1]["stable_steps"] == 0
    assert info["compliance"] == pytest.approx(964.058501, rel=1e-5)
    with np.load(Path(__file__).parent / "data/v040_cantilevers.npz") as ref:
        # The old first-crossing design and the new terminal design differ.
        assert np.count_nonzero(abs(ref["n30"][-1] - states[-1]["density"]) > .05) > 0


def test_cli_records_stopping_rule(tmp_path):
    cli = Path(__file__).parents[1] / "main.py"
    args = [sys.executable, str(cli), "--nelx", "4", "--nely", "3", "--nelz", "2",
            "--volfrac", "0.45", "--tolx", "1", "--maxloop", "2", "--convergence-steps"]
    subprocess.run([*args, "2"], check=True, cwd=tmp_path)
    path, = tmp_path.rglob("metrics.json")
    metrics = json.loads(path.read_text())
    assert metrics["convergence_steps"] == metrics["stable_steps"] == metrics["iterations"] == 2
    assert metrics["stop_reason"] == "converged"
    bad = subprocess.run([*args, "0"], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode != 0 and "--convergence-steps" in bad.stderr


def test_stationarity_diagnostic_respects_bounds_and_load_scaling():
    x = np.array([0., .5, 1.])
    dv = np.ones_like(x)
    for scale in (1e-5, 1., 1e5):
        assert stationarity(x, -scale * np.array([1., 2., 3.]), dv, 1.5, 1.5) < 1e-12
        assert stationarity(x, -scale * np.array([3., 2., 1.]), dv, 1.5, 1.5) > .1
        assert stationarity(x, -scale * np.array([1., 2., 3.]), dv, 1.5, 2.) > .01


def test_reload_pre_streak_settings(tmp_path):
    from dataclasses import asdict, replace

    p, cfg = topo.benchmark("mbb")
    path = tmp_path / "settings.json"
    old = asdict(cfg)
    # Construct the pre-auto schema, which had an explicit CPU default.
    old.pop("acceleration")
    old.pop("solver")
    old["use_gpu"] = False
    path.write_text(json.dumps(old))
    assert topo.OptimizationSettings.load(path) == replace(cfg, matrix_free=False, use_gpu=False)
    del old["convergence_steps"]
    path.write_text(json.dumps(old))
    legacy = topo.OptimizationSettings.load(path)
    assert legacy.convergence_steps == 1
    assert topo.optimize(p, legacy).info["iterations"] == 40
    path.write_text("[]")
    with pytest.raises(ValueError, match="settings"):
        topo.OptimizationSettings.load(path)


def test_stationarity_on_filtered_design_gradient():
    from pytopo3d.core.physical import DensityMap
    from tests.test_gradient_check import _build

    # In a one-cell-wide bar loaded axially on the free face the energy is
    # uniform. Poisson contraction would perturb this near the clamp.
    from pytopo3d.utils.stiffness import lk_H8
    ev, H, Hs, shape = _build(4, 1, 1, 1.5)
    ev.KE = lk_H8(0.)
    ev.F[:] = 0
    nodes = np.arange(ev.ndof // 3).reshape((2, 5, 2), order="F")
    ev.F[3 * nodes[:, -1, :]] = .25
    x = np.full(shape, .5)
    rho, _ = DensityMap(H, Hs, ev.obstacle_mask, None, np)(x, 0.)
    _, dc, dv = ev.evaluate(rho, 3.)
    assert np.ptp(dv) > 0.01
    assert stationarity(x, dc, dv, rho.sum(), 2.) < 1e-10
