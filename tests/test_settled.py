"""An optional stop once more updates hardly make the design stiffer."""

import numpy as np
import pytest

import pytopo3d as topo

CASE = dict(nelx=12, nely=4, nelz=5, volfrac=0.4, penal=3.0, rmin=1.5, disp_thres=0.5)


@pytest.fixture(scope="module")
def full():
    return topo.top3d(**CASE, save_history=True, history_frequency=1)


def first_small_gain(compliance, steps, tolerance, start=0):
    return next(
        n for n in range(start + steps, len(compliance)) if compliance[n - steps] / compliance[n] - 1 <= tolerance
    )


def test_off_by_default(full):
    _, info = full
    assert info["stop_reason"] == "converged" and info["gain_tolerance"] is None


def test_stops_on_the_same_path_at_the_first_small_gain(full):
    """The rule ends a run early. It must not change any design on the way."""
    _, info = full
    expected = first_small_gain(info["compliance_history"], 10, 0.01)
    assert expected < info["iterations"]
    rho, short = topo.top3d(**CASE, gain_tolerance=0.01, gain_steps=10, return_info=True)
    assert short["stop_reason"] == "settled" and short["iterations"] == expected
    np.testing.assert_array_equal(rho, info["density_history"][expected])
    assert short["compliance"] == info["compliance_history"][expected]
    plain = topo.top3d(**CASE, gain_tolerance=0.01, gain_steps=10)
    np.testing.assert_array_equal(plain, rho)


def test_the_usual_rule_comes_first(full):
    _, info = full
    _, same = topo.top3d(**CASE, gain_tolerance=0.0, gain_steps=1000, return_info=True)
    assert same["stop_reason"] == "converged" and same["iterations"] == info["iterations"]


def test_counts_only_the_final_stage():
    states = []
    _, info = topo.top3d(
        **CASE, projection=True, projection_beta=4.0, continuation_interval=5, gain_tolerance=0.5, gain_steps=3,
        return_info=True, callback=states.append,
    )
    # Stages start at updates 0, 5 and 10. Three more states are needed after that.
    assert info["stop_reason"] == "settled" and info["iterations"] == 13
    assert [s["projection_beta"] for s in states][9:11] == [2.0, 4.0]


def test_a_settled_design_can_exceed_the_volume_bound_after_thresholding():
    problem = topo.Problem(topo.Box(16, 4, 8), volume_fraction=0.5)
    problem.fix(problem.domain.faces("xmin"))
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -1))
    settings = topo.OptimizationSettings(projection=True, gain_tolerance=0.01, gain_steps=5)
    result = topo.optimize(problem, settings)
    report = topo.evaluate(problem, result)
    assert result.info["stop_reason"] == report["verification"]["optimization"] == "settled"
    assert report["flags"] == [] and report["physical_limits"][0]["met"]
    assert report["binary"]["volume_fraction"] > 0.5 * 1.001
    assert not report["limits"][0]["met"] and not report["verification"]["verified"]


@pytest.mark.parametrize("bad", [-0.1, 1.0, True, "0.1", np.nan])
def test_invalid_tolerance(bad):
    with pytest.raises(ValueError, match="gain_tolerance"):
        topo.top3d(**CASE, gain_tolerance=bad)


@pytest.mark.parametrize("bad", [0, 1.5, True])
def test_invalid_window(bad):
    with pytest.raises(ValueError, match="gain_steps"):
        topo.top3d(**CASE, gain_steps=bad)
