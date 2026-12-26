from types import SimpleNamespace

import numpy as np
import pytest

from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.filter import build_filter
from pytopo3d.utils.metrics import calculate_compliance
from tests.test_gradient_check import _build
from tests.test_independent_fem import CASE, dense_solve, gauss_h8

SHAPE = (3, 4, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"nelx": 0},
        {"volfrac": 0},
        {"volfrac": 1.1},
        {"volfrac": np.nan},
        {"penal": 0.8},
        {"rmin": 0},
        {"tolx": -1},
        {"tolx": np.inf},
        {"maxloop": 0},
        {"history_frequency": 0, "save_history": True},
        {"support_mask": np.zeros(SHAPE, bool)},
        {"support_mask": np.ones(SHAPE, bool)},
        {"obstacle_mask": np.ones(SHAPE, bool)},
        {"obstacle_mask": np.zeros(SHAPE, int)},
        {"obstacle_mask": np.zeros((4, 3, 2), bool)},
        {"force_field": np.full(SHAPE + (3,), np.nan)},
        {"force_field": np.zeros(SHAPE + (3,))},
    ],
)
def test_reject_invalid_problem(change):
    with pytest.raises(ValueError):
        top3d(**dict(CASE, **change))


def test_no_effective_load():
    support = np.zeros(SHAPE, bool)
    support[1, 1, 1] = True
    force = np.zeros(SHAPE + (3,))
    force[1, 1, 1, 0] = 1.0
    with pytest.raises(ValueError):
        top3d(**CASE, support_mask=support, force_field=force)


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_bad_solver_result(value):
    ev, _, _, shape = _build(4, 3, 2, 1.6)
    ev.solver_func = lambda A, b: np.full(b.shape, value)
    with pytest.raises(RuntimeError):
        ev.evaluate(np.full(shape, 0.5), 3.0)


def test_sub_cell_radius():
    H, sums = build_filter(4, 3, 2, 1e-7)
    np.testing.assert_allclose(H.toarray() / sums[:, None], np.eye(24))


@pytest.mark.parametrize(
    "tolx,reason,frames", [(0.0, "maxloop", [0, 2, 3]), (0.9, "converged", [0, 1])]
)
def test_stop_and_off_cadence_history(tolx, reason, frames):
    result, hist = top3d(
        **dict(CASE, tolx=tolx), save_history=True, history_frequency=2, convergence_steps=1
    )
    assert hist["iteration_history"] == frames
    assert hist["stop_reason"] == reason
    np.testing.assert_array_equal(result, hist["density_history"][-1])


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_load_units_do_not_change_design(scale):
    f = np.zeros(SHAPE + (3,))
    f[0, -1, 0, 2] = -1
    normal = top3d(**CASE, force_field=f)
    other = top3d(**CASE, force_field=f * scale)
    np.testing.assert_allclose(normal, other, rtol=0, atol=0.002)
    assert other.mean() <= CASE["volfrac"] + 0.005


def test_metrics_match_external_work():
    rho = np.full(SHAPE, 0.45)
    _, force, u, _, _ = dense_solve(rho)
    assert calculate_compliance(rho, u, gauss_h8(0.3), 3.0) == pytest.approx(force @ u)


def test_inactive_volume_constraint():
    mask = np.zeros(SHAPE, bool)
    mask[1, 1, 0] = True
    rho = top3d(**dict(CASE, volfrac=1), obstacle_mask=mask)
    assert rho[mask] == 0
    assert 0.9 < rho[~mask].mean() < 1


def test_zero_design_does_not_inflate_oc_slack_bound():
    from pytopo3d.utils.oc_update import optimality_criteria_update

    x = np.array([0.0, 1.0])
    unit = np.ones(2)
    new, change = optimality_criteria_update(
        x, -unit, unit, 0.55, None, unit, 2, np.zeros(2, bool), 2
    )
    np.testing.assert_array_equal(new, x)
    assert change == 0


def test_explicit_empty_support_is_never_a_clamp():
    from pytopo3d.utils.assembly import build_supports

    with pytest.raises(ValueError, match="empty"):
        build_supports(4, 3, 2, 180, np.zeros(SHAPE, bool))


def test_custom_force_and_support_corners():
    from pytopo3d.utils.assembly import build_force_vector, build_supports

    force = np.zeros(SHAPE + (3,))
    force[1, 2, 0] = [1, -2, 3]
    fixed = np.zeros(SHAPE, bool)
    fixed[1, 2, 0] = True
    _, dofs = build_supports(4, 3, 2, 180, fixed)
    loads = build_force_vector(4, 3, 2, 180, force).reshape(-1, 3)
    nodes = [9, 10, 13, 14, 29, 30, 33, 34]
    np.testing.assert_array_equal(np.unique(dofs // 3), nodes)
    assert len(dofs) == 24
    np.testing.assert_array_equal(loads[nodes], np.tile([1, -2, 3], (8, 1)) / 8)
    np.testing.assert_array_equal(loads.sum(axis=0), [1, -2, 3])


def test_incomplete_gpu_stack(monkeypatch):
    from pytopo3d.utils import solver
    from pytopo3d.core import optimizer

    monkeypatch.setattr(optimizer, "HAS_CUPY", True)
    runtime = SimpleNamespace(getDeviceCount=lambda: 1)
    cuda = SimpleNamespace(runtime=runtime)
    monkeypatch.setattr(optimizer, "cp", SimpleNamespace(cuda=cuda), raising=False)
    monkeypatch.delitem(solver.solvers, "gpu", raising=False)
    with pytest.raises(RuntimeError, match="GPU solver unavailable"):
        top3d(**CASE, use_gpu=True, matrix_free=False)


def test_unrepresentable_load_has_actionable_error():
    force = np.full(SHAPE + (3,), 1e-170)
    with pytest.raises(ValueError, match="rescale"):
        top3d(**CASE, force_field=force)


def test_midrun_failure_preserves_requested_snapshots(monkeypatch):
    from pytopo3d.core import optimizer

    original = optimizer.ComplianceEvaluator.evaluate
    calls = 0

    def fail_on_third(self, rho, penal):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("failed solve")
        return original(self, rho, penal)

    monkeypatch.setattr(optimizer.ComplianceEvaluator, "evaluate", fail_on_third)
    with pytest.raises(RuntimeError, match="failed solve") as exc:
        top3d(**CASE, save_history=True, history_frequency=1, matrix_free=False)
    assert exc.value.history["iteration_history"] == [0, 1]
    assert exc.value.history["stop_reason"] == "failed"


@pytest.mark.parametrize("at_x", [0, -1])
def test_unsupported_boundary_nodes_are_diagnosed(at_x):
    mask = np.zeros(SHAPE, bool)
    mask[:, at_x, :] = True
    with pytest.raises(ValueError, match="designable"):
        top3d(**CASE, obstacle_mask=mask)


def test_distributed_force_on_masked_element_is_diagnosed():
    mask = np.zeros(SHAPE, bool)
    mask[1, 1, 1] = True
    force = np.zeros(SHAPE + (3,))
    force[1, 1, 1, 2] = -1
    with pytest.raises(ValueError, match="force_field"):
        top3d(**CASE, obstacle_mask=mask, force_field=force)


def test_oc_extreme_gain_ratio():
    from pytopo3d.utils.oc_update import optimality_criteria_update

    x = np.full(2, 0.5)
    new, _ = optimality_criteria_update(
        x, np.array([-1.0, -1e-100]), np.ones(2), 0.6, None, None, 2, np.zeros(2, bool), 2
    )
    assert new.sum() <= 1.2
    np.testing.assert_allclose(new, [0.7, 0.5], rtol=1e-6)


def test_oc_infeasible_move_limit():
    from pytopo3d.utils.oc_update import optimality_criteria_update

    with pytest.raises(ValueError, match="volume"):
        optimality_criteria_update(
            np.full(2, 0.9), -np.ones(2), np.ones(2), 0.3, None, None, 2, np.zeros(2, bool), 2
        )


def test_backend_exception_preserves_history(monkeypatch):
    from pytopo3d.core.optimizer import OptimizationError
    from pytopo3d.utils.solver import solvers

    class BackendError(Exception):
        pass

    solve = solvers["cpu"]
    calls = 0

    def fail_on_second(matrix, rhs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise BackendError("factorization failed")
        return solve(matrix, rhs)

    monkeypatch.setitem(solvers, "cpu", fail_on_second)
    with pytest.raises(OptimizationError, match="factorization failed") as exc:
        top3d(**CASE, save_history=True, history_frequency=1, matrix_free=False)
    assert exc.value.history["iteration_history"] == [0]
    assert exc.value.history["stop_reason"] == "failed"
    assert isinstance(exc.value.__cause__.__cause__, BackendError)


def test_oc_recovers_when_move_limit_permits():
    from pytopo3d.utils.oc_update import optimality_criteria_update

    new, _ = optimality_criteria_update(
        np.full(2, 0.6), -np.ones(2), np.ones(2), 0.5, None, None, 2, np.zeros(2, bool), 2
    )
    assert new.sum() <= 1
    np.testing.assert_allclose(new, 0.5, rtol=1e-6)
