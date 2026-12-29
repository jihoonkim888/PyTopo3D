"""Real CUDA parity of MMA responses, adjoints and case distribution."""

import os
from dataclasses import replace

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core.general import Model, State
from scripts.benchmark_scenarios import SCENARIOS, scenario
from tests.test_general import (
    STEEL, arm, check_best_design, check_cut_off, check_gradient, check_intermediate_design, two_loads,
)

cp = pytest.importorskip("cupy")
try:
    count = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    count = 0
pytestmark = pytest.mark.skipif(not count, reason="CUDA device required")


@pytest.fixture(params=[False, True], ids=["standard", "fused"])
def cuda(request):
    return topo.OptimizationSettings(use_gpu=True, cuda_fused_cg=request.param, cuda_solver_fallback=not request.param)


@pytest.mark.parametrize("name", ["loads", "constraints", "active", "worst", "shape", "projection"])
def test_auto_and_replay_on_cuda(name, monkeypatch):
    # The caller has already allocated these CUDA devices for the test suite.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES") or "0")
    p, s = scenario(name)
    s = replace(s, maxloop=3)
    result = topo.optimize(p, s)
    assert result.execution.device == "cuda" and result.info["cuda_environment"]["devices"]
    if name == "shape":
        assert result.execution.method == "standard"
    if name == "loads":
        assert result.info["reuse_counts"]["load"] > 0
    if name == "constraints":
        assert result.info["reuse_counts"]["adjoint"] > 0
    again = topo.optimize(p, result.execution.to_settings())
    assert again.execution.method == result.execution.method
    reference = topo.optimize(p, replace(s, use_gpu=True))
    np.testing.assert_allclose(result.density, reference.density, atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(result.density, again.density, atol=1e-5)


def test_repeat_disconnected_shape_on_the_same_device():
    p, s = scenario("shape")
    settings = replace(s, use_gpu=True, cuda_graph=True)
    first = topo.optimize(p, settings)
    again = topo.optimize(p, settings)
    for result in (first, again):
        assert result.info["stop_reason"] == "converged"
        assert not result.info["connectivity"]["load_path"]
    assert first.info["iterations"] == again.info["iterations"]
    np.testing.assert_array_equal(first.density >= 0.5, again.density >= 0.5)


@pytest.mark.skipif(count < 2, reason="needs two CUDA devices")
def test_distributed_basis_replays_on_the_requested_devices():
    p, s = scenario("loads")
    settings = replace(s, acceleration="cuda", maxloop=3, cuda_devices=(1, 0))
    result = topo.optimize(p, settings)
    assert result.info["reuse_counts"]["load"] > 0
    assert all(result.info["rhs_by_device"])
    assert result.execution.to_settings().cuda_devices == (1, 0)
    ref = topo.optimize(p, replace(s, use_gpu=False, maxloop=3))
    np.testing.assert_allclose(result.density, ref.density, atol=1e-6)


def test_each_rhs_has_its_own_scale_and_start(cuda):
    p = two_loads(size=(7, 5, 4))
    model = Model(p, cuda)
    reference = Model(p, topo.OptimizationSettings(matrix_free=False))
    modulus = np.random.default_rng(92).uniform(0.2, 1, p.domain.shape) * model.ev.E0
    loads = [*model.forces, 1e-12 * model.forces[0], np.zeros_like(model.forces[0])]
    solved = reference.ev.respond(modulus, loads, [None] * 4)
    prepared = model.ev.prepare(modulus)
    fields = prepared(loads, [None] * 4)
    assert len(model.ev.residuals) == 4 and model.ev.residuals[-1] == 0
    assert model.ev.residual < 1e-7
    verify = model.ev.load_checker(modulus)
    assert verify(loads[0], fields[0]) is not None
    repeated = (loads * 3)[:10]
    candidates = (fields * 3)[:10]
    candidates[-1] = -candidates[-1]
    checked = verify.batch(repeated, candidates)
    assert checked == [verify(f, u) for f, u in zip(repeated, candidates)]
    assert checked[-1] is None
    modulus *= 2
    with pytest.raises(ValueError, match="prepared modulus"):
        model.ev.load_checker(modulus)
    other = model.ev.prepare(modulus)(loads, [None] * 4)
    with pytest.raises(ValueError, match="different design"):
        verify(loads[0], fields[0])
    again = prepared(loads[::-1], fields)
    for u, v, w, twice in zip(solved, fields, again[::-1], other):
        for got in (v, w, 2 * twice):
            np.testing.assert_allclose(got, u, atol=1e-7 * np.abs(u).max())
    for i in (0, 1):
        actual = model.ev.mutual_energy(fields[i], fields[0])
        expected = reference.ev.mutual_energy(solved[i], solved[0])
        np.testing.assert_allclose(actual, expected, atol=1e-7 * np.abs(expected).max())


def test_adjoint_and_gravity_against_direct(cuda):
    p = two_loads(size=(6, 4, 5), material=topo.materials["PLA"])
    p.gravity("-z", acceleration=2e6)
    rho = np.random.default_rng(5).uniform(0.3, 1.0, p.domain.shape)
    direct = State(Model(p, topo.OptimizationSettings(matrix_free=False)), rho, 3.0, {})
    accelerated = State(Model(p, cuda), rho, 3.0, {})
    for case in direct.cases:
        for key in ("compliance", "deflection", "largest_displacement"):
            value, slope = getattr(accelerated, key)(case)
            ref, grad = getattr(direct, key)(case)
            assert value == pytest.approx(ref, rel=1e-6)
            np.testing.assert_allclose(slope, grad, atol=1e-6 * np.abs(grad).max())


@pytest.mark.parametrize("name,fused", [(name, False) for name in SCENARIOS] + [
    (name, True) for name in SCENARIOS if name not in {"oc", "projection", "passive", "stl", "shape"}
])
def test_registered_cuda_updates(name, fused):
    p, s = scenario(name)
    s = replace(s, maxloop=3)
    cpu = topo.optimize(p, replace(s, use_gpu=False))
    gpu = topo.optimize(p, replace(s, use_gpu=True, cuda_fused_cg=fused,
                                   cuda_graph=fused, cuda_solver_fallback=not fused))
    if fused:
        report = gpu.info["cuda_fused_cg"]
        assert not report["fallback_allowed"] and not report["retries"]
        assert report["max_residual"] <= report["target"] == 1e-9
        assert report["max_accepted_work_error"] <= report["target"]
        assert report["cg_iterations"] > 0 and report["refinements"] >= 0
        assert gpu.info["cuda_graph"] > 0
        assert report["accepted"] > 0 and "fused CG" in gpu.info["solver"]
    else:
        assert "cuda_fused_cg" not in gpu.info
    assert "CuPy" in gpu.info["solver"] and gpu.info["residual"] <= 1e-4
    assert gpu.info.get("update", "OC") == cpu.info.get("update", "OC")
    if "cases" in cpu.info:
        assert gpu.info["rhs_by_device"][0] > 0
        assert gpu.info["cases"].keys() == cpu.info["cases"].keys()
        for case, row in cpu.info["cases"].items():
            for key in ("deflection", "compliance", "largest_displacement"):
                assert gpu.info["cases"][case][key] == pytest.approx(row[key], rel=1e-4, abs=1e-6)
    key = "objective" if "objective" in cpu.info else "compliance"
    assert gpu.info[key] == pytest.approx(cpu.info[key], rel=1e-4, abs=1e-6)
    for a, b in zip(cpu.info.get("limits", []), gpu.info.get("limits", []), strict=True):
        assert (a["name"], a["met"]) == (b["name"], b["met"])
        assert a["value"] == pytest.approx(b["value"], rel=1e-4)
    np.testing.assert_allclose(gpu.density, cpu.density, atol=0.002, rtol=0)


@pytest.mark.skipif(count < 2, reason="Two CUDA devices required")
def test_distribute_primal_and_adjoint(cuda):
    p = two_loads()
    p.limit_displacement(10.0)
    s = replace(cuda, maxloop=3, cuda_graph=True)
    one = topo.optimize(p, s)
    two = topo.optimize(p, replace(s, cuda_devices=(0, 1)))
    assert all(n > 0 for n in two.info["rhs_by_device"])
    assert sum(two.info["rhs_by_device"]) == sum(one.info["rhs_by_device"])
    assert two.info["analysis_counts"]["adjoint"] > 0
    if cuda.cuda_fused_cg:
        summary = two.info["cuda_fused_cg"]
        assert len(summary["devices"]) == 2 and not summary["retries"]
        for role in ("load", "adjoint"):
            total = sum(d["roles"].get(role, {}).get("accepted", 0) for d in summary["devices"])
            assert total == two.info["analysis_counts"][role]
    np.testing.assert_allclose(two.density, one.density, atol=1e-6)


def test_binary_limit_recheck_runs_on_cuda():
    p = two_loads()
    p.limit_displacement(10.0)
    full = np.ones(p.domain.shape)
    cpu = topo.evaluate(p, full)
    gpu = topo.evaluate(p, full, use_gpu=True)
    assert "CuPy" in gpu["limit_solver"]
    for a, b in zip(cpu["limits"], gpu["limits"], strict=True):
        assert a["name"] == b["name"] and a["met"] == b["met"]
        assert a["value"] == pytest.approx(b["value"], rel=1e-5)


def test_impossible_bound_is_rejected_before_mma():
    p = two_loads(None)
    p.limit_displacement(1e-6)
    with pytest.raises(ValueError, match="Even the full part"):
        topo.optimize(p, topo.OptimizationSettings(use_gpu=True))


@pytest.mark.parametrize("weighted", [False, True])
def test_finished_problem_releases_gpu_buffers(weighted, cuda):
    p = two_loads()
    if weighted:
        p.combine_cases("sum", down=3, side=1)
    s = replace(cuda, maxloop=1, cuda_graph=True)
    pool = cp.get_default_memory_pool()
    topo.optimize(p, s)
    before = pool.used_bytes()
    for _ in range(3):
        topo.optimize(p, s)
    # Cached blocks in the pool are fine. No live hierarchy should accumulate.
    assert pool.used_bytes() <= before


@pytest.mark.parametrize("case", ["oc", "named", "worst"])
def test_captured_cycle_across_design_changes(case):
    p, s = scenario(case)
    with cp.cuda.Stream(non_blocking=True):
        s = replace(s, maxloop=3, use_gpu=True)
        ref = topo.optimize(p, s)
        graph = topo.optimize(p, replace(s, cuda_graph=True))
    assert graph.info["cuda_graph"] > 0
    assert graph.info["residual"] < 1e-4
    np.testing.assert_allclose(graph.density, ref.density, atol=0.002, rtol=0)


def test_cuda_differences_include_weight_torque_surfaces_and_user_adjoints(cuda):
    p = arm(size=(6, 4, 5), material=STEEL)
    p.force(p.domain.faces("xmax"), total=(1, 2, -10))
    p.torque(p.domain.faces("xmax"), (10, 0, 0))
    p.gravity("-z", acceleration=2e6)
    p.limit_displacement(1, where=p.domain.faces("ymax"), direction=(1, 2, 0.5))
    face = p._limits[0]

    def custom(state):
        u = state.displacement()
        answer = (u**4).sum() + state.density.sum(), state.derivative(4 * u**3) + 1
        u.fill(np.nan)
        state.density.fill(np.nan)
        assert np.isfinite(state.displacement()).all() and np.isfinite(state.density).all()
        return answer

    for response in (
        State.compliance, State.deflection, State.largest_displacement,
        lambda state: state._surface_displacement(face["share"], face["direction"]), custom,
    ):
        check_gradient(p, response, use_gpu=True, tolerance=1e-5, cuda_fused_cg=cuda.cuda_fused_cg)


def test_rigid_motion_cannot_change_mutual_energy():
    p = two_loads(size=(4, 3, 2))
    model = Model(p, topo.OptimizationSettings(use_gpu=True))
    a, b = np.indices(model.forces[0].shape)[-1].astype(float), model.forces[0]
    z, y, x = np.indices(a.shape[1:])
    rigid = (np.stack((-y, x, np.zeros_like(z))) + 1.0) * 2**32
    expected = model.ev.mutual_energy(a, b)
    np.testing.assert_allclose(model.ev.mutual_energy(a + rigid, b), expected, atol=1e-12)
    np.testing.assert_allclose(model.ev.mutual_energy(b, a + rigid), expected, atol=1e-12)


def test_best_feasible_and_intermediate_design_on_cuda():
    check_best_design(use_gpu=True)
    check_intermediate_design(use_gpu=True)


def test_cut_off_recovers_a_measured_design_on_cuda():
    check_cut_off((10, 3, 8), 5, True, (17, 21, 26), use_gpu=True)


def test_tie_and_switch_on_cuda(cuda):
    from tests.test_several_loads import check_worst_switch

    check_worst_switch(cuda)


def test_exception_in_a_user_derivative_keeps_the_cause():
    p = two_loads(size=(5, 3, 3))

    def response(state):
        u = state.displacement("side")
        state.derivative(u, "side")
        raise ValueError("user response failed")

    p.minimize(response)
    with pytest.raises(RuntimeError, match="user response failed") as failure:
        topo.optimize(p, topo.OptimizationSettings(use_gpu=True))
    assert isinstance(failure.value.__cause__, ValueError)


@pytest.mark.skipif(count < 2, reason="needs two CUDA devices")
def test_replay_when_only_one_worker_can_capture_a_graph(monkeypatch):
    from pytopo3d.core import _cuda_graph

    capture = _cuda_graph.capture

    def capture_on_first_device(root):
        if cp.cuda.Device().id == 1:
            raise _cuda_graph.GraphUnsupported("capture unavailable")
        return capture(root)

    monkeypatch.setattr(_cuda_graph, "capture", capture_on_first_device)
    p = two_loads()
    settings = topo.OptimizationSettings(
        maxloop=2, use_gpu=True, cuda_devices=(0, 1), cuda_graph=True, cuda_graph_fallback=True,
    )
    first = topo.optimize(p, settings)
    second = topo.optimize(p, first.execution.to_settings())
    for result in (first, second):
        assert result.info["cuda_graph"] > 0
        assert result.info["cuda_graph_fallback"] == {1: "capture unavailable"}
    np.testing.assert_allclose(first.density, second.density, atol=1e-10)


@pytest.mark.parametrize("case", ["passive", "named"])
def test_graph_fallback_requires_consent_and_records_the_cause(monkeypatch, case):
    from pytopo3d.core import _cuda_graph

    p, s = scenario(case)
    s = replace(s, maxloop=2, use_gpu=True)
    reference = topo.optimize(p, s)
    s = replace(s, cuda_graph=True)

    def reject(root):
        raise _cuda_graph.GraphUnsupported("capture unavailable")

    monkeypatch.setattr(_cuda_graph, "capture", reject)
    with pytest.raises(RuntimeError, match="capture unavailable"):
        topo.optimize(p, s)
    explicit = replace(s, cuda_graph_fallback=True)
    actual = topo.optimize(p, explicit)
    assert actual.info["cuda_graph"] == 0 and "CuPy" in actual.info["solver"]
    assert actual.info["cuda_graph_fallback"] == {cp.cuda.Device().id: "capture unavailable"}
    np.testing.assert_allclose(actual.density, reference.density, atol=1e-10)

    def no_space(root):
        raise MemoryError("allocation failed")

    monkeypatch.setattr(_cuda_graph, "capture", no_space)
    with pytest.raises((RuntimeError, MemoryError), match="allocation failed"):
        topo.optimize(p, explicit)


def test_repeat_limits_and_backend_error_are_visible(monkeypatch):
    from pytopo3d.core import _multigrid

    p = two_loads(size=(5, 2, 3))
    p.limit_displacement(1, case="side")
    p.limit_displacement(1, case="side")
    p.limit_displacement(1e-8, case="side")
    s = topo.OptimizationSettings(maxloop=2, use_gpu=True)
    with pytest.warns(UserWarning, match="does not meet"):
        result = topo.optimize(p, s)
    limits = result.info["limits"]
    assert len(limits) == 4 and limits[1]["value"] == limits[2]["value"]
    assert not limits[-1]["met"]

    def fail(*args, **kwargs):
        raise RuntimeError("forced CUDA residual failure")

    monkeypatch.setattr(_multigrid, "solve", fail)
    with pytest.raises(RuntimeError, match="forced CUDA residual failure"):
        topo.optimize(p, s)


@pytest.mark.parametrize("devices", [None, (0, 1)])
@pytest.mark.parametrize("history", [False, True])
def test_auto_replays_standard_after_all_initial_solves_retry(devices, history, monkeypatch):
    from pytopo3d.core._fused_cg import FusedCG
    from pytopo3d.core._kcycle import _Rejected

    if devices and count < 2:
        pytest.skip("Two CUDA devices required")
    monkeypatch.setattr("pytopo3d.acceleration._benchmarked", lambda *_: True)
    p = two_loads()
    p.self_supporting("+z")
    p.min_thickness(4.0)
    s = topo.OptimizationSettings(acceleration="cuda", cuda_devices=devices, maxloop=3,
                                  save_history=history, history_frequency=1)
    attempts = []

    def reject(self):
        attempts.append(self)
        raise _Rejected("test rejection")

    monkeypatch.setattr(FusedCG, "solve_rhs", reject)
    result = topo.optimize(p, s)
    assert len(attempts) == 2
    assert result.info["cuda_fused_cg_trial"]["retries"] == {"test rejection": 2}
    assert "cuda_fused_cg" not in result.info and "fused" not in result.info["solver"]
    assert result.execution.method == "standard"
    replay = topo.optimize(p, result.execution.to_settings())
    assert len(attempts) == 2 and "cuda_fused_cg_trial" not in replay.info
    assert result.info["analysis_counts"] == replay.info["analysis_counts"]
    np.testing.assert_array_equal(result.density, replay.density)
    if history:
        np.testing.assert_array_equal(result.info["density_history"], replay.info["density_history"])
        np.testing.assert_array_equal(result.info["objective_history"], replay.info["objective_history"])

    # Explicit experimental runs must keep trying the requested method.
    for pinned in (
        replace(s, solver=topo.SolverSettings(method="fused_cg", graph=True)),
        replace(s, acceleration="auto", use_gpu=True, cuda_fused_cg=True),
    ):
        forced = topo.optimize(p, pinned)
        assert forced.execution.method == "fused_cg"
        assert forced.info["cuda_fused_cg"]["retries"]["test rejection"] > 2
    with pytest.raises(RuntimeError, match="retry disabled"):
        topo.optimize(p, replace(s, solver=topo.SolverSettings(fallback=False)))


def test_auto_keeps_fused_after_partial_initial_retry(monkeypatch):
    from pytopo3d.core._fused_cg import FusedCG
    from pytopo3d.core._kcycle import _Rejected

    monkeypatch.setattr("pytopo3d.acceleration._benchmarked", lambda *_: True)
    solve = FusedCG.solve_rhs

    def reject_once(self):
        if not self.retries:
            raise _Rejected("test rejection")
        return solve(self)

    monkeypatch.setattr(FusedCG, "solve_rhs", reject_once)
    s = topo.OptimizationSettings(acceleration="cuda", maxloop=2)
    r = topo.optimize(two_loads(), s)
    assert r.execution.method == "fused_cg" and "cuda_fused_cg_trial" not in r.info
    assert r.info["cuda_fused_cg"]["retries"] == {"test rejection": 1}
    assert r.info["cuda_fused_cg"]["accepted"] > 1


def test_auto_counts_preliminary_full_part_before_initial_retries(monkeypatch):
    from pytopo3d.core._fused_cg import FusedCG
    from pytopo3d.core._kcycle import _Rejected

    monkeypatch.setattr("pytopo3d.acceleration._benchmarked", lambda *_: True)
    solve = FusedCG.solve_rhs

    def accept_full_part_only(self):
        if self.accepted:
            raise _Rejected("after full part")
        return solve(self)

    monkeypatch.setattr(FusedCG, "solve_rhs", accept_full_part_only)
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(10.0)
    r = topo.optimize(p, topo.OptimizationSettings(acceleration="cuda", maxloop=2))
    assert r.execution.method == "fused_cg"
    summary = r.info["cuda_fused_cg"]
    assert summary["accepted"] == 1
    assert summary["devices"][0]["roles"]["adjoint"]["retried"] > 0


def test_fused_retry_is_per_rhs_and_never_masks_driver_failures(monkeypatch):
    from pytopo3d.core._kcycle import _Rejected

    p = two_loads(size=(6, 4, 3))
    s = topo.OptimizationSettings(use_gpu=True, cuda_fused_cg=True, cuda_graph=True)
    model = Model(p, s)
    ref = Model(p, replace(s, cuda_fused_cg=False))
    modulus = np.full(p.domain.shape, 0.6 * model.ev.E0)
    loads = model.forces
    starts = [None] * len(loads)
    expected = ref.ev.prepare(modulus)(loads, starts)
    prepared = model.ev.prepare(modulus)
    worker = model.ev.workers[0]
    fast = worker.fast
    solve = fast.solve_rhs

    def reject():
        fast.u.fill(cp.nan)
        fast.p.fill(cp.nan)
        raise _Rejected("test rejection")

    monkeypatch.setattr(fast, "solve_rhs", reject)
    first, = prepared(loads[:1], starts[:1])
    monkeypatch.setattr(fast, "solve_rhs", solve)
    second, = prepared(loads[1:], starts[1:], role="adjoint")
    for field, other in zip([first, second], expected, strict=True):
        np.testing.assert_allclose(field, other, atol=1e-7 * np.abs(other).max())
    summary = model.ev.fused_cg_summary()
    assert summary["retries"] == {"test rejection": 1} and summary["accepted"] == 1
    assert worker.by_role["load"]["retried"] == worker.by_role["adjoint"]["accepted"] == 1

    fast.allow_fallback = False
    monkeypatch.setattr(fast, "solve_rhs", reject)
    with pytest.raises(RuntimeError, match="retry disabled"):
        prepared(loads, expected)
    fast.allow_fallback = True

    def fatal():
        raise MemoryError("allocation failed")

    monkeypatch.setattr(fast, "solve_rhs", fatal)
    with pytest.raises(MemoryError, match="allocation failed"):
        prepared(loads, expected)
    assert fast.retries == {"test rejection": 1}


def test_fused_cg_graph_and_eager_share_tolerances():
    p, s = scenario("derivative")
    s = replace(s, maxloop=5, use_gpu=True, cuda_fused_cg=True, cuda_solver_fallback=False)
    with cp.cuda.Stream(non_blocking=True):
        eager = topo.optimize(p, s)
        captured = topo.optimize(p, replace(s, cuda_graph=True))
    for result in (eager, captured):
        assert result.info["cuda_fused_cg"]["max_residual"] <= 1e-9
    np.testing.assert_allclose(eager.density, captured.density, rtol=0, atol=1e-7)


@pytest.mark.parametrize("index", range(int(os.environ.get("PYTOPO3D_MMA_SAMPLES", 12))))
@pytest.mark.parametrize("reused", [False, True], ids=["fresh", "coarse"])
def test_random_fused_fields_and_gradients(index, reused):
    """Each index is reproducible without running the preceding cases."""
    rng = np.random.default_rng([17, index])
    size = tuple(map(int, rng.integers([4, 3, 2], [10, 7, 6])))
    p = two_loads(size=size, pitch=(0.5, 1.0, 2.0)[index % 3], material=STEEL)
    if index % 2 == 0:
        p.gravity("-z", acceleration=2e6)
    if index % 3 == 0:
        p.torque(p.domain.faces("xmax"), (10, 0, 0), case="side")
    if index % 5 == 0:
        p.combine_cases("sum", down=3, side=1)
    rho = rng.uniform(0.05, 1, p.domain.shape)
    power = (1.0, 2.0, 3.0, 4.0)[index % 4]
    standard = Model(p, topo.OptimizationSettings(matrix_free=False))
    gpu = Model(p, topo.OptimizationSettings(
        use_gpu=True, cuda_graph=True, cuda_fused_cg=True, cuda_solver_fallback=reused,
    ), reuse=reused)
    if reused:
        # Build the hierarchy for a different material field. For every
        # power tested, the modulus ratio remains within the reuse bound.
        previous = np.minimum(rho * rng.uniform(.72, 1.4, rho.shape), 1.)
        ev = gpu.ev
        modulus = ev.Emin + (ev.E0 - ev.Emin) * previous**power
        ev.prepare(modulus)([np.zeros_like(gpu.forces[0])], [None])
    direct, fused = [State(m, rho, power, {}) for m in (standard, gpu)]
    assert gpu.ev.workers[0].coarse_uses == int(reused)

    def check(ref, actual):
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-6 * np.abs(ref).max())

    for case in direct.cases:
        u, v = direct.displacement(case), fused.displacement(case)
        check(u, v)
        for name in ("compliance", "deflection", "largest_displacement"):
            value, grad = getattr(direct, name)(case)
            other, slope = getattr(fused, name)(case)
            check(value, other)
            check(grad, slope)
        check(direct.derivative(2 * u, case), fused.derivative(2 * v, case))
    report = gpu.ev.fused_cg_summary()
    assert report["accepted"] == 6 and not report["retries"]
    assert report["max_residual"] <= 1e-9 and report["max_accepted_work_error"] <= 1e-9


def test_late_retries_replay_the_transition(monkeypatch):
    from pytopo3d.core._fused_cg import FusedCG
    from pytopo3d.core._kcycle import _Rejected

    monkeypatch.setattr("pytopo3d.acceleration._benchmarked", lambda *_: True)
    solve = FusedCG.solve_rhs

    def fail_later(self):
        if self.accepted >= 2:
            raise _Rejected("late rejection")
        return solve(self)

    monkeypatch.setattr(FusedCG, "solve_rhs", fail_later)
    p = two_loads()
    s = topo.OptimizationSettings(acceleration="cuda", maxloop=6)
    r = topo.optimize(p, s)
    summary = r.info["cuda_fused_cg"]
    assert summary["standard_after"] == 3
    assert r.execution.to_settings().solver.standard_after == 3
    again = topo.optimize(p, r.execution.to_settings())
    np.testing.assert_array_equal(again.density, r.density)
    assert again.info["cuda_fused_cg"]["retries"] == summary["retries"]
    forced = topo.optimize(p, replace(s, solver=topo.SolverSettings(method="fused_cg")))
    assert "standard_after" not in forced.info["cuda_fused_cg"]


@pytest.mark.parametrize("name", ["worst", "loads", "active", "limits"])
def test_graph_poll_keeps_first_fused_stop(name, monkeypatch):
    from pytopo3d.core._fused_cg import FusedCG
    from pytopo3d.core._kcycle import _CheckedCG

    p, s = scenario(name)
    settings = replace(s, maxloop=3, use_gpu=True, cuda_graph=True, cuda_fused_cg=True)
    batch = topo.optimize(p, settings)
    def every_step(self, stop2):
        self.s[3] = stop2
        return _CheckedCG._iterate(self, stop2)
    monkeypatch.setattr(FusedCG, "_iterate", every_step)
    single = topo.optimize(p, settings)
    assert batch.info["cuda_fused_cg"] == single.info["cuda_fused_cg"]
    np.testing.assert_array_equal(batch.density, single.density)


def test_coarse_reuse_updates_fine_operator_and_rebuilds_before_retry(monkeypatch):
    from pytopo3d.core._kcycle import _Rejected

    p = two_loads(size=(7, 5, 4))
    s = topo.OptimizationSettings(use_gpu=True, cuda_fused_cg=True, cuda_graph=True)
    model = Model(p, s, reuse=True)
    w = model.ev.workers[0]
    assert w.reuse_coarse
    modulus = np.full(p.domain.shape, model.ev.E0)

    def field(factor):
        solve = model.ev.prepare(factor * modulus)
        return solve(model.forces[:1], [None])[0]

    base = field(1.)
    for factor in (.5, .25, .75):
        np.testing.assert_allclose(field(factor) * factor, base, rtol=1e-6, atol=1e-9)
    assert w.coarse_uses == 3 and w._age == 3
    field(.5)
    assert w._age == 0
    field(.25)
    field(.1)  # close to .25 but outside the bound from the last build at .5
    assert w._age == 0

    def reject():
        raise _Rejected("coarse retry")

    monkeypatch.setattr(w.fast, "solve_rhs", reject)
    np.testing.assert_allclose(field(.2) * .2, base, rtol=1e-6, atol=1e-9)
    assert w.coarse_retries == 1 and w._age == 0


def test_history_and_replay_do_not_move_the_coarse_refresh():
    p, settings = scenario("worst")
    s = replace(settings, acceleration="cuda", maxloop=12)
    plain = topo.optimize(p, s)
    saved = topo.optimize(p, replace(s, save_history=True, history_frequency=1))
    again = topo.optimize(p, plain.execution.to_settings())
    for other in (saved, again):
        assert other.info["reuse_counts"] == plain.info["reuse_counts"]
        np.testing.assert_array_equal(other.density, plain.density)
    assert plain.info["reuse_counts"]["coarse"] > 0
    p, settings = scenario("mixed")
    custom = topo.optimize(p, replace(settings, acceleration="cuda", maxloop=3))
    assert "coarse" not in custom.info["reuse_counts"]
