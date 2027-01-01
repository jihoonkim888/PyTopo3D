"""Hardware selection, old settings, replay and safe reuse without a CUDA driver."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

import pytopo3d as topo
import pytopo3d.acceleration as policy
from pytopo3d.core import _load_basis
from pytopo3d.core.general import Model, State
from scripts.benchmark_scenarios import scenario


def choose(settings=None, shape=(10, 20, 24), **options):
    return policy.select(settings or topo.OptimizationSettings(), shape, oc=options.pop("oc", False), **options)


@pytest.fixture
def runtime(monkeypatch):
    for key in ("SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    gpu = SimpleNamespace(
        getDeviceCount=lambda: 1, getDevice=lambda: 0,
        getDeviceProperties=lambda i: dict(name=b"NVIDIA GeForce RTX 4090"),
        memGetInfo=lambda: (4 << 30, 8 << 30),
    )
    pool = SimpleNamespace(get_limit=lambda: 0, total_bytes=lambda: 0, free_bytes=lambda: 0)
    cupy = SimpleNamespace(cuda=SimpleNamespace(runtime=gpu), get_default_memory_pool=lambda: pool)
    monkeypatch.setattr(policy, "HAS_CUPY", True)
    monkeypatch.setattr(policy, "cp", cupy)
    return gpu


def test_auto_no_probe_for_explicit_choices_and_tiny_grids(runtime, monkeypatch):
    runtime.getDeviceCount = lambda: pytest.fail("unexpected probe")
    assert choose(shape=(2, 3, 4)).device == "cpu"
    assert choose(shape=(512, 512, 512)).device == "cpu"
    assert choose(topo.OptimizationSettings(matrix_free=False)).device == "cpu"
    for device in ("cpu", "cuda", "metal"):
        assert choose(topo.OptimizationSettings(acceleration=device)).device == device
    assert choose(topo.OptimizationSettings(use_gpu=False)).device == "cpu"
    legacy = choose(topo.OptimizationSettings(use_gpu=True))
    assert legacy.method == "standard" and not legacy.graph and not legacy.reuse
    monkeypatch.setattr(policy, "HAS_CUPY", False)
    assert "unavailable" in choose().reason


def test_auto_allocations_memory_and_probe_failures(runtime, monkeypatch):
    runtime.getDeviceCount = lambda: 2
    assert "unassigned" in choose().reason
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    assert "allocation" in choose().reason
    for hidden in ("", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", hidden)
        assert choose().device == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert choose().device == "cuda"
    runtime.memGetInfo = lambda: (8, 8 << 30)
    assert "memory" in choose().reason
    policy.cp.get_default_memory_pool().free_bytes = lambda: 1 << 30
    assert choose().device == "cuda"
    runtime.getDeviceCount = lambda: 0
    assert choose().device == "cpu"

    def failure():
        raise RuntimeError("driver mismatch")

    runtime.getDeviceCount = failure
    assert "probe failed" in choose().reason


@pytest.mark.parametrize("captured", [0, 3])
def test_replay_keeps_graph_policy_for_mixed_workers(captured, monkeypatch):
    monkeypatch.setattr(policy, "HAS_CUPY", False)
    settings = topo.OptimizationSettings(
        use_gpu=True, cuda_devices=(0, 1), cuda_graph=True, cuda_graph_fallback=True,
    )
    plan = choose(settings)
    info = dict(cuda_graph=captured, cuda_graph_fallback={1: "unsupported"})
    replay = policy.record(settings, plan, info).to_settings()
    recovered = choose(topo.OptimizationSettings(**replay.to_dict()))
    assert recovered.graph == recovered.graph_fallback == bool(captured)
    assert replay.cuda_devices == (0, 1)


def test_reference_studies_pin_cpu_without_changing_shared_scenarios(runtime):
    from scripts.verify_general import ARM, _solve_cpu, cantilever

    problem = cantilever((16, 6, 6), 0.4)
    problem.limit_displacement(1e6)
    settings = replace(ARM, maxloop=1)
    assert policy.for_problem(problem, settings).device == "cuda"
    assert _solve_cpu(problem, settings).execution.device == "cpu"
    assert settings.acceleration == "auto"


def test_auto_solver_coverage_and_overrides(runtime):
    assert choose().method == "fused_cg"
    assert choose(oc=True).method == "kcycle"
    assert choose(oc=True, shape=(1, 80, 80)).method == "standard"
    assert choose(restricted=True).method == "standard"
    assert choose().graph and choose().graph_fallback
    runtime.getDeviceProperties = lambda i: dict(name=b"Other GPU")
    other = choose()
    assert other.device == "cuda" and other.method == "standard" and not other.graph
    assert choose(topo.OptimizationSettings(acceleration="cuda")).method == "standard"
    assert choose(topo.OptimizationSettings(acceleration="cuda", cuda_devices=(0,))).method == "standard"
    strict = topo.SolverSettings(method="standard", graph=False, reuse=False)
    plan = choose(topo.OptimizationSettings(acceleration="cuda", solver=strict))
    assert plan.device == "cuda" and not plan.graph and not plan.reuse


@pytest.mark.parametrize("name", [
    b"NVIDIA GeForce RTX 3060", b"NVIDIA GeForce RTX 4090", b"NVIDIA RTX PRO 6000 Blackwell",
])
def test_measured_devices_use_the_accelerated_solvers(runtime, name):
    runtime.getDeviceProperties = lambda i: dict(name=name)
    plan = choose()
    assert plan.device == "cuda" and plan.method == "fused_cg" and plan.graph
    assert choose(oc=True, shape=(16, 16, 16)).method == "kcycle"


@pytest.mark.parametrize("retries, accepted", [(0, 0), (0, 1), (1, 1), (1, 0)])
def test_initial_fused_trial_counts_all_workers_and_pins_replay(runtime, monkeypatch, retries, accepted):
    from pytopo3d.core._cuda_cases import CudaResponses
    from pytopo3d.core._kcycle import _CheckedCG

    # Use real counters without allocating a CUDA context on CPU-only CI.
    responses = object.__new__(CudaResponses)
    first, second = _CheckedCG(1e-9), _CheckedCG(1e-9)
    if retries:
        first.reject("refinement limit")
        first.calls = 3
        first.graph_unavailable = "capture unavailable"
    second.accepted = accepted
    responses.workers = [
        SimpleNamespace(device=i, fast=fast, by_role={}) for i, fast in enumerate((first, second))
    ]
    trial = responses.finish_fused_trial()
    if accepted or not retries:
        assert trial is None
        assert [w.fast for w in responses.workers] == [first, second]
        return

    assert trial["retries"] == {"refinement limit": 1}
    assert trial["graph_calls"] == 3
    assert trial["graph_fallback"] == {0: "capture unavailable"}
    assert all(w.fast is None for w in responses.workers)
    runtime.getDeviceCount = lambda: 2
    s = topo.OptimizationSettings(acceleration="cuda", cuda_devices=(0, 1))
    plan = choose(s)
    assert plan.method == "fused_cg"
    monkeypatch.setattr(policy, "HAS_CUPY", False)
    info = {"cuda_fused_cg_trial": trial, "cuda_graph": 4}
    execution = policy.record(policy.effective(s, plan), plan, info)
    replay = execution.to_settings()
    assert execution.method == "standard" and "retries" in execution.reason
    assert choose(replay).method == "standard" and replay.cuda_devices == (0, 1)
    assert replay.solver.graph and replay.solver.reuse
    info = {"cuda_fused_cg_trial": trial, "cuda_graph": 0, "cuda_graph_fallback": {0: "unsupported"}}
    assert not policy.record(policy.effective(s, plan), plan, info).to_settings().solver.graph


@pytest.mark.parametrize("options", [
    dict(acceleration="early"), dict(acceleration="cpu", use_gpu=True),
    dict(acceleration="cpu", solver=topo.SolverSettings(graph=True)),
    dict(acceleration="metal", matrix_free=False),
    dict(solver=topo.SolverSettings(method="kcycle")),
    dict(solver=topo.SolverSettings(), cuda_graph=True, use_gpu=True),
    dict(solver="cuda"),
])
def test_reject_conflicting_settings(options):
    with pytest.raises(ValueError):
        choose(topo.OptimizationSettings(**options))


@pytest.mark.parametrize("name", ["oc", "loads", "constraints"])
def test_export_replay_and_no_second_selection(name, tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "HAS_CUPY", False)
    p, s = scenario(name)
    r = topo.optimize(p, replace(s, maxloop=2))
    assert r.settings.acceleration == r.execution.requested == "auto"
    assert r.execution.device == "cpu"
    assert r.execution.to_dict() == r.info["execution"]
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(r.info["execution"]["settings"]))
    pinned = topo.OptimizationSettings.load(path)
    assert pinned == r.execution.to_settings()
    monkeypatch.setattr(policy, "_automatic", lambda *args: pytest.fail("selected again"))
    again = topo.optimize(p, pinned)
    np.testing.assert_allclose(r.density, again.density, atol=1e-10)
    assert again.info.get("analysis_counts") == r.info.get("analysis_counts")
    path.write_text('{"acceleration":"auto"}')
    assert topo.OptimizationSettings.load(path) == topo.OptimizationSettings()
    path.write_text('{}')
    old = topo.OptimizationSettings.load(path)
    assert old.use_gpu is False and old.matrix_free is False and old.convergence_steps == 1


def test_basis_scaling_zero_rank_and_true_residual():
    a, b = np.eye(2)
    forces = [a, b, 1e-12 * a, 1e12 * (a - b)]
    indices, weights = _load_basis.independent(forces)
    for i, w in weights.items():
        np.testing.assert_allclose(sum(f * forces[j] for f, j in zip(w, indices)), forces[i],
                                   atol=1e-14 * abs(forces[i]).max())
    assert _load_basis.independent([a, b]) is None
    assert _load_basis.independent([a, np.zeros_like(a)]) is None
    assert _load_basis.independent([a, a + 1e-9 * b, a]) is None
    assert _load_basis.check(a, a, a, 1e-9) == 0
    assert _load_basis.check(a, a, b, 1e-9) is None
    assert _load_basis.check(a, -a, a, 1e-9) is None


@pytest.mark.parametrize("reject", [True, False])
def test_verified_combinations_and_direct_retry(reject, monkeypatch):
    p, settings = scenario("loads", load_count=8)
    s = replace(settings, use_gpu=False)
    fast = Model(p, s, reuse=True)
    plain = Model(p, s)
    if reject:
        monkeypatch.setattr(fast.ev, "load_checker", lambda _: lambda f, u: None)
    rho = np.random.default_rng(13).uniform(.3, .8, p.domain.shape)
    a, b = (State(m, rho, 3, {}) for m in (fast, plain))
    assert fast.saved["checked"] == 6 and fast.saved["rejected"] == (6 if reject else 0)
    assert fast.counts["load"] == (8 if reject else 2)
    for case in b.cases:
        va, ga = a.compliance(case)
        vb, gb = b.compliance(case)
        assert va == pytest.approx(vb, rel=1e-8)
        np.testing.assert_allclose(ga, gb, atol=1e-8 * np.abs(gb).max())
    p.gravity("-z")
    assert Model(p, s, reuse=True).basis is None


def test_same_state_adjoint_reuse_does_not_change_limits():
    p, s = scenario("constraints", constraint_count=3)
    s = replace(s, acceleration="cpu", maxloop=2)
    a, b = [topo.optimize(p, replace(s, solver=topo.SolverSettings(reuse=reuse))) for reuse in (True, False)]
    assert a.info["analysis_counts"]["adjoint"] < b.info["analysis_counts"]["adjoint"]
    assert a.info["reuse_counts"]["adjoint"] > 0
    assert [i["met"] for i in a.info["limits"]] == [i["met"] for i in b.info["limits"]]
    np.testing.assert_allclose(a.density, b.density, atol=1e-9)
    assert not topo.optimize(p, replace(s, projection=True)).info["reuse_counts"]["adjoint"]


def test_later_retries_need_consecutive_batches(runtime, monkeypatch):
    from pytopo3d.core._cuda_cases import CudaResponses
    from pytopo3d.core._kcycle import _CheckedCG

    responses = object.__new__(CudaResponses)
    fast = _CheckedCG(1e-9)
    fast.allow_fallback = True
    fast.accepted = 1
    responses.workers = [SimpleNamespace(device=0, fast=fast, by_role={})]
    assert responses.finish_fused_trial(0) is None
    for step in range(1, 6):
        fast.reject("stalled refinement")
        if step == 3:
            fast.accepted += 1
        assert responses.finish_fused_trial(step) is None
    fast.reject("stalled refinement")
    summary = responses.finish_fused_trial(6)
    assert summary["standard_after"] == 6
    s = topo.OptimizationSettings(acceleration="cuda")
    plan = choose(s)
    monkeypatch.setattr(policy, "HAS_CUPY", False)
    record = policy.record(policy.effective(s, plan), plan, {"cuda_fused_cg": summary})
    replay = record.to_settings()
    assert replay.solver.standard_after == 6
    assert replay.solver.method == "fused_cg"
    assert topo.OptimizationSettings(**replay.to_dict()) == replay
    with pytest.raises(ValueError, match="standard_after"):
        topo.SolverSettings(method="standard", standard_after=2)


def test_history_solves_are_excluded_from_retry_decisions():
    from pytopo3d.core._cuda_cases import CudaResponses
    from pytopo3d.core._kcycle import _CheckedCG

    responses = object.__new__(CudaResponses)
    fast = _CheckedCG(1e-9)
    responses.workers = [SimpleNamespace(device=0, fast=fast, by_role={})]
    fast.accepted = 1
    assert responses.finish_fused_trial(0) is None
    for step in range(1, 4):
        fast.accepted += 1  # optional history
        before = responses.fused_totals()
        fast.reject("stalled refinement")
        result = responses.finish_fused_trial(step, before=before)
        if step < 3:
            assert result is None
    assert result["standard_after"] == 3


def test_refine_small_equilibrium_residual_with_large_work_error():
    from pytopo3d.core._kcycle import _CheckedCG

    cg = _CheckedCG(1e-9)
    cg.u, cg.nb = None, 1.
    stops = []
    cg._iterate = stops.append

    def residual(u):
        cg.work = 1e-12 if stops else 2e-9
        return 1e-12 if stops else 2e-10

    cg._resid = residual
    assert cg._refine(2e-10) == 1e-12
    assert len(stops) == 1 and 0 < stops[0] < (2e-10) ** 2
