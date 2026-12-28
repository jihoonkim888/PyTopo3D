"""Contracts shared by the standard and experimental accelerators."""

from dataclasses import replace
import json

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core import optimizer
from pytopo3d.core.physical import DensityMap
from pytopo3d.utils.oc_update import MultiplierSearch


@pytest.mark.parametrize("options", [
    dict(cuda_graph=True), dict(cuda_graph=True, use_gpu=True, matrix_free=False),
    dict(cuda_fused_cg=True), dict(cuda_fused_cg=1, use_gpu=True),
    dict(cuda_fused_cg=True, use_gpu=True, matrix_free=False),
    dict(cuda_fused_cg=True, use_gpu=True, cuda_kcycle=True),
    dict(cuda_solver_fallback=False, use_gpu=True), dict(cuda_solver_fallback=0),
    dict(cuda_kcycle=True), dict(cuda_kcycle=1, use_gpu=True),
    dict(cuda_kcycle=True, use_gpu=True, matrix_free=False),
    dict(cuda_kcycle=True, use_gpu=True, cuda_devices=(0, 1)),
    dict(use_gpu=True, cuda_graph_fallback=True), dict(cuda_graph_fallback=1),
    dict(cuda_devices=[0]), dict(cuda_devices=(), use_gpu=True),
    dict(cuda_devices=[1, 1], use_gpu=True), dict(cuda_devices=[-1], use_gpu=True),
    dict(cuda_devices=[True], use_gpu=True), dict(metal_preconditioner=True, use_gpu=True),
    dict(metal_preconditioner=True, matrix_free=False),
])
def test_ambiguous_requests_are_rejected(options):
    with pytest.raises(ValueError):
        topo.OptimizationSettings(**options)


def test_kcycle_requires_an_oc_problem_without_initializing_cuda(tmp_path):
    settings = topo.OptimizationSettings(use_gpu=True, cuda_kcycle=True, cuda_graph=True)
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(settings.to_dict()))
    assert topo.OptimizationSettings.load(path) == replace(settings, matrix_free=True)
    from tests.test_general import two_loads

    with pytest.raises(ValueError, match="requires OC"):
        topo.optimize(two_loads(), settings)
    with pytest.raises(ValueError, match="cuda_kcycle"):
        optimizer._evaluator(None, None, None, None, None, None, None, False, cuda_kcycle=True)


def test_cuda_solver_selection_roundtrip_and_scope(tmp_path):
    from scripts.benchmark_scenarios import scenario

    for option in (dict(cuda_kcycle=True), dict(cuda_fused_cg=True, cuda_devices=(0, 1))):
        settings = topo.OptimizationSettings(use_gpu=True, cuda_solver_fallback=False, **option)
        path = tmp_path / "settings.json"
        path.write_text(json.dumps(settings.to_dict()))
        assert topo.OptimizationSettings.load(path) == replace(settings, matrix_free=True)

    with pytest.raises(ValueError, match="requires MMA"):
        topo.optimize(scenario("oc")[0], settings)
    with pytest.raises(ValueError, match="minimum thickness"):
        topo.optimize(scenario("shape")[0], settings)
    assert not topo.OptimizationSettings(use_gpu=True).cuda_fused_cg
    assert not topo.OptimizationSettings(use_gpu=True).cuda_kcycle


def test_explicit_scipy_solver_wins_even_with_pardiso(monkeypatch):
    from pytopo3d.utils import solver

    monkeypatch.setattr(solver, "_direct", lambda: (None, "selected automatically"))
    assert solver.get_solver()[1] == "selected automatically"
    monkeypatch.setitem(solver.solvers, "cpu", solver.seq_solve)
    monkeypatch.setitem(solver.solvers, "cpu_name", "SciPy spsolve (single-core)")
    assert solver.get_solver()[0] is solver.seq_solve


def test_settings_and_diagnostics_roundtrip(tmp_path):
    s = topo.OptimizationSettings(use_gpu=True, cuda_devices=(0, 1), cuda_graph=True)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(s.to_dict()))
    assert topo.OptimizationSettings.load(path) == replace(s, matrix_free=True)
    assert "cuda" in json.loads(json.dumps(topo.show_config()))
    with pytest.raises(ValueError, match="MMA"):
        topo.optimize(topo.benchmark("cantilever")[0], s)


@pytest.mark.parametrize("volume,projection", [(0.45, False), (1.0, False), (0.45, True)])
def test_prescribed_material_volume_matches_physical_filter(monkeypatch, volume, projection):
    p = topo.Problem.from_cells(topo.Box(7, 4, 5), volume_fraction=volume)
    p.preserve(p.domain.faces("xmin"))
    void = np.zeros(p.domain.shape, bool)
    void[1, 2:4, 2] = True
    p.exclude(void)
    settings = topo.OptimizationSettings(maxloop=4, projection=projection)
    original = optimizer.optimality_criteria_update
    actual = topo.optimize(p, settings)
    seen = []

    def physical_update(x, dc, dv, fraction, H, Hs, n, mask, design, **kwargs):
        physical = DensityMap(H, Hs, mask, p.solid_mask, np)
        beta = 1.0 if projection else 0.0
        callback = kwargs["physical_volume"]

        def check(trial):
            reference = physical(trial, beta)[0].sum()
            assert callback(trial) == pytest.approx(reference, abs=1e-11, rel=0.0)
            seen.append(True)
            return reference

        return original(x, dc, dv, fraction, H, Hs, n, mask, design, **dict(kwargs, physical_volume=check))

    monkeypatch.setattr(optimizer, "optimality_criteria_update", physical_update)
    reference = topo.optimize(p, settings)
    assert seen
    np.testing.assert_allclose(actual.density, reference.density, atol=1e-10, rtol=0)


def test_cuda_assembled_and_metal_do_not_mix():
    with pytest.raises(ValueError, match="metal_preconditioner"):
        topo.top3d(3, 2, 2, .4, 3., 1.5, .5, metal_preconditioner=True, use_gpu=True)


def test_accelerated_search_returns_the_original_dyadic_endpoint():
    rng = np.random.default_rng(32)
    roots = list(2.0 ** rng.uniform(-90, -0.1, 400))
    for i in (999_999, 1_000_000, 1_000_001, 1_999_998, 1_999_999):
        v = i * 2.0**-21
        roots.extend((v, np.nextafter(v, 0.0), np.nextafter(v, 1.0)))
    search, hits = MultiplierSearch(), 0
    for root in roots:
        def volume(point):
            return np.sqrt(root / point)

        left, right = 0.0, 1.0
        while right - left > 1e-6 * right:
            mid = (left + right) / 2
            if volume(mid) > 1.0:
                left = mid
            else:
                right = mid
        search.previous = root * rng.uniform(0.8, 1.2)
        answer = search.find(lambda x: x, volume, 1.0)
        if answer is not None:
            hits += 1
            assert answer == right
    assert hits > len(roots) // 2


@pytest.mark.parametrize("projection", [False, True])
def test_multiplier_rechecks_the_volume_at_each_stage(monkeypatch, projection):
    problem = topo.Problem.from_cells(topo.Box(9, 4, 4), volume_fraction=0.4)
    settings = topo.OptimizationSettings(maxloop=15, projection=projection, continuation_interval=3)
    new = topo.optimize(problem, settings)
    monkeypatch.setattr(MultiplierSearch, "find", lambda *args: None)
    reference = topo.optimize(problem, settings)
    np.testing.assert_array_equal(new.density, reference.density)
    assert new.info["iterations"] == reference.info["iterations"]
