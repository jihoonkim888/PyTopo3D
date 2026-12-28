"""Acceptance, exact retries and end-to-end checks for single-load CUDA OC."""

from dataclasses import replace

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core.optimizer import _evaluator
from scripts.compare_cpu_solvers import random_problem
from tests.gpu.test_matrix_free import make_case

cp = pytest.importorskip("cupy")
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
pytestmark = pytest.mark.skipif(not devices, reason="CUDA device required")


@pytest.mark.parametrize("seed, index", [(0, 265), (17, 70)])
def test_near_rigid_binary_component(seed, index):
    # These inputs stress the equilibrium norm and residual work separately.
    rng = np.random.default_rng(seed)
    accepted = 0
    while accepted < index:
        problem = random_problem(rng, True)
        if problem is not None:
            accepted += 1
    args, material, field = problem
    cpu, _ = _evaluator(*args, matrix_free=True, **material)
    reference, _, _ = cpu.evaluate(field, 3.0)
    for fast in (False, True):
        ev, _ = _evaluator(*args[:-1], True, matrix_free=True, cuda_kcycle=fast, **material)
        value, _, _ = ev.evaluate(cp.asarray(field), 3.0)
        assert ev.residual <= 1e-4
        assert value == pytest.approx(reference, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45, 0.49])
def test_oblique_load_gradient_and_displacement(nu):
    _, args = make_case(7, 5, 3, nu)
    rho = np.linspace(0.4, 0.8, 105).reshape(args[0])
    direct, _ = _evaluator(*args, False, matrix_free=False, poisson_ratio=nu)
    fast, _ = _evaluator(*args, True, cuda_kcycle=True, poisson_ratio=nu)
    reference, dc, dv = direct.evaluate(rho, 2.5)
    value, slope, volumes = fast.evaluate(cp.asarray(rho, order="F"), 2.5)
    assert value == pytest.approx(reference, rel=1e-4)
    assert fast.residual <= 1e-4
    np.testing.assert_allclose(cp.asnumpy(volumes), dv, atol=1e-12)
    assert np.max(abs(cp.asnumpy(slope) - dc)) <= 1e-4 * np.max(abs(dc))
    u = direct.displacement()
    assert np.max(abs(fast.displacement() - u)) <= 1e-4 * np.max(abs(u))


@pytest.mark.parametrize("radius,projection,volume", [
    (1.0, False, 0.45), (1.5, False, 0.45), (1.5, True, 0.45), (1.5, False, 1.0)
])
def test_oc_masks_and_continuation(radius, projection, volume):
    problem = topo.Problem.from_cells(topo.Box(7, 4, 5), volume_fraction=volume)
    problem.preserve(problem.domain.faces("xmin"))
    hole = np.zeros(problem.domain.shape, bool)
    hole[1, 2:4, 2] = True
    problem.exclude(hole)
    common = topo.OptimizationSettings(
        use_gpu=True, rmin=radius, maxloop=8, continuation_interval=3, projection=projection
    )
    ref = topo.optimize(problem, common)
    fast = topo.optimize(problem, replace(common, cuda_kcycle=True, cuda_graph=True))
    report = fast.info["cuda_kcycle"]
    assert report["accepted"] + sum(report["retries"].values()) == fast.info["iterations"] + 1
    assert report["max_residual"] <= 1e-4 and report["max_accepted_work_error"] <= 1e-5
    assert fast.info["cuda_graph"] > 0
    assert fast.info["volume_fraction"] <= volume + 1e-9
    assert fast.info["compliance"] == pytest.approx(ref.info["compliance"], rel=1e-4)
    np.testing.assert_array_equal(fast.density[hole], 0.)
    np.testing.assert_array_equal(fast.density[problem.solid_mask], 1.)
    np.testing.assert_array_equal(fast.density >= 0.5, ref.density >= 0.5)


def test_line_uses_the_standard_filter():
    problem = topo.Problem.from_cells(topo.Box(5, 1, 1), volume_fraction=0.6)
    settings = topo.OptimizationSettings(use_gpu=True, maxloop=3)
    ref = topo.optimize(problem, settings)
    fast = topo.optimize(problem, replace(settings, cuda_kcycle=True))
    assert fast.info["compliance"] == pytest.approx(ref.info["compliance"], rel=1e-4)


def test_only_numerical_rejections_trigger_retries(monkeypatch):
    from pytopo3d.core._kcycle import _Rejected

    _, args = make_case(7, 5, 3, 0.3)
    standard, _ = _evaluator(*args, True)
    fast, _ = _evaluator(*args, True, cuda_kcycle=True)
    rho = cp.full(args[0], 0.6)
    reference = standard.evaluate(rho, 3.0)[0]
    original = fast.system._solve

    def reject():
        fast.system.u.fill(cp.nan)
        raise _Rejected("injected failure")

    monkeypatch.setattr(fast.system, "_solve", reject)
    assert fast.evaluate(rho, 3.0)[0] == pytest.approx(reference, rel=1e-4)
    assert fast.system.retries == {"injected failure": 1}
    fast.system.allow_fallback = False
    with pytest.raises(RuntimeError, match="retry disabled"):
        fast.evaluate(rho, 3.0)
    assert fast.system.retries == {"injected failure": 1}
    fast.system.allow_fallback = True
    monkeypatch.setattr(fast.system, "_solve", original)
    assert fast.evaluate(rho * .9, 3.0)[0] == pytest.approx(standard.evaluate(rho * .9, 3.0)[0], rel=1e-4)
    assert fast.system.accepted == 1

    def fatal():
        raise RuntimeError("launch failed")

    monkeypatch.setattr(fast.system, "_solve", fatal)
    with pytest.raises(RuntimeError, match="launch failed"):
        fast.evaluate(rho, 3.0)
    assert fast.system.retries == {"injected failure": 1}
