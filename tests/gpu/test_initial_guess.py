"""Starts from another design on both CUDA solvers, checked against the CPU."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import pytopo3d as topo
from tests.test_initial_guess import GRID, SHAPE, beam, degraded, masks, solve

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("No CUDA runtime", allow_module_level=True)

both_solvers = pytest.mark.parametrize("matrix_free", [False, True])


def assert_solver(info, matrix_free):
    assert "CuPy" in info["solver"] and ("matrix-free" in info["solver"]) == matrix_free


@both_solvers
@pytest.mark.parametrize("beta", [0, 16])
def test_first_state_matches_the_cpu(matrix_free, beta):
    # The sparse and FFT filters repeat the same 20 fitting steps and bisection.
    obstacle, pad = masks()
    case = dict(
        GRID, volfrac=0.35, rmin=2.3, maxloop=1, obstacle_mask=obstacle, solid_mask=pad,
        initial_guess=np.random.default_rng(3).random(SHAPE) ** 0.5,
    )
    if beta:
        case.update(projection=True, projection_beta=beta, beta_continuation=False)
    _, a, cpu, _ = solve(**case)
    _, b, gpu, _ = solve(**case, use_gpu=True, matrix_free=matrix_free)
    assert_solver(b, matrix_free)
    assert isinstance(gpu[0]["density"], np.ndarray)
    np.testing.assert_allclose(gpu[0]["density"], cpu[0]["density"], rtol=0, atol=1e-9)
    assert gpu[0]["compliance"] == pytest.approx(cpu[0]["compliance"], rel=1e-4)
    first, second = a["initial_guess"], b["initial_guess"]
    assert first.pop("sha256") == second.pop("sha256")
    assert first["scale"] < 1 and second == pytest.approx(first, rel=1e-9)


@both_solvers
def test_broken_start_is_solved_and_reconnected(matrix_free):
    # Two loose halves are held by the 1e-9 void stiffness in the first solve. CG
    # with these tolerances needs about four times the usual iterations on the CPU.
    p, settings = beam()
    cut = degraded(topo.optimize(p, settings).density)["cut"]
    short = replace(settings, maxloop=10, tolx=0.0, beta_continuation=False)
    runs = []
    for chosen in (short, replace(short, use_gpu=True, matrix_free=matrix_free)):
        states = []
        result = topo.optimize(p, chosen, initial_guess=cut, callback=states.append)
        assert result.info["connectivity"]["load_path"]
        runs.append([s["compliance"] for s in states])
    assert_solver(result.info, matrix_free)
    cpu, gpu = runs
    assert cpu[0] > 1e6 * cpu[-1]
    assert gpu[0] == pytest.approx(cpu[0], rel=1e-4)
    # Roundoff in the broken states can separate the paths before they reconnect.
    assert gpu[-1] == pytest.approx(cpu[-1], rel=0.01)


@both_solvers
def test_even_start_ignores_the_new_argument(matrix_free):
    # Identical runs with assembled CUDA differ by up to 2.5e-7 after these updates,
    # also before this option existed. State zero does not vary.
    case = dict(GRID, volfrac=0.4, rmin=1.5, maxloop=3, use_gpu=True, matrix_free=matrix_free)
    a, info, first, notes = solve(**case)
    b, _, second, _ = solve(**case, initial_guess=None)
    np.testing.assert_array_equal(first[0]["density"], second[0]["density"])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
    assert_solver(info, matrix_free)
    assert info["initial_guess"] is None and not notes


def test_refine_a_packaged_problem_at_full_size():
    # 72 x 72 x 12 cells. Solve it once, then refine degraded copies.
    p, settings = topo.benchmark("rotor")
    settings = replace(settings, use_gpu=True)
    full = topo.optimize(p, settings)
    assert_solver(full.info, True)
    assert full.info["stop_reason"] == "converged"
    solid = np.where(p.obstacle_mask, 0.0, full.density >= 0.5)
    gap = solid.copy()
    gap[:, 35:37] = 0.0
    starts = {
        "filtered": full.filtered_density,
        "binary": solid,
        "gap": gap,
        "blur": gaussian_filter(solid, 1.5),
    }
    short = replace(settings, maxloop=10, beta_continuation=False)
    for name, guess in starts.items():
        states = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refined = topo.optimize(p, short, initial_guess=guess, callback=states.append)
        assert_solver(refined.info, True)
        report = topo.evaluate(p, refined, use_gpu=True)
        ratio = refined.info["compliance"] / full.info["compliance"] - 1
        print(name, f"state 0 {states[0]['compliance'] / full.info['compliance'] - 1:+.2%}",
              f"after {refined.info['iterations']} updates {ratio:+.2%}", report["binary"]["load_path"])
        assert report["binary"]["load_path"], name
        assert refined.info["volume_fraction"] <= p.volume_fraction * (1 + 1e-9)
        assert states[-1]["compliance"] <= states[0]["compliance"], name
