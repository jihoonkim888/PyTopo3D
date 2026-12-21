"""GPU <-> CPU cross-validation.

Skipped automatically unless CuPy is importable (i.e. on a CUDA box).
The solvers and array libraries differ across backends. These checks detect
backend discrepancies in the shared optimization code. Independent FEM
and gradient tests check the underlying equations.

Run on a GPU machine, or on a Slurm cluster -- see tests/gpu/README.md and
tests/gpu/slurm_gpu_test.sbatch.
"""

import numpy as np
import pytest

# Skip the whole module unless a usable CUDA device is present. `importorskip` alone is
# not enough: the cupy wheel can be installed on a CPU-only box (it imports fine) and
# would then NOT skip, failing later inside top3d. Check the device count too.
cp = pytest.importorskip("cupy", reason="CuPy not installed (needs a CUDA GPU)")
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("no CUDA device available", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA runtime unavailable", allow_module_level=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from pytopo3d.core.optimizer import top3d  # noqa: E402
from tests.cases import SMALL_CASE  # noqa: E402

VOXEL_DELTA = 0.05
MAX_FRAC_DISAGREE = 0.02
MEAN_TOL = 5e-3


@pytest.mark.parametrize(
    "nx,ny,nz,radius",
    [(12, 6, 6, 1.5), (12, 8, 6, 1.5), (12, 6, 8, 1.5), (30, 15, 10, 3.0)],
)
@pytest.mark.parametrize("matrix_free", [False, True])
def test_cpu_gpu_density_parity(nx, ny, nz, radius, matrix_free):
    cpu_case = dict(SMALL_CASE, nelx=nx, nely=ny, nelz=nz, rmin=radius, use_gpu=False)
    gpu_case = dict(cpu_case, use_gpu=True, matrix_free=matrix_free)

    cpu = np.asarray(top3d(**cpu_case))
    gpu = np.asarray(top3d(**gpu_case))

    assert cpu.shape == gpu.shape
    frac_disagree = float(np.mean(np.abs(cpu - gpu) > VOXEL_DELTA))
    assert frac_disagree <= MAX_FRAC_DISAGREE, (
        f"CPU and GPU disagree on {frac_disagree:.1%} of voxels "
        f"(allowed {MAX_FRAC_DISAGREE:.0%})"
    )
    assert abs(float(cpu.mean()) - float(gpu.mean())) < MEAN_TOL


@pytest.mark.parametrize("matrix_free", [False, True])
def test_masked_first_step(monkeypatch, matrix_free):
    """Inspect sensitivities at the actual OC boundary for both backends."""
    from pytopo3d.core import optimizer
    from tests.test_independent_fem import CASE

    original = optimizer.optimality_criteria_update
    snapshots = []

    def capture(x, dc, dv, *args, **kwargs):
        snapshots.append((isinstance(x, cp.ndarray), cp.asnumpy(dc), cp.asnumpy(dv)))
        return original(x, dc, dv, *args, **kwargs)

    monkeypatch.setattr(optimizer, "optimality_criteria_update", capture)
    obstacle = np.zeros((3, 4, 2), bool)
    obstacle[1, 2, 0] = True
    case = dict(CASE, obstacle_mask=obstacle, maxloop=1, save_history=True)
    cpu, hc = top3d(**case)
    gpu, hg = top3d(**case, use_gpu=True, matrix_free=matrix_free)
    assert [s[0] for s in snapshots] == [False, True]
    for a, b in zip(snapshots[0][1:], snapshots[1][1:]):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(cpu, gpu, rtol=0, atol=.002)
    np.testing.assert_allclose(hc["compliance_history"], hg["compliance_history"],
                               rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_cylinder_to_convergence(matrix_free):
    """A separate stop-by-tolerance test, independent of the fixed-budget cases."""
    from pathlib import Path
    from pytopo3d.utils.obstacles import parse_obstacle_config_file

    config = Path(__file__).resolve().parents[2] / "examples/obstacles_config_cylinder.json"
    mask = parse_obstacle_config_file(config, (8, 12, 6))
    case = dict(SMALL_CASE, nely=8, rmin=3., obstacle_mask=mask, maxloop=2000, return_info=True)
    cpu, a = top3d(**case)
    gpu, b = top3d(**dict(case, use_gpu=True, matrix_free=matrix_free))
    assert "CuPy" in b["solver"]
    assert ("matrix-free" in b["solver"]) == matrix_free
    for rho, result in ((cpu, a), (gpu, b)):
        assert result["stop_reason"] == "converged"
        assert result["change"] <= case["tolx"]
        assert not rho[mask].any()
        assert abs(result["volume_fraction"] - case["volfrac"]) < MEAN_TOL
    assert np.mean(np.abs(cpu-gpu) > VOXEL_DELTA) <= MAX_FRAC_DISAGREE
    assert a["compliance"] == pytest.approx(b["compliance"], rel=1e-4)


def test_oc_extreme_gain_ratio_on_device():
    from pytopo3d.utils.oc_update import optimality_criteria_update

    new, _ = optimality_criteria_update(
        cp.full(2, 0.5), cp.array([-1.0, -1e-100]), cp.ones(2),
        0.6, None, None, 2, cp.zeros(2, bool), 2, use_gpu=True
    )
    assert isinstance(new, cp.ndarray)
    assert float(new.sum()) <= 1.2
    np.testing.assert_allclose(cp.asnumpy(new), [0.7, 0.5], rtol=1e-6)


@pytest.mark.parametrize("beta", [4., 16.])
@pytest.mark.parametrize("matrix_free", [False, True])
def test_projected_solid_gradients_and_reanalysis(monkeypatch,beta, matrix_free):
    from pytopo3d.core import optimizer
    from pytopo3d.core.quality import assess_design
    from tests.test_projection import CASE, masks

    original = optimizer.optimality_criteria_update
    snapshots = []

    def capture(x, dc, dv, *args, **kwargs):
        snapshots.append((isinstance(x, cp.ndarray), cp.asnumpy(dc), cp.asnumpy(dv)))
        return original(x, dc, dv, *args, **kwargs)

    monkeypatch.setattr(optimizer, "optimality_criteria_update", capture)
    obstacle, solid = masks()
    options = dict(obstacle_mask=obstacle, solid_mask=solid)
    case = dict(CASE, **options, projection=True, projection_beta=beta, beta_continuation=False,
                maxloop=1, return_info=True)
    cpu, a = top3d(**case)
    gpu, b = top3d(**case, use_gpu=True, matrix_free=matrix_free)
    assert [s[0] for s in snapshots] == [False, True]
    for x, y in zip(snapshots[0][1:], snapshots[1][1:]):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(cpu, gpu, rtol=0, atol=.002)
    assert b["compliance"] == pytest.approx(a["compliance"], rel=1e-4)
    check = assess_design(gpu, **options, volfrac=case["volfrac"], use_gpu=True, matrix_free=matrix_free)
    assert "CuPy" in check["solver"]
    assert check["physical"]["compliance"] == pytest.approx(b["compliance"], rel=1e-4)
