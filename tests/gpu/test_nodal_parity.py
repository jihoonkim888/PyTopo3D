"""Device parity with directional restraints and non-unit H8 coefficients."""

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core.optimizer import top3d
from pytopo3d.core.quality import assess_design
from tests.test_nodal_physics import bar

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("no CUDA device available", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA runtime unavailable", allow_module_level=True)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_directional_supports_and_material(matrix_free):
    opts = dict(**bar(), young_modulus=71000.0, poisson_ratio=0.22, pitch=0.25)
    opts["nodal_forces"][1, -1, 1] += [60.0, -120.0, -45.0]
    states = []
    for gpu in (False, True):
        history = []
        rho, info = top3d(
            4,
            2,
            3,
            0.75,
            3,
            1.5,
            0.5,
            maxloop=3,
            tolx=0.0,
            use_gpu=gpu, matrix_free=matrix_free and gpu,
            return_info=True,
            callback=history.append,
            **opts,
        )
        assert ("CuPy" in info["solver"]) == gpu
        assert all(isinstance(s["density"], np.ndarray) for s in history)
        q = assess_design(rho, volfrac=0.75, use_gpu=gpu, matrix_free=matrix_free and gpu, **opts)
        assert q["physical"]["compliance"] == pytest.approx(info["compliance"], rel=1e-4)
        states.append(history)

    cpu, gpu = states
    assert len(cpu) == len(gpu) == 4
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(a["density"], b["density"], rtol=0.0, atol=0.002)
        assert a["compliance"] == pytest.approx(b["compliance"], rel=1e-4)


@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize("force, modulus", [(3.0, 71000.0), (1e11, 2e12)])
def test_displacement_of_a_design(matrix_free, force, modulus):
    """The matrix-free solver scales extreme units and keeps a halo around the grid."""
    box = topo.Box(6, 3, 4, pitch=1)
    problem = topo.Problem(box, volume_fraction=0.9, material=topo.Material(modulus, 0.3))
    problem.fix(box.faces("xmin"))
    problem.nodal_forces[1, -1, 2] = (0, 0, -force)
    design = np.ones(box.shape)
    design[:, 1:4, 3] = 0
    cpu = topo.summary(problem, design, matrix_free=False)["design"]
    gpu = topo.summary(problem, design, use_gpu=True, matrix_free=matrix_free)["design"]
    assert "CuPy" in gpu["solver"]
    for key in ("deflection", "largest_displacement"):
        assert gpu[key] == pytest.approx(cpu[key], rel=1e-4)
    assert gpu["largest_displacement_at"] == cpu["largest_displacement_at"]
