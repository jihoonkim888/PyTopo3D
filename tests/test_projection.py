"""Masked chain-rule, feasibility and continuation tests."""

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from pytopo3d.core.optimizer import _boundary, _evaluator, top3d
from pytopo3d.core.physical import DensityMap, project
from tests.test_gradient_check import _build


CASE = dict(nelx=4, nely=3, nelz=2, volfrac=0.46, penal=3.0, rmin=1.7, disp_thres=0.5)
SHAPE = (3, 4, 2)


def masks():
    obstacle = np.zeros(SHAPE, bool)
    obstacle[2, 1, 1] = True
    solid = np.zeros(SHAPE, bool)
    solid[1, 2, 0] = True
    return obstacle, solid


@pytest.mark.parametrize("beta", [1, 3, 16])
def test_tanh(beta):
    f = np.linspace(0, 1, 101)
    rho, d = project(f, beta, np)
    np.testing.assert_allclose(rho[[0, 50, 100]], [0.0, 0.5, 1.0], atol=1e-15)
    assert np.all(np.diff(rho) > 0) and d.min() > 0
    np.testing.assert_allclose(rho + rho[::-1], 1.0)


@pytest.mark.parametrize("beta,power", [(0.0, 3.0), (1.0, 1.0), (4.0, 2.0), (16.0, 3.0)])
@pytest.mark.parametrize("h", [1e-5, 1e-6])
def test_masked_chain_rule(beta, power, h):
    obstacle, solid = masks()
    _, _, ndof, F, free, _ = _boundary(4, 3, 2, obstacle, None, None, solid)
    ev, _ = _evaluator(SHAPE, 1.7, obstacle, solid, ndof, F, free, False)
    mapping = DensityMap(ev.H, ev.Hs, ev.obstacle_mask, solid, np)
    design = np.random.default_rng(12).uniform(0.43, 0.62, SHAPE)
    design[solid | obstacle] = 0.0

    # Independent normalization using direct distances and a dense forward map.
    coords = np.indices(SHAPE).reshape(3, -1).T
    H = np.maximum(0.0, 1.7 - np.linalg.norm(coords[:, None] - coords[None, :], axis=2))
    H[:, solid.ravel()] = 0.0
    H /= H.sum(axis=1, keepdims=True)

    def objective(x):
        f = (H @ np.where(obstacle, 0.0, x).ravel()).reshape(SHAPE)
        if beta:
            f = (np.tanh(beta / 2) + np.tanh(beta * (f - 0.5))) / (2 * np.tanh(beta / 2))
        f[solid], f[obstacle] = 1.0, 0.0
        return np.array([ev.evaluate(f, power)[0], f.sum()])

    rho, derivative = mapping(design, beta)
    c, dc, dv = ev.evaluate(rho, power, derivative)
    np.testing.assert_allclose([c, rho.sum()], objective(design), rtol=1e-10)
    assert not dc[solid | obstacle].any() and not dv[solid | obstacle].any()
    exact = np.array([dc.ravel(), dv.ravel()])
    fd = np.array(
        [
            (objective(design + h * e) - objective(design - h * e)) / (2 * h)
            for e in np.eye(design.size).reshape((-1,) + SHAPE)
        ]
    ).T
    assert np.linalg.norm(exact[0] - fd[0]) / np.linalg.norm(fd[0]) < 1e-4
    np.testing.assert_allclose(exact[1], fd[1], atol=1e-7, rtol=0)


def test_history_is_evaluated_on_the_recorded_stage():
    obstacle, solid = masks()
    rho, info = top3d(
        **CASE,
        obstacle_mask=obstacle,
        solid_mask=solid,
        projection=True,
        penal_continuation=True,
        continuation_interval=2,
        tolx=2.0,
        convergence_steps=1,  # Original one-update continuation fixture.
        save_history=True,
        history_frequency=1,
    )
    assert info["iterations"] == 9 and info["stop_reason"] == "converged"
    assert info["beta_history"] == [1, 1, 2, 2, 4, 4, 8, 8, 16, 16]
    assert info["penal_history"] == [1, 1, 1.5, 1.5, 2, 2, 2.5, 2.5, 3, 3]
    assert info["solid_elements"] == 4  # One manual solid and the three load cells.
    ev = _build(4, 3, 2, 1)[0]
    for i, field in enumerate(info["density_history"]):
        assert field[solid].min() == 1 and not field[obstacle].any()
        assert field.sum() / (field.size - 1) <= CASE["volfrac"] + 1e-12
        assert field.sum() / (field.size - 1) == pytest.approx(info["volume_history"][i])
        c = ev.evaluate(field, info["penal_history"][i])[0]
        assert c == pytest.approx(info["compliance_history"][i], rel=1e-8)
    np.testing.assert_array_equal(rho, info["density_history"][-1])


@pytest.mark.parametrize("n", [1, 4, 8])
def test_cap_before_or_at_transition(n):
    _, info = top3d(
        **CASE, projection=True, continuation_interval=2, maxloop=n, tolx=1.0, return_info=True
    )
    assert info["iterations"] == n and info["stop_reason"] == "maxloop"
    assert info["final_stage"] == (n == 8)
    json.dumps(info, allow_nan=False)


def test_legacy_and_independent_options():
    x = top3d(**CASE, maxloop=4)
    y = top3d(**CASE, maxloop=4, projection=False, solid_mask=np.zeros_like(x, bool))
    np.testing.assert_array_equal(x, y)
    _, h = top3d(**CASE, maxloop=2, projection=True, beta_continuation=False, return_info=True)
    assert h["projection_beta"] == 16 and h["final_stage"]
    _, h = top3d(**CASE, maxloop=2, penal_continuation=True, return_info=True)
    assert h["projection_beta"] == 0 and h["penal"] == 1 and not h["final_stage"]


def test_solid_only_budget():
    mask = np.ones(SHAPE, bool)
    mask[:, :, 1] = False
    x, h = top3d(**dict(CASE, volfrac=0.5), solid_mask=mask, projection=True, return_info=True)
    np.testing.assert_array_equal(x, mask)
    assert h["iterations"] == 0 and h["free_material_volume"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [dict(projection_beta=b) for b in [0, True, np.nan, 17]]
    + [
        dict(projection=1),
        dict(continuation_interval=0),
        dict(penal_continuation="no"),
        dict(solid_mask=np.ones(SHAPE, bool)),
        dict(solid_mask=np.ones(SHAPE)),
        dict(solid_mask=masks()[0], obstacle_mask=masks()[0]),
    ],
)
def test_reject_invalid(kwargs):
    with pytest.raises(ValueError):
        top3d(**CASE, **kwargs)


def test_cli_records_projection_and_reanalyzes_stl(tmp_path):
    solid = masks()[1]
    np.save(tmp_path / "pad.npy", solid)
    args = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--solid-mask",
        "pad.npy",
        "--projection",
        "--no-beta-continuation",
        "--projection-beta",
        "2",
        "--maxloop",
        "2",
        "--experiment-name",
        "check",
        "--assess-quality",
        "--export-stl",
        "--no-smooth-stl",
    ]
    for name, value in CASE.items():
        args.extend(["--" + name, str(value)])
    proc = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stderr[-1400:]
    run = tmp_path / "results/check"
    config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert config["projection"] and not config["beta_continuation"]
    assert metrics["projection_beta"] == 2 and metrics["stop_reason"] == "maxloop"
    expected = top3d(
        **CASE,
        solid_mask=solid,
        projection=True,
        projection_beta=2,
        beta_continuation=False,
        maxloop=2,
    )
    np.testing.assert_allclose(expected, np.load(run / "optimized_design.npy"))
    assert metrics["quality"]["stl"]["changed_cells"] == 0


@pytest.fixture(scope="module")
def native_v040(tmp_path_factory):
    """Compare releases on the same host, including CI runners with different BLAS kernels."""
    wheel = os.environ.get("PYTOPO3D_V040_WHEEL")
    if not wheel:
        return None
    output = tmp_path_factory.mktemp("reference") / "v040.npz"
    script = Path(__file__).with_name("_trace_v040.py")
    subprocess.run(
        [sys.executable, "-I", str(script), wheel, str(output)],
        check=True,
        cwd=output.parent,
        timeout=180,
    )
    with np.load(output, allow_pickle=False) as data:
        return dict(data)


@pytest.mark.parametrize("nx,ny,nz,vf,r", [(30, 2, 10, 0.5, 1.2), (12, 8, 6, 0.3, 3.0)])
def test_load_opt_out_against_v040(nx, ny, nz, vf, r, native_v040):
    from pytopo3d.utils.solver import get_solver

    if "SciPy" not in get_solver(False)[1]:
        if native_v040 is not None:
            pytest.fail("The same-host comparison requires SciPy")
        pytest.skip("Pinned trace uses SciPy spsolve")
    _, h = top3d(
        nx, ny, nz, vf, 3.0, r, 0.5, maxloop=200, save_history=True,
        history_frequency=1, preserve_loads=False, convergence_steps=1, matrix_free=False,
    )
    states = np.asarray(h["density_history"])[[1, 10, -1]]
    with np.load(Path(__file__).parent / "data/v040_cantilevers.npz") as ref:
        assert h["stop_reason"] == "converged" and h["iterations"] == ref[f"i{nx}"]
        archived = ref[f"n{nx}"]

    if native_v040 is not None:
        assert h["iterations"] == native_v040[f"i{nx}"]
        baseline = native_v040[f"n{nx}"]
        # No numerical tolerance between versions on an identical backend.
        np.testing.assert_array_equal(states, baseline)
        drift = np.max(np.abs(baseline - archived), axis=(1, 2, 3))
        if drift[-1] > 1e-7:
            # The old solver itself differs on this BLAS kernel. Still require
            # agreement at early steps and an identical final binary design.
            warnings.warn(
                f"v0.4.0 vs archived v0.4.0 on {nx}x{ny}x{nz}: max density differences "
                f"{drift.tolist()}. Both versions agree exactly on this host.",
                RuntimeWarning,
            )
            np.testing.assert_allclose(states[:2], archived[:2], rtol=0, atol=1e-7)
            np.testing.assert_array_equal(states[-1] >= 0.5, archived[-1] >= 0.5)
            return
    np.testing.assert_allclose(states, archived, rtol=0, atol=1e-7)


def test_capacity_warns_before_thresholding_and_respects_passive_cells():
    # A one-cell bar in a wide void cannot pass a 0.5 cutoff at this radius.
    shape = (5, 5, 5)
    void = np.ones(shape, bool)
    void[2, :, 2] = False
    force = np.zeros(shape + (3,))
    force[2, -1, 2, 2] = -1.0
    opts = dict(projection=True, obstacle_mask=void, force_field=force, return_info=True, maxloop=1)
    _, bad = top3d(5, 5, 5, 1.0, 3.0, 2.5, 0.5, preserve_loads=False, **opts)
    assert not bad["filter_capacity"]["load_path"]
    assert bad["filter_capacity"]["unreachable_cells"] == 5
    x, good = top3d(5, 5, 5, 1.0, 3.0, 2.5, 0.5, solid_mask=~void, **opts)
    assert good["filter_capacity"]["load_path"]
    np.testing.assert_array_equal(x, ~void)
