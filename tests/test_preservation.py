"""Regression tests for prescribed interfaces and post-optimization checks."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pytopo3d.core.optimizer import top3d
from pytopo3d.core.preservation import resolve_solid_mask
from pytopo3d.core.quality import assess_design, inspect_stl, verification_summary
from pytopo3d.utils.export import voxel_to_stl


SHAPE = (3, 6, 2)
CASE = (6, 3, 2, 0.5, 3.0, 1.5, 0.5)


def test_default_load_footprint_and_historical_opt_out():
    rho, info = top3d(*CASE, maxloop=1, return_info=True)
    assert info["preserve_loads"] and not info["preserve_supports"]
    assert info["solid_elements"] == 3
    assert np.all(rho[:, -1, 0] == 1)
    assert not np.all(rho[:, 0, :] == 1)
    assert rho.mean() <= 0.5 + 1e-12
    assert info["connectivity"]["missing_load_nodes"] == 0
    old = top3d(*CASE, maxloop=1, preserve_loads=False)
    assert not np.all(old[:, -1, 0] == 1)
    pads = np.zeros(SHAPE, bool)
    pads[:, -1, 0] = True
    manual = top3d(*CASE, maxloop=1, preserve_loads=False, solid_mask=pads)
    np.testing.assert_array_equal(rho, manual)


@pytest.mark.parametrize("projection", [False, True])
def test_forces_and_overlapping_pads_use_one_budget(projection):
    force = np.zeros(SHAPE + (3,))
    force[0, -1, 1] = [0.1, 0, -1]
    force[1, -1, 1, 2] = -1
    support = np.zeros(SHAPE, bool)
    support[:, 0, :] = True
    user = np.zeros(SHAPE, bool)
    user[0, 0, 0] = user[0, -1, 1] = user[2, 2, 1] = True
    args = dict(force_field=force, support_mask=support, solid_mask=user, preserve_supports=True)
    pads = resolve_solid_mask(SHAPE, **args)
    assert pads.sum() == 9
    assert not pads[:, -1, 0].any()
    rho, h = top3d(
        *CASE, **args, projection=projection, maxloop=3, save_history=True, history_frequency=1
    )
    assert h["solid_elements"] == 9
    assert user.sum() == 3 and support.sum() == 6
    assert h["connectivity"]["missing_load_nodes"] == 0
    for field in h["density_history"]:
        assert np.all(field[pads] == 1) and field.mean() <= 0.5 + 1e-12
    np.testing.assert_array_equal(h["density_history"][-1], rho)


def test_fixed_budget_can_converge_without_a_load_path():
    with pytest.raises(ValueError, match="volume budget"):
        top3d(6, 3, 2, 0.08, 3.0, 1.5, 0.5)
    rho, h = top3d(6, 3, 2, 3 / 36, 3.0, 1.5, 0.5, return_info=True)
    assert h["iterations"] == 0 and h["stop_reason"] == "converged"
    assert h["fixed_design"] and h["stable_steps"] == 0 and h["convergence_steps"] == 3
    assert h["connectivity"]["missing_load_nodes"] == 0
    assert not h["connectivity"]["load_path"]
    report = assess_design(rho, volfrac=3 / 36)
    assert report["binary"]["compliance"] is None
    verdict = verification_summary(report, h["stop_reason"])
    assert not verdict["geometry_passed"] and not verdict["reanalysis_passed"]
    assert not verdict["verified"]


def test_masks_respect_exclusions_and_validate_switches():
    void = np.zeros(SHAPE, bool)
    void[1, -1, 0] = void[1, 0, 0] = True
    pads = resolve_solid_mask(SHAPE, obstacle_mask=void, preserve_supports=True)
    assert pads.sum() == 7 and not pads[void].any()
    with pytest.raises(ValueError, match="support_mask"):
        resolve_solid_mask(SHAPE, obstacle_mask=void, support_mask=void, preserve_supports=True)
    with pytest.raises(ValueError, match="excluded"):
        resolve_solid_mask(SHAPE, obstacle_mask=void, force_field=np.ones(SHAPE + (3,)))
    for name in ("preserve_loads", "preserve_supports"):
        with pytest.raises(ValueError, match="boolean"):
            top3d(*CASE, **{name: "false"})


def test_verification_requires_actual_delivered_geometry(tmp_path):
    rho = np.ones(SHAPE)
    report = assess_design(rho, volfrac=1)
    assert verification_summary(report, "converged")["verified"]
    assert verification_summary(report, "settled")["verified"]
    assert not verification_summary(report, "maxloop")["verified"]
    assert not verification_summary(report, "converged", require_stl=True)["verified"]
    mesh = tmp_path / "part.stl"
    assert inspect_stl(mesh, SHAPE)["flags"] == ["invalid_mesh"]
    voxel_to_stl(rho[:, :-1, :], str(mesh), smooth_mesh=False)
    opts = dict(solid_mask=resolve_solid_mask(SHAPE))
    geometry = inspect_stl(mesh, SHAPE, **opts)
    assert geometry["missing_solid_cells"] == 3 and "disconnected" in geometry["flags"]
    q = assess_design(rho, volfrac=1, stl_path=mesh, **opts)
    assert q["binary"]["load_path"] and q["stl"]["compliance"] is None
    assert not verification_summary(q, "converged")["verified"]


@pytest.mark.parametrize("capped", [False, True])
def test_cli_verification_saves_metrics_before_exit(tmp_path, capped):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--experiment-name",
        "check",
        "--nelx",
        "6",
        "--nely",
        "3",
        "--nelz",
        "2",
        "--volfrac",
        "1",
        "--preserve-supports",
        "--verify",
        "--projection",
        "--export-stl",
        "--preserve-boundaries",
        "--continuation-interval",
        "2",
    ]
    if capped:
        cmd.extend(["--maxloop", "1"])
    run = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert run.returncode == (3 if capped else 0), (run.stdout[-800:], run.stderr[-800:])
    metrics = json.loads((tmp_path / "results/check/metrics.json").read_text())
    assert metrics["solid_elements"] == 9 and metrics["preserve_supports"]
    assert metrics["quality"]["stl"]["status"] == "solved"
    assert metrics["verification"]["verified"] == (not capped)
    assert metrics["verification"]["optimization"] == ("maxloop" if capped else "converged")


def test_screening_and_geometry_have_distinct_outcomes():
    rho = np.ones(SHAPE)
    report = assess_design(rho, volfrac=0.8)
    result = verification_summary(report, "converged")
    assert result["geometry_passed"] and result["reanalysis_passed"]
    assert set(result["screening_flags"]) == {"physical.volume", "binary.volume"}
    assert not result["verified"]


def test_historical_study_modes_and_support_choices():
    from scripts.verify_output import settings

    for mode in "ABCDE":
        assert not settings(mode, "portal")["preserve_loads"]
        assert not settings(mode, "portal")["preserve_supports"]
    for case in ("vault", "spire", "portal", "rotor"):
        opts = settings("F", case)
        assert opts["preserve_loads"] and opts["projection"]
        assert opts["preserve_supports"] == (case in {"portal", "spire"})


@pytest.mark.parametrize(
    "options,expected",
    [
        (["--stl-level", "2"], 2),
        ([], 0),
        (["--smooth-stl"], 3),
        (["--no-smooth-stl"], 0),
    ],
)
def test_cli_usage_and_actual_stl_outcomes(tmp_path, options, expected):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--experiment-name",
        "export",
        "--nelx",
        "6",
        "--nely",
        "3",
        "--nelz",
        "2",
        "--volfrac",
        "1",
        "--export-stl",
        "--verify",
        *options,
    ]
    run = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert run.returncode == expected, (run.stdout[-800:], run.stderr[-800:])
    path = tmp_path / "results/export/metrics.json"
    if expected == 2:
        assert not path.exists()
        return
    metrics = json.loads(path.read_text())
    assert metrics["stop_reason"] == "converged"
    assert metrics["quality"]["binary"]["load_path"]
    assert metrics["verification"]["solver"] == metrics["quality"]["solver"]
    assert metrics["verification"]["verified"] == (expected == 0)
    assert bool(metrics["quality"]["stl"]["missing_solid_cells"]) == (expected == 3)


def test_cli_retains_failed_solver_state(monkeypatch, tmp_path):
    import main as cli
    from pytopo3d.core.optimizer import OptimizationError

    def fail(**kwargs):
        raise OptimizationError(RuntimeError("solver test"), 7, {"density_history": [np.ones(1)]})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--experiment-name", "failure", "--verify"])
    monkeypatch.setattr(cli, "visualize_initial_setup", lambda **kwargs: None)
    monkeypatch.setattr(cli, "execute_optimization", fail)
    assert cli.main() == 1
    report = json.loads((tmp_path / "results/failure/metrics.json").read_text())
    assert report["stop_reason"] == "failed" and report["iterations"] == 7
    assert "solver test" in report["error"] and "density_history" not in report


def test_default_load_pad_covers_the_assembled_edge():
    from pytopo3d.utils.assembly import build_force_vector, incident_nodes

    ny, nx, nz = SHAPE
    ndof = 3 * (ny + 1) * (nx + 1) * (nz + 1)
    loaded = np.flatnonzero(build_force_vector(nx, ny, nz, ndof)) // 3
    nodes = incident_nodes(resolve_solid_mask(SHAPE))
    edge = np.ravel_multi_index((np.arange(ny + 1), nx, 0), nodes.shape, order="F")
    np.testing.assert_array_equal(loaded, edge)
    assert nodes.ravel(order="F")[loaded].all()


def test_initial_mapping_failure_records_state_zero(monkeypatch):
    from pytopo3d.core.optimizer import OptimizationError
    from pytopo3d.core.physical import DensityMap

    def fail(*args):
        raise RuntimeError("initial filter failure")

    monkeypatch.setattr(DensityMap, "__call__", fail)
    with pytest.raises(OptimizationError, match="initial filter failure") as error:
        top3d(*CASE, save_history=True)
    assert error.value.history["iterations"] == 0
    assert error.value.history["density_history"] == []
