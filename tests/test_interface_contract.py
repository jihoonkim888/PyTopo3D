"""Exercise the installed dependencies and real CLI in an isolated directory."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from pytopo3d.cli.parser import parse_args
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl, voxel_to_stl_tpms
from pytopo3d.utils.import_design_space import import_stl
from pytopo3d.utils.obstacles import parse_obstacle_config_file
from pytopo3d.utils.results_manager import ResultsManager
from tests.test_independent_fem import CASE


def test_cli_matches_api_and_records_status(tmp_path):
    args = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--experiment-name",
        "audit",
        "--output",
        "solution.npy",
        "--create-animation",
        "--animation-frequency",
        "2",
        "--animation-fps",
        "5",
    ]
    for name, value in CASE.items():
        args.extend([f"--{name}", str(value)])
    proc = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stderr[-1500:]
    run = tmp_path / "results" / "audit"
    config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert all(config[k] == v for k, v in CASE.items())
    assert metrics["stop_reason"] == "maxloop" and metrics["iterations"] == 3
    rho, info = top3d(**CASE, return_info=True)
    np.testing.assert_allclose(np.load(run / "solution.npy"), rho, atol=1e-8)
    assert metrics["compliance"] == pytest.approx(info["compliance"], rel=1e-8)
    with Image.open(run / "visualizations" / "optimization_animation.gif") as gif:
        assert gif.n_frames == 3
        assert gif.info["duration"] == 200


def test_duplicate_names_preserve_results(tmp_path):
    first = ResultsManager(str(tmp_path), "audit")
    output = first.save_result(np.ones(3))
    second = ResultsManager(str(tmp_path), "audit")
    second.save_result(np.zeros(3))
    np.testing.assert_array_equal(np.load(output), np.ones(3))


def test_cli_smoothing_explicit():
    assert not parse_args([]).smooth_stl
    assert parse_args(["--smooth-stl"]).smooth_stl
    assert not parse_args(["--no-smooth-stl"]).smooth_stl


@pytest.mark.parametrize("scale", [1, 2])
def test_voxel_bounds_use_grid_coordinates(scale):
    mesh = voxel_to_stl(np.ones((3, 5, 2)), smooth_mesh=False, upscale_factor=scale)
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [5, 3, 2]], atol=1e-6)


def test_tpms_respects_per_axis_spacing():
    mesh = voxel_to_stl_tpms(np.ones((3, 10, 5)), None, t_shell=3, plot_mapping=False)
    assert np.isfinite(mesh.vertices).all()
    np.testing.assert_allclose(mesh.bounds.mean(axis=0), [20, 6, 10], atol=0.1)


def test_empty_geometry(tmp_path):
    empty = tmp_path / "empty.stl"
    empty.write_text("solid empty\nendsolid empty\n")
    with pytest.raises((ValueError, ImportError)):
        import_stl(str(empty))


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"obstacles": [{"type": "cube", "size": 0.01}]},
        {"obstacles": [{"type": "sphere", "radius": -1}]},
    ],
)
def test_invalid_or_empty_obstacle(tmp_path, data):
    cfg = tmp_path / "invalid.json"
    cfg.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        parse_obstacle_config_file(cfg, (3, 4, 2))


@pytest.mark.parametrize("depth", [1, 5])
def test_tpms_full_grid_including_single_layer(depth):
    mesh = voxel_to_stl_tpms(np.ones((3, 10, depth)), None, t_shell=3, plot_mapping=False)
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [40, 12, 4 * depth]], atol=1e-5)
    assert mesh.is_watertight and mesh.volume > 0


@pytest.mark.parametrize("smooth", [True, False])
def test_export_winding_and_domain(smooth):
    mesh = voxel_to_stl(np.ones((3, 20, 2)), smooth_mesh=smooth)
    assert mesh.is_watertight and mesh.volume > 0
    assert np.all(mesh.bounds[0] >= -1e-6)
    assert np.all(mesh.bounds[1] <= np.array([20, 3, 2]) + 1e-6)


@pytest.mark.parametrize("kind", ["cube", "sphere", "cylinder"])
def test_centered_obstacle_is_symmetric(kind):
    from pytopo3d.utils.obstacles import create_obstacle_from_config

    mask = create_obstacle_from_config((6, 8, 4), dict(type=kind, size=0.5, radius=0.25))
    assert mask.any()
    np.testing.assert_array_equal(mask, mask[::-1, ::-1, ::-1])


@pytest.mark.parametrize("axis", [True, 2.0, 3])
def test_reject_bad_cylinder_axis(axis):
    from pytopo3d.utils.obstacles import create_obstacle_from_config

    with pytest.raises(ValueError, match="axis"):
        create_obstacle_from_config((6, 8, 4), dict(type="cylinder", axis=axis))


def test_failed_requested_export_recorded(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "main.py"),
            "--nelx",
            "4",
            "--nely",
            "3",
            "--nelz",
            "2",
            "--maxloop",
            "1",
            "--experiment-name",
            "empty-surface",
            "--no-preserve-loads",  # Otherwise there is always material at 0.99.
            "--export-stl",
            "--stl-level",
            ".99",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode != 0
    metrics = json.loads((tmp_path / "results" / "empty-surface" / "metrics.json").read_text())
    assert metrics["stl_exported"] is False and metrics["stl_requested"] is True


def test_example_scripts_use_valid_arguments():
    import shlex

    for script in (Path(__file__).resolve().parents[1] / "scripts").glob("run_*.sh"):
        tokens = shlex.split(script.read_text().replace(chr(92) + "\n", " "), comments=True)
        assert tokens[:2] == ["python", "main.py"]
        parse_args(tokens[2:])


@pytest.mark.parametrize("kwargs", [{"padding": -1}, {"upscale_factor": 1.5}, {"upscale_factor": 0}])
def test_invalid_stl_sampling_options(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        voxel_to_stl(np.ones((3, 5, 2)), smooth_mesh=False, **kwargs)


def test_tpms_default_preserves_existing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = [Path("gyroid_with_shell.stl"), Path("stromberg_mapping.png")]
    for path in names:
        path.write_bytes(b"previous result")
    data = np.ones((2, 2, 2))
    mesh = voxel_to_stl_tpms(data)
    assert len(mesh.faces) > 0
    for path in names:
        assert path.read_bytes() == b"previous result"
    assert voxel_to_stl_tpms(data, "requested.stl", plot_mapping=True) == "requested.stl"
    assert Path("requested.stl").stat().st_size > 0
    assert names[1].read_bytes().startswith(b"\x89PNG")


def test_unmeshable_inputs():
    with pytest.raises(ValueError, match="level"):
        voxel_to_stl(np.full((3, 3, 3), 0.3))
    with pytest.raises(ValueError, match="three-dimensional"):
        voxel_to_stl_tpms(np.ones((3, 3)))
    with pytest.raises(ValueError, match="zero_thresh"):
        voxel_to_stl_tpms(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError, match="res_factor"):
        voxel_to_stl_tpms(np.ones((3, 3, 3)), res_factor=True)
