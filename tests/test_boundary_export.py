"""Check projected STL geometry against analytic edges and actual STL bytes."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

from pytopo3d.cli.parser import parse_args
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.stl_sampling import sample_stl


def projected(t, beta=16.0):
    return 0.5 + 0.5 * np.tanh(beta * (t - 0.5)) / np.tanh(beta / 2)


@pytest.mark.parametrize("beta", [1.0, 3.5, 16.0])
def test_interpolate_free_edges_only(beta):
    # One row has an obstacle, a free crossing, a pad, another free
    # crossing, then a boundary against exterior padding.
    t = np.broadcast_to([0, 0.56, 0.32, 1, 0.34, 0.61], (3, 2, 6)).swapaxes(1, 2)
    rho = projected(t, beta)
    raw = voxel_to_stl(rho, padding=2, smooth_mesh=False)
    mesh = voxel_to_stl(
        rho,
        padding=2,
        preserve_boundaries=True,
        projection_beta=beta,
        obstacle_mask=t == 0,
        solid_mask=t == 1,
    )
    np.testing.assert_array_equal(rho, projected(t, beta))
    np.testing.assert_array_equal(mesh.faces, raw.faces)
    x = raw.vertices[:, 0]
    free_a = (x > 1.5) & (x < 2.5)
    free_b = (x > 4.5) & (x < 5.5)
    fixed = ~(free_a | free_b)
    assert free_a.sum() == free_b.sum() == 6
    np.testing.assert_array_equal(mesh.vertices[fixed], raw.vertices[fixed])
    np.testing.assert_array_equal(mesh.vertices[:, 1:], raw.vertices[:, 1:])
    np.testing.assert_allclose(mesh.vertices[free_a, 0], 1.5 + 0.06 / 0.24, atol=1e-6)
    np.testing.assert_allclose(mesh.vertices[free_b, 0], 4.5 + 0.16 / 0.27, atol=1e-6)
    assert mesh.is_volume and mesh.body_count == raw.body_count == 3
    assert abs(mesh.volume - raw.volume) > 1e-4


def test_masked_cavity_and_exterior_volume():
    obstacle = np.zeros((5, 7, 4), dtype=bool)
    obstacle[1:3, 2:4, 1:3] = True
    rho = np.where(obstacle, 0, 0.79)
    raw = voxel_to_stl(rho, smooth_mesh=False)
    mesh = voxel_to_stl(
        rho,
        preserve_boundaries=True,
        projection_beta=16,
        obstacle_mask=obstacle,
    )
    # Every crossing touches either padding or a prescribed void.
    assert mesh.is_volume and mesh.body_count == 2
    assert mesh.volume == pytest.approx(raw.volume, abs=1e-8)
    np.testing.assert_array_equal(mesh.vertices, raw.vertices)


def test_saddle_keeps_physical_triangulation():
    # The decider on this checkerboard face flips after projection even
    # though the same two diagonal samples remain above the threshold.
    t = np.repeat(np.array([[0.62, 0.45], [0.10, 0.62]])[..., None], 2, axis=2)
    rho = projected(t)
    raw = voxel_to_stl(rho, smooth_mesh=False)
    before = voxel_to_stl(t, smooth_mesh=False)
    mesh = voxel_to_stl(rho, preserve_boundaries=True, projection_beta=16)
    assert before.body_count == 2
    assert mesh.is_volume and mesh.body_count == raw.body_count == 1
    np.testing.assert_array_equal(mesh.faces, raw.faces)
    assert not np.array_equal(mesh.vertices, raw.vertices)


def test_planar_surface_and_stl_roundtrip(tmp_path):
    y, x, z = np.indices((9, 16, 7))
    t = np.clip(0.5 + 0.17 * (x + 0.61 * y + 0.29 * z - 10.373), 0, 1)
    rho = projected(t)
    raw = voxel_to_stl(rho, smooth_mesh=False)
    mesh = voxel_to_stl(rho, preserve_boundaries=True, projection_beta=16)
    # Stay clear of the exterior. Every edge on this plane has an analytic hit.
    points = raw.vertices[raw.face_adjacency_edges].mean(axis=1)
    zone = np.all((points > 1.6) & (points < np.array([16, 9, 7]) - 1.6), axis=1)
    assert zone.sum() > 30
    assert np.max(raw.face_adjacency_angles[zone]) > np.deg2rad(20)
    assert np.max(mesh.face_adjacency_angles[zone]) < np.deg2rad(0.1)
    path = tmp_path / "plane.stl"
    mesh.export(path)
    cells, info = sample_stl(path, rho.shape)
    assert info["ambiguous_centres"] == 0
    assert info["mesh_volume"] == pytest.approx(mesh.volume)
    np.testing.assert_array_equal(cells, t >= 0.5)
    assert label(cells)[1] == 1 and mesh.euler_number == raw.euler_number


def test_legacy_smoothing_and_exact_midpoint():
    rho = np.full((3, 5, 2), 0.8)
    rho[:, 1, :] = 0.5
    expected = voxel_to_stl(rho, smooth_mesh=True)
    assert not np.array_equal(voxel_to_stl(rho).vertices, expected.vertices)
    actual = voxel_to_stl(rho, preserve_boundaries=True, projection_beta=16)
    raw = voxel_to_stl(rho, smooth_mesh=False)
    np.testing.assert_array_equal(voxel_to_stl(rho).vertices, raw.vertices)
    np.testing.assert_array_equal(actual.vertices, raw.vertices)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"projection_beta": None},
        {"projection_beta": 0},
        {"projection_beta": True},
        {"projection_beta": np.nan},
        {"projection_beta": 17},
        {"smooth_mesh": True},
        {"level": 0.4},
        {"upscale_factor": 2},
        {"preserve_boundaries": False},
        {"obstacle_mask": np.zeros((5, 3, 2), bool)},
        {"solid_mask": np.zeros((3, 5, 2))},
        {"obstacle_mask": np.ones((3, 5, 2), bool)},
        {"solid_mask": np.ones((3, 5, 2), bool)},
    ],
)
def test_reject_inconsistent_export(kwargs):
    opts = {"preserve_boundaries": True, "projection_beta": 16}
    opts.update(kwargs)
    with pytest.raises(ValueError):
        voxel_to_stl(np.full((3, 5, 2), 0.8), **opts)


@pytest.mark.parametrize(
    "args",
    [
        ["--export-stl"],
        ["--projection"],
        ["--projection", "--export-stl", "--smooth-stl"],
        ["--projection", "--export-stl", "--stl-level", "0.6"],
    ],
)
def test_cli_rejects_incompatible_flags(args):
    with pytest.raises(SystemExit):
        parse_args(["--preserve-boundaries", *args])


def test_cli_uses_returned_stage_and_masks(tmp_path):
    solid = np.zeros((3, 6, 2), dtype=bool)
    solid[:, 0, :] = True
    np.save(tmp_path / "pads.npy", solid)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--experiment-name",
        "projected",
        "--nelx",
        "6",
        "--nely",
        "3",
        "--nelz",
        "2",
        "--volfrac",
        "0.52",
        "--rmin",
        "1.6",
        "--maxloop",
        "3",
        "--continuation-interval",
        "2",
        "--projection",
        "--solid-mask",
        "pads.npy",
        "--export-stl",
        "--preserve-boundaries",
    ]
    run = tmp_path / "results" / "projected"
    proc = subprocess.run(
        cmd, cwd=tmp_path, capture_output=True, text=True, timeout=90, check=False
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["projection_beta"] == 2 and metrics["preserve_boundaries"]
    assert metrics["stl_exported"] and not metrics["stl_smoothed"]
    assert metrics["stl_geometry"]["missing_solid_cells"] == 0
    assert metrics["solid_elements"] == int(solid.sum()) + 3
    solid[:, -1, 0] = True
    expected = voxel_to_stl(
        str(run / "optimized_design.npy"),
        preserve_boundaries=True,
        projection_beta=2,
        solid_mask=solid,
    )
    assert (run / "optimized_design.stl").read_bytes() == expected.export(file_type="stl")
