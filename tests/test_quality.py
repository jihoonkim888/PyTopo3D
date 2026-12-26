"""Reanalysis and geometric integrity are independent of optimizer termination."""

import json

import numpy as np
import pytest
import trimesh

from pytopo3d.core.quality import assess_design
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.stl_sampling import sample_stl
from tests.test_gradient_check import _build


def test_work_is_recomputed_without_filter():
    x, h = top3d(
        5,
        3,
        2,
        0.7,
        3.0,
        1.7,
        0.5,
        projection=True,
        projection_beta=2.0,
        maxloop=4,
        return_info=True,
    )
    q = assess_design(x, volfrac=0.7, penal=h["penal"], threshold=0.2)
    json.dumps(q, allow_nan=False)
    assert q["physical"]["compliance"] == pytest.approx(h["compliance"], rel=1e-8)
    ev = _build(5, 3, 2, 1.0)[0]
    expected = ev.evaluate((x >= 0.2).astype(float), 1.0)[0]
    assert q["binary"]["compliance"] == pytest.approx(expected, rel=1e-8)
    assert q["binary"]["residual"] < 1e-4


def test_empty_and_unsupported_load_nodes():
    x = np.full((2, 5, 2), 0.45)
    q = assess_design(x, volfrac=0.45)
    assert q["physical"]["gray_fraction"] == 1
    assert q["binary"]["components"] == 0
    assert q["binary"]["missing_load_nodes"] == 3
    assert q["binary"]["compliance"] is None
    assert q["thresholds"]["0.4"]["load_path"]
    assert not q["thresholds"]["0.5"]["load_path"]
    x[:, :4, :] = 1
    q = assess_design(x, volfrac=1.0)
    assert q["binary"]["components"] == 1 and "binary.disconnected" in q["flags"]


@pytest.mark.parametrize("offset", [1, 2])
def test_disallow_edge_or_corner_as_load_path(offset):
    # A one-cell loaded block touches a clamped block along an edge or corner.
    x = np.zeros((2, 2, 2))
    x[0, 0, 0] = x[1, 1, offset - 1] = 1
    force = np.zeros(x.shape + (3,))
    force[1, 1, offset - 1, 2] = -1.0
    q = assess_design(x, volfrac=0.25, force_field=force)
    assert q["binary"]["component_cells"] == [1, 1]
    assert q["binary"]["missing_load_nodes"] == 0
    assert q["binary"]["unanchored_cells"] == 1
    assert not q["binary"]["load_path"]


def test_lost_support_patch_and_island_survive():
    rho = np.zeros((5, 6, 2))
    rho[0, :, 0] = 1
    rho[4, 4, 1] = 1
    support = np.zeros_like(rho, bool)
    support[[0, 4], 0, 0] = True
    force = np.zeros(rho.shape + (3,))
    force[0, -1, 0, 2] = -1.0
    q = assess_design(rho, volfrac=7 / 60, force_field=force, support_mask=support)
    assert q["binary"]["load_path"] and q["binary"]["detached_cells"] == 1
    assert q["binary"]["lost_support_patches"] == 1
    assert "binary.lost_support_patches" in q["flags"]
    assert "binary.components" in q["flags"]


@pytest.mark.parametrize("scale", [1, 2])
def test_stl_keeps_offset_axis_order_and_voids(tmp_path, scale):
    cells = np.zeros((7, 12, 6), bool)
    cells[1:6, 3:11, 1:6] = True
    cells[3, 6, 3] = False
    cells[2, 8, :] = False
    f = tmp_path / "hollow.stl"
    voxel_to_stl(cells, str(f), smooth_mesh=False, upscale_factor=scale)
    actual, meta = sample_stl(f, cells.shape)
    np.testing.assert_array_equal(cells, actual)
    assert meta["ambiguous_centres"] == 0
    assert len(meta["shell_volumes"]) == 2 and min(meta["shell_volumes"]) < 0


def test_actual_file_drives_stl_diagnostics(tmp_path):
    rho = np.ones((3, 5, 3))
    rho[1, 1, 1] = 0
    mask = rho == 0
    path = tmp_path / "out.stl"
    solid = np.zeros_like(mask)
    solid[0, 0, 0] = True
    voxel_to_stl(np.ones_like(rho), str(path), smooth_mesh=False)
    q = assess_design(rho, volfrac=1.0, obstacle_mask=mask, solid_mask=solid, stl_path=path)
    assert q["stl"]["changed_cells"] == 1
    assert "stl.changed_cells" in q["flags"]
    assert "stl.obstacle_intrusions" in q["flags"]
    assert q["stl"]["compliance"] != q["binary"]["compliance"]
    voxel_to_stl(rho, str(path), smooth_mesh=True, smooth_iterations=5)
    q = assess_design(rho, volfrac=1.0, solid_mask=solid, stl_path=path)
    assert q["stl"]["changed_cells"] > 0 and q["stl"]["missing_solid_cells"] == 1


def test_invalid_mesh_is_not_a_success(tmp_path):
    path = tmp_path / "open.stl"
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(4))
    mesh.export(path)
    q = assess_design(np.ones((3, 4, 2)), volfrac=1, stl_path=path)
    assert q["stl"]["status"] == "invalid_mesh" and q["binary"]["status"] == "solved"


def test_linear_failure_is_not_a_success(monkeypatch):
    from pytopo3d.core import optimizer

    def fail(*a):
        raise RuntimeError("singular")

    monkeypatch.setattr(optimizer, "get_solver", lambda _: (fail, "failed"))
    q = assess_design(np.ones((3, 4, 2)), volfrac=1, matrix_free=False)
    assert q["flags"] == ["physical.solve_failed", "binary.solve_failed"]


@pytest.mark.parametrize(
    "rho",
    [np.array([0, 1]), np.ones((1, 1, 1)) * np.nan, np.ones((1, 1, 1)) * 1.1, np.array([[["a"]]])],
)
def test_bad_density(rho):
    with pytest.raises(ValueError):
        assess_design(rho, volfrac=0.5)


def test_fixed_loads_do_not_create_false_missing_load_nodes():
    rho = np.zeros((4, 5, 2))
    rho[0, :, 0] = 1
    support = np.zeros_like(rho, bool)
    support[[0, 3], 0, 0] = True
    force = np.zeros(rho.shape + (3,))
    force[0, -1, 0, 2] = -1.0
    force[3, 0, 0, 0] = 5.0  # all eight corners fixed, no work
    q = assess_design(rho, volfrac=1.0, support_mask=support, force_field=force)
    assert q["binary"]["load_path"]
    assert q["binary"]["missing_load_nodes"] == 0
    assert q["binary"]["lost_support_patches"] == 1


def test_low_level_allows_only_the_export_padding(tmp_path):
    from pytopo3d.core.quality import inspect_stl

    rho = np.ones((3, 6, 2))
    path = tmp_path / "level03.stl"
    voxel_to_stl(rho, str(path), level=0.3, smooth_mesh=False)
    q = assess_design(rho, volfrac=1, threshold=0.3, stl_path=path)
    assert q["stl"]["status"] == "solved"
    assert q["stl"]["exterior_extension"] == pytest.approx(0.2, abs=1e-6)
    assert q["stl"]["changed_cells"] == 0
    assert not inspect_stl(path, rho.shape, threshold=0.3)["flags"]
    assert inspect_stl(path, rho.shape)["flags"] == ["invalid_mesh"]
    mesh = trimesh.load_mesh(path)
    mesh.apply_translation([0.01, 0, 0])
    mesh.export(path)
    assert inspect_stl(path, rho.shape, threshold=0.3)["flags"] == ["invalid_mesh"]
