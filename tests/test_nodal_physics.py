"""Check physical units, direct boundary data and attachment under directional supports."""

import numpy as np
import pytest

from pytopo3d.core.optimizer import _boundary, _evaluator, top3d
from pytopo3d.core.quality import assess_design, inspect_stl
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.stl_sampling import _scan, sample_stl


def bar(nx=4, ny=2, nz=3, tension=600.0):
    """A pointwise-exact H8 patch with three planes of symmetry and a free end."""
    forces = np.zeros((ny + 1, nx + 1, nz + 1, 3))
    fixed = np.zeros_like(forces, dtype=bool)
    fixed[:, 0, :, 0] = fixed[0, :, :, 1] = fixed[:, :, 0, 2] = True
    # Lump uniform tractions via each exposed square's four corner weights.
    for iy in range(ny):
        for iz in range(nz):
            forces[iy : iy + 2, nx, iz : iz + 2, 0] += tension / (4 * ny * nz)
    return {"nodal_forces": forces, "fixed_dofs": fixed}


@pytest.mark.parametrize("nu", [-0.15, 0.27, 0.41])
@pytest.mark.parametrize("pitch", [0.25, 2.5])
def test_exact_axial_work(nu, pitch):
    E = 210000.0
    opts = dict(**bar(), young_modulus=E, poisson_ratio=nu, pitch=pitch)
    rho, info = top3d(4, 2, 3, 1, 3, 1, 0.5, maxloop=1, return_info=True, **opts)
    assert not info["preserve_loads"] and info["solid_elements"] == 0
    assert info["connectivity"]["load_path"]
    report = assess_design(rho, volfrac=1, **opts)
    # C = P^2 L / (A E)
    expected = 600**2 * (4 * pitch) / (2 * 3 * pitch**2 * E)
    for field in (info, report["physical"], report["binary"]):
        assert field["compliance"] == pytest.approx(expected, rel=1e-8)


def test_nodal_order_and_material_sensitivity():
    opts = bar()
    f = opts["nodal_forces"]
    f[1, 3, 2, :] = [6.0, 7.5, -3.0]
    void, _, ndof, force, free, fixed = _boundary(4, 2, 3, None, None, None, None, **opts)
    np.testing.assert_array_equal(force.reshape(4, 5, 3, 3)[2, 3, 1], [6, 7.5, -3])
    assert not np.intersect1d(free, fixed).size and len(free) + len(fixed) == ndof
    ev, _ = _evaluator(
        void.shape,
        1,
        void,
        None,
        ndof,
        force,
        free,
        False,
        young_modulus=71235.0,
        pitch=0.28,
        poisson_ratio=0.22,
    )
    x = np.linspace(0.4, 0.8, void.size).reshape(void.shape)
    _, dc, _ = ev.evaluate(x, 3)
    for index in ((0, 0, 1), (1, 3, 2)):
        step = np.zeros_like(x)
        h = 1e-5
        step[index] = h
        fd = (ev.evaluate(x + step, 3)[0] - ev.evaluate(x - step, 3)[0]) / (2 * h)
        assert dc[index] == pytest.approx(fd, rel=1e-6)


def test_loss_of_one_directional_restraint_blocks_reanalysis():
    opts = bar()
    # A symmetry face, a roller line and one remote anchor pin all six modes.
    fix = opts["fixed_dofs"]
    fix.fill(False)
    fix[:, 0, :, 0] = True
    fix[0, 0, :, 1] = True
    fix[2, 2, 0, 2] = True
    opts["nodal_forces"].fill(0)
    opts["nodal_forces"][0, -1, 0, 0] = 1.0
    rho = np.ones((2, 4, 3))
    assert assess_design(rho, volfrac=1, **opts)["binary"]["load_path"]
    rho[1] = 0.49
    result = assess_design(rho, volfrac=1, **opts)["binary"]
    assert result["components"] == 1
    assert result["missing_load_nodes"] == 0 and result["lost_support_patches"] == 1
    assert not result["load_path"] and result["compliance"] is None
    fix[2, 2, 0, 2] = False
    with pytest.raises(ValueError, match="rigid"):
        assess_design(rho, volfrac=1, **opts)


def test_two_fragments_cannot_pool_constraints():
    opts = bar()
    fix = opts["fixed_dofs"]
    fix.fill(False)
    fix[:, 0, :, :2] = True
    fix[:, -1, :, 2] = True
    rho = np.ones((2, 4, 3))
    rho[:, 2, :] = 0.49
    check = assess_design(rho, volfrac=1, **opts)["binary"]
    assert check["components"] == 2 and check["unanchored_cells"] == 18
    assert check["missing_fixed_nodes"] == check["missing_load_nodes"] == 0
    assert not check["load_path"] and check["compliance"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"young_modulus": 0},
        {"young_modulus": np.inf},
        {"poisson_ratio": -1},
        {"poisson_ratio": 0.5},
        {"pitch": 0},
        {"pitch": True},
        {"callback": "print"},
        {"preserve_loads": True},
        {"preserve_supports": True},
        {"support_mask": np.ones((2, 4, 3), bool)},
        {"force_field": np.zeros((2, 4, 3, 3))},
        {"nodal_forces": np.ones((3, 5, 4))},
        {"nodal_forces": np.full((3, 5, 4, 3), np.nan)},
        {"fixed_dofs": np.zeros((3, 5, 4, 3))},
        {"fixed_dofs": np.zeros((3, 5, 4, 3), bool)},
    ],
)
def test_invalid_setup(bad):
    with pytest.raises(ValueError):
        top3d(4, 2, 3, 1.0, 3, 1, 0.5, **{**bar(), **bad})


def test_callback_snapshots_are_evaluated_and_isolated():
    opts = dict(**bar(), young_modulus=1000.0, pitch=0.4)
    states = []

    def check(state):
        states.append(state["iteration"])
        rho = state["density"]
        q = assess_design(rho, volfrac=0.5, **opts)
        assert q["physical"]["compliance"] == pytest.approx(state["compliance"])
        assert rho.mean() == pytest.approx(state["volume_fraction"])
        rho.fill(0)  # must not modify the PDE solve or the returned field

    args = dict(**opts, maxloop=3, tolx=0.0)
    x = top3d(4, 2, 3, 0.5, 3, 1, 0.5, callback=check, **args)
    assert states == [0, 1, 2, 3]
    assert x.sum() > 0
    np.testing.assert_allclose(x, top3d(4, 2, 3, 0.5, 3, 1, 0.5, **args), atol=1e-8)


def test_callback_can_stop_loop():
    def stop(state):
        raise ValueError(f"stop at {state['iteration']}")

    with pytest.raises(ValueError, match="stop at 0"):
        top3d(4, 2, 3, 0.5, 3, 1, 0.5, callback=stop, **bar())


def test_world_stl_roundtrip(tmp_path):
    rho = np.ones((2, 4, 3))
    mesh = voxel_to_stl(rho, smooth_mesh=False)
    stl = tmp_path / "bar.stl"
    pitch = 0.125
    origin = np.array([12345.6789, -500.2, 80.45])
    mesh.apply_scale(pitch)
    mesh.apply_translation(origin)
    mesh.export(stl)
    opts = dict(**bar(), pitch=pitch, stl_origin=origin)
    q = inspect_stl(stl, rho.shape, **opts)
    assert q["load_path"] and not q["flags"]
    report = assess_design(rho, volfrac=1, stl_path=stl, **opts)
    assert report["stl"]["changed_cells"] == 0
    assert report["stl"]["compliance"] == pytest.approx(report["binary"]["compliance"])
    assert inspect_stl(stl, rho.shape, **bar())["status"] == "invalid_mesh"
    with pytest.raises(ValueError, match="float32"):
        sample_stl(stl, rho.shape, stl_origin=[2e9, 0, 0], pitch=pitch)


def test_ray_parallel_to_oblique_triangle():
    tri = np.array([[[0.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 1.0, 1.0]]])
    with np.errstate(invalid="raise", divide="raise"):
        assert not _scan(tri, (2, 2, 2), 1e-8).any()


def test_standalone_stl_samples_and_solves_once(tmp_path, monkeypatch):
    from pytopo3d.core import quality

    rho = np.ones((2, 4, 3))
    path = tmp_path / "bar.stl"
    voxel_to_stl(rho, str(path), smooth_mesh=False)
    events = []
    solve = quality._solve

    def count_solve(*args, **kw):
        events.append("solve")
        return solve(*args, **kw)

    def count_read(*args, **kw):
        events.append("read")
        return sample_stl(*args, **kw)

    monkeypatch.setattr(quality, "_solve", count_solve)
    monkeypatch.setattr(quality, "sample_stl", count_read)
    report = assess_design(None, stl_path=path, volfrac=0.75, young_modulus=210000.0, **bar())
    assert events == ["read", "solve"]
    assert not {"physical", "binary", "thresholds"}.intersection(report)
    assert report["flags"] == ["stl.volume"] and report["solver"]
    q = report["stl"]
    assert not {"changed_cells", "relative_compliance_change"}.intersection(q)
    assert q["status"] == "solved" and q["volume_fraction"] == 1.0
    assert q["compliance"] == pytest.approx(600**2 * 4 / (6 * 210000.0))
    with pytest.raises(ValueError, match="density"):
        quality.verification_summary(report, "converged")


def test_standalone_stl_reports_rejections_without_solving(tmp_path):
    path = tmp_path / "part.stl"
    shape = (2, 4, 3)
    with pytest.raises(ValueError, match="grid"):
        assess_design(None, stl_path=path, volfrac=1)
    with pytest.raises(ValueError, match="stl_path"):
        assess_design(None, volfrac=1, **bar())
    mask = np.zeros(shape, bool)
    mask[0, 2, 1] = True
    opts = {"stl_path": path, "volfrac": 1.0, "obstacle_mask": mask}
    q = assess_design(None, **opts)
    assert q["flags"] == ["stl.invalid_mesh"] and q["solver"] is None
    cells = np.ones(shape)
    voxel_to_stl(cells, str(path), smooth_mesh=False)
    q = assess_design(None, **opts)
    assert "stl.obstacle_intrusions" in q["flags"] and q["solver"] is None
    assert q["stl"]["status"] == "invalid_design"
    cells[:, -1, :] = 0
    voxel_to_stl(cells, str(path), smooth_mesh=False)
    q = assess_design(None, **opts)
    assert "stl.disconnected" in q["flags"] and q["solver"] is None
    assert q["stl"]["status"] == "disconnected"
