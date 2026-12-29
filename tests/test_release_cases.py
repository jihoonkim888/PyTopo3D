"""Physical examples for the release checks. MBB uses component-level constraints."""

import warnings

import numpy as np
import pytest
import trimesh

from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.import_design_space import stl_to_design_space
from pytopo3d.utils.oc_update import optimality_criteria_update
from tests.test_gradient_check import _build


def beam(half):
    # Half thickness in both models. z is vertical, y is transverse.
    nx, ny, nz = (9 if half else 18), 2, 4
    ev, H, Hs, shape = _build(nx, ny, nz, 1.5)
    nodes = np.arange(ev.ndof // 3).reshape((ny + 1, nx + 1, nz + 1), order="F")
    fixed = np.zeros(ev.ndof, dtype=bool)
    fixed[3 * nodes[0] + 1] = True
    fixed[3 * nodes[:, -1, 0] + 2] = True
    if half:
        fixed[3 * nodes[:, 0, :]] = True
    else:
        fixed[3 * nodes[:, 0, 0] + 2] = True
        fixed[3 * nodes[0, nx // 2, 0]] = True
    ev.freedofs0 = np.flatnonzero(~fixed)
    ev.F.fill(0)
    ev.F[3 * nodes[:, 0 if half else nx // 2, -1] + 2] = (-0.5 if half else -1.0) / (ny + 1)
    return ev, H, Hs, shape


def test_mbb_symmetry_and_optimization():
    ev, H, Hs, shape = beam(True)
    full = beam(False)[0]
    x = np.full(shape, 0.45)
    rho = x.copy()
    initial = ev.evaluate(rho, 3)[0]
    for i in range(1, 2001):
        _, dc, dv = ev.evaluate(rho, 3)
        x, change = optimality_criteria_update(
            x, dc, dv, 0.45, H, Hs, x.size, ev.obstacle_mask, x.size
        )
        rho = ((H @ x.ravel(order="F")) / Hs).reshape(shape, order="F")
        if change <= 0.01:
            break
    final = ev.evaluate(rho, 3)[0]
    mirrored = np.concatenate([rho[:, ::-1, :], rho], axis=1)
    full_c = full.evaluate(mirrored, 3)[0]
    print("MBB", i, initial, final, full_c, change, rho.mean())
    assert full_c == pytest.approx(2 * final, rel=1e-8)
    assert final < initial and change <= 0.01
    assert abs(rho.mean() - 0.45) < 0.005


def test_perforated_cantilever(tmp_path):
    # Build the surface directly, leaving a rectangular through hole in y
    # and a second cut at the upper edge. No external CAD files are required.
    cells = np.ones((16, 4, 8), dtype=bool)
    cells[4:9, :, 2:6] = False
    cells[11:14, :, 6:] = False
    vertices, triangles = [], []
    for idx in np.argwhere(cells):
        for axis in range(3):
            a, b, c = np.roll(np.eye(3, dtype=int), -axis, axis=0)
            for sign in (-1, 1):
                neighbor = idx + sign * a
                if (
                    (neighbor >= 0).all()
                    and (neighbor < cells.shape).all()
                    and cells[tuple(neighbor)]
                ):
                    continue
                o = idx + (a if sign == 1 else 0)
                k = len(vertices)
                vertices.extend([o, o + b, o + b + c, o + c])
                triangles.extend([t[::sign] for t in [[k, k + 1, k + 2], [k, k + 2, k + 3]]])
    mesh = trimesh.Trimesh(vertices, triangles)
    assert mesh.is_volume
    source = tmp_path / "profile.stl"
    mesh.export(source)
    region = stl_to_design_space(str(source), pitch=1.0)
    ny, nx, nz = region.shape
    assert (nx, ny, nz) == (17, 5, 9)
    assert not region[:, 6, 4].any() and not region[:, 12, -1].any()
    rho, info = top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5, obstacle_mask=~region, return_info=True)
    print("STL", region.sum(), info)
    assert info["stop_reason"] == "converged"
    assert 0 <= rho.min() <= rho.max() <= 1 + 1e-12
    assert not rho[~region].any()
    assert abs(rho[region].mean() - 0.4) < 0.005
    surface = voxel_to_stl(rho, smooth_mesh=False)
    assert surface.is_watertight and surface.volume > 0


@pytest.mark.parametrize("first", ["top3d", "optimize"])
def test_automatic_selection_no_longer_gives_a_notice(first):
    import pytopo3d as topo

    def solve(**choice):
        top3d(4, 3, 2, 0.6, 3.0, 1.6, 0.5, maxloop=1, **choice)

    def optimize():
        problem, _ = topo.benchmark("cantilever")
        topo.optimize(problem, topo.OptimizationSettings(maxloop=1))

    def notices():
        return [str(w.message) for w in seen if str(w.message).startswith("PyTopo3D ")]

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        solve(use_gpu=False)
        solve(acceleration="cpu")
        solve(matrix_free=False)
        assert not notices()
        start, repeat = (solve, optimize) if first == "top3d" else (optimize, solve)
        start()
        repeat()
        assert not notices()


def test_new_limit_failure_only_interrupts_a_strict_program_once(monkeypatch):
    import pytopo3d as topo
    from pytopo3d.utils import release_notice

    b = topo.Box(6, 2, 2)
    p = topo.Problem(b, volume_fraction=None)
    p.fix(b.faces("xmin"))
    p.force(b.faces("xmax"), total=(0, 0, -1))
    full = np.ones(b.shape)
    p.limit_displacement(1.005 * topo.summary(p, full)["design"]["largest_displacement"])
    rho = np.where(p.solid_mask, 1., .995)
    monkeypatch.setattr(release_notice, "_warned", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not topo.evaluate(p, full).failed_limits
        with pytest.raises(UserWarning, match=r"0\.9\.0 checks limits.*report\.failed_limits"):
            topo.evaluate(p, rho)
        assert set(topo.evaluate(p, rho).failed_limits) == {"physical_limits"}
