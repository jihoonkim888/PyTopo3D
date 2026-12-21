"""Verify the saved high-resolution inputs and the geometric probes without CUDA."""

import json

import numpy as np
import pytest
import trimesh

import pytopo3d as topo
from examples.industrial import probes, replay


def checked_input(name, rmin, n_fixed, n_loaded):
    problem, settings, record = replay.load_case(name)
    assert settings == topo.OptimizationSettings(
        rmin=rmin,
        projection=True,
        projection_beta=16,
        maxloop=1_000_000,
        convergence_steps=3,
        use_gpu=True,
        matrix_free=True,
    )
    assert problem.domain.dimensions == tuple(record["grid"])
    assert problem.domain.pitch == record["pitch"]
    assert problem.domain.unit == "mm"
    assert problem.fixed_dofs.all(axis=3).sum() == n_fixed
    assert problem.fixed_dofs.sum() == n_fixed * 3
    loaded = problem.nodal_forces.any(axis=3)
    assert loaded.sum() == n_loaded
    assert not loaded[problem.fixed_dofs.any(axis=3)].any()
    assert all(q["pass"] for q in record["paths"] + record["seats"])
    return problem, record


def test_mount_input():
    p, record = checked_input("mount", rmin=10.4, n_fixed=4864, n_loaded=3066)
    assert p.domain.dimensions == (232, 160, 156) and p.domain.pitch == 0.5
    assert p.excluded.sum() == 1909652 and p.solid_mask.sum() == 241152
    expected = [(-960, 0, 240), (0, -61440, 0)]
    np.testing.assert_allclose(p.resultant(), expected, rtol=0, atol=1e-7)
    assert len(record["paths"]) == 13 and len(record["seats"]) == 12
    assert len(record["coincident_centres_mm"]) == 2


def test_gripper_input():
    p, record = checked_input("gripper", rmin=6.75, n_fixed=3164, n_loaded=4977)
    assert p.domain.dimensions == (288, 157, 78) and p.domain.pitch == 4
    assert p.excluded.sum() == 214440 and p.solid_mask.sum() == 112080
    expected = [(105, 168, -665), (23712.66773163, 0, 3744.10543131)]
    np.testing.assert_allclose(p.resultant(), expected, rtol=0, atol=1e-7)
    assert len(record["paths"]) == 35 and len(record["seats"]) == 26
    loaded = p.nodal_forces.any(axis=3)
    xyz = np.argwhere(loaded)[:, [1, 0, 2]] * p.domain.pitch + p.domain.origin
    assert (xyz[:, 2] == 0).all()
    pads = [q["xy"] for q in record["paths"] if q["kind"] == "pad socket"]
    assert len(pads) == 7
    for xy in pads:
        pad = np.linalg.norm(xyz[:, :2] - xy, axis=1) < 65
        assert pad.sum() == 711
        np.testing.assert_allclose(
            p.nodal_forces[loaded][pad].sum(axis=0), [15, 24, -95]
        )


def test_probes_use_triangle_interiors_and_edges():
    path = {"axis": 2, "a": 0, "b": 10, "xy": [0, 0], "ray": None}
    across = np.array([[[-3.0, -3, 2], [3, -3, 2], [0, 3, 2]]])
    assert probes._clearance(across, path) == 0
    offset = across + [0, 5, 0]
    assert probes._clearance(offset, path) == pytest.approx(2)
    assert probes._clearance(offset, dict(path, ray=1)) == 0
    assert np.isinf(probes._clearance(across - [0, 0, 2], path))
    # A triangle crosses the axis below the seat. Only its clipped portion matters.
    slope = np.array([[[-1.0, -1, -1], [-1, 1, -1], [3, 0, 1]]])
    assert probes._clearance(slope, path) == pytest.approx(1 + 2 * probes.EPS)


def test_rod_hull_and_seat_coverage():
    rod = {"diameter": 2, "angle_deg": [-18, 18]}
    triangle = np.array([[[-2.0, 0, 1], [-1, 0.5, 1], [-1, -0.5, 1]]])
    assert probes._rod_slack(triangle, rod, [0, 0]) < 0
    assert probes._rod_slack(triangle + [0, 0, 1], rod, [0, 0]) > 0
    flat = np.array(
        [[[-3.0, -3, 0], [3, -3, 0], [3, 3, 0]], [[-3, -3, 0], [3, 3, 0], [-3, 3, 0]]]
    )
    seat = {"axis": 2, "xy": [0, 0], "plane": 0, "band": [1, 2]}
    assert probes._coverage(flat, seat) == 1
    assert 0 < probes._coverage(flat[:1], seat) < 1
    assert probes._coverage(flat, dict(seat, plane=1)) == 0


def test_probe_recomputes_outcomes_from_stl(tmp_path):
    path = tmp_path / "test.stl"
    trimesh.creation.box(extents=(6, 6, 6)).export(path)
    case = {
        "paths": [
            {
                "tag": "A",
                "kind": "socket",
                "axis": 2,
                "xy": [0, 0],
                "a": -10,
                "b": 10,
                "diameter": 1,
                "ray": None,
                "pass": True,
            }
        ],
        "seats": [
            {
                "tag": "A",
                "axis": 2,
                "xy": [0, 0],
                "plane": 3,
                "band": [1, 2],
                "pass": False,
            }
        ],
    }
    measurements = probes.inspect(path, case)
    assert not measurements["paths"][0]["pass"]
    assert measurements["seats"][0]["pass"]


def test_replay_driver_on_small_cpu_fixture(tmp_path):
    problem = topo.Problem(topo.Box(4, 3, 2), volume_fraction=0.5)
    problem.fix(problem.domain.faces("xmin"))
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -1))
    settings = topo.OptimizationSettings(maxloop=2, tolx=0)
    output = tmp_path / "run"
    stl, report = replay.solve(problem, settings, output)
    assert stl.is_file()
    assert np.load(output / "density.npy").shape == (3, 4, 2)
    assert report["optimizer"]["stop_reason"] == "maxloop"
    assert not report["assessment"]["verification"]["verified"]
    json.dumps(report, allow_nan=False)
    with pytest.raises(FileExistsError):
        replay.solve(problem, settings, output)
