"""Research workflow, archival consistency and decisions on external designs."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import trimesh

import pytopo3d as topo


def beam(unit="mm", scale=1.0, fraction=0.6):
    b = topo.Box(
        12 * scale,
        4 * scale,
        6 * scale,
        pitch=2 * scale,
        unit=unit,
        origin=tuple(np.array([12.0, -4.0, 3.0]) * scale),
    )
    p = topo.Problem(b, volume_fraction=fraction, material=topo.Material(210000 / scale**2, 0.28))
    p.fix(b.faces("xmin"))
    p.force(b.faces("xmax"), total=(0.0, 0.0, -25.0))
    return p


def test_world_scale_and_material():
    work = []
    graded = []
    for unit, scale in [("mm", 1.0), ("m", 0.001)]:
        p = beam(unit, scale)
        r = topo.evaluate(p, np.ones(p.domain.shape))
        work.append(r["physical"]["compliance"] / scale)
        rho = np.ones(p.domain.shape)
        rho[0, 1:3, :] = 0.0
        rho[1, 3, :] = 0.4
        graded.append(topo.evaluate(p, rho)["physical"]["compliance"] / scale)
        assert "physical.volume" in r["flags"]
        assert r["binary"]["load_path"]
        np.testing.assert_allclose(
            p.resultant(about=p.domain.faces("xmin").centroid)[1], [0, 300 * scale, 0], atol=1e-11
        )
    assert work[0] == pytest.approx(work[1], rel=1e-9)
    assert graded[0] == pytest.approx(graded[1], rel=1e-9)


def test_surface_mismatch_and_pressure():
    p = beam()
    a, b = p.domain.faces("xmin"), p.domain.faces("xmax")
    with pytest.raises(ValueError, match="touch"):
        topo.Surface(b.nodes, b.weights, b.normals, a.cells)
    with pytest.raises(ValueError, match="areas"):
        topo.Surface(b.nodes, np.zeros_like(b.weights), b.normals, b.cells)
    with pytest.raises(ValueError, match="another domain"):
        p.fix(topo.Box(12, 4, 6, pitch=2).faces("xmin"))
    p.pressure(a, 5, preserve=False)
    np.testing.assert_allclose(p.resultant()[0], [120, 0, -25])
    np.testing.assert_allclose(p.resultant(free_only=True)[0], [0, 0, -25])
    with pytest.raises(ValueError, match="axes"):
        p.fix(a, axes="u")


def test_regions_and_budget():
    p = beam(fraction=0.75)
    p.preserve(p.domain.faces("xmin"), depth=4)
    assert p.solid_mask.sum() == 18
    m = np.zeros_like(p.solid_mask)
    m[0, 3, 1] = True
    p.exclude(m, depth=p.domain.pitch)
    assert p.excluded.sum() == 6
    with pytest.raises(ValueError, match="overlap"):
        p.preserve(m)
    assert p.budget == 22.5
    with pytest.raises(ValueError, match="budget"):
        beam(fraction=0.01).validate()


def test_problem_roundtrip_exact_and_checked(tmp_path):
    p = beam()
    m = np.zeros_like(p.solid_mask)
    m[0, 2, 0] = True
    p.exclude(m)
    path = tmp_path / "frozen.json"
    p.save(path)
    with pytest.raises(FileExistsError):
        p.save(path)
    new = topo.Problem.load(path)
    assert new.fingerprint() == p.fingerprint()
    assert p.material == new.material
    for k in ["fixed_dofs", "nodal_forces", "excluded", "solid_mask"]:
        np.testing.assert_array_equal(getattr(p, k), getattr(new, k))
    meta = json.loads(path.read_text())
    meta["pitch"] = 1.0
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="fingerprint"):
        topo.Problem.load(path)


def test_partial_restraint_rejected_before_archive(tmp_path):
    p = beam()
    p.fixed_dofs[:] = False
    p.fix(p.domain.faces("xmin"), axes="xy")
    with pytest.raises(ValueError, match="six rigid"):
        p.save(tmp_path / "bad.json")
    assert not list(tmp_path.iterdir())


def test_external_candidate_and_modified_result():
    p = beam()
    rho = np.ones(p.domain.shape)
    rho[p.solid_mask] = 0.9
    report = topo.evaluate(p, rho)
    assert report["flags"] == ["physical.missing_solid_cells"]
    assert report["physical"]["compliance"] is None
    for bad in (rho.swapaxes(0, 1), 2 * rho, rho * np.nan):
        with pytest.raises(ValueError, match="density"):
            topo.evaluate(p, bad)
    settings = topo.OptimizationSettings(penal=4.0, maxloop=2, tolx=0)
    r = topo.optimize(p, settings)
    report = topo.compare(p, {"ours": r, "other": r.density.copy()})
    assert report["ours"]["physical"]["compliance"] == pytest.approx(
        report["other"]["physical"]["compliance"], rel=1e-12
    )
    assert report["other"]["penal"] == 4.0
    assert "verification" not in report["other"]
    assert not report["ours"]["verification"]["verified"]
    p.nodal_forces *= 2
    with pytest.raises(ValueError, match="different problem"):
        topo.evaluate(p, r)
    p.nodal_forces /= 2
    r.density[0, 0, 0] = 0.91
    with pytest.raises(ValueError, match="edited"):
        topo.evaluate(p, r)


@pytest.mark.parametrize("origin", [(0, 0, 0), (10.25, -20.0, 5.0)])
def test_stl_world_and_independent_candidate(tmp_path, origin):
    source = tmp_path / "in.stl"
    mesh = trimesh.creation.box([10, 10, 10])
    mesh.apply_translation(np.add(origin, 5)).export(source)
    d = topo.load_stl(source, pitch=1)
    assert d.dimensions == (10, 10, 10)
    assert d.inside.sum() == 1000
    np.testing.assert_allclose(d.bounds, mesh.bounds)
    p = beam(fraction=1.0)
    out = tmp_path / "file.stl"
    exported = topo.export_stl(p, np.ones(p.domain.shape), out)
    np.testing.assert_allclose(exported.bounds, p.domain.bounds)
    report = topo.evaluate(p, out)
    assert report["stl"]["status"] == "solved" and report["flags"] == ["stl.mesh_volume"]
    assert report["stl"]["enclosed_volume"] == pytest.approx(exported.volume)
    assert report["stl"]["target_volume"] == 12 * 4 * 6
    assert not {"physical", "binary", "verification"} & set(report)
    assert json.loads(json.dumps(report, allow_nan=False))["source"] == "stl"
    assert "stl.invalid_mesh" in topo.evaluate(p, source)["flags"]
    with pytest.raises(FileExistsError):
        topo.export_stl(p, np.ones(p.domain.shape), out)


def test_batch_and_independent_observations():
    p = beam()
    states = []

    def record(state):
        states.append(state["iteration"])
        state["density"][:] = 0

    results = dict(
        topo.batch({"one": p, "two": beam()}, topo.OptimizationSettings(maxloop=1), callback=record)
    )
    assert states == [0, 1, 0, 1]
    assert results["one"].density.sum() > 0
    np.testing.assert_array_equal(results["one"].density, results["two"].density)


def test_benchmarks_all_available():
    assert len(set(topo.benchmarks())) == 12
    for name in topo.benchmarks():
        p, settings = topo.benchmark(name)
        p.validate()
        assert settings.rmin > 1
    with pytest.raises(ValueError, match="Unknown benchmark"):
        topo.benchmark("missing")


def test_dataset_replay(tmp_path):
    ex = Path(__file__).parents[1] / "examples"
    run = runpy.run_path(str(ex / "13_benchmarks.py"))["run"]
    root = tmp_path / "mbb"
    recorded = run("mbb", root)
    replay = runpy.run_path(str(ex.parent / "scripts" / "replay_study.py"))["replay"]
    assert replay(root)["problem_id"] == recorded["problem_id"]
    history = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
    assert len(history) == recorded["updates"] + 1
    # Preserve the old stopping point as part of the new trajectory.
    assert history[40]["compliance"] == pytest.approx(25.870849, rel=1e-6)
    assert [h["stable_steps"] for h in history[39:]] == [0, 1, 2, 3]
    assert recorded["updates"] == 42
    assert history[-1]["compliance"] == pytest.approx(25.857449, rel=1e-6)
    p = topo.Problem.load(root / "problem.json")
    rho = np.load(root / "density.npy", allow_pickle=False)
    r = topo.evaluate(p, rho, stl_path=root / "design.stl")
    assert r["problem_id"] == recorded["problem_id"]
    assert r["physical"]["compliance"] == pytest.approx(history[-1]["compliance"])
    assert r["flags"] == recorded["flags"]


def test_changed_cells_fail_grid_even_with_one_connected_body(tmp_path):
    box = topo.Box(8, 4, 4)
    p = topo.Problem(box, volume_fraction=1.0)
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0.0, 0.0, -1.0))
    result = topo.optimize(p)
    other = result.density.copy()
    other[1, 3, 1] = 0
    path = tmp_path / "one-change.stl"
    topo.export_stl(p, other, path)
    r = topo.evaluate(p, result, stl_path=path)
    assert r["stl"]["components"] == r["stl"]["changed_cells"] == 1
    assert r["flags"].count("stl.changed_cells") == 1
    for key in ("grid_verification", "verification"):
        assert not r[key]["geometry_passed"]
        assert not r[key]["verified"]
