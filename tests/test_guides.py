"""Run the code of the guides as printed, so that it keeps working."""

import dataclasses
from pathlib import Path
import re

import numpy as np
import pytest
import trimesh

import pytopo3d as topo

DOCS = Path(__file__).resolve().parents[1] / "docs"


def hole_radius(mesh, centre, depth):
    """Distance from the axis of a hole along x to the nearest vertex down to this depth."""
    x, y, z = mesh.vertices.T
    return np.hypot(y - centre[0], z - centre[1])[x < depth].min()


@pytest.fixture
def follow(tmp_path, monkeypatch):
    """Execute the Python blocks of a guide in order. A small update budget keeps it quick."""
    solve = topo.optimize

    def run(name, updates, coarse=None, **numbers):
        def short(problem, settings):
            return solve(problem, dataclasses.replace(settings, maxloop=updates))

        monkeypatch.setattr(topo, "optimize", short)
        monkeypatch.chdir(tmp_path)
        text = (DOCS / name).read_text(encoding="utf-8")
        if coarse:
            assert text.count(coarse[0]) == 1
            text = text.replace(*coarse)
        for key, value in numbers.items():
            text, found = re.subn(rf"^{key} = \d+$", f"{key} = {value}", text, flags=re.M)
            assert found == 1
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        assert blocks
        names = {}
        for block in blocks:
            exec(block, names)
        return names

    return run


def test_solid_design_workflow(follow):
    names = follow("verification/solid-design.md", updates=100)
    assert names["screen"]["issues"] == []
    assert names["part"].report["status"] == "grid_passed"
    assert not names["report"].failed_limits
    assert names["study"]["status"] == "inconclusive"


def test_training_data(follow, tmp_path):
    names = follow("training-data.md", updates=5, count=2)
    assert len(list((tmp_path / "data").glob("*.npz"))) == 2
    sample = names["sample"]
    assert sample["density"].shape == (12, 24, 12)
    assert sample["forces"].shape == sample["fixed"].shape == (13, 25, 13, 3)
    np.testing.assert_allclose(sample["forces"].sum(axis=(0, 1, 2)), [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(
        names["again"]["physical"]["compliance"], sample["compliance"], rtol=1e-4
    )


def test_loads_and_limits(follow, tmp_path):
    names = follow("loads-and-limits.md", updates=4, coarse=("pitch=1.25", "pitch=2.5"))
    assert set(names["result"].info["cases"]) == {"load", "wrench"}
    assert [limit["at_most"] for limit in names["lightest"].info["limits"]] == [0.5, 0.7]
    assert set(names["report"]["cases"]) == {"flight", "handling"}
    assert (tmp_path / "loads.png").exists() and (tmp_path / "arm.stl").exists()


def test_printing(follow, tmp_path):
    pytest.importorskip("cadquery")
    names = follow("printing.md", updates=6)
    second = names["second"]
    np.testing.assert_allclose(second.density, second.density[::-1], atol=1e-9)
    assert (tmp_path / "bracket.stl").exists() and (tmp_path / "bracket.step").exists()


def test_strength(follow, capsys):
    names = follow("strength.md", updates=20)
    assert names["stress"].shape == names["problem"].fixed_dofs.shape[:3]
    assert "safety factor" in capsys.readouterr().out


def test_own_goals(follow):
    names = follow("own-goals.md", updates=6)
    assert names["held"].info["limits"][1]["name"] == "tilt"
    assert names["result"].info["goal"] == "compact"


def test_flat_bracket(follow):
    pytest.importorskip("manifold3d")
    bracket = follow("flat-bracket.md", updates=30)["bracket"]
    assert bracket.is_volume
    np.testing.assert_allclose(bracket.extents, [175, 30, 150], atol=0.1)
    for height in (20, 130):
        assert hole_radius(bracket, (15, height), depth=7) == pytest.approx(2.6, abs=0.02)
        # A driver reaches the screw from the front.
        way = trimesh.creation.cylinder(5.8, segment=[[7.6, 15, height], [200, 15, height]])
        assert trimesh.boolean.intersection([bracket, way], engine="manifold").is_empty


def test_lighten_a_part(follow):
    pytest.importorskip("cadquery")
    pytest.importorskip("manifold3d")
    names = follow("lighten-a-part.md", updates=12)
    light, original = trimesh.load("bracket-light.stl"), names["part"].part
    assert light.is_volume and light.volume < 0.75 * original.volume
    # The four bolt holes keep their 3.3 mm radius on a 4 mm grid.
    for y in (-30, 30):
        for z in (-30, 30):
            assert hole_radius(light, (y, z), depth=13) == pytest.approx(3.3, abs=0.02)
    # The plate is kept, so all of it is there, and nothing lies outside the original.
    slab = trimesh.creation.box(bounds=[[0, -50, -50], [12, 50, 50]])
    plate, drawn = (
        trimesh.boolean.intersection([mesh, slab], engine="manifold").volume
        for mesh in (light, original)
    )
    assert plate == pytest.approx(drawn, rel=1e-4)
    outside = trimesh.boolean.difference([light, original], engine="manifold")
    assert outside.is_empty or outside.volume < 1e-6 * original.volume
    grid = topo.Box(20, 5, 20, pitch=2.5, origin=(-10, 0, 0))
    near = names["around"](grid, [(-5, 5), (5, 5)], radius=3)
    assert near.shape == grid.shape and near.sum() == 2 * 4 * 2
