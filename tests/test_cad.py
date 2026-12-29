"""Optional CAD checks against independent dimensions and exact pressure integrals."""

import runpy
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

import pytopo3d as topo

cq = pytest.importorskip("cadquery")


def plate():
    return (
        cq.Workplane("XY")
        .box(16, 8, 4)
        .faces(">Z")
        .workplane()
        .pushPoints([(-5, 0), (5, 0)])
        .hole(4)
        .translate((-4, 7, 2))
    )


@pytest.mark.parametrize("pitch", [2.0, 1.0, 0.5])
def test_end_load_and_pressure_in_world_frame(pitch):
    shape = cq.Workplane("XY").box(40, 10, 10).translate((11, 32, -7))
    part = topo.from_cad(shape, pitch=pitch)
    problem = topo.Problem(part, volume_fraction=0.4)
    mount = part.faces(normal=(-1, 0, 0), position="min")
    tip = part.faces("xmax")
    assert tip.area == pytest.approx(100.0)
    np.testing.assert_allclose(tip.centroid, (31, 32, -7), atol=1e-10)
    assert tip.mapping[0]["max_offset"] < 1e-10
    problem.fix(mount)
    problem.force(tip, total=(0, 0, -100))
    assert not problem.fixed_dofs[:, 1:, :].any()
    assert not problem.nodal_forces[:, :-1, :].any()
    np.testing.assert_allclose(
        problem.resultant(about=(-9, 32, -7)), [[0, 0, -100], [0, 4000, 0]], atol=1e-10, rtol=1e-10
    )
    problem.pressure(tip, 3)
    np.testing.assert_allclose(
        problem.resultant(about=(-9, 32, -7)),
        [[-300, 0, -100], [0, 4000, 0]],
        atol=1e-10,
        rtol=1e-10,
    )


def test_step_roundtrip_coordinates_units_and_trimmed_area(tmp_path):
    path = tmp_path / "holes.step"
    plate().val().exportStep(str(path))
    part = topo.load_step(path, pitch=1.0)
    assert part.shape == (8, 16, 4)
    assert part.origin == pytest.approx((-12.0, 3.0, 0.0))
    y, x, _ = np.indices(part.shape) + 0.5
    expected = (np.hypot(x - 3, y - 4) > 2) & (np.hypot(x - 13, y - 4) > 2)
    np.testing.assert_array_equal(part.inside, expected)
    top = part.faces("zmax")
    assert top.area == pytest.approx(128 - 8 * np.pi)
    np.testing.assert_allclose(top.centroid, [-4, 7, 4])
    assert not top.cells[~expected].any()
    si = topo.load_step(path, pitch=0.001, unit="m")
    np.testing.assert_array_equal(part.inside, si.inside)
    np.testing.assert_allclose(si.bounds, part.bounds / 1000)
    assert si.faces("zmax").area == pytest.approx(top.area / 1e6)
    assert si.faces(radius=0.002, all=True).area == pytest.approx(32 * np.pi / 1e6)


@pytest.mark.parametrize("pitch", [1.0, 0.5])
def test_bore_symmetry_orientation_and_pressure(pitch):
    part = topo.from_cad(plate(), pitch=pitch)
    with pytest.raises(ValueError, match="Ambiguous"):
        part.faces(type="cylinder", radius=2)
    left = part.faces(type="cylinder", radius=2, point=(-11, 7, 2))
    assert left.area == pytest.approx(16 * np.pi)
    assert left.mapping[0]["cad_area"] == pytest.approx(16 * np.pi)
    assert left.mapping[0]["max_offset"] <= pitch / 2
    assert not left.cells[~part.inside].any()
    np.testing.assert_allclose(left.centroid, [-9, 7, 2], atol=1e-10)
    # A bore's outward normal points toward its axis, not into the plate.
    radial = left.points - [-9, 7, 2]
    assert np.all((radial * left.normals).sum(axis=1) < 0)
    p = topo.Problem(part, volume_fraction=0.5)
    p.pressure(left, 2.0)
    np.testing.assert_allclose(p.resultant(), np.zeros((2, 3)), atol=1e-10)
    assert np.any(p.nodal_forces)
    pair = part.faces(radius=2, all=True)
    assert len(pair.mapping) == 2
    assert pair.area == pytest.approx(2 * left.area)
    np.testing.assert_allclose(pair.centroid, [-4, 7, 2], atol=1e-10)


def test_geometric_region_and_invalid_selections(tmp_path):
    domain = topo.from_cad(plate(), pitch=1)
    region = cq.Workplane("XY").box(2, 4, 6).translate((-4, 7, 2))
    mask = domain.mask(region)
    assert mask.sum() == 2 * 4 * 4
    assert mask[2:6, 7:9].all()
    for selector in [
        {"type": "sphere"},
        {"type": "plane", "point": (-9, 7, 0)},
        {"point": (-12, 3, 0)},
        {"radius": -1},
        {"normal": (0, 0, 0)},
        {"radius": 4},
        {"position": "max"},
        {},
    ]:
        with pytest.raises(ValueError):
            domain.faces(**selector)
    with pytest.raises(ValueError, match="solid"):
        topo.from_cad(plate().faces(">Z"), pitch=1)
    with pytest.raises(ValueError, match="solid"):
        topo.from_cad(cq.Compound.makeCompound([plate().val(), region.val()]), pitch=1)
    with pytest.raises(FileNotFoundError):
        topo.load_step(tmp_path / "unknown.step", pitch=1)
    with pytest.raises(ValueError):
        topo.from_cad(region, pitch=1.0, unit="ft")
    # A small through bore with no void centres must not map to the outer skin.
    fine = cq.Workplane().box(6, 4, 2).faces(">Z").workplane().hole(0.25)
    with pytest.raises(ValueError, match="Refine"):
        topo.from_cad(fine, pitch=1.0).faces(type="cylinder")


def test_resolved_bracket_roundtrip(tmp_path):
    example = runpy.run_path(str(Path(__file__).parents[1] / "examples/14_cad_bracket.py"))
    path = tmp_path / "bracket.step"
    example["stock"]().val().exportStep(str(path))
    problem, mapping = example["setup"](path)
    assert len(mapping["mounts"]) == 2
    problem.validate()
    control, _ = example["setup"](path, collars=True)
    control.validate()
    # Independent counts include the 8 x 4 tip loaded on both problems.
    assert problem.solid_mask.sum() == 128
    assert control.solid_mask.sum() == 192
    assert not (control.solid_mask & ~control.domain.inside).any()
    np.testing.assert_array_equal(control.nodal_forces, problem.nodal_forces)
    np.testing.assert_array_equal(control.fixed_dofs, problem.fixed_dofs)
    assert problem.budget == control.budget == pytest.approx(0.4 * 1008)
    np.testing.assert_allclose(problem.resultant(), [[0, 0, -100], [0, 2000, 0]], atol=1e-10)
    problem.save(tmp_path / "bracket.json")
    loaded = topo.Problem.load(tmp_path / "bracket.json")
    assert loaded.fingerprint() == problem.fingerprint()


@pytest.mark.parametrize("unit, mm", [("mm", 1), ("cm", 10)])
def test_a_step_part_comes_out_as_drawn(tmp_path, unit, mm):
    """Bores of 2 mm radius on a grid of 1.3 mm, from every kind of drawing."""
    path = tmp_path / "plate.step"
    plate().val().exportStep(str(path))
    part = topo.load_step(path, pitch=1.3 / mm, unit=unit)
    problem = topo.Problem(part, volume_fraction=1.0)
    problem.fix(part.faces("xmin"))
    problem.force(part.faces(radius=2 / mm, point=(1 / mm - 2 / mm, 7 / mm, 2 / mm)), total=(0, 0, -1))
    exact = plate().val().Volume() / mm**3
    assert part.part.is_volume and part.part.volume == pytest.approx(exact, rel=1e-3)
    for i, drawing in enumerate((None, path, plate())):
        file = tmp_path / f"part-{i}.stl"
        mesh = topo.export_part(problem, part.inside.astype(float), file, trim_to=drawing)
        assert mesh.volume == pytest.approx(exact, rel=1e-3)
        x, y, _ = mesh.vertices.T * mm
        for centre in (-9, 1):
            r = np.hypot(x - centre, y - 7)
            assert r.min() == pytest.approx(2, abs=0.01)
    report = topo.summary(problem, file, g_per_cm3=7.8)
    assert report["design"]["volume_cm3"] == pytest.approx(plate().val().Volume() / 1000, rel=1e-3)
    assert report["design"]["deflection"] == pytest.approx(report["original"]["deflection"], rel=1e-6)


def test_a_slanted_face_through_cell_centres_loses_nothing(tmp_path):
    """The file rounds its corners, which must not decide about the cells on the face."""
    corners = [(0, 0), (4, 0), (4, 16), (24, 36), (40, 36), (40, 40), (0, 40)]
    brace = cq.Workplane("XZ").polyline(corners).close().extrude(-12).translate((53.1, 19.9, -44.0))
    part = topo.from_cad(brace, pitch=2.0)
    problem = topo.Problem(part, volume_fraction=1.0)
    problem.fix(part.faces("xmin"))
    problem.force(part.faces("xmax"), total=(0, 0, -100))
    problem.preserve(part.inside)
    topo.export_part(problem, part.inside.astype(float), tmp_path / "part.stl")
    report = topo.summary(problem, tmp_path / "part.stl")
    assert report["missing_kept_cells"] == 0
    assert report["design"]["deflection"] == pytest.approx(report["original"]["deflection"], rel=1e-9)


@pytest.mark.parametrize("name", ["sphere", "cone", "fillets", "hollow"])
def test_poles_and_tips_leave_a_closed_surface(tmp_path, name):
    """The kernel meshes them with triangles that have two corners in one place."""
    box = cq.Workplane("XY").box(12, 10, 8)
    solid = {
        "sphere": cq.Workplane("XY").sphere(5),
        "cone": cq.Workplane("XY").add(cq.Solid.makeCone(5, 0, 9)),
        "fillets": box.edges().fillet(2),
        "hollow": box.cut(cq.Workplane("XY").sphere(3)),
    }[name]
    part = topo.from_cad(solid, pitch=1.1).part
    assert part.is_volume and part.volume == pytest.approx(solid.val().Volume(), rel=2e-3)
    cq.exporters.export(solid, str(tmp_path / "part.stl"))
    assert topo.load_stl(tmp_path / "part.stl", pitch=1.1).part.is_volume


def test_a_shape_brings_its_own_kernel(monkeypatch):
    """build123d 0.15 makes its shapes with nanocct, while CadQuery and STEP files use OCP."""
    from pytopo3d.cad import _kernel

    nanocct = types.ModuleType("nanocct")
    monkeypatch.setitem(sys.modules, "nanocct", nanocct)
    shape = type("TopoDS_Solid", (), {"__module__": "nanocct.TopoDS"})()
    assert _kernel(shape) is nanocct
    assert _kernel(plate().val().wrapped).__name__ == _kernel().__name__ == "OCP"
    with pytest.raises(TypeError, match="Expected a CadQuery, build123d or OCP solid"):
        topo.from_cad("bracket.step", pitch=1.0)


def test_mirrored_solid_preserves_outward_orientation():
    part = topo.from_cad(plate().mirror("YZ"), pitch=1.0)
    side = part.faces("xmax")
    np.testing.assert_allclose(side.centroid, [12, 7, 2])
    assert (side.normals[:, 0] == 1.0).all()
    wall = part.faces(type="cylinder", point=(11, 7, 2))
    assert np.all(((wall.points - [9, 7, 2]) * wall.normals).sum(axis=1) < 0)


def test_face_between_grid_planes_keeps_the_moment_arm():
    shape = cq.Workplane("XY").box(6.25, 4, 2, centered=False)
    part = topo.from_cad(shape, pitch=1.0)
    tip = part.faces("xmax")
    (transfer,) = tip.mapping
    assert transfer["cad_centroid"] == pytest.approx([6.25, 2, 1])
    assert transfer["mapped_centroid"] == pytest.approx([6.25, 2, 1])
    assert transfer["max_offset"] == pytest.approx(0.25)
    p = topo.Problem(part, volume_fraction=0.5)
    p.force(tip, total=(0, 0, -10))
    np.testing.assert_allclose(p.resultant(), [[0, 0, -10], [-20, 62.5, 0]])
    # The nodal forces in front are larger than the load and those behind point the other way.
    assert np.abs(p.nodal_forces).sum() == pytest.approx(15) and p._load_size("load") == pytest.approx(10)
    # A support holds the nodes in front alone. Both layers would shorten the part by a cell.
    p.fix(tip)
    assert p.fixed_dofs[:, 6].all() and not p.fixed_dofs[:, :6].any()


def test_loads_behind_a_surface_keep_their_distribution_without_a_transition_notice():

    block = cq.Workplane("XY").box(12.4, 10, 6, centered=False).faces(">Z").workplane().hole(5.0)
    roof = cq.Workplane("XZ").polyline([(0, 0), (12, 0), (12, 4), (0, 9)]).close().extrude(-6)
    part, slope = topo.from_cad(block, pitch=1.0), topo.from_cad(roof, pitch=1.0)
    flat, bore, tip = part.faces("ymax"), part.faces(type="cylinder"), part.faces("xmax")
    slanted = slope.faces(normal=(5, 0, 12))

    def told(surface, act):
        p = topo.Problem(part if surface is not slanted else slope, volume_fraction=0.5)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            for _ in range(2):
                act(p, surface)
        return p, [str(w.message) for w in seen]

    push, press = lambda p, s: p.force(s, total=(1, 0, -3)), lambda p, s: p.pressure(s, 2.0)
    for act in (push, press):
        p, messages = told(flat, act)
        assert not messages
        np.testing.assert_array_equal(p.nodal_forces, p._arrows[0])  # all of it on the nodes in front
        for surface in (bore, slanted, tip):
            p, messages = told(surface, act)
            assert not messages
            assert abs(p.nodal_forces - p._arrows[0]).max() > 1e-3
    # Supports hold the same nodes as before, and 0.6.1 knew no torque.
    for act in (lambda p, s: p.fix(s), lambda p, s: p.torque(s, (0, 0, 1))):
        assert not told(bore, act)[1]


def test_the_layer_behind_a_bore_is_one_piece():
    for radius in (2.6, 3.3, 4.0, 5.0, 6.2):
        for pitch in (0.8, 1.0, 1.7):
            part = topo.from_cad(cq.Workplane("XY").box(20, 20, 4).faces(">Z").workplane().hole(2 * radius), pitch=pitch)
            wall = part.faces(type="cylinder")
            assert label(wall._layer)[1] == 1 and not (wall._layer & ~part.inside).any()
            p = topo.Problem(part, volume_fraction=0.5)
            p.force(wall, total=(0, 0, 1))
            np.testing.assert_array_equal(p.solid_mask, wall._layer)
            assert (wall.cells <= wall._layer).all()


def test_a_moment_on_a_small_face_between_grid_planes():
    """The pushes must not grow without end when the face lies just behind two planes of the grid."""
    for length in (12.0, 12.3, 12.366, 12.4):
        part = topo.from_cad(cq.Workplane("XY").box(length, 2, 2, centered=False), pitch=1.0)
        p = topo.Problem(part, volume_fraction=0.5)
        p.torque(part.faces("xmax"), (0, 1, 0))
        force, moment = p.resultant(about=(length, 1, 1))
        np.testing.assert_allclose(moment, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(force, 0, atol=1e-9)
        assert p._load_size("load") == pytest.approx(1) and np.abs(p.nodal_forces).sum() < 2


def test_arrows_follow_the_load_on_every_face(tmp_path):
    from pytopo3d.drawing.conditions import read

    shape = cq.Workplane("XY").box(20.4, 20, 4).faces(">Z").workplane().hole(9.0)
    for face in (dict(side="xmax"), dict(type="cylinder")):
        p = topo.Problem(topo.from_cad(shape, pitch=1.0), volume_fraction=0.5)
        p.fix(p.domain.faces("xmin"))
        p.force(p.domain.faces(**face), total=(3, 0, 0))
        assert (p.nodal_forces[..., 0] < 0).any()  # behind the face
        p.save(tmp_path / f"{len(face)}{next(iter(face))}.json")
        for problem in (p, topo.Problem.load(tmp_path / f"{len(face)}{next(iter(face))}.json")):
            ways = np.concatenate([load.directions for load in read(problem).loads])
            assert len(ways) and (ways[:, 0] > 0).all()
        p.nodal_forces *= -1  # changed by hand, so the picture shows what the array holds
        assert (np.concatenate([load.directions for load in read(p).loads])[:, 0] < 0).any()


def test_the_curved_arrow_of_a_torque_lies_on_its_face():
    """Also if the face lies between two planes of the grid, is slanted, or is the wall of a hole."""
    from pytopo3d.drawing.conditions import read

    def turned(shape, moment, **face):
        part = topo.from_cad(shape, pitch=1.0)
        p = topo.Problem(part, volume_fraction=0.5)
        p.torque(part.faces(**face), moment)
        c = read(p)
        (turn,) = c.turns
        assert not c.loads and c.counts[0] == 1
        return part, turn

    part, turn = turned(cq.Workplane("XY").box(20, 16, 12.4, centered=False), (0, 0, 1), side="zmax")
    assert turn.centre[2] == np.argwhere(part.inside)[:, 2].max() + 1 and turn.outlines
    wedge = cq.Workplane("XZ").polyline([(0, 0), (30, 0), (30, 5), (0, 17)]).close().extrude(-20)
    slope = np.array([12, 0, 30]) / np.hypot(12, 30)
    _, turn = turned(wedge, slope, normal=(12, 0, 30))
    np.testing.assert_allclose(turn.axis, slope)
    assert turn.normal is None and 5 < turn.radius < 10
    _, turn = turned(wedge, (0, 1, 0), normal=(12, 0, 30))
    assert turn.normal @ slope > 0.99  # it stands on the slope
    gentle = cq.Workplane("XZ").polyline([(0, 0), (30, 0), (30, 4), (0, 6)]).close().extrude(-20)
    part, turn = turned(gentle, (2, 0, 30), normal=(2, 0, 30))
    y, x, z = np.nonzero(part.inside)
    tops = np.c_[np.r_[x, x + 1], np.r_[y, y + 1], np.r_[z, z] + 1] - turn.centre
    assert (tops @ turn.axis).max() < 1e-9  # above the steps of the cells, where nothing hides it
    holes = cq.Workplane("XY").box(60, 40, 8).faces(">Z").workplane().rect(40, 22, forConstruction=True).vertices().hole(8)
    _, turn = turned(holes, (0, 0, 1), type="cylinder", all=True)
    np.testing.assert_allclose(turn.ends, [-4, 4], atol=0.2)
    assert 10 < turn.radius < np.hypot(20, 11) - 4  # between the four of them


@pytest.mark.parametrize("seed", range(4))
def test_every_loaded_face_shows_and_no_edge_between_them(seed):
    """The nodes on an edge carry a part of every load around it, also on slopes and in a hole."""
    from pytopo3d.drawing.conditions import read

    roof = cq.Workplane("XZ").polyline([(0, 0), (24, 0), (24, 6), (12, 13), (0, 6)]).close().extrude(-16)
    bored = cq.Workplane("XY").box(24, 24, 10).faces(">Z").workplane().hole(10)
    level = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)]
    for shape, faces in (
        (roof, [dict(normal=way) for way in (*level, (7, 0, 12), (-7, 0, 12))]),
        (bored, [dict(normal=way) for way in (*level, (0, 0, 1))] + [dict(type="cylinder")]),
    ):
        part = topo.from_cad(shape, pitch=1.0)
        p, rng, given = topo.Problem(part, volume_fraction=0.4), np.random.default_rng(seed), []
        for face in faces:
            surface = part.faces(**face)
            nodes, ways = {*map(tuple, surface._front.tolist())}, rng.normal(size=(4000, 3))
            ways /= np.linalg.norm(ways, axis=1, keepdims=True)
            beside = [way for other, way in given if nodes & other]
            way = next(way for way in ways if all(way @ other < 0.6 for other in beside))
            p.force(surface, total=100 * way, preserve=False)
            given.append((nodes, way))
        shown = np.array([load.directions.mean(0) for load in read(p).loads]) @ np.transpose([way for _, way in given])
        assert shown.shape == (len(faces), len(faces)) and (shown.max(0) > 0.97).all() and (shown.max(1) > 0.97).all()


@pytest.mark.parametrize("sides", [5, 6])
def test_pressure_on_all_sides_of_a_prism(sides):
    """Beside a slanted wall the last cells of a level one carry a part of both loads."""
    from pytopo3d.drawing.conditions import read

    part = topo.from_cad(cq.Workplane("XY").polygon(sides, 22).extrude(10), pitch=1.0)
    p, angles = topo.Problem(part, volume_fraction=0.4), 2 * np.pi * (np.arange(sides) + 0.5) / sides
    normals = np.array([(0, 0, 1), (0, 0, -1), *np.stack([np.cos(angles), np.sin(angles), 0 * angles], 1)])
    for normal in normals:
        p.pressure(part.faces(normal=normal), 1, preserve=False)
    shown = np.array([load.directions.mean(0) for load in read(p).loads]) @ -normals.T
    assert shown.shape == (sides + 2, sides + 2) and (shown.max(0) > 0.97).all() and (shown.max(1) > 0.97).all()


def test_a_load_on_a_round_wall_beside_even_ones():
    """The nodes at its ends look to both faces. The arrows stand on the wall."""
    from pytopo3d.drawing.conditions import read

    boss = cq.Workplane("XY").box(24, 24, 6).faces(">Z").workplane().circle(7).extrude(6)
    part = topo.from_cad(boss, pitch=1.0)
    p = topo.Problem(part, volume_fraction=0.4)
    p.force(part.faces(type="cylinder"), total=(100, 0, 0))
    p.pressure(part.faces("zmax"), 1)
    p.pressure(part.faces(normal=(0, 0, 1), point=(10, 10, 3)), 1)
    loads = read(p).loads
    assert len(loads) == 3 and all(load.line is None for load in loads)
    side = max(loads, key=lambda load: load.directions[0, 0])
    np.testing.assert_allclose(side.directions, [[1, 0, 0]] * len(side.points), atol=0.02)
    assert (side.points[:, 2] > 6).all() and (side.points[:, 2] < 12).all()
    # Pressure on a thin shaft has a line along each of its sides, alone and beside other loads.
    part = topo.from_cad(cq.Workplane("XY").circle(2.75).extrude(10), pitch=1.0)
    p = topo.Problem(part, volume_fraction=0.4)
    p.pressure(part.faces(type="cylinder"), 1)
    for number in (6, 8):
        loads = [load for load in read(p).loads if abs(load.directions[0, 2]) < 0.5]
        assert len(loads) == 6 and all(load.line is not None for load in loads) and len(read(p).loads) == number
        for side in ("zmin", "zmax"):
            p.pressure(part.faces(side), 1)


def test_pressure_pushes_on_the_crown_of_a_half_round_bar():
    """The highest row of cells is one cell wide there. It is no even load of its own."""
    from pytopo3d.drawing.conditions import read

    bar = cq.Workplane("XZ").moveTo(-4.5, 0).threePointArc((0, 4.5), (4.5, 0)).close().extrude(12)
    part = topo.from_cad(bar, pitch=1.0)
    p = topo.Problem(part, volume_fraction=0.4)
    p.fix(part.faces("zmin"))
    p.pressure(part.faces(type="cylinder"), 1)
    loads = read(p).loads
    assert len(loads) == 3 and all(load.push and load.line is not None for load in loads)


def test_an_arrow_between_two_directions_of_one_pressure_stays_where_it_is():
    """Only a load of its own beside it moves an arrow."""
    from pytopo3d.drawing.conditions import read

    tilted = cq.Workplane("XY").circle(2).extrude(60, both=True).rotate((0, 0, 0), (1, 0.3, 0), 25)
    part = topo.from_cad(cq.Workplane("XY").box(16, 16, 14).cut(tilted), pitch=1.3)
    p = topo.Problem(part, volume_fraction=0.4)
    p.pressure(part.faces(type="cylinder", all=True), 1)
    points = np.concatenate([load.points for load in read(p).loads])
    assert np.abs(points - [8, 6.25, 5.5]).max(1).min() < 1e-9


def test_opposite_loads_along_an_inner_edge():
    """They cancel there, up to the ends of the edge, where a face without a load begins."""
    from pytopo3d.drawing.conditions import read

    bracket = cq.Workplane("XZ").polyline([(0, 0), (18, 0), (18, 8), (8, 8), (8, 18), (0, 18)]).close().extrude(-24)
    part = topo.from_cad(bracket, pitch=1.0)
    p = topo.Problem(part, volume_fraction=0.4)
    p.force(part.faces(normal=(1, 0, 0), point=(8, 6, 14)), total=(0, 60, 0))
    p.force(part.faces(normal=(0, 0, 1), point=(14, 6, 8)), total=(0, -60, 0))
    loads = read(p).loads
    assert len(loads) == 2
    for load in loads:
        assert (np.abs(load.directions[:, 1]) == 1).all() and [len(ring) for ring in load.outlines] == [4]
        assert sorted(np.ptp(load.outlines[0], axis=0)) == [0, 10, 24]


def test_a_face_between_grid_planes_has_one_load_also_by_hand():
    """Its forces act on two layers of nodes. Scaled in the array they show there."""
    from pytopo3d.drawing.conditions import read

    part = topo.from_cad(cq.Workplane("XY").box(20, 16, 10.7), pitch=1.0)
    p = topo.Problem(part, volume_fraction=0.4)
    p.force(part.faces("zmax"), total=(0, 0, -100))
    p.force(part.faces("xmax"), total=(0, 50, 20))
    for _ in range(2):
        loads = read(p).loads
        ways = np.array([load.directions.mean(0) for load in loads])
        assert len(loads) == 2 and all(load.line is None for load in loads)
        assert ((ways @ np.transpose([(0, 0, -1), np.array([0, 5, 2]) / 29**0.5])).max(0) > 0.98).all()
        p.nodal_forces *= 2


def test_a_bore_turns_and_pushes_exactly():
    shape = cq.Workplane("XY").box(20, 20, 4).faces(">Z").workplane().hole(9.0)
    part = topo.from_cad(shape, pitch=1.0)
    bore = part.faces(type="cylinder")
    p = topo.Problem(part, volume_fraction=0.5)
    p.force(bore, total=(3, 0, 4), case="push")
    p.torque(bore, (0, 0, 50), case="turn")
    p.pressure(bore, 2.0, case="press")
    force, moment = p.resultant(about=(0, 0, 0), case="push")
    np.testing.assert_allclose(force, [3, 0, 4], atol=1e-9)
    np.testing.assert_allclose(moment, 0, atol=1e-6)
    force, moment = p.resultant(case="turn")
    np.testing.assert_allclose(force, 0, atol=1e-9)
    np.testing.assert_allclose(moment, [0, 0, 50], atol=1e-9)
    np.testing.assert_allclose(p.resultant(case="press")[0], 0, atol=1e-6)
    assert p._load_size("push") == pytest.approx(5)
    assert p._load_size("press") == pytest.approx(2 * np.pi * 9 * 4, rel=1e-6)
    # Half of the pushes of a torque spread over the wall at a radius of 4.5 mm.
    assert p._load_size("turn") == pytest.approx(50 / 4.5, rel=0.15)


def test_step_in_fresh_interpreter(tmp_path):
    # CadQuery sets compatibility aliases on OCP types when imported.
    path = tmp_path / "plate.step"
    plate().val().exportStep(str(path))
    script = """
import sys
import pytopo3d as topo
part = topo.load_step(sys.argv[1], pitch=1.)
assert part.faces("xmax").area == 32.
assert len(part.faces(radius=2., all=True).mapping) == 2
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True)
