"""STEP files: the drawn part cut once with the design. Its other faces stay exact."""

import numpy as np
import pytest

import pytopo3d as topo

cq = pytest.importorskip("cadquery")

from pytopo3d.cad import _coords, _faces, _kernel, read_solids, read_step, solid_volume  # noqa: E402


def bracket():
    """A plate with two bolt holes and an arm with a pin hole."""
    plate = cq.Workplane("YZ").rect(40, 40).extrude(6).faces("<X").workplane().pushPoints([(-12, 0), (12, 0)]).hole(6.6)
    arm = cq.Workplane("XZ").center(0, 0).moveTo(6, -8).lineTo(44, -8).lineTo(44, 8).lineTo(6, 8).close().extrude(5, both=True)
    return plate.union(arm).faces(">Y[-2]").workplane(origin=(36, 0, 0)).hole(8.0)


@pytest.fixture(scope="module")
def solved():
    part = topo.from_cad(bracket(), pitch=2.0)
    p = topo.Problem(part, volume_fraction=0.8, material=topo.materials["aluminum 6061-T6"])
    p.fix(part.faces("xmin"))
    p.preserve(part.faces("xmin"), depth=5)
    p.preserve(part.faces(type="cylinder", radius=4), depth=5)
    p.force(part.faces(type="cylinder", radius=4), total=(0, 0, -100))
    return p, topo.optimize(p, topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=5, maxloop=30))


def shapes(path):
    """Volume, radii of the cylinders and number of faces of a STEP file."""
    solid = read_step(path)
    oc = _kernel(solid)
    props = oc.GProp.GProp_GProps()
    oc.BRepGProp.BRepGProp.VolumeProperties_s(solid, props)
    radii, count = [], 0
    for face in _faces(solid):
        surface = oc.BRepAdaptor.BRepAdaptor_Surface(face)
        count += 1
        if surface.GetType() == oc.GeomAbs.GeomAbs_Cylinder:
            radii.append(round(surface.Cylinder().Radius(), 6))
    return props.Mass(), sorted(set(radii)), count, _coords(props.CentreOfMass())


def test_holes_stay_cylinders_and_the_volume_is_that_of_the_stl(solved, tmp_path):
    p, result = solved
    mesh = result.export_part(tmp_path / "part.stl")
    again = result.export_part(tmp_path / "part.step")
    volume, radii, count, centre = shapes(tmp_path / "part.step")
    # The holes of the STL are polygons, so its volume differs by a little.
    assert volume == pytest.approx(mesh.volume, rel=2e-3) and again.volume == mesh.volume
    np.testing.assert_allclose(centre, mesh.center_mass, atol=0.02)
    assert radii == [3.3, 4.0] and count > 500


def test_writing_is_quiet(solved, tmp_path, capfd):
    solved[1].export_part(tmp_path / "part.step")
    assert capfd.readouterr().out == ""


def test_the_summary_takes_an_stl_of_the_same_design(solved, tmp_path):
    p, result = solved
    result.export_part(tmp_path / "part.step")
    with pytest.raises(ValueError, match="does not read STEP"):
        result.summary(tmp_path / "part.step")
    result.export_part(tmp_path / "part.stl")
    summary = result.summary(tmp_path / "part.stl")
    assert summary["pieces"] == 1 and summary["outside_original_cm3"] < 1e-4
    volume = shapes(tmp_path / "part.step")[0]
    assert summary["design"]["volume_cm3"] == pytest.approx(volume / 1000, rel=2e-3)
    # The factor is that of the design. The original has its stress alone.
    assert summary["design"]["safety_factor"] > 1 and "safety_factor" not in summary["original"]
    (row,) = [line for line in str(summary).splitlines() if line.startswith("safety factor")]
    assert row.split()[2] == "-"


@pytest.mark.parametrize("unit,scale", [("mm", 1.0), ("cm", 0.1)])
def test_a_box_is_cut_as_well(unit, scale, tmp_path):
    p = topo.Problem(topo.Box(12 * scale, 6 * scale, 6 * scale, pitch=scale, unit=unit), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), preserve=False)
    design = np.ones(p.domain.shape)
    design[2:4, 4:8, 2:4] = 0  # a cavity
    design[:, :, 5] = np.where(np.arange(12) < 6, 1, 0)
    mesh = topo.export_part(p, design, tmp_path / "box.step")
    volume = shapes(tmp_path / "box.step")[0]
    assert volume == pytest.approx(mesh.volume / scale**3, rel=1e-4)  # millimetres in the file


def test_a_body_that_touches_no_drawn_face(tmp_path):
    """With a cavity inside, and then a second body beside it."""
    p = topo.Problem(topo.Box(16, 8, 8), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), preserve=False)
    design = np.zeros(p.domain.shape)
    design[1:7, 1:9, 1:7] = 1
    design[3:5, 4:6, 3:5] = 0
    p.fixed_dofs[4, 2, 4] = p.fixed_dofs[4, 12, 4] = True  # held inside, so that both are kept
    for name, count in (("one", 1), ("two", 2)):
        mesh = topo.export_part(p, design, tmp_path / f"{name}.step")
        solids = read_solids(tmp_path / f"{name}.step")
        assert len(solids) == count
        assert sum(map(solid_volume, solids)) == pytest.approx(mesh.volume, rel=1e-4)
        design[2:6, 11:14, 2:6] = 1


def test_a_damaged_step_file_is_not_kept(tmp_path, monkeypatch):
    import pytopo3d.cad as cad

    p = topo.Problem(topo.Box(12, 6, 6), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    half = np.ones(p.domain.shape)
    half[:, :, 3:] = 0
    real = cad.read_solids
    for name in ("read_solids", "cut_solid"):
        with monkeypatch.context() as patch:
            patch.setattr(cad, name, lambda *a, **k: [cad.box_solid([[0, 0, 0], [12, 6, 2]], unit="mm")])
            with pytest.raises(ValueError, match="as .stl"):
                topo.export_part(p, half, tmp_path / "half.step")
        assert not (tmp_path / "half.step").exists()
    topo.export_part(p, half, tmp_path / "half.step")
    assert sum(map(solid_volume, real(tmp_path / "half.step"))) == pytest.approx(216, rel=1e-3)


def test_loose_pieces_are_left_out(tmp_path):
    p = topo.Problem(topo.Box(16, 6, 6), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), preserve=False)
    design = np.zeros(p.domain.shape)
    design[:, :, :2] = 1
    design[2:4, 7:9, 4:] = 1
    with pytest.warns(UserWarning, match="loose piece"):
        mesh = topo.export_part(p, design, tmp_path / "bar.step")
    assert shapes(tmp_path / "bar.step")[0] == pytest.approx(mesh.volume, rel=1e-4)


def test_what_a_step_file_needs(solved, tmp_path):
    p, result = solved
    bracket().val().exportStl(str(tmp_path / "bracket.stl"), tolerance=0.02)
    bracket().val().exportStep(str(tmp_path / "bracket.step"))
    grid = topo.load_stl(tmp_path / "bracket.stl", pitch=2.1)
    q = topo.Problem(grid, volume_fraction=0.8)
    q.fix(q.domain.faces("xmin"))
    q.force(q.domain.faces("xmax"), total=(0, 0, -100))
    full = grid.inside.astype(float)
    with pytest.raises(ValueError, match="needs a CAD part"):
        topo.export_part(q, full, tmp_path / "a.step")
    with pytest.raises(ValueError, match="needs a CAD part"):
        topo.export_part(q, full, tmp_path / "a.step", trim_to=tmp_path / "bracket.stl")
    topo.export_part(q, full, tmp_path / "a.step", trim_to=tmp_path / "bracket.step")
    assert shapes(tmp_path / "a.step")[1] == [3.3, 4.0]
    with pytest.raises(FileExistsError):
        topo.export_part(q, full, tmp_path / "a.step", trim_to=tmp_path / "bracket.step")
    with pytest.raises(ValueError, match="as .stl or .step"):
        topo.export_part(q, full, tmp_path / "a.obj")


def test_a_very_fine_surface_is_refused(solved, tmp_path, monkeypatch):
    import pytopo3d.finish as finish

    monkeypatch.setattr(finish, "MOST_FACETS", 100)
    with pytest.raises(ValueError, match="larger pitch"):
        solved[1].export_part(tmp_path / "fine.step")
