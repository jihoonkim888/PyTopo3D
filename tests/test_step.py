"""A STEP file with the kernel of the cad extra alone. test_cad.py needs CadQuery."""

import numpy as np
import pytest

import pytopo3d as topo

pytest.importorskip("OCP")


def test_a_step_file_from_the_drawing_to_the_part(tmp_path):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    axis = gp_Ax2(gp_Pnt(20, 10, -1), gp_Dir(0, 0, 1))
    plate = BRepAlgoAPI_Cut(
        BRepPrimAPI_MakeBox(30.0, 20.0, 6.0).Shape(), BRepPrimAPI_MakeCylinder(axis, 3.0, 8.0).Shape()
    )
    writer = STEPControl_Writer()
    writer.Transfer(plate.Shape(), STEPControl_AsIs)
    writer.Write(str(tmp_path / "plate.step"))

    part = topo.load_step(tmp_path / "plate.step", pitch=1.7)
    drawn = 30 * 20 * 6 - 6 * np.pi * 3**2
    assert part.part.volume == pytest.approx(drawn, rel=1e-3)
    problem = topo.Problem(part, volume_fraction=0.6)
    problem.fix(part.faces("xmin"))
    problem.force(part.faces(type="cylinder", radius=3), total=(0, 0, -5))
    result = topo.optimize(problem, topo.OptimizationSettings(maxloop=3))
    mesh = result.export_part(tmp_path / "part.stl")
    assert mesh.is_volume and 0 < mesh.volume <= drawn * (1 + 1e-3)
    assert result.summary(tmp_path / "part.stl")["outside_original_cm3"] < 1e-6

    from pytopo3d.cad import read_solids, solid_volume

    result.export_part(tmp_path / "part.step")
    volumes = [solid_volume(body) for body in read_solids(tmp_path / "part.step")]
    assert volumes and min(volumes) > 0
    assert sum(volumes) <= drawn * (1 + 1e-3)
    assert sum(volumes) == pytest.approx(mesh.volume, rel=1e-2)
