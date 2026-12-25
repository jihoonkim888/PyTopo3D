"""Cells of a design space that comes from an STL file."""

from pathlib import Path
import runpy

import numpy as np
import pytest
import trimesh

import pytopo3d as topo
from pytopo3d.utils.import_design_space import stl_to_design_space

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def box(size, move=(0, 0, 0)):
    return trimesh.creation.box((size,) * 3).apply_translation(move)


@pytest.fixture
def cells(tmp_path):
    """Save meshes together and read them back as cells."""

    def read(*meshes, pitch=1.0, **options):
        path = tmp_path / "part.stl"
        trimesh.util.concatenate(meshes).export(path)
        return stl_to_design_space(str(path), pitch=pitch, **options)

    return read


def test_the_examples_keep_their_cells(cells):
    for pitch, count in ((1.0, 685), (0.5, 4302)):
        assert stl_to_design_space(str(EXAMPLES / "beam.stl"), pitch=pitch).sum() == count
    blank = runpy.run_path(str(EXAMPLES / "08_bracket.py"))["blank"]()
    assert cells(blank).sum() == 20_488


def test_a_closed_cavity_stays_empty(cells):
    hole = box(8)
    hole.invert()
    full, hollow = cells(box(20)), cells(box(20), hole)
    assert full.all() and full.shape == hollow.shape == (21, 21, 21)
    # The cavity spans 8 cells between centres. Those at its wall still hold material.
    np.testing.assert_array_equal(np.argwhere(~hollow).min(0), 7)
    np.testing.assert_array_equal(np.argwhere(~hollow).max(0), 13)
    assert (~hollow).sum() == 7**3


def test_bodies_may_overlap_or_be_inside_out(cells):
    apart = cells(box(14)).sum() + cells(box(14, (5, 5, 5))).sum()
    both = cells(box(14), box(14, (5, 5, 5)))
    assert both.shape == (20, 20, 20) and both.sum() == apart - 10**3
    turned = box(14)
    turned.invert()
    np.testing.assert_array_equal(cells(turned), cells(box(14)))


def test_an_open_surface_is_refused(cells):
    lid_missing = box(20)
    lid_missing.update_faces(lid_missing.face_normals[:, 2] < 0.5)
    with pytest.raises(ValueError, match="open"):
        cells(lid_missing)


def test_material_between_the_points_is_not_lost_silently(cells):
    sheet = trimesh.creation.box((30, 20, 0.1))
    with pytest.raises(ValueError, match="smaller pitch"):
        cells(sheet)
    assert cells(sheet, pitch=0.2).any()


def test_invert_gives_the_other_cells(cells):
    ball = trimesh.creation.icosphere(subdivisions=3, radius=6.2)
    np.testing.assert_array_equal(cells(ball, invert=True), ~cells(ball))


def test_collapsed_triangles_do_not_open_a_surface(tmp_path):
    """CAD programs write a triangle with two equal corners at the pole of a sphere."""
    block = trimesh.creation.box((6, 4, 3))
    a, b, _ = block.triangles[0]
    corners = np.concatenate([block.triangles, [[a, b, b]]])
    soup = trimesh.Trimesh(**trimesh.triangles.to_kwargs(corners), process=False)
    soup.export(tmp_path / "block.stl")
    grid = topo.load_stl(tmp_path / "block.stl", pitch=0.9)
    assert grid.inside.sum() == 7 * 4 * 3
    assert grid.part.is_volume and grid.part.volume == pytest.approx(72)
