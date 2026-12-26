"""Cells of a design space that comes from an STL file."""

from pathlib import Path
import re
import runpy
import warnings

import numpy as np
import pytest
import trimesh

import pytopo3d as topo
from pytopo3d.utils import release_notice, stl_sampling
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


def test_a_block_fills_every_layer_of_its_grid(cells):
    """Its faces may lie anywhere in the last cell."""
    g = np.random.default_rng(0)
    for size, move in zip(g.uniform(6, 30, (40, 3)), g.uniform(-9, 9, (40, 3))):
        block = trimesh.creation.box(size).apply_translation(move)
        assert cells(block, pitch=2.0).all()


def test_a_face_between_two_cells_belongs_to_one(cells):
    """So a part has the same cells wherever it lies, and a slot in it keeps its width."""
    for pitch in (1.0, 0.3):
        for count, move in ((5, 0), (5, 1), (7, 0), (7, 1), (7, 333)):
            grid = cells(box(count * pitch, (move * pitch,) * 3), pitch=pitch)
            assert grid.shape == (count,) * 3 and grid.all()
    hole = box(3)
    hole.invert()
    assert (~cells(box(9), hole)).sum() == 3**3


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("low, layers", [(1.5, [1, 1, 0, 0, 1]), (1.4, [1, 1, 0, 1])])
def test_a_thin_sheet_fills_the_cells_it_lies_in(cells, axis, low, layers):
    """On either side of the border between two cells."""
    bounds = np.array([[-1.4] * 3, [1.4] * 3])
    block, sheet = bounds.copy(), bounds.copy()
    block[:, axis], sheet[:, axis] = (-2.5, -0.5), (low, low + 0.1)
    grid = cells(*(trimesh.creation.box(bounds=b) for b in (block, sheet)))
    found = grid.any(axis=tuple({0, 1, 2} - {(1, 0, 2)[axis]}))
    np.testing.assert_array_equal(found, layers)


def test_a_sharp_tip_leaves_no_empty_layer(cells):
    """The default support and load need cells at both ends of the grid."""
    g = np.random.default_rng(1)
    for _ in range(40):
        turned = trimesh.creation.box(g.uniform(8, 24, 3))
        turned.apply_transform(trimesh.transformations.random_rotation_matrix(g.random(3)))
        grid = cells(turned.apply_translation(g.uniform(-9, 9, 3)), pitch=2.0)
        for axis in range(3):
            assert grid.any(axis=tuple({0, 1, 2} - {axis})).all()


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


def test_bodies_that_touch_are_joined_or_named(cells, tmp_path):
    """Two boxes share a face, and two foils thinner than the shortest run overlap."""
    long = trimesh.creation.box((8, 4, 4)).apply_translation((2, 0, 0))
    np.testing.assert_array_equal(cells(long), cells(box(4), box(4, (4, 0, 0))))
    with pytest.raises(ValueError, match="where bodies touch"):
        topo.load_stl(tmp_path / "part.stl", pitch=1)
    foils = [trimesh.creation.box(bounds=[[-2, -2, a], [2, 2, b]]) for a, b in ((0.25, 0.2506), (0.2504, 0.2512))]
    assert cells(*foils).shape == (5, 5, 1)


def test_an_opening_wider_than_a_cell_is_refused(cells):
    lid_missing = box(20)
    lid_missing.update_faces(lid_missing.face_normals[:, 2] < 0.5)
    with pytest.raises(ValueError, match="open"):
        cells(lid_missing)


def test_a_small_opening_does_no_harm(cells):
    """One lost triangle at the top of a ball, about half a cell wide."""
    ball = trimesh.creation.icosphere(subdivisions=4, radius=10.3)
    torn = ball.copy()
    torn.update_faces(np.arange(len(ball.faces)) != ball.triangles_center[:, 2].argmax())
    assert not torn.is_watertight
    np.testing.assert_array_equal(cells(torn, pitch=2.0), cells(ball, pitch=2.0))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_thin_wall_is_never_lost(cells, axis):
    """Alone, next to a block and as a fin on it, at any place between two centres."""
    block = trimesh.creation.box(bounds=[[-4] * 3, [4] * 3])
    for place in (0.01, 0.12, 0.31, 0.47, 0.62):
        low, high = np.array([-9.0] * 3), np.array([9.0] * 3)
        low[axis], high[axis] = place, place + 0.02
        wall = trimesh.creation.box(bounds=[low, high])
        assert cells(wall).sum() == 19**2
        joined = trimesh.boolean.union([block, wall], engine="manifold")
        for grid in (cells(joined), cells(block, wall)):
            assert grid.shape == tuple(np.where(np.arange(3) == (1, 0, 2)[axis], 9, 19))
            assert grid.sum() == 9**3 + 19**2 - 9**2


def test_a_needle_between_the_lines_is_refused(cells):
    needle = trimesh.creation.box((30, 0.1, 0.1)).apply_translation((0, 0.26, 0.26))
    with pytest.raises(ValueError, match="smaller pitch"):
        cells(needle)
    assert cells(needle, pitch=0.2).any()


def test_the_notice_stops_a_strict_program_once(cells, monkeypatch):
    monkeypatch.setattr(release_notice, "_warned", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="0.7.0"):
            cells(box(5))
        assert cells(box(5)).all()


def test_long_triangles_are_read_in_pieces(cells, monkeypatch):
    """The sides of a turned rod are long and thin, with wide bounds around them."""
    rod = trimesh.creation.cylinder(3.3, height=24, sections=60)
    rod.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 1, 0]))
    whole = cells(rod)
    assert rod.volume < whole.sum() < 2 * rod.volume
    monkeypatch.setattr(stl_sampling, "BLOCK", 100)
    np.testing.assert_array_equal(cells(rod), whole)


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


@pytest.mark.parametrize(
    "size, pitch", [((10, 10, 10), 4), ((35, 20, 12.5), 5), ((7, 3, 5), 2 / 3), ((3, 3, 3), 0.4)]
)
def test_a_refused_pitch_comes_with_one_that_works(tmp_path, size, pitch):
    """Faces at round numbers lie on the centres of round cells."""
    path = tmp_path / "block.stl"
    trimesh.creation.box(size).export(path)
    with pytest.raises(ValueError, match="crosses cell centres at pitch=") as refused:
        topo.load_stl(path, pitch=pitch)
    other = float(re.search(r"Use pitch=(\S+) instead", str(refused.value))[1])
    assert 0.95 * pitch <= other < pitch
    # Along each side count the cells whose centre lies inside.
    assert topo.load_stl(path, pitch=other).inside.sum() == np.prod(np.rint(np.array(size) / other))


def test_a_refused_pitch_without_a_better_one(tmp_path, monkeypatch):
    path = tmp_path / "block.stl"
    trimesh.creation.box((10, 10, 10)).export(path)
    monkeypatch.setattr(stl_sampling, "sample_stl", lambda *_, **__: (None, dict(ambiguous_centres=1)))
    with pytest.raises(ValueError, match="Choose a different pitch"):
        topo.load_stl(path, pitch=4)
