"""The shapes and files that topo.draw makes. No test compares pixels with a stored picture."""

import base64
import gzip
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import find_contours, points_in_poly

import pytopo3d as topo
from pytopo3d.core.physical import project, unproject
from pytopo3d.drawing import Drawing, outline, save_space, surface
from pytopo3d.drawing.conditions import read
from pytopo3d.drawing.picture import Picture

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (4, 12, 6)


def beam(nx=12, ny=4, nz=6, **options):
    return topo.Problem.from_cells(topo.Box(nx, ny, nz), volume_fraction=0.4, **options)


def lesson(number):
    """Problems of the first, third and fourth notebook."""
    if number == 1:
        return beam()
    if number == 3:
        fixed, force = np.zeros(SHAPE, bool), np.zeros(SHAPE + (3,))
        fixed[:, 0, 0] = fixed[:, 0, -1] = True
        force[:, -1, 0, 2] = -0.25
        return beam(support_mask=fixed, force_field=force)
    void = np.zeros(SHAPE, bool)
    void[:, 5:7, 2:4] = True
    return topo.Problem.from_cells(topo.Grid(~void), volume_fraction=0.4)


@pytest.fixture(scope="module")
def solved():
    """A short run of lesson 4 with every state kept."""
    settings = topo.OptimizationSettings(save_history=True, history_frequency=1, maxloop=12, convergence_steps=1)
    return topo.optimize(lesson(4), settings)


# Outlines ----------------------------------------------------------------------------


def test_steps_become_the_line_they_stand_for():
    x, y = np.indices((60, 40)) + 0.5
    (path,) = outline.loops((y < 8 + x / 7) & (y > 3))
    even = outline.smooth(path)
    middle = even[(even[:, 0] > 10) & (even[:, 0] < 50) & (even[:, 1] > 4)]
    assert np.abs(middle[:, 1] - 8 - middle[:, 0] / 7).max() < 0.2  # the steps are up to 0.5 off
    assert np.abs(np.diff(middle[:, 1], 2)).max() < 0.02
    (path,) = outline.loops(np.hypot(x - 30, y - 20) < 15)
    away = np.linalg.norm(outline.smooth(path) - [30, 20], axis=1)
    assert np.ptp(away) < 1e-9 and abs(away.mean() - 15) < 0.1
    square = outline.loops((np.abs(x - 30) < 9) & (np.abs(y - 20) < 4))[0]
    assert outline.smooth(square) is square


def test_outlines_that_share_a_border_have_one_line_there():
    x, y = np.indices((60, 40)) + 0.5
    low, disc = y < 8 + x / 7, np.hypot(x - 30, y - 25) < 9
    regions = low & ~disc, ~low & ~disc, disc
    curves = outline.together([path for region in regions for path in outline.loops(region)])
    a, b, ring, (disc,) = curves[0], curves[1], curves[2:-1], curves[-1:]
    line = lambda curve: curve[(curve[:, 0] > 2) & (curve[:, 0] < 15) & (np.abs(curve[:, 1] - 10) < 2.5)]
    assert len(line(a)) == len(line(b)) > 10
    np.testing.assert_array_equal(np.unique(line(a), axis=0), np.unique(line(b), axis=0))
    assert np.abs(line(a)[:, 1] - 8 - line(a)[:, 0] / 7).max() < 0.8  # no steps
    away = np.linalg.norm(disc - disc.mean(0), axis=1)
    assert np.ptp(away) < 1e-9 and np.abs(disc.mean(0) - [30, 25]).max() < 0.3  # still round
    alone = outline.loops(low)
    np.testing.assert_array_equal(outline.together(alone)[0], outline.smooth(alone[0]))


def nearest(points, ring):
    """The nearest point of a closed line to each of these."""
    along = np.roll(ring, -1, 0) - ring
    t = ((points[:, None] - ring) * along).sum(2) / np.maximum((along**2).sum(1), 1e-12)
    on = ring + np.clip(t, 0, 1)[..., None] * along
    return on[np.arange(len(points)), np.linalg.norm(points[:, None] - on, axis=2).argmin(1)]


def away(points, ring):
    return np.linalg.norm(nearest(points, ring) - points, axis=1)


@pytest.mark.parametrize("radius", [2.6, 4, 7.3])
def test_a_disc_on_the_border_of_two_regions_stays_round(radius):
    """Its neighbours follow it and are straight elsewhere, even where the whole loop has few steps."""
    x, y = np.indices((40, 30)) + 0.5
    disc = np.hypot(x - 20, y - 14.6) < radius
    regions = (x < 20) & ~disc, (x > 20) & ~disc, disc
    left, right, ring = outline.together([outline.loops(region)[0] for region in regions])
    centre = ring.mean(0)
    size = np.linalg.norm(ring - centre, axis=1)
    assert np.ptp(size) < 1e-9 and abs(size.mean() - radius) < 0.5
    for curve in (left, right):
        near = np.linalg.norm(curve - centre, axis=1) < size.mean() + 0.95
        assert near.sum() >= 5 and np.abs(np.linalg.norm(curve[near] - centre, axis=1) - size.mean())[1:-1].max() < 0.5
        assert (away(curve[~near], np.array([[0, 0], [20, 0], [20, 30], [0, 30]]) + [20 * (curve is right), 0]) < 1e-9).all()


def test_all_borders_of_random_regions_have_one_line():
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x, y = np.indices((36, 28)) + 0.5
        names = np.zeros(x.shape, int)
        for k in range(1, 5):
            a, b, r, slope = rng.uniform(4, 32), rng.uniform(4, 24), rng.uniform(2.6, 9), rng.uniform(-1, 1)
            kinds = np.hypot(x - a, y - b) < r, x < a, y + slope * x > b + slope * 18, (abs(x - a) < r) & (abs(y - b) < 4)
            names[kinds[rng.integers(4)]] = k
        paths = [path for k in np.unique(names) for path in outline.loops(names == k)]
        curves, edges = outline.together(paths), []
        for path in paths:
            steps = np.abs(np.roll(path, -1, 0) - path).sum(1).astype(int)
            corners = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in zip(path, np.roll(path, -1, 0), steps)])
            edges.append({(*a, *b) for a, b in zip(corners.tolist(), np.roll(corners, -1, 0).tolist())})
        for i in range(len(paths)):
            assert away(curves[i], paths[i]).max() < 1, seed
            for j in range(i):
                both = [(*edge[:2], *edge[2:]) for edge in edges[i] if (*edge[2:], *edge[:2]) in edges[j]]
                if len(both) > 9:
                    first = nearest(np.array(both).reshape(-1, 2, 2).mean(1), curves[i])
                    gap = away(first, curves[j])
                    assert np.median(gap) < 0.05 and gap.max() < 0.6, (seed, i, j)


def test_a_straight_outline_stays_straight_beside_a_circle():
    """One that only lies over it or touches it, such as a load of another case."""
    x, y = np.indices((40, 40)) + 0.5
    square, disc = (np.abs(x - 12) < 8) & (np.abs(y - 20) < 8), np.hypot(x - 24, y - 20) < 9
    (box,), (path,) = outline.loops(square), outline.loops(disc)
    first, second = outline.together([box, path])
    np.testing.assert_array_equal(first, box)
    np.testing.assert_array_equal(second, outline.smooth(path))
    (rest,) = outline.loops(disc & ~square)
    first, second = outline.together([box, rest])  # now they have a border in common
    assert away(first, box).max() < 1e-9 and away(second[second[:, 0] < 20.5], box).max() < 0.5


def regions():
    x, y, z = np.indices((30, 20, 24)) + 0.5
    foot = z < 6
    yield "plain", foot | ((x < 12) & (z < 20))
    yield "pulled", np.hypot(x - 14, z - 11) < 9
    lug = (y > 6) & (y < 14) & (z < 23 - 0.6 * np.abs(x - 15)) & (z < 21)
    yield "taut", foot | lug


@pytest.mark.parametrize("kind, cells", list(regions()), ids=lambda a: a if isinstance(a, str) else "")
def test_region_is_closed_and_near_its_cells(kind, cells):
    region = outline.Region(cells)
    assert region.plain == (kind == "plain") and bool(region.curves) == (kind == "pulled")
    mesh = trimesh.Trimesh(region.vertices, region.faces)
    mesh.merge_vertices(merge_norm=True)
    # Every triangle faces outwards. Large flat faces of a plain region share sides in part.
    assert mesh.volume == pytest.approx(cells.sum(), rel=0.03)
    assert mesh.is_watertight or kind == "plain"
    # No corner is far from the cell faces it stands for.
    skin = np.concatenate([np.argwhere(m) + 0.5 for m in outline.exposed(cells).values()])
    near = np.linalg.norm(region.vertices[::7, None] - skin[None], axis=2).min(1)
    assert near.max() < 1.6


def test_bars_of_one_cell_keep_their_width():
    bent = np.zeros((14, 14, 14), bool)
    bent[2:12, 3, 3] = bent[11, 3:12, 3] = bent[11, 11, 3:12] = True
    far = np.zeros((9, 9, 9), bool)
    far[0, 0, 0] = far[8, 8, 8] = far[1, 7, 4] = True  # single cells
    for cells in (bent, far):
        region = outline.Region(cells)
        assert not region.plain and not region.curves
        assert trimesh.Trimesh(region.vertices, region.faces).volume == pytest.approx(cells.sum(), rel=0.08)


def test_a_plate_with_many_holes_is_filled_between_them():
    x, y, _ = np.indices((62, 62, 2)) % 4
    cells = (x < 2) | (y < 2)
    region = outline.Region(cells)  # 225 holes
    mesh = trimesh.Trimesh(region.vertices, region.faces)
    assert region.curves and mesh.volume == pytest.approx(cells.sum()) and region.inner.sum() == 225 * 16


def test_sharp_edges_of_any_region():
    lines = outline.Region(dict(regions())["taut"]).creases
    straight = {tuple(map(tuple, line.tolist())) for line in lines if len(line) == 2}
    assert ((0, 0, 6), (30, 0, 6)) in straight  # the rim of the foot
    assert ((0, 6, 6), (30, 6, 6)) in straight  # where the lug stands on it
    assert sorted(len(line) > 2 for line in lines)[-3:] == [False, True, True]  # the two faces of the lug
    x, y, _ = np.indices((40, 30, 10)) + 0.5
    fork = outline.Region((x < 20) | (np.abs(y - 15) > 0.5 * (x - 20)))
    ends = np.array([[0, 0], [40, 0], [40, 30], [0, 30]])

    def found(lines):
        at = np.array([line[0][:2] for line in lines])
        return (np.linalg.norm(ends[:, None] - at, axis=2).min(1) < 1).tolist()

    assert len(fork.sides()) == 4 and all(found(fork.sides()))
    assert found(fork.sides(surface.camera(-55, 28)[2])) == [True, True, True, False]  # the last is behind


def test_slope_on_a_foot_is_drawn_straight():
    """The Pedestal kind of space, neither a box nor one figure pulled along an axis."""
    cells = dict(regions())["taut"]
    region = outline.Region(cells)
    v = region.vertices
    slope = v[(v[:, 0] > 21) & (v[:, 0] < 28) & (v[:, 1] > 8) & (v[:, 1] < 12) & (v[:, 2] > 8)]
    off = (slope[:, 2] - (23 - 0.6 * (slope[:, 0] - 15))) / np.hypot(1, 0.6)
    assert len(slope) > 20 and np.abs(off).max() < 0.2
    top = v[(v[:, 0] < 5) & (v[:, 1] < 4) & (v[:, 2] > 5.5)]
    assert len(top) > 10 and (top[:, 2] == 6).all()  # the foot stays level


# Surface -----------------------------------------------------------------------------


def test_blocks_of_any_width_keep_the_material():
    rho = np.random.default_rng(0).random((97, 31, 40))
    small = surface.coarser(rho, 40)
    assert small.shape == (40, 13, 17)
    assert small.mean() == pytest.approx(rho.mean(), rel=1e-12)
    np.testing.assert_allclose(surface.coarser(np.ones((8, 8, 4)), 4), 1)
    exact = rho[:96, :30].reshape(48, 2, 15, 2, 20, 2).mean((1, 3, 5))
    np.testing.assert_allclose(surface.coarser(rho[:96, :30], 48), exact)
    assert surface.coarser(np.ones((300, 90, 3)), np.inf, 24_000).shape == (200, 60, 2)  # not finer than it must
    for shape in ((64, 64, 32), (6000, 4, 2), (30_000, 1, 1)):
        blocks = surface.coarser(np.ones(shape), np.inf, 24_000)
        assert 0.9 * 24_000 < blocks.size <= 24_000
        np.testing.assert_allclose(blocks, 1)


@pytest.mark.parametrize("cells", [12, 41, 80, 81])
def test_material_shows_where_a_cell_passes_the_level_and_nowhere_else(cells):
    rho = np.zeros((cells, 4, 6))
    rho[:, :, 2] = 0.51
    assert len(surface.shape(rho, (-55, 28), lit=False).faces)
    rho[:, :, 2:4] = 0.49
    assert not len(surface.shape(rho, (-55, 28), lit=False).faces)


def test_surface_reaches_the_box_and_faces_outwards():
    rho = np.zeros((12, 4, 6))
    rho[:, :, :3] = 1
    s = surface.shape(rho, (-55, 28), lit=False)
    np.testing.assert_allclose([s.vertices.min(0), s.vertices.max(0)], [[0, 0, 0], [12, 4, 3]], atol=1e-3)
    mesh = trimesh.Trimesh(s.vertices, s.faces)
    mesh.merge_vertices(merge_norm=True)
    assert mesh.is_volume and mesh.volume == pytest.approx(rho.sum(), rel=1e-3)
    for density in (0.2, 0.5, 0.500000001):
        assert not len(surface.shape(np.full((4, 4, 4), density), (-55, 28)).faces)
    assert len(surface.shape(np.full((4, 4, 4), 0.5000005), (-55, 28)).faces)  # above it in single precision too


@pytest.mark.parametrize("cells", [80, 81, 200])
def test_a_layer_of_one_cell_shows_on_any_grid(cells):
    rho = np.zeros((cells, 4, 6))
    rho[:, :, 2] = 1
    s = surface.shape(rho, (-55, 28), lit=False)
    # Splines between the samples of a small grid make it a sixth thicker.
    assert trimesh.Trimesh(s.vertices, s.faces).volume == pytest.approx(4 * cells, rel=0.2)


def test_a_gap_of_one_cell_has_light_on_both_sides():
    rho = np.zeros((81, 10, 6))
    rho[:, :, 1] = rho[:, :, 3] = 1  # with one sample to a cell
    s = surface.shape(rho, (-90, 10))
    np.testing.assert_allclose(np.linalg.norm(s.normals, axis=1), 1)
    inner = (s.vertices[:, 0] > 2) & (s.vertices[:, 0] < 79) & (s.vertices[:, 1] > 2) & (s.vertices[:, 1] < 8)
    for height, way in ((1, -1), (2, 1), (3, -1), (4, 1)):
        on = inner & (np.abs(s.vertices[:, 2] - height) < 1e-6)
        assert on.sum() > 100 and (s.normals[on, 2] * way > 0.99).all()


def wavy(*shape):
    x, y, z = np.indices(shape) / 3
    return np.clip(0.5 + np.sin(x) * np.cos(y) + np.sin(y + 0.3) * np.cos(z), 0, 1)


def test_thinning_keeps_every_place_of_a_line():
    thin = np.array([[1.501, 2.5], [1.501, 10], [1.499, 10], [1.499, 0], [1.501, 0], [1.501, 2.5]])
    assert np.ptp(thin[outline.bends(thin, 0.006)], axis=0).tolist() == pytest.approx([0.002, 10], abs=0.003)
    bent = np.array([[0, 0, 0], [128, 0.025, 0], [256, 0, 0]], np.float32)
    assert outline.bends(bent, 0.02).tolist() == [0, 1, 2] and outline.bends(bent, 0.03).tolist() == [0, 2]
    assert outline.bends(np.array([[0, 0], [10, 0], [20, 0]], np.int8), 0.02).tolist() == [0, 2]


def test_cut_edges_go_around_the_triangles_on_the_box():
    """Also where a contour of the samples could turn either way, as it often can in noise."""
    size = (81, 5, 4)  # with one sample to a cell
    s = surface.shape(np.random.default_rng(3).random(size), (-55, 28), lit=False)
    p = s.vertices[s.faces]
    for axis, end in outline.SIDES:
        i, j = outline.others(axis)
        on = p[(p[..., axis] == end * size[axis]).all(1)]
        u, v = on[:, 1] - on[:, 0], on[:, 2] - on[:, 0]
        triangles = np.abs(u[:, i] * v[:, j] - u[:, j] * v[:, i]).sum() / 2
        curves = [line[:, [i, j]] for line, normal in s.edges if normal[axis] == 2 * end - 1]
        enclosed = sum(np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1]) / 2 for c in curves)
        assert triangles > 3 and abs(enclosed) == pytest.approx(triangles, rel=0.01)


def test_a_shape_inside_blocks_has_no_triangles():
    rho = np.zeros((384, 1, 1))
    rho[6] = 1
    held = np.zeros(rho.shape, bool)
    held[:12] = True
    held[6] = False  # it blends with its neighbours on the coarser grid of the page
    s = surface.shape(rho, (-55, 28), held=(held, held.copy()), longest=96, lit=False)
    assert not len(s.faces)


@pytest.mark.parametrize("cells", [(12, 9, 7), (41, 9, 7), (90, 9, 7)])
def test_cut_edges_run_where_the_density_passes_the_level(cells):
    """They come from the triangles on the faces of the box. Contours of the faces agree."""
    rho = wavy(*cells)
    s = surface.shape(rho, (-55, 28), lit=False)
    field, places = surface.samples(rho, *surface.fineness(cells), cells)

    def dense(line):
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = np.linspace(0, l[-1], max(2, int(l[-1] / 0.004)))
        return np.stack([np.interp(t, l, line[:, i]) for i in range(line.shape[1])], 1)

    assert all(normal.any() for _, normal in s.edges)  # there is no block to go around
    for axis, end in outline.SIDES:
        own = [line for line, normal in s.edges if normal[axis] == 2 * end - 1]
        o = outline.others(axis)
        assert own and all(np.allclose(line[0], line[-1]) for line in own)  # closed
        assert all((line[:, axis] == end * cells[axis]).all() for line in own)
        layer = np.pad(np.take(field, -end, axis), 1)
        found = [np.clip(curve - 1, 0, np.array(layer.shape) - 3) for curve in find_contours(layer, 0.5)]
        found = [np.stack([np.interp(c[:, k], range(len(places[i])), places[i]) for k, i in enumerate(o)], 1) for c in found]
        a, b = (np.concatenate([dense(line) for line in lines]) for lines in ([line[:, o] for line in own], found))
        assert len(own) == len(found)
        assert max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) < 0.01  # thinned to 0.006


def lit(rho, view=(-55, 28), level=0.5):
    s = surface.shape(rho, view, level=level)
    return s.vertices, s.normals, s.light


@pytest.mark.parametrize("level", [0.5, 0.1])
def test_light_is_that_of_very_many_rays(level):
    """The drawing sends 45 rays to every corner. This sends 600 of them to some."""
    rho, view = wavy(9, 7, 5), (-55, 28)
    v, n, light = lit(rho, view, level)
    some = np.random.default_rng(0).choice(np.flatnonzero(n @ surface.camera(*view)[2] > 0.05), 400, replace=False)
    v, n, light = v[some], n[some], light[some]
    padded = np.pad(rho.astype(np.float32), 2)
    far, steep = 0.6 * max(padded.shape), max(4, 0.5 / level)

    def arrives(way):
        t = np.arange(0.45, far, 0.5)
        at = (v + 1.5 + 0.35 * n)[:, None] + t[:, None] * way
        there = map_coordinates(padded, np.moveaxis(at, 2, 0).astype(np.float32), order=1)
        return np.exp(-1.1 * np.clip((there - level) * steep + 0.5, 0, 1).sum(1))

    def spiral(count):
        k = np.arange(count) + 0.5
        return k / count, np.pi * (1 + 5**0.5) * k

    right, up, eye = surface.camera(*view)
    lamp, second = outline.unit(-0.56 * right + 0.86 * up + 0.67 * eye), outline.unit(0.9 * right + 0.2 * up + 0.5 * eye)
    x = outline.unit(np.cross(lamp, [0, 0, 1.0]))
    y = np.cross(lamp, x)
    share, turn = spiral(40)
    places = [lamp + 0.155 * np.sqrt(s) * (np.cos(a) * x + np.sin(a) * y) for s, a in zip(share, turn)]
    key = np.clip(n @ lamp, 0, 1) * np.mean([arrives(outline.unit(way)) for way in places], 0)
    share, turn = spiral(600)
    z = 1 - 2 * share
    sky = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], 1)
    facing = np.clip(n @ sky.T, 0, 1)
    shares = [w * (0.45 + 0.275 * (way[2] + 1)) * arrives(way) for w, way in zip(facing.T, sky)]
    ambient = np.sum(shares, 0) / facing.sum(1)
    full = (0.85 * key + 0.1 * np.clip(n @ second, 0, 1) + 0.34 * ambient) * np.clip(ambient / 0.72, 0, 1) ** 0.35
    off = np.abs(surface.tone(light) - surface.tone(full))
    assert off.mean() < 0.015 and np.quantile(off, 0.99) < 0.1
    assert np.median(surface.tone(light)) > 0.3  # not black, also at a low level


def test_a_shadow_has_no_patches():
    rho = np.zeros((44, 40, 40))
    rho[:4] = 1  # a wall
    rho[4:, 14:26, 24:28] = 1  # and an arm in front of it
    v, n, light = lit(rho, (-50, 14))
    wall = (np.abs(v[:, 0] - 4) < 0.6) & (n[:, 0] > 0.99) & (v[:, 2] < 23)
    v, grey = v[wall], surface.tone(light[wall])
    under = np.abs(v[:, 1] - 20) < 4
    height = np.round(v[under, 2]).astype(int)
    down = np.array([grey[under][height == h].mean() for h in range(22, 2, -1)])
    assert down[0] < down[-1] - 0.1 and (np.diff(down) > -0.01).all()
    # A place looks like those around it.
    near = cKDTree(v[:, 1:]).query_ball_point(v[:, 1:], 2.0)
    assert np.abs(grey - [grey[i].mean() for i in near]).max() < 0.05


def test_shape_meets_a_held_block_without_a_gap():
    drawing = topo.draw(lesson(3), np.where(np.indices(SHAPE)[1] > 0, 0.9, 0.0))
    s = drawing._design
    x, z = s.vertices[:, 0], s.vertices[:, 2]
    level = (z < 1) | (z > 5)  # beside the two blocks it ends on their faces
    assert x[level].min() == pytest.approx(1) and np.isclose(x[level], 1).sum() > 50
    assert any(not normal.any() for _, normal in s.edges)  # and a line runs where they meet


def test_projected_design_is_drawn_from_the_density_before_it():
    x = np.indices(SHAPE)[1]
    field = np.clip(0.9 - x / 14 + np.indices(SHAPE)[2] / 30, 0, 1)
    rho = project(field, 16.0, np)[0]
    d = topo.draw(lesson(1), rho, info=dict(stop_reason="converged", iterations=3, projection_beta=16.0))
    np.testing.assert_allclose(d._density, np.moveaxis(field, 0, 1), atol=1e-6)
    assert d._level == pytest.approx(0.5)


# A run -------------------------------------------------------------------------------


def test_a_printed_design_does_not_show_its_layers():
    """The layers come after the projection. Undone in full they would be steps on the surface."""
    problem = beam()
    rho = project(np.random.default_rng(0).random(SHAPE), 16.0, np)[0]
    plain = topo.draw(problem, rho, info={"projection_beta": 16.0})
    problem.self_supporting("+z")
    printed = topo.draw(problem, rho, info={"projection_beta": 16.0})
    np.testing.assert_allclose(plain._density, np.moveaxis(unproject(rho, 16.0), 0, 1))
    np.testing.assert_allclose(printed._density, np.moveaxis(unproject(rho, 4.0), 0, 1))
    assert plain._level == printed._level == pytest.approx(0.5)


def test_replay_starts_with_the_passage_empty(solved):
    drawing = solved.draw()
    first = drawing._run.shape(0, 0.0)
    mesh = trimesh.Trimesh(first.vertices, first.faces)
    mesh.merge_vertices(merge_norm=True)
    free = (~solved.problem.obstacle_mask).sum()
    assert mesh.volume == pytest.approx(free, rel=0.02)
    v = first.vertices
    deep = (v[:, 0] > 5.3) & (v[:, 0] < 6.7) & (v[:, 2] > 2.3) & (v[:, 2] < 3.7)
    assert not deep.any()


def test_replay_keeps_a_narrow_passage_open_on_a_large_grid():
    first = np.full((65, 4, 6), 0.4)
    first[5, :, 2] = 0
    s = surface.Run([first, first], [0, 1]).shape(0, 0.0)
    # A hole of one cell is drawn rounded, with half of its volume.
    assert trimesh.Trimesh(s.vertices, s.faces).volume == pytest.approx(65 * 4 * 6 - 2, abs=0.5)


def test_replay_starts_with_the_space_itself():
    first = np.zeros((70, 8, 12))
    first[:, 1:-1, 2:-2] = 0.4  # it leaves a margin in the box
    run = surface.Run([first, first], [0, 1])
    for exact in (False, True):
        s = run.shape(0, 0.0, exact=exact)
        np.testing.assert_allclose([s.vertices.min(0), s.vertices.max(0)], [[0, 1, 2], [70, 7, 10]], atol=0.01)
        assert trimesh.Trimesh(s.vertices, s.faces).volume == pytest.approx(70 * 6 * 8, rel=0.02)


def test_replay_runs_from_the_first_update_to_the_last(solved):
    run = solved.draw()._run
    moments = run.moments(40)
    assert moments[0] == (0.0, 0.0) and moments[-1] == (12.0, 1.0)
    updates, times = np.array(moments).T
    assert (np.diff(times) > 0).all() and (np.diff(updates[updates < 12]) > 0).all()
    assert (updates == 12).sum() == 8  # a short run rests on its last state
    first, early, *late = [
        trimesh.Trimesh(s.vertices, s.faces).volume for s in (run.shape(u, t) for u, t in moments[::13])
    ]
    assert first > 1.2 * early > 1.2 * max(late)  # material leaves the full space
    assert run.shape(12, 1.0).name == "12"


def test_replay_of_a_large_problem_stays_small():
    """Forty states go into one notebook output."""
    x, y, z = np.indices((64, 64, 32)) / 6
    rho = 0.5 + 0.5 * np.sin(x) * np.cos(y) + 0.5 * np.sin(y) * np.cos(z) + 0.5 * np.sin(z) * np.cos(x)
    run = surface.Run([np.full(rho.shape, 0.4), np.clip(rho, 0, 1)], [0, 1])
    faces = [len(run.shape(u, t).faces) for u, t in run.moments(5)]
    assert 2000 < min(faces) and max(faces) < 40_000
    # Cells that are kept stay in sight, also when a block of the coarse grid holds more than them.
    first, last = np.full((80, 60, 40), 0.4), np.zeros((80, 60, 40))
    kept = np.s_[60:62, 30:32, 20:22]
    last[:32] = first[kept] = last[kept] = 1
    first[61, 31, 21], last[61, 31, 21] = 0.4, 0
    run = surface.Run([first] + [last] * 16, np.arange(17))
    assert min(run.shape(u, t).vertices[:, 0].max() for u, t in run.moments()) > 60


def test_replay_of_another_start_shows_that_start():
    guess = np.full(SHAPE, 0.55)
    guess[:, 4:9] = 0.1
    settings = topo.OptimizationSettings(save_history=True, maxloop=1, rmin=1)
    result = topo.optimize(beam(), settings, initial_guess=guess)
    run = result.draw()._run
    assert not run.even
    s = run.shape(0, 0.0)
    material = (result.info["density_history"][0] > 0.5).sum()
    assert trimesh.Trimesh(s.vertices, s.faces).volume == pytest.approx(material, rel=0.2) and material < 0.6 * 288


def test_replay_keeps_full_cells_and_ends_at_the_last_update():
    guess = np.zeros((4, 65, 6))
    guess[:, :25] = 0.8
    settings = topo.OptimizationSettings(maxloop=1, save_history=True, rmin=1)
    run = topo.optimize(beam(65), settings, initial_guess=guess).draw()._run
    for exact in (False, True):  # the loaded cells at the far end are full from the start
        assert run.shape(0, 0.0, exact=exact).vertices[:, 0].max() == pytest.approx(65)
    run = surface.Run([np.full((4, 4, 4), 0.4)] * 4, [0, 10, 20, 25])
    assert run.moments()[-1] == (25.0, 1.0) and run.shape(*run.moments()[-1]).name == "25"


def test_history_must_belong_to_the_design(solved):
    with pytest.raises(ValueError, match="another design"):
        topo.draw(solved.problem, solved.density * 0.5, info=solved.info)
    with pytest.raises(ValueError, match="different problem"):
        topo.draw(lesson(1), solved)
    with pytest.raises(ValueError, match="own info"):
        topo.draw(solved.problem, solved, info=solved.info)
    with pytest.raises(ValueError, match="Pass the density"):
        topo.draw(solved.problem, info=solved.info)


# Files -------------------------------------------------------------------------------


def test_nothing_that_is_drawn_changes(solved, tmp_path):
    ident, density = solved.problem.fingerprint(), solved.density.copy()
    states = [s.copy() for s in solved.info["density_history"]]
    drawing = solved.draw()
    for name in ("a.png", "a.html", "a.gif"):
        assert drawing.save(tmp_path / name) == tmp_path / name
    assert solved.problem.fingerprint() == ident
    np.testing.assert_array_equal(solved.density, density)
    np.testing.assert_array_equal(solved.info["density_history"], states)
    solved.export_stl(tmp_path / "still_valid.stl")


def test_a_drawing_keeps_what_it_was_given(tmp_path):
    p = lesson(1)
    rho = np.full(SHAPE, 0.9)
    drawing = topo.draw(p, rho)
    rho[:] = 0
    p.nodal_forces[:] = 0
    assert drawing._design.vertices[:, 2].max() == pytest.approx(6)
    assert repr(drawing).startswith("Drawing(1 load + 1 support, 90% of 12 × 4 × 6 cells")


def unpack(html):
    """What a drawing passes to its script."""
    data = re.search(r'show\(document\.getElementById\("[\w-]+"\),"([^"]+)"\)', html).group(1)
    data = gzip.decompress(base64.b64decode(data))
    return json.loads(data[4 : 4 + int.from_bytes(data[:4], "little")])


@pytest.mark.parametrize("density", [0.2, 0.5])
def test_a_design_without_a_surface_shows_its_conditions(density, tmp_path):
    drawing = topo.draw(lesson(1), np.full(SHAPE, density))
    html = drawing._repr_mimebundle_()["text/html"]
    assert f"{100 * density:.0f}% of 12 × 4 × 6 cells" in html and "f" not in unpack(html)["states"][-1]
    drawing.save(tmp_path / "design.png", scale=1)
    topo.draw(lesson(1)).save(tmp_path / "given.png", scale=1)
    design, given = (np.asarray(Image.open(tmp_path / f"{name}.png")) for name in ("design", "given"))
    np.testing.assert_array_equal(design, given)


def test_png(solved, tmp_path):
    with Image.open(solved.draw().save(tmp_path / "design.png")) as image:
        grey = np.asarray(image.convert("L")).astype(float)
        assert image.size == (1676, 880)
    assert (grey[:20] == 255).all() and (grey[-20:] == 255).all()  # paper all around
    shaded = (grey > 60) & (grey < 250)
    assert 0.08 < shaded.mean() < 0.35
    with Image.open(topo.draw(solved.problem).save(tmp_path / "given.png", scale=1)) as image:
        lines = np.asarray(image.convert("L")).astype(float)
        assert image.size == (838, 440)
    assert 0.005 < (lines < 128).mean() < 0.03  # lines alone, no shade


def test_picture_of_the_conditions_tells_near_from_far(tmp_path):
    """Three supports of the Vault stand at corners in sight and one behind the space."""
    problem, _ = topo.benchmark("vault")
    path = topo.draw(problem).save(tmp_path / "vault.png", scale=2)
    grey = np.asarray(Image.open(path).convert("L")).astype(int)
    assert (np.abs(grey - 115) < 6).sum() > 300  # marks behind the space
    assert (np.abs(grey - 163) < 6).sum() > 1000  # its edges
    assert (grey < 20).sum() > 4000


@pytest.mark.parametrize("size, view", [((8, 8, 24), (-55, 28)), ((12, 4, 8), (0, 0)), ((4, 30, 4), (90, 0))])
def test_held_translations_are_named_on_the_page(size, view, monkeypatch):
    p, seen = topo.Problem(topo.Box(*size), volume_fraction=0.4), {}
    p.fix(p.domain.faces("zmin"), "yz")
    p.fixed_dofs[1:3, 1:3, 1:3, 0] = True  # and a block held in x
    monkeypatch.setattr(Picture, "_letter", lambda self, name, at: seen.update({name: at / self.fine}))
    Picture(read(p), view, fine=2)
    assert set(seen) >= {"y", "z"} - {"xyz"[int(np.abs(surface.camera(*view)[2]).argmax())]}
    assert all((at > 6).all() and (at < [832, 434]).all() for at in seen.values())


def test_the_level_of_the_command_line_is_kept():
    for level, density in ((0.99999, 0.99995), (0.5, 0.4), (0.00001, 0.000005)):
        assert not len(Drawing(beam(), np.full(SHAPE, density), level=level)._design.faces)
    assert len(Drawing(beam(), np.full(SHAPE, 0.00005), level=0.00001)._design.faces)
    assert len(surface.shape(np.ones((3, 2, 2)), (-55, 28), level=0.0).faces)


def test_a_short_fold_is_drawn_only_at_an_outline():
    picture = Picture(read(beam()), (-55, 28), fine=2)
    depth, edge = np.full((200, 300), -np.inf), np.zeros((200, 300), bool)
    depth[20:180, 20:280] = 0
    edge[20, 20:280] = True  # the outline of the body
    edge[60, 40:55] = True  # a dash
    edge[100, 40:140] = True  # a long fold
    edge[21:50, 200] = True  # a short one that begins at the outline
    edge[20:26, 240] = True  # and a speck there
    kept = picture._long(edge.copy(), depth, depth == 0)
    assert kept[20, 20:280].all() and kept[100, 40:140].all() and kept[22:50, 200].all()
    assert not kept[60].any() and not kept[22:26, 240].any()


def test_a_head_without_its_arrow_is_no_mark():
    problem = topo.Problem(topo.Box(20, 20, 20), volume_fraction=0.5)
    problem.fixed_dofs[:, 0] = True
    problem.nodal_forces[6:15, 6:15, 20, 2] = 1.0  # out of the top, in sight
    conditions, body = read(problem), surface.shape(np.ones((20, 20, 20)), (-55, 28))
    (load,) = conditions.loads
    heads = []

    class Counted(Picture):
        def polygon(self, corners, depth, colour, lift):
            heads.append(colour)

    Counted(conditions, (-55, 28), fine=2, shape=body)
    assert heads.count("pen") == len(load.points)
    heads.clear()
    load.points[: len(load.points) // 2, 2] = 15.5  # these end just above the top
    Counted(conditions, (-55, 28), fine=2, shape=body)
    assert heads.count("pen") == len(load.points) - len(load.points) // 2


def test_dark_png(tmp_path):
    with Image.open(topo.draw(lesson(1), theme="dark").save(tmp_path / "dark.png", scale=1)) as image:
        assert image.mode == "RGB" and image.getpixel((2, 2)) == (13, 17, 23)
        assert max(image.convert("L").tobytes()) == 255


def test_gif_shows_every_saved_state(solved, tmp_path):
    path = solved.draw().save(tmp_path / "run.gif", fps=10)
    with Image.open(path) as gif:
        assert gif.n_frames == len(solved.info["iteration_history"]) == 13
        assert gif.info["duration"] == 100
        frames = []
        for i in range(13):
            gif.seek(i)
            frames.append(np.asarray(gif.convert("L")).astype(float)[:440])  # above the caption
    assert all((np.abs(a - b) > 60).sum() > 100 for a, b in zip(frames, frames[1:]))  # every one is new
    first, last = (((grey > 100) & (grey < 230)).mean() for grey in (frames[0], frames[-1]))
    assert last > 0.08 > 0.04 > first  # lines while it runs, shade at the end
    with Image.open(solved.draw().save(tmp_path / "short.gif", frames=4)) as gif:
        assert gif.n_frames == 4


def test_gif_of_a_run_with_one_state(tmp_path):
    """All material is prescribed, so there is nothing to update."""
    p = topo.Problem.from_cells(topo.Box(4, 2, 1), volume_fraction=0.25)
    drawing = topo.optimize(p, topo.OptimizationSettings(save_history=True)).draw()
    with Image.open(drawing.save(tmp_path / "run.gif")) as gif:
        assert gif.n_frames == 1
    assert len(unpack(drawing._repr_mimebundle_()["text/html"])["states"]) == 1  # no replay


def test_html_needs_nothing_else(solved, tmp_path):
    text = solved.draw().save(tmp_path / "design.html").read_text(encoding="utf-8")
    script = text[text.index("<script>") :]
    assert not re.search(r"(?:https?:)?//[\w-]+\.\w", re.sub(r"base64,[\w+/=]+", "", text))
    assert not re.search(r"\b(?:src|href)=(?!\"data:)", text) and "import(" not in script and "fetch(" not in script
    assert len(text) < 2_000_000
    # Without scripts the still picture and the caption remain.
    page = text[: text.index("<script>")]
    image = re.search(r'src="data:image/png;base64,([^"]+)"', page).group(1)
    assert base64.b64decode(image).startswith(b"\x89PNG")
    assert "1 load + 1 support + 1 passage" in page and "40% of 272 free cells, stopped after 12 updates" in page


def test_notebook_gets_html_and_a_picture(solved):
    bundle = solved.draw()._repr_mimebundle_()
    assert set(bundle) == {"text/html", "image/png"}
    assert "<html" not in bundle["text/html"]
    states = unpack(bundle["text/html"])["states"]
    assert len(states) == 41 and states[0]["name"] == "0" and all("f" in state for state in states)
    assert len(unpack(topo.draw(solved.problem, solved.density)._fragment())["states"]) == 1
    json.dumps(bundle)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
def test_viewer_syntax():
    script = ROOT / "pytopo3d/drawing/view.js"
    subprocess.run(["node", "--check", str(script)], check=True)
    # Notebooks get it without comments and indents.
    from pytopo3d.drawing.page import _script

    subprocess.run(["node", "--check", "-"], input=_script(), text=True, check=True)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda p: topo.draw(p, theme="blue"), "theme"),
        (lambda p: topo.draw(p, view=(0, 95)), "elevation"),
        (lambda p: topo.draw(p, view=(0, np.nan)), "elevation"),
        (lambda p: topo.draw(p, np.ones((2, 2, 2))), "density"),
        (lambda p: topo.draw(p).save("design.svg"), ".png, .html or .gif"),
        (lambda p: topo.draw(p).save("design.png", scale=1.5), "scale"),
        (lambda p: topo.draw(p, np.ones(SHAPE)).save("run.gif"), "save_history"),
    ],
)
def test_invalid_requests(call, message, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=re.escape(message)):
        call(lesson(1))
    assert not list(tmp_path.iterdir())


def test_only_problems_can_be_drawn():
    with pytest.raises(TypeError, match="from_cells"):
        topo.draw(np.ones(SHAPE))


@pytest.mark.parametrize("view", [(0, 90), (0, -90), (90, 0), (-55, 28)])
def test_any_view(view, tmp_path):
    with Image.open(topo.draw(lesson(4), view=view).save(tmp_path / "view.png", scale=1)) as image:
        assert np.asarray(image).min() == 0


def test_arrows_stay_on_the_page():
    """Those that point at the viewer are drawn longer."""
    p = beam(12, 12, 9)
    p.nodal_forces[:] = 0
    p.nodal_forces[6, 12, 9] = [1, 0, 0.21]
    given = read(p)
    for view in ((0, 0), (-55, 28), (0, 89)):
        picture = Picture(given, view, fine=1)
        x, y, _ = picture.at(np.concatenate(picture.stage.tips(given.loads[0]))).T
        assert 15 < y.min() and y.max() < 425 and 33 < x.min() and x.max() < 805


def turned(side="zmax", moment=(0, 0, 1), size=(12, 12, 9), **options):
    p = topo.Problem(topo.Box(*size), volume_fraction=0.4)
    p.torque(p.domain.faces(side, **options), moment)
    return p


def head_of(picture, turn):
    """The shade of a picture in the middle of the head of a curved arrow."""
    p = picture.at(picture.stage.arc(turn)[0])[:, :2]
    size = 11 * turn.size * picture.fine
    foot = p[np.abs(np.linalg.norm(p - p[-1], axis=1) - size).argmin()]
    x, y = (p[-1] + 0.6 * size * outline.unit(foot - p[-1])).astype(int)
    return picture.image[y, x, 0]


def test_a_turned_face_holds_nothing_but_its_curved_arrow():
    """Thick lines used to cross in it like a pinwheel."""
    given = read(turned(size=(10, 10, 30)))
    picture = Picture(given, (-55, 28), fine=2)
    y, x = np.indices(picture.depth.shape)
    pixels = np.stack([x.ravel(), y.ravel()], 1) + 0.5
    corners = np.array([[0.4, 0.4, 30], [9.6, 0.4, 30], [9.6, 9.6, 30], [0.4, 9.6, 30]])
    (turn,) = given.turns
    arc = picture.at(picture.stage.arc(turn)[0])[:, :2]
    free = points_in_poly(pixels, picture.at(corners)[:, :2]) & (cKDTree(arc).query(pixels)[0] > 9 * picture.fine)
    assert free.sum() > 5000 and picture.image[..., 0].ravel()[free].min() > 0.6  # no more than edges behind it
    assert head_of(picture, turn) == 0


@pytest.mark.parametrize("view", [(0, 0), (90, 0), (0, 90), (0, -90), (-55, 28), (35, 0), (10, -3)])
def test_a_curved_arrow_never_looks_straight(view):
    for side, moment in (("zmax", (0, 0, 1)), ("xmax", (0, 1, 0)), ("ymin", (1, 0, 1)), ("zmax", (0, 1, 1))):
        given = read(turned(side, moment))
        picture = Picture(given, view, fine=1)
        x, y, _ = picture.at(picture.stage.arc(given.turns[0])[0]).T
        assert 15 < y.min() and y.max() < 425 and 33 < x.min() and x.max() < 805
        length, width = np.linalg.svd(np.stack([x - x.mean(), y - y.mean()]), compute_uv=False)
        assert width > 0.1 * length and head_of(picture, given.turns[0]) in (0, np.float32(0.45))


def test_the_head_of_a_curved_arrow_is_on_top():
    p = turned("zmax", (0, 0, 1), size=(24, 24, 10))
    y, x, _ = np.indices(p.domain.shape) + 0.5
    ways = [(0, 0, -1), (1, 0, 0), (0, 0, 1), (0, 1, 0)]
    for i, j in np.ndindex(4, 4):  # a crowd of arrows
        where = (np.abs(x - 6 * i - 3) < 3) & (np.abs(y - 6 * j - 3) < 3)
        p.force(p.domain.faces("zmax", where=where), total=ways[(i + 2 * j) % 4])
    given = read(p)
    assert len(given.loads) > 12
    body = surface.shape(np.ones((24, 24, 10)), (-55, 28), lit=False)
    for shape in (None, body):
        for view in ((-55, 28), (20, 60), (160, 15)):
            assert head_of(Picture(given, view, fine=2, shape=shape), given.turns[0]) == 0


def test_a_design_leaves_the_torque_behind_it_grey():
    given = read(turned("zmin"))
    body = surface.shape(np.ones((12, 12, 9)), (-55, 28), lit=False)
    picture = Picture(given, (-55, 28), fine=2, shape=body)
    assert head_of(picture, given.turns[0]) == np.float32(0.45)
    assert head_of(Picture(given, (-55, -28), fine=2, shape=body), given.turns[0]) == 0  # and not from below


def test_nothing_hides_a_curved_arrow_at_eye_level():
    for side in ("zmin", "zmax"):
        given = read(turned(side))
        assert [head_of(Picture(given, (a, 0), fine=2), given.turns[0]) for a in (-55, 0, 90)] == [0, 0, 0]
        above, below = (head_of(Picture(given, (-55, e), fine=2), given.turns[0]) for e in (5, -5))
        assert [above, below] == [np.float32(0.45), 0] if side == "zmin" else [0, np.float32(0.45)]


def test_the_page_knows_the_torques():
    data = unpack(topo.draw(turned())._fragment())
    (turn,) = data["turns"]
    assert turn["axis"] == [0, 0, 1] and turn["centre"] == [6, 6, 9] and len(turn["outlines"]) == 1
    assert turn["normal"] is turn["start"] is turn["ends"] is None and not data["loads"]
    (arch,) = unpack(topo.draw(turned("xmax", (0, 1, 0)))._fragment())["turns"]
    assert arch["normal"] == [1, 0, 0]
    assert not unpack(topo.draw(lesson(1))._fragment())["turns"]


def test_level_of_the_command_line():
    assert Drawing(beam(), np.ones(SHAPE), level=0.999)._level == pytest.approx(0.999)


def test_design_space(tmp_path):
    inside = np.ones((5, 17, 9), bool)
    inside[:, 5:9, 3:6] = False
    save_space(inside, tmp_path / "space.png")
    with Image.open(tmp_path / "space.png") as image:
        assert image.size == (1676, 880)


# Command line ------------------------------------------------------------------------


def run(folder, *args):
    command = [sys.executable, str(ROOT / "main.py"), "--experiment-name", "drawn", *args]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=120)


def test_command_line_pictures(tmp_path):
    (tmp_path / "duct.json").write_text(
        json.dumps({"obstacles": [{"type": "cube", "center": [0.5, 0.5, 0.5], "size": [0.2, 1, 0.3]}]})
    )
    size = "--nelx 12 --nely 4 --nelz 6 --rmin 1.5 --volfrac 0.4 --maxloop 6".split()
    done = run(tmp_path, *size, "--obstacle-config", "duct.json", "--create-animation", "--animation-frequency", "2")
    assert done.returncode == 0, done.stderr[-1500:]
    folder = tmp_path / "results/drawn/visualizations"
    names = {
        "boundary_conditions_and_obstacles.png",
        "optimized_design_with_boundary_conditions.png",
        "optimized_design.html",
        "optimization_animation.gif",
    }
    assert {path.name for path in folder.iterdir()} == names
    page = (folder / "optimized_design.html").read_text(encoding="utf-8")
    assert "1 load + 1 support + 1 passage" in page and "stopped after 6 updates" in page


def test_command_line_animates_a_run_without_updates(tmp_path):
    done = run(tmp_path, *"--nelx 4 --nely 2 --nelz 1 --rmin 1.5 --volfrac 0.25 --create-animation".split())
    assert done.returncode == 0, done.stderr[-1500:]
    assert (tmp_path / "results/drawn/visualizations/optimization_animation.gif").exists()


def test_command_line_draws_the_space_of_an_stl(tmp_path):
    stl = str(ROOT / "examples/beam.stl")
    done = run(tmp_path, "--design-space-stl", stl, "--rmin", "1.5", "--volfrac", "0.4", "--maxloop", "2")
    assert done.returncode == 0, done.stderr[-1500:]
    assert (tmp_path / "results/drawn/visualizations/design_space_mask.png").stat().st_size > 5000


def test_a_failed_picture_does_not_stop_a_run(tmp_path, monkeypatch, caplog):
    import logging

    from pytopo3d.runners import experiment
    from pytopo3d.utils.results_manager import ResultsManager

    def fail(*args, **kwargs):
        raise RuntimeError("no paper")

    monkeypatch.setattr(experiment, "Drawing", fail)
    results = ResultsManager(str(tmp_path), "drawn")
    with caplog.at_level(logging.ERROR):
        made = experiment.visualize_initial_setup(lesson(1), results, logging.getLogger("test"))
    assert made is None and "no paper" in caplog.text
    from pytopo3d.preprocessing import geometry

    monkeypatch.setattr(geometry, "save_space", fail)
    options = dict(pitch=1.0, results_mgr=results, logger=logging.getLogger("test"))
    space, *_ = geometry.load_geometry_data(1, 1, 1, str(ROOT / "examples/beam.stl"), **options)
    assert space.any()


def test_draw_is_public_and_the_deprecated_renderer_is_retired():
    assert callable(topo.draw)
    with pytest.raises(ModuleNotFoundError, match="pytopo3d.visualization"):
        importlib.import_module("pytopo3d.visualization.display")
