"""The marks that topo.draw reads from a problem."""

import json

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_opening, label

import pytopo3d as topo
from pytopo3d.drawing import surface
from pytopo3d.drawing.conditions import read
from pytopo3d.drawing.outline import unit
from pytopo3d.drawing.picture import Picture, Stage
from pytopo3d.geometry import Surface
from pytopo3d.utils.assembly import incident_nodes
from tests.test_drawing import beam, head_of, lesson


COUNTS = {
    "cantilever": (1, 1, 0),
    "mbb": (1, 3, 0),
    "vault": (16, 4, 0),
    "rotor": (8, 1, 1),
    "arch": (7, 4, 0),
    "spire": (4, 4, 1),
    "clearance": (1, 1, 1),
    "portal": (5, 2, 0),
    "canopy": (8, 1, 0),
    "fork": (2, 1, 0),
    "dome": (18, 4, 1),
    "pedestal": (1, 4, 0),
}


def test_every_packaged_problem_is_counted():
    assert set(COUNTS) == set(topo.benchmarks())


@pytest.mark.parametrize("name", topo.benchmarks())
def test_packaged_problem(name):
    problem, _ = topo.benchmark(name)
    before = problem.fingerprint()
    c = read(problem)
    assert c.counts == COUNTS[name]
    assert problem.fingerprint() == before
    # Every arrow stands on a loaded node, or between loaded nodes, and points where the force does.
    nodes = np.argwhere(np.where(problem.fixed_dofs, 0, problem.nodal_forces).any(-1))[:, [1, 0, 2]]
    for load in c.loads:
        gap = np.linalg.norm(load.points[:, None] - nodes[None], axis=2).min(1)
        assert gap.max() < 0.06 * max(c.size)
        np.testing.assert_allclose(np.linalg.norm(load.directions, axis=1), 1)
    total = problem.resultant(free_only=True)[0]
    if name not in ("rotor", "spire"):  # their forces turn the part and cancel out
        drawn = np.sum([load.directions.mean(0) for load in c.loads], axis=0)
        assert drawn @ total > 0.95 * np.linalg.norm(drawn) * np.linalg.norm(total)


@pytest.mark.parametrize("number", [1, 3, 4])
def test_lessons(number):
    c = read(lesson(number))
    (load,) = c.loads
    np.testing.assert_allclose(load.points, [[12, y, 0] for y in range(5)])
    np.testing.assert_allclose(load.directions, [[0, 0, -1]] * 5)
    assert not load.push and load.line is not None
    if number == 3:
        assert [b.box for b in c.blocks] == [np.s_[0:1, 0:4, 0:1], np.s_[0:1, 0:4, 5:6]]
        assert c.caption == "1 load + 2 supports" and not c.supports
    else:
        (support,) = c.supports
        assert not support.points[:, 0].any() and support.axes == "xyz"
        np.testing.assert_array_equal(support.ways, [[-1, 0, 0]])
    if number == 4:
        assert [p.box for p in c.passages] == [np.s_[5:7, 0:4, 2:4]]
        assert c.boxed and c.caption == "1 load + 1 support + 1 passage"


def box():
    return topo.Box(24, 12, 16)


def test_pressure_on_five_sides():
    p = topo.Problem(box(), volume_fraction=0.3)
    p.fix(p.domain.faces("zmin"))
    for side in ("xmin", "xmax", "ymin", "ymax", "zmax"):
        p.pressure(p.domain.faces(side), 0.1)
    loads = read(p).loads
    main = {tuple(np.round(load.directions.mean(0)).astype(int)) for load in loads}
    assert main == {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)}
    for load in loads:
        assert load.push and len(load.outlines) == 1
        # Arrows keep clear of the edges that two faces share.
        across = [i for i in range(3) if abs(load.directions[0][i]) < 0.5]
        for i in across:
            assert 0.9 < load.points[:, i].min() and load.points[:, i].max() < box().dimensions[i] - 0.9


def test_force_across_a_face_and_along_it():
    p = topo.Problem(box(), volume_fraction=0.3)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("zmax"), total=(0, 0, -10))
    (load,) = read(p).loads
    assert load.push and len(load.points) == 12 and (load.points[:, 2] == 16).all()
    p.nodal_forces[:] = 0
    p.force(p.domain.faces("zmax"), total=(10, 0, 0))
    (load,) = read(p).loads
    assert not load.push and (load.points[:, 2] == 16).all()
    np.testing.assert_allclose(load.directions, [[1, 0, 0]] * len(load.points), atol=1e-12)
    p.nodal_forces[:] = 0
    p.force(p.domain.faces("xmax"), total=(5, 0, -5))
    (load,) = read(p).loads
    assert not load.push and (load.points[:, 0] == 24).all()
    np.testing.assert_allclose(load.directions, [[0.5**0.5, 0, -(0.5**0.5)]] * len(load.points))


def test_partial_holds_and_points():
    p = topo.Problem(box(), volume_fraction=0.3)
    p.fix(p.domain.faces("xmin"), axes="xz")
    p.fix(p.domain.faces("ymin"), axes="y")
    held = {s.axes: s for s in read(p).supports}
    assert set(held) == {"xz", "y"} and all(s.rolls(s.ways[0]) for s in held.values())
    np.testing.assert_array_equal(held["y"].ways, [[0, -1, 0]])
    p = topo.Problem(box(), volume_fraction=0.3)
    for y, x in ((0, 0), (12, 0), (6, 24)):
        p.fixed_dofs[y, x, 0] = True
    p.nodal_forces[6, 12, 16, 2] = -1
    c = read(p)
    assert c.counts[:2] == (1, 3) and not any(s.loop or s.rolls(s.ways[0]) for s in c.supports)
    assert all((s.ways[0] == [0, 0, -1]).all() for s in c.supports)
    np.testing.assert_allclose(c.loads[0].points, [[12, 6, 16]])


def bore(radius):
    x, _, z = np.indices((24, 12, 16)) + 0.5
    return (np.hypot(x - 12, z - 8) < radius).transpose(1, 0, 2)


def test_arrows_along_a_low_face_stay_clear_of_each_other():
    p = topo.Problem(topo.Box(20, 12, 4), volume_fraction=0.3)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    (load,) = read(p).loads
    rows = np.unique(load.points[:, 2])
    length = 0.115 * 20 * load.size  # as the pictures draw it
    assert len(rows) == 2 and np.diff(rows)[0] > 1.1 * length


def test_wall_of_a_small_hole_is_a_thin_ring():
    """Two held bolt holes on a coarse grid, one with a kept ring of the same cells around it."""
    y, x, _ = np.indices((16, 20, 4)) + 0.5
    away = [np.hypot(x - 5, y - 4), np.hypot(x - 5, y - 12)]
    p = topo.Problem(topo.Grid((away[0] > 2) & (away[1] > 2)), volume_fraction=0.4)
    node = np.indices((17, 21, 5))
    for b in (4, 12):
        p.fixed_dofs[np.hypot(node[1] - 5, node[0] - b) < 2.3] = True
    p.preserve((away[1] > 2) & (away[1] < 3))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), preserve=False)
    c = read(p)
    assert c.counts[:2] == (1, 2) and len(c.blocks) == 2 and len(c.passages) == 2 and not c.reserved
    for ring in c.blocks:
        out = np.hypot(*(ring.vertices[:, :2] - ring.middle[:2]).T)
        assert 1.8 < out.min() < 2.3 and 2.7 < out.max() < 3.6


def test_the_mark_of_a_held_hole_stays_near_it():
    """On a fine grid it grows to be seen, but not to many times the hole."""
    x, y, z = np.indices((66, 40, 40)) + 0.5
    hole = (np.hypot(y - 20, z - 20) < 2.5) & (x < 6)
    problem = topo.Problem(topo.Grid(np.moveaxis(~hole, 0, 1)), volume_fraction=0.5)
    wall = incident_nodes(np.moveaxis(hole, 0, 1)) & incident_nodes(np.moveaxis(~hole & (x < 6), 0, 1))
    wall[:, 6:] = False
    problem.fixed_dofs[wall] = True
    (block,) = read(problem).blocks
    assert max(block.cells.shape[1:]) <= 9  # the hole itself takes 5


def test_free_bore_kept_ring_and_held_wall():
    p = topo.Problem(box(), volume_fraction=0.5)
    p.exclude(bore(3))
    p.preserve(bore(5) & ~bore(3))
    p.fix(p.domain.faces("zmin"))
    c = read(p)
    assert len(c.passages) == len(c.reserved) == 1 and c.boxed
    circle = c.passages[0].curves[0]
    away = np.linalg.norm(circle[:, [0, 2]] - [12, 8], axis=1)
    np.testing.assert_allclose(away, away.mean(), rtol=1e-9)  # drawn as a true circle
    p = topo.Problem(topo.Grid(~bore(3)), volume_fraction=0.5)
    node = np.indices((13, 25, 17))
    p.fixed_dofs[(np.hypot(node[1] - 12, node[2] - 8) < 4.3)] = True
    c = read(p)
    assert len(c.blocks) == 1 and not c.supports and c.counts[:2] == (0, 1)


def test_pin_in_a_bore_shows_as_one_row():
    c = read(topo.benchmark("pedestal")[0])
    (load,) = c.loads
    assert load.push and np.ptp(load.points[:, 0]) == 0 and np.ptp(load.points[:, 1]) > 10
    np.testing.assert_allclose(load.directions, [[0, 0, -1]] * len(load.points), atol=1e-12)


def test_what_the_empty_space_hides():
    """Without a design, marks behind the space are grey. Seen from the usual side."""
    eye = surface.camera(-55, 28)[2]
    c = read(topo.benchmark("canopy")[0])
    assert c.open(np.concatenate([load.points for load in c.loads]), eye).all()  # on top
    assert not c.open(c.supports[0].points, eye).any()  # below the middle
    c = read(topo.benchmark("pedestal")[0])
    seen = c.open(c.loads[0].points, eye)
    assert seen[0] and not seen[-1]  # the bore shows its near end only
    c = read(topo.benchmark("vault")[0])
    corners = np.array([[0, 0, 0], [64, 0, 0], [64, 64, 0], [0, 64, 0]]) - np.array([0, 0, 0.5])
    np.testing.assert_array_equal(c.open(corners + (corners - [32, 32, 0]) / 32, eye), [True, True, True, False])


def test_arrows_on_a_stepped_slope_are_in_sight():
    """Their ends lie between the steps of the cells, and the viewer looks along the slope."""
    y, x, z = np.indices((24, 40, 30))
    p = topo.Problem(topo.Grid(z < 6 + x / 2), volume_fraction=0.3)
    b, a, c = np.indices((25, 41, 31))
    p.nodal_forces[np.abs(c - 6 - a / 2) < 0.6] = [0.447, 0, -0.894]
    given = read(p)
    (load,) = given.loads
    picture = Picture(given, (-55, 28), fine=2)
    tails, heads = picture.stage.tips(load)
    assert load.push and given.open((tails + heads) / 2, picture.stage.axes[2]).all()
    below = np.array([[20, 12, -0.5], [10, 12, -0.5]])
    assert not given.open(below, picture.stage.axes[2]).any()


def test_a_block_inside_the_space_is_grey_but_for_its_top():
    c = read(topo.benchmark("rotor")[0])
    picture = Picture(c, (-55, 28), fine=2)
    (hub,) = c.blocks
    middle, wide = hub.middle, 0.5 * np.ptp(hub.vertices[:, 0])
    top, low = hub.vertices[:, 2].max(), hub.vertices[:, 2].min()
    eye = unit(picture.stage.axes[2] * [1, 1, 0])

    def darkest(points):
        x, y = np.round(picture.at(points)[:, :2]).astype(int).T
        return min(picture.image[j - 6 : j + 7, i - 6 : i + 7].min() for i, j in zip(x, y))

    assert darkest([[*(middle + eye * 0.75 * wide)[:2], top]]) == 0
    wall = [[*(middle + eye * wide)[:2], z] for z in np.linspace(low, top, 5)[1:4]]
    assert darkest(wall) == pytest.approx(0.45)


def test_ground_line_leaves_the_loaded_edge():
    c = read(topo.benchmark("mbb")[0])
    wall = next(s for s in c.supports if s.axes == "x")
    ends = np.stack([wall.points, np.roll(wall.points, -1, 0)], 1)
    top = (ends[:, :, 2] == 4).all(1)
    np.testing.assert_array_equal(wall.busy, top)


def alike(a, b):
    return a.push == b.push and a.points.shape == b.points.shape and np.allclose(a.points, b.points)


def test_moving_one_condition_moves_one_symbol():
    p, _ = topo.benchmark("vault")
    before = read(p)
    forces = p.nodal_forces.copy()
    pad = np.s_[:12, :12]  # the load at one corner
    p.nodal_forces[pad] = 0
    p.nodal_forces[2:14, 3:15] += forces[pad]
    after = read(p)
    same = [any(alike(a, b) for b in after.loads) for a in before.loads]
    assert same.count(False) == 1
    moved = next(b for b in after.loads if not any(alike(a, b) for a in before.loads))
    np.testing.assert_allclose(moved.points - before.loads[same.index(False)].points, [[3, 2, 0]])
    assert all(np.allclose(a.points, b.points) for a, b in zip(before.supports, after.supports))


def test_unfinished_problem_can_be_drawn():
    p = topo.Problem(box(), volume_fraction=0.3)
    assert read(p).caption == "0 loads + 0 supports"
    p.fix(p.domain.faces("xmin"))
    assert repr(topo.draw(p)) == "Drawing(0 loads + 1 support, up to 30% of 24 × 12 × 16 cells)"
    p.nodal_forces[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        topo.draw(p)


# Conditions that no packaged problem has -----------------------------------------------


def grid(*size):
    """A problem without conditions, and the x, y, z of its nodes in the order of its arrays."""
    p = topo.Problem(topo.Box(*size), volume_fraction=0.3)
    y, x, z = np.indices(np.array(p.fixed_dofs.shape[:3]))
    return p, x, y, z


def unusual(name):
    """Problems for the marks that the packaged ones do not need."""
    p, x, y, z = grid(24, 16, 10)
    rim = (x == 0) | (x == 24) | (y == 0) | (y == 16)
    if name == "loaded rim":
        p.fix(p.domain.faces("zmin"))
        p.nodal_forces[rim & (z == 10), 2] = -1
        return p
    if name == "held bore":
        cy, cx, _ = np.indices((16, 24, 10)) + 0.5
        p = topo.Problem(topo.Grid(np.hypot(cx - 12, cy - 8) > 4), volume_fraction=0.3)
        p.fixed_dofs[np.hypot(x - 12, y - 8) < 4.6, :2] = True
        p.fix(p.domain.faces("zmin"), axes="z")
    elif name == "held slope":
        _, cx, cz = np.indices((16, 24, 10)) + 0.5
        p = topo.Problem(topo.Grid(cz < 9 - 0.3 * cx), volume_fraction=0.3)
        p.fixed_dofs[np.abs(z - 9 + 0.3 * x) < 0.7] = True
    elif name == "held rim":
        p.fixed_dofs[rim & (z == 0)] = True
    elif name == "held ring":
        p.fixed_dofs[(np.abs(np.hypot(x - 12, y - 8) - 6) < 0.5) & (z == 0)] = True
    elif name == "held twice":
        p.fixed_dofs[x == 24, 0] = True
        p.fixed_dofs[(x == 24) & (y >= 2), 2] = True
    p.force(p.domain.faces("xmin"), total=(0, 0, -1))
    return p


def extent(points):
    return np.array([np.min(points, axis=0), np.max(points, axis=0)]).tolist()


def test_every_held_side_shows():
    """Sides that meet are one group of nodes, but no side may be missing or hide the space."""
    p, *_ = grid(24, 16, 10)
    p.fix(p.domain.faces("xmin"))
    p.fix(p.domain.faces("zmin"))
    c = read(p)
    assert c.counts[:2] == (0, 1) and not c.blocks
    assert sorted(extent(s.points) for s in c.supports) == [[[0, 0, 0], [0, 16, 10]], [[0, 0, 0], [24, 16, 0]]]
    p, *_ = grid(24, 16, 10)
    for side in ("xmin", "xmax", "ymin", "ymax"):
        p.fix(p.domain.faces(side))
    c = read(p)
    assert len(c.supports) == 4 and all(s.loop for s in c.supports) and not c.blocks


def test_each_part_of_a_face_tells_what_it_holds():
    c = read(unusual("held twice"))
    held = {s.axes: extent(s.points) for s in c.supports}
    assert held == {"xz": [[24, 2, 0], [24, 16, 10]], "x": [[24, 0, 0], [24, 2, 10]]}
    assert c.counts[:2] == (1, 2)


def test_held_lines_stay_on_their_nodes():
    c = read(unusual("held rim"))
    assert c.counts[:2] == (1, 1) and not any(s.loop for s in c.supports)
    corners = [[0, 0, 0], [0, 16, 0], [24, 0, 0], [24, 16, 0]]
    ends = sorted(sorted(s.points.tolist()) for s in c.supports)
    assert ends == [[corners[i], corners[j]] for i, j in ((0, 1), (0, 2), (1, 3), (2, 3))]
    assert all((s.ways[0] == [0, 0, -1]).all() for s in c.supports)
    (ring,) = read(unusual("held ring")).supports  # one curve, without sharp bends
    away = np.hypot(ring.points[:, 0] - 12, ring.points[:, 1] - 8)
    assert len(ring.points) > 8 and abs(away - 6).max() < 0.6
    p, x, y, z = grid(24, 16, 10)
    p.fixed_dofs[(x == 0) | ((y == 8) & (z == 0))] = True
    face, line = sorted(read(p).supports, key=lambda s: not s.loop)
    assert extent(face.points) == [[0, 0, 0], [0, 16, 10]] and extent(line.points) == [[0, 8, 0], [24, 8, 0]]


def test_round_and_sloped_walls_are_blocks():
    c = read(unusual("held bore"))
    (ring,), (floor,) = c.blocks, c.supports
    assert ring.axes == "xy" and floor.axes == "z" and c.counts[:2] == (1, 2)
    # Two layers of nodes around a larger hole, with whole cells between them
    y, x, z = np.indices((30, 40, 24)) + 0.5
    p = topo.Problem(topo.Grid(np.hypot(x - 20, y - 15) > 6), volume_fraction=0.3)
    b, a, _ = np.indices((31, 41, 25))
    p.fixed_dofs[np.hypot(a - 20, b - 15) < 7.3] = True
    (ring,) = read(p).blocks
    away = np.hypot(*(ring.vertices[:, :2] - [20, 15]).T)
    assert np.ptp(away[away < 7]) < 0.01 and np.ptp(away[away > 7]) < 0.01  # two true circles
    c = read(unusual("held slope"))
    assert len(c.blocks) == 1 and not c.supports
    slope = c.blocks[0].vertices
    assert np.ptp(slope[:, 0]) > 22 and np.ptp(slope[:, 1]) == pytest.approx(16)


def test_a_support_beside_another_keeps_its_mark():
    p = beam(24, 12, 16)
    p.fixed_dofs[2:6, 4:25, 4:8, 0] = True  # a deep region held in x
    p.fixed_dofs[2, 1, 12, 0] = True  # a node next to the clamped face
    c = read(p)
    assert [(b.axes, extent(b.vertices)) for b in c.blocks] == [("x", [[4, 2, 4], [24, 5, 7]])]
    assert [extent(s.points) for s in c.supports if not s.loop] == [[[1, 2, 12], [1, 2, 12]]]
    for length in (8, 2):
        p = beam(length, 4, 6)
        p.fixed_dofs[:, length] = True
        p.fixed_dofs[2, :, 0, 2] = True  # a line from one held face to the other
        assert [extent(s.points) for s in read(p).supports if not s.loop] == [[[0, 2, 0], [length, 2, 0]]]
    p = beam(24, 12, 10)
    p.fixed_dofs[3:7, 4:8, 3:7, 0] = True
    p.fixed_dofs[4, 8, 4, [0, 2]] = True  # a node beside a block tells all that it holds
    assert [(s.axes, extent(s.points)[0]) for s in read(p).supports if not s.loop] == [("xz", [8, 4, 4])]


def test_held_cells_and_planes_inside():
    p, x, y, z = grid(24, 16, 10)
    p.fixed_dofs[..., 1] = True  # a plane problem
    (side,) = read(p).supports
    assert side.axes == "y" and extent(side.points) == [[0, 0, 0], [24, 0, 10]] and not read(p).blocks
    p, x, y, z = grid(24, 16, 10)
    p.fixed_dofs[x >= 12, 0] = True  # half of the space is no plane problem
    (half,) = read(p).blocks
    assert half.axes == "x" and extent(half.vertices) == [[12, 0, 0], [24, 16, 10]]
    p, x, y, z = grid(40, 12, 10)
    p.fixed_dofs[x < 21] = True
    p.fixed_dofs[x > 21, 0] = True  # nor is one with a free layer of nodes
    assert sorted((b.axes, extent(b.vertices)[0][0]) for b in read(p).blocks) == [("x", 22), ("xyz", 0)]
    single = np.zeros((16, 24, 10), bool)
    single[0, 0, 0] = single[-1, 0, 0] = single[8, 12, 0] = True
    p = topo.Problem.from_cells(topo.Box(24, 16, 10), volume_fraction=0.3, support_mask=single)
    assert [extent(s.points)[0][2] for s in read(p).supports] == [0, 0, 0]  # each stands on one face
    # Thousands of nodes on a plane inside the material
    p, x, y, z = grid(128, 128, 4)
    p.fixed_dofs[(x > 0) & (x < 128) & (y > 1) & (y < 128) & (z == 2), 2] = True
    (plane,) = read(p).supports
    assert plane.loop and extent(plane.points) == [[1, 2, 2], [127, 127, 2]]


def test_loads_along_bent_lines():
    c = read(unusual("loaded rim"))
    (load,) = c.loads
    assert load.push and len(load.points) == 12 and c.counts[:2] == (1, 1)
    on_rim = (load.points[:, 0] % 24 == 0) | (load.points[:, 1] % 16 == 0)
    assert on_rim.all() and (load.points[:, 2] == 10).all()
    assert {(0, 0), (24, 0), (0, 16), (24, 16)} < {tuple(q) for q in load.points[:, :2].tolist()}
    np.testing.assert_array_equal(load.line[0], load.line[-1])  # the line closes
    p, x, y, z = grid(24, 16, 10)
    p.nodal_forces[((x == 0) | (y == 16)) & (z == 10), 2] = -1
    (load,) = read(p).loads
    assert extent(load.points) == [[0, 0, 10], [24, 16, 10]]
    assert ((load.points[:, 0] == 0) | (load.points[:, 1] == 16)).all()


def test_a_row_keeps_its_slope():
    p, x, y, z = grid(100, 12, 12)
    along = np.arange(10, 91)
    p.nodal_forces[6, along, 2 + (along - 10) // 10, 1] = -1
    (load,) = read(p).loads
    assert load.points[:, 2].tolist() == [2, 3, 4, 6, 7, 8, 10]
    p, *_ = grid(100, 12, 12)
    p.nodal_forces[6, along, 9 + ((along > 15) & (along < 85)), 1] = -1
    (load,) = read(p).loads
    assert set(load.points[:, 2]) == {10}  # a step at each end means nothing


@pytest.mark.parametrize("n", [1, 3, 4, 9])
def test_the_smallest_face_has_an_arrow(n):
    p, *_ = grid(n, n, n)
    p.pressure(p.domain.faces("xmax"), 1)
    (load,) = read(p).loads
    assert load.push and len(load.points) and (load.points[:, 0] == n).all()
    np.testing.assert_allclose(load.directions, [[-1, 0, 0]] * len(load.points))


@pytest.mark.parametrize("force", [(-4, 9, 0), (0, 0, -1e-15), (3e-200, 0, -4e-200), (1e200, 0, 0)])
def test_a_force_on_one_node_points_its_way(force):
    p = beam()
    p.nodal_forces[:] = 0
    p.nodal_forces[2, 12, 3] = force
    (load,) = read(p).loads
    np.testing.assert_allclose(load.points, [[12, 2, 3]])
    way = np.array(force) / np.abs(force).max()
    np.testing.assert_allclose(load.directions[0], way / np.linalg.norm(way))


def test_forces_on_neighbours_keep_their_ways():
    p, *_ = grid(8, 6, 6)
    for large, small in ((1e200, -1e-200), (1, -1e-313)):
        p.nodal_forces[3, 3:5, 6, 2] = large, small
        assert sorted((load.points[0, 0], load.directions[0, 2]) for load in read(p).loads) == [(3, 1), (4, -1)]
    p, *_ = grid(24, 12, 10)
    p.nodal_forces[6, 24, 9] = [0, 0, 100]  # by far the largest, on the side of the box
    p.nodal_forces[6, 23, 10] = [1, 0, 1]
    p.nodal_forces[6, 22, 10] = [10, 0, 0]
    ways = [load.directions[0].round(1).tolist() for load in read(p).loads]
    assert sorted(ways) == [[0, 0, 1], [1, 0, 0]]
    p.nodal_forces[:] = 0
    p.nodal_forces[6, 10:13, 10] = [1, 0, 8], [-0.03, 0, 0.08], [0, 0, -1e14]  # two small ones add up as they are
    down, up = sorted((load.directions[0] for load in read(p).loads), key=lambda way: way[2])
    np.testing.assert_allclose(up, unit([0.97, 0, 8.08]), atol=1e-9)


@pytest.mark.parametrize("size", [(40, 8, 1), (60, 8, 2)])
def test_a_small_loaded_side_shows_beside_a_large_one(size):
    p, *_ = grid(*size)
    for side in ("xmax", "zmax"):
        p.pressure(p.domain.faces(side), 1, preserve=False)
    ways = {tuple(np.round(load.directions[0]).astype(int)): load for load in read(p).loads}
    assert set(ways) == {(-1, 0, 0), (0, 0, -1)}
    assert (ways[-1, 0, 0].points[:, 0] == size[0]).all()


def test_outlines_of_loaded_faces():
    p, x, y, z = grid(24, 16, 10)
    cy, cx = np.indices((16, 24)) + 0.5
    away = np.hypot(cx - 12, cy - 8)
    where = np.repeat(((away > 4) & (away < 7))[..., None], 10, 2)
    p.force(p.domain.faces("zmax", where=where), total=(0, 0, -1))
    (load,) = read(p).loads
    wide = sorted(np.ptp(path[:, 0]) for path in load.outlines)
    assert len(wide) == 2 and wide[0] == pytest.approx(8, abs=0.6) and wide[1] == pytest.approx(14, abs=0.6)
    assert (np.hypot(*(load.points[:, :2] - [12, 8]).T) > 3).all()
    p, x, y, z = grid(24, 16, 10)
    p.nodal_forces[(z == 10) & (x > 8) & (x < 16), 2] = -1
    p.nodal_forces[(z == 10) & (x >= 16), 2] = 1
    down, up = sorted(read(p).loads, key=lambda load: load.directions[0, 2])
    assert down.push and not up.push
    assert extent(down.outlines[0]) == [[9, 0, 10], [15, 16, 10]]
    assert extent(up.outlines[0]) == [[16, 0, 10], [24, 16, 10]]
    p, *_ = grid(24, 12, 10)
    p.nodal_forces[1:6, 1:6, 10, 2] = -1
    p.nodal_forces[6:11, 6:11, 10, 2] = 1  # as large, and next to the other at a corner
    down, up = sorted(read(p).loads, key=lambda load: load.directions[0, 2])
    assert extent(down.outlines[0]) == [[1, 1, 10], [5, 5, 10]]
    assert extent(up.outlines[0]) == [[6, 6, 10], [10, 10, 10]]


def test_a_ring_around_a_passage_keeps_its_outer_outline():
    p, *_ = grid(24, 12, 10)
    p.excluded[2:10, 6:14] = True
    ring = np.zeros(p.domain.shape, bool)
    ring[1:11, 5:15, -1] = True
    p.pressure(p.domain.faces("zmax", where=ring & ~p.excluded), 1, preserve=False)
    ((outer,),) = [load.outlines for load in read(p).loads]  # dashes show the inner one
    assert extent(outer) == [[5, 1, 10], [15, 11, 10]]


def test_equal_loads_apart_are_drawn_apart():
    p = beam(10, 6, 6)
    p.nodal_forces[:] = 0
    p.nodal_forces[1:6, 3, 6] = [0.5, 0, 1]
    p.nodal_forces[1:6, 7, 6] = [-0.5, 0, 1]
    p.nodal_forces[1:6, 4:7, 6] = [0, 0, -1]
    ways = {load.points[0, 0]: load.directions[0].round(2).tolist() for load in read(p).loads}
    assert ways[3] == [0.45, 0, 0.89] and ways[7] == [-0.45, 0, 0.89]
    p = beam(100, 6, 6)
    p.nodal_forces[:] = 0
    p.nodal_forces[1:6, 3:8, 6, 2] = [1, -1, -1, -1, 1]
    assert sorted((load.points[0, 0], load.directions[0, 2]) for load in read(p).loads) == [(3, 1), (5, -1), (7, 1)]


def test_a_small_ring_has_its_arrow_on_it():
    p = beam(128, 12, 6)
    p.nodal_forces[:] = 0
    p.excluded[2:10, 41:49] = True
    ring = np.zeros(p.domain.shape, bool)
    ring[1:11, 40:50, -1] = True
    p.pressure(p.domain.faces("zmax", where=ring & ~p.excluded), 1, preserve=False)
    (load,) = read(p).loads
    x, y, _ = load.points.T
    assert ((x <= 41) | (x >= 49) | (y <= 2) | (y >= 10)).all()


def test_marks_stay_few_on_winding_and_porous_problems():
    n = 64
    p = beam(n, n, 2)
    p.nodal_forces[:] = 0
    for y in range(1, n - 2, 4):
        x = np.arange(2, n - 1)
        p.nodal_forces[y + x % 2 * ((x >= 4) & (x <= n - 4)), x, 2, 2] = -1
        if y + 4 < n - 2:
            p.nodal_forces[y : y + 5, n - 2 if y % 8 == 1 else 2, 2, 2] = -1
    assert 0 < sum(len(load.points) for load in read(p).loads) < 30  # on one line with 900 bends
    inside = np.ones((32, 32, 2), bool)
    inside[..., 1] = np.indices((32, 32)).sum(0) % 2 == 0
    p = topo.Problem(topo.Grid(inside), volume_fraction=1)
    p.excluded[::4, ::4, 0] = True  # empty by request, and not by the shape of the space
    c = read(p)
    assert c.counts[2] == 450 + 64 and len(c.passages) == 200  # one cell each, within the rim
    assert c.caption == f"0 loads + 0 supports + {c.counts[2]} passages"
    p, *_ = grid(500, 1, 1)
    p.nodal_forces[0, :, 1, 2] = np.where(np.arange(501) % 2, 1, -1)  # every node pulls the other way
    c = read(p)
    assert c.counts[0] == 1 and len(c.loads) == 200
    p, x, y, z = grid(84, 48, 4)
    for i, j in np.ndindex(20, 10):
        p.fixed_dofs[4 * j + 2, 4 * i + 3 : 4 * i + 6, 0, 2] = True
        p.fixed_dofs[4 * j + 2 : 4 * j + 5, 4 * i + 3, 0, 2] = True
    p.fixed_dofs[45, 8:12, 0, 2] = True  # one longer line beside 200 small corners
    c = read(p)
    assert c.counts[1] == 201 and len(c.supports) == 200 and max(np.ptp(s.points[:, 0]) for s in c.supports) == 3


def test_two_loads_on_one_face():
    """An arrow stands on its own load and shows a direction that some node has."""
    p, x, y, z = grid(24, 16, 10)
    inner = (z == 10) & (np.abs(x - 12) < 5) & (np.abs(y - 8) < 5)
    p.nodal_forces[(z == 10) & ~inner, 2] = 1
    p.nodal_forces[inner] = [3, 0, -3]
    p.nodal_forces[(z == 10) & (x == 0) & (y < 5)] = [0, -1, 0]
    loads = read(p).loads
    seen = {tuple(np.round(way, 2).tolist()) for load in loads for way in load.directions}
    assert seen == {(0, 0, 1), (0.71, 0, -0.71), (0, -1, 0)}
    for load in loads:
        for point, way in zip(load.points, load.directions):
            gap = np.linalg.norm(np.stack([x, y, z], -1) - point, axis=3)
            near = p.nodal_forces[gap < gap.min() + 1e-6]
            assert max(near @ way / np.linalg.norm(near, axis=1)) > 0.99


def test_holes_in_a_held_face():
    c = read(topo.benchmark("clearance")[0])  # the end of a passage has dashes of its own
    assert len(c.passages) == 1 and not any(s.holes for s in c.supports)
    p, x, y, z = grid(24, 16, 10)
    p.fixed_dofs[(x == 0) & (np.hypot(y - 8, z - 5) > 3)] = True
    (face,) = read(p).supports
    (hole,) = face.holes  # nodes left free
    assert extent(face.points) == [[0, 0, 0], [0, 16, 10]] and 5 < np.ptp(hole[:, 1]) < 9
    p, x, y, z = grid(24, 12, 10)
    p.fixed_dofs[(z == 10) & (x > 4) & (x < 16) & (y > 0) & (y < 12)] = True
    p.fixed_dofs[(z == 10) & (x > 6) & (x < 14) & (y > 2) & (y < 10)] = False
    p.excluded[[2, 9], 6:14] = True  # two passages along sides of a larger hole
    (face,) = read(p).supports
    assert [extent(hole) for hole in face.holes] == [[[6, 2, 10], [14, 10, 10]]]


def random_nodes(rng, shape):
    """A face, part of a face, a line, a bent line, a box, a ball or one node."""
    g, s = np.indices(shape), np.array(shape)
    low, axis = rng.integers(0, s), rng.integers(3)
    a, b, c = g[axis], g[(axis + 1) % 3], g[(axis + 2) % 3]
    x, y, z = low[axis], low[(axis + 1) % 3], low[(axis + 2) % 3]
    box = np.all([(q >= u) & (q < u + v) for q, u, v in zip(g, low, rng.integers(1, 1 + s))], 0)
    side = a == rng.choice([0, s[axis] - 1])
    ball = sum((q - u) ** 2 for q, u in zip(g, low)) < rng.uniform(1, 25)
    ways = [side, side & box, (a == x) & (b == y), ((a == 0) | (b == 0)) & (c == z), box, ball]
    return [*ways, (a == x) & (b == y) & (c == z)][rng.integers(7)]


def test_marks_of_random_problems_match_their_arrays():
    turn, near = lambda a: np.moveaxis(a, 0, 1), np.ones((3, 3, 3))
    # In the last ones forces given node by node look like even loads at first sight.
    odd = [np.random.default_rng(seed) for seed in (455, 491, 1023, 1333, 1864, 2745, 3610, 8203, 8303, 9261, 9582)]
    for rng in [np.random.default_rng(4)] * 250 + odd:
        size = rng.integers(1, 15, 3)
        centre = rng.uniform(0, size[[1, 0, 2]])[:, None, None, None]
        away = np.sum((np.indices(size[[1, 0, 2]]) - centre) ** 2, 0)
        p = topo.Problem(topo.Grid(away >= min(rng.uniform(0, 16), away.max())), volume_fraction=0.5)
        nodes = p.fixed_dofs.shape[:3]
        for _ in range(rng.integers(0, 4)):
            p.fixed_dofs[random_nodes(rng, nodes)] |= rng.random(3) < rng.choice([0.4, 1.1])
            p.nodal_forces[random_nodes(rng, nodes)] += rng.choice([-1, 0, 1], 3) * 10.0 ** rng.integers(-3, 3)
        c = read(p)
        # Every arrow points as the force on the nearest node does.
        force, held = turn(p.nodal_forces), turn(p.fixed_dofs)
        acts = np.argwhere(((force != 0) & ~held).any(-1))
        assert bool(c.loads) == bool(len(acts))
        for load in c.loads:
            gap = np.linalg.norm(load.points[:, None] - acts, axis=2)
            f = force[tuple(acts.T)]
            along = load.directions @ (f / np.linalg.norm(f, axis=1, keepdims=True)).T
            assert gap.min(1).max() < 1.6
            assert np.where(gap < gap.min(1, keepdims=True) + 1e-6, along, -1).max(1).min() > 0.5
        # Every point of a support lies beside a node that holds what it names.
        held &= turn(incident_nodes(p.domain.inside))[..., None]
        for s in c.supports:
            on = binary_dilation(held[..., ["xyz".index(name) for name in s.axes]].all(-1), near)
            assert on[tuple(np.clip(np.round(s.points), 0, np.array(on.shape) - 1).astype(int).T)].all()
        assert bool(c.supports or c.blocks) == bool(held.any())


def test_cells_kept_solid():
    p = beam(24, 12, 16)
    p.fixed_dofs[2:6, 3:11, 2:7] = True
    p.solid_mask[2:5, 3:10, 2:6] = True
    p.solid_mask[3, 10:22, 3] = True  # a bar that stands out of a held block
    assert [extent(kept.vertices) for kept in read(p).reserved] == [[[10, 3, 3], [22, 4, 4]]]
    p.solid_mask[:] = False
    p.solid_mask[2:5, 3:11, 2:6] = True  # one layer more than the block
    assert [extent(kept.vertices) for kept in read(p).reserved] == [[[10, 2, 2], [11, 5, 6]]]
    p = beam()
    assert not read(p).reserved  # the arrows tell the cells under a load
    p.preserve(p.domain.faces("xmin"))
    (pad,) = read(p).reserved
    assert extent(pad.vertices) == [[0, 0, 0], [1, 4, 6]]
    p = beam()
    p.force(p.domain.faces("xmin"), total=(1, 0, 0))  # it goes into the support and has no arrow
    assert [extent(kept.vertices) for kept in read(p).reserved] == [extent(pad.vertices)]


def test_supports_show_from_every_side(tmp_path):
    """Seen straight ahead, a support would have no side for its ground."""
    p = beam()
    with_point = beam()
    with_point.fixed_dofs[2, 7, 0] = True
    for view in ((0, 90), (90, 0), (-55, 28)):
        plain, marked = (np.asarray(topo.draw(q, view=view)._picture(None, 1), int) for q in (p, with_point))
        assert (np.abs(plain - marked) > 60).sum() > 15


# Torques -------------------------------------------------------------------------------

VIEWS = [(-55, 28), (0, 0), (90, 0), (35, 5), (0, 90), (0, -90), (130, -40)]


def block(*size, inside=None):
    """A box held at its bottom, or a part of one, and the middles of its cells."""
    y, x, z = np.indices((size[1], size[0], size[2])) + 0.5
    p = topo.Problem(topo.Grid(np.ones(y.shape, bool) if inside is None else inside(x, y, z)), volume_fraction=0.3)
    p.fix(p.domain.faces("zmin"))
    return p, x, y, z


def cells_under(points):
    """Indices of the cells of a level face under these points."""
    return tuple(np.floor(points[:, [1, 0]]).astype(int).T)


@pytest.mark.parametrize("much", [1, 1.5, 20])
@pytest.mark.parametrize("angle", [30, 60, 90, 130, 150, 170, 180])
def test_two_loads_that_meet_have_one_line_between_them(angle, much):
    """The nodes on the border carry a part of both and are no load of their own."""
    p, x, y, _ = block(24, 20, 10)
    a = np.radians(angle)
    ways = np.array([[0, 0, -1], [np.sin(a), 0, -np.cos(a)]])
    p.force(p.domain.faces("zmax", where=x < 10), total=ways[0] * 10)
    p.force(p.domain.faces("zmax", where=x > 10), total=ways[1] * 14 * much)
    loads = sorted(read(p).loads, key=lambda load: load.points[:, 0].mean())
    assert len(loads) == 2
    for load, way, low, high in zip(loads, ways, (0, 10), (10, 24)):
        np.testing.assert_allclose(load.directions, [way] * len(load.points), atol=1e-9)
        assert load.line is None and [extent(ring) for ring in load.outlines] == [[[low, 0, 10], [high, 20, 10]]]


def test_a_round_patch_in_a_face_with_another_load():
    p, x, y, _ = block(40, 24, 12)
    disc = np.hypot(x - 20, y - 12) < 8
    p.force(p.domain.faces("zmax", where=disc), total=(0, 0, -200))
    p.force(p.domain.faces("zmax", where=~disc), total=(600, 0, 450))
    around, patch = sorted(read(p).loads, key=lambda load: load.directions[0, 2], reverse=True)
    np.testing.assert_allclose(around.directions, [[0.8, 0, 0.6]] * len(around.points), atol=1e-9)
    np.testing.assert_allclose(patch.directions, [[0, 0, -1]] * len(patch.points), atol=1e-9)
    (ring,), (outer, inner) = patch.outlines, around.outlines
    assert np.abs(np.hypot(*(ring[:, :2] - [20, 12]).T) - 8).max() < 0.5 and extent(outer) == [[0, 0, 12], [40, 24, 12]]
    gap = np.linalg.norm(inner[:, None] - ring, axis=2).min(1)
    assert gap.max() < 0.5  # both loads have the same line there, with points of their own


def test_outlines_beside_a_slanted_border_stay_on_their_face():
    p, x, y, _ = block(40, 30, 8)
    across = y + 0.4 * x
    for low, high, way in ((-1, 12, (0, 0, -1)), (12, 26, (1, 0, 0)), (26, 99, (0, 0, -1))):
        face = p.domain.faces("zmax", where=(across > low) & (across < high))
        p.force(face, total=np.array(way) * face.area)
    loads = read(p).loads
    points = np.concatenate([ring[:, :2] for load in loads for ring in load.outlines])
    assert len(loads) == 3 and points.min() >= 0 and (points <= [40, 30]).all()
    for corner in ((0, 0), (40, 0), (0, 30), (40, 30)):
        assert (points == corner).all(1).any()


def test_loads_that_meet_at_a_point():
    p, x, y, _ = block(24, 20, 10)
    for right, back, way in (0, 0, (0, 0, -1)), (1, 0, (1, 0, 0)), (1, 1, (0, 0, 1)), (0, 1, (0, 1, 0)):
        p.force(p.domain.faces("zmax", where=((x > 12) == right) & ((y > 10) == back)), total=way)
    loads = read(p).loads
    assert len(loads) == 4
    for load in loads:
        ((ring),) = load.outlines
        assert (ring == [12, 10, 10]).all(1).any() and np.ptp(ring, axis=0).tolist() == [12, 10, 0]


def test_equal_loads_that_cancel_at_their_border():
    """No force is left at the nodes between them. The outlines meet there all the same."""
    p, x, y, _ = block(24, 20, 10)
    for right, back in np.ndindex(2, 2):
        where = ((x > 12) == right) & ((y > 10) == back)
        p.pressure(p.domain.faces("zmax", where=where), 1 if right == back else -1)
    loads = read(p).loads
    assert len(loads) == 4 and sorted(load.directions[0, 2] for load in loads) == [-1, -1, 1, 1]
    assert all(np.ptp(ring, axis=0).tolist() == [12, 10, 0] for load in loads for ring in load.outlines)
    p, *_ = block(20, 16, 12)  # over an edge
    p.force(p.domain.faces("zmax"), total=(0, 0, -320))
    p.force(p.domain.faces("xmax"), total=(0, 0, 192))
    down, up = sorted(read(p).loads, key=lambda load: load.directions[0, 2])
    assert [extent(load.outlines[0]) for load in (down, up)] == [[[0, 0, 12], [20, 16, 12]], [[20, 0, 1], [20, 16, 12]]]


@pytest.mark.parametrize("wide, way", [(1, (1, 0, 0)), (2, (1, 0, 0)), (2, (0, 0, 1))])
def test_a_strip_between_the_same_load_on_both_sides(wide, way):
    """All nodes of a narrow strip carry a half of both, as if it had a load of its own kind."""
    p, x, y, _ = block(24, 20, 10)
    where = x < 11, x > 11 + wide, (x > 11) & (x < 11 + wide)
    for some, force in zip(where, ((0, 0, -1), (0, 0, -1), way)):
        p.force(p.domain.faces("zmax", where=some), total=np.array(force) * some[..., 0].sum())
    strip, left, right = sorted(read(p).loads, key=lambda load: (load.line is None, load.points[0, 0]))
    np.testing.assert_allclose(strip.directions, [way] * len(strip.points), atol=1e-9)
    assert 11 <= strip.points[:, 0].min() and strip.points[:, 0].max() <= 11 + wide
    for load, low, high in ((left, 0, 11), (right, 11 + wide, 24)):
        np.testing.assert_allclose(load.directions, [[0, 0, -1]] * len(load.points), atol=1e-9)
        assert load.line is None and [extent(ring) for ring in load.outlines] == [[[low, 0, 10], [high, 20, 10]]]


def test_a_strip_that_goes_on_over_an_edge_is_one_load():
    """No corner of a cell tells the load of a strip by itself."""
    p, x, y, z = grid(12, 10, 8)
    y, x, z = np.indices(p.domain.shape) + 0.5
    top, front = p.domain.faces("zmax", where=x < 4), p.domain.faces("ymin", where=(x > 5) & (x < 7) & (z < 7))
    p.force(top, total=(-40, 0, 0))
    p.force(p.domain.faces("zmax", where=x > 6), total=(0, 0, 60))
    p.force(front, total=(0, -14, 0))
    p.force(p.domain.faces("zmax", where=(x > 4) & (x < 6) & (y < 4)), total=(8, 0, 0))
    p.force(p.domain.faces("ymin", where=x < 5), total=(40, 0, 0))
    loads = read(p).loads
    ways = np.array([load.directions.mean(0) for load in loads])
    assert len(loads) == 4 and (np.abs(ways).max(1) > 0.99).all()
    (along,) = [load for load in loads if load.directions[0, 0] > 0.9]
    assert extent(along.nodes) == [[0, 0, 0], [6, 4, 8]]


def test_a_strip_against_the_load_beside_it():
    p, x, y, _ = block(24, 20, 10)
    p.force(p.domain.faces("zmax", where=x < 14), total=(0, 0, -280))
    p.force(p.domain.faces("zmax", where=(x > 14) & (x < 15)), total=(0, 0, 20))
    wide, strip = sorted(read(p).loads, key=lambda load: load.directions[0, 2])
    assert extent(wide.outlines[0]) == [[0, 0, 10], [14, 20, 10]] and strip.line is not None
    assert strip.points[:, 0].min() >= 14 and not strip.push


@pytest.mark.parametrize("much", [0.05, 40])
def test_a_line_load_shows_on_the_border_of_two_others(much):
    p, x, y, _ = block(24, 20, 10)
    p.force(p.domain.faces("zmax", where=x < 12), total=(0, 0, -240))
    p.force(p.domain.faces("zmax", where=x > 12), total=(240, 0, 0))
    p.nodal_forces[:, 12, 10] += [much, 0, -much]  # between the directions of the others
    line, *others = sorted(read(p).loads, key=lambda load: load.line is None)
    assert len(others) == 2 and (line.points[:, 0] == 12).all() and np.ptp(line.points[:, 1]) == 20
    np.testing.assert_allclose(line.directions, [unit([1, 0, -1])] * len(line.points), atol=1e-6)
    for load, way in zip(sorted(others, key=lambda load: load.points[0, 0]), ((0, 0, -1), (1, 0, 0))):
        np.testing.assert_allclose(load.directions, [way] * len(load.points), atol=1e-9)
        assert load.line is None and np.ptp(load.outlines[0][:, 0]) == 12


@pytest.mark.parametrize("size", [(24, 16, 10), (40, 24, 2), (40, 24, 1)])
def test_pressure_on_all_sides(size):
    """Six loads that hang together. None of them looks like a load along a line, unless its side
    is that narrow, and none acts on an edge."""
    p, *_ = grid(*size)
    for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        p.pressure(p.domain.faces(side), 1, preserve=False)
    loads = read(p).loads
    ways = np.array([unit(load.directions.sum(0)) for load in loads])
    assert len(loads) == 6 and np.abs(ways).max(1).min() > 0.99 and np.abs(ways.sum(0)).max() < 0.2
    for load, way in zip(loads, ways):
        if size[2] > 2 or abs(way[2]) > 0.9:
            assert load.push and load.line is None and len(load.points) >= 4
            (ring,) = load.outlines
            assert np.ptp(ring, axis=0).tolist() == [0 if abs(a) > 0.9 else n for a, n in zip(way, size)]


@pytest.mark.parametrize("size, ways", [
    ((29, 18, 2), ((-1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0.3), (0, 0, -1), (0, -1, 0))),
    ((20, 14, 2), ((-1, 0, 0), (0, 0, -1), (1, 0, 0), (0, -1, 0), (0, 1, 1), (0, 0, 1))),
])
def test_a_load_on_every_side_of_a_thin_plate(size, ways):
    """All nodes of its narrow sides carry parts of other loads, those on its edges of three."""
    p, *_ = grid(*size)
    for side, way in zip(("zmax", "zmin", "xmin", "xmax", "ymin", "ymax"), ways):
        p.force(p.domain.faces(side), total=way)
    shown = unit([load.directions.sum(0) for load in read(p).loads]) @ unit(np.array(ways, float)).T
    assert shown.shape == (6, 6) and (shown.max(0) > 0.98).all() and (shown.max(1) > 0.98).all()


def test_two_single_cells_on_the_border_of_two_loads():
    p, x, y, _ = block(24, 20, 10)
    cells = (x > 12) & (x < 13) & (y > 6) & (y < 7), (x > 11) & (x < 12) & (y > 7) & (y < 8)
    rest, ways = ~cells[0] & ~cells[1], ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (1, 0, 0))
    for where, way in zip((*cells, rest & (x < 12), rest & (x > 12)), ways):
        p.force(p.domain.faces("zmax", where=where), total=np.array(way) * where[..., 0].sum())
    loads = sorted(read(p).loads, key=lambda load: len(load.nodes))
    assert len(loads) == 4
    for load, way, near in zip(sorted(loads[:2], key=lambda load: load.directions[0, 0]), ways, ((12.5, 6.5), (11.5, 7.5))):
        assert (load.directions @ way > 0.9).all() and np.abs(load.points[:, :2] - near).max() < 1.1


def test_loads_on_a_part_with_its_weight_in_the_array():
    """Forces inside it that point another way take nothing from the loads on its surface."""
    p, *_ = grid(30, 20, 8)
    p.nodal_forces[..., 2] = -0.05
    x = np.indices(p.domain.shape)[1] + 0.5
    p.force(p.domain.faces("zmax", where=x < 14), total=(280, 0, 0))
    p.force(p.domain.faces("zmax", where=x > 14), total=(0, 320, 0))
    loads = read(p).loads
    assert len(loads) == 3
    for way, low, high in ((1, 0, -0.05), 0, 14), ((0, 1, -0.05), 14, 30):
        (load,) = [load for load in loads if (load.directions @ unit(np.array(way)) > 1 - 1e-6).all()]
        assert [extent(ring) for ring in load.outlines] == [[[low, 0, 8], [high, 20, 8]]]


def test_rounded_forces_look_as_the_exact_ones():
    p, *_ = grid(24, 16, 10)
    for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        p.pressure(p.domain.faces(side), 1 / 3, preserve=False)
    exact = read(p).loads
    p.nodal_forces[:] = np.round(p.nodal_forces, 4)
    rounded = read(p).loads
    assert len(rounded) == len(exact) == 6
    for load, other in zip(rounded, exact):
        np.testing.assert_allclose(load.points, other.points)
        np.testing.assert_allclose(load.directions, other.directions, atol=2e-3)
        np.testing.assert_array_equal(load.outlines[0], other.outlines[0])


def test_the_same_force_at_every_node_of_a_face():
    """Not in quarters from squares. A node on an edge has the forces of all its faces in full."""
    p, x, y, z = grid(24, 20, 12)
    faces = [(z == 12, (0, 0, -1)), (y == 20, (0, -1, 0)), (x == 0, (1, 0, 0))]
    faces += [(z == 0, (0, 0, 1)), (y == 0, (0, 1, 0)), (x == 24, (-1, 0, 0))]
    for number in (3, 6):
        p.nodal_forces[:] = 0
        for face, way in faces[:number]:
            p.nodal_forces[face] += way
        loads = read(p).loads
        ways = np.array([unit(load.directions.sum(0)) for load in loads])
        assert len(loads) == number and all(load.line is None and load.outlines for load in loads)
        assert ((ways @ np.transpose([way for _, way in faces[:number]]) > 0.98).sum(0) == 1).all()


@pytest.mark.parametrize("size, cut", [((12, 4, 6), 4), ((24, 16, 1), 8)])
def test_forces_on_two_regions_of_cells(size, cut):
    """They act on the layer of nodes below the surface as well, or on both sides of a plate."""
    forces = np.zeros((size[1], size[0], size[2], 3))
    forces[:, :cut, -1], forces[:, cut:, -1] = (0, 0, -1), (1, 0, 0)
    loads = read(topo.Problem.from_cells(topo.Box(*size), volume_fraction=0.4, force_field=forces)).loads
    push, pull = sorted(loads, key=lambda load: load.directions[0, 2])
    assert push.push and push.line is pull.line is None
    for load, way in (push, (0, 0, -1)), (pull, (1, 0, 0)):
        assert (load.directions @ way > 0.99).all() and (load.points[:, 2] == size[2]).all()


def marks(load):
    return [load.push, load.points, load.directions, *load.outlines]


@pytest.mark.parametrize("slope", [0, 1])
@pytest.mark.parametrize("way", [(0, 0, -1), (1, 0, -2)])
def test_loads_with_a_free_node_between_them_look_as_they_do_alone(slope, way):
    """Also if they run against each other, as loads that cancel at a common border do."""
    p, *_ = grid(24, 16, 2)
    y, x, _ = np.indices(p.domain.shape) + 0.5
    faces = [p.domain.faces("zmax", where=where) for where in (x + slope * y < 14, x + slope * y > 16 + 1.5 * slope)]
    alone = []
    for face, much in zip([p.domain.faces("zmin"), *faces], (-1, 1, -1)):
        q = topo.Problem(p.domain, volume_fraction=0.3)
        for problem in (p, q):
            problem.force(face, total=np.array(way) * much * face.area)
        alone += read(q).loads
    together, place = read(p).loads, lambda load: (load.push, *load.points.mean(0))
    assert len(together) == len(alone) == 3
    for load, other in zip(sorted(together, key=place), sorted(alone, key=place)):
        for a, b in zip(marks(load), marks(other)):
            np.testing.assert_array_equal(a, b)


def test_a_load_through_the_part_beside_one_on_its_surface():
    p, x, y, _ = grid(30, 20, 6)
    p.nodal_forces[np.hypot(x - 10, y - 10) < 5] = (0, 0, -1)
    p.force(p.domain.faces("zmax", where=np.indices(p.domain.shape)[1] >= 16), total=(280, 0, 0))
    pad, side = sorted(read(p).loads, key=lambda load: load.points[:, 0].mean())
    np.testing.assert_allclose(pad.directions, [[0, 0, -1]] * len(pad.points), atol=1e-9)
    np.testing.assert_allclose(side.directions, [[1, 0, 0]] * len(side.points), atol=1e-9)
    assert pad.push and extent(side.outlines[0]) == [[16, 0, 6], [30, 20, 6]]


def test_loads_apart_keep_all_of_their_arrows():
    p, x, y, _ = block(24, 20, 10)
    p.pressure(p.domain.faces("zmax", where=x < 11), 1)
    p.pressure(p.domain.faces("zmax", where=x > 13), -1)
    assert [len(load.points) for load in read(p).loads] == [12, 12]
    p, x, y, z = grid(24, 20, 10)
    p.nodal_forces[z == 10, 2] = x[z == 10] - 12  # bending, with nothing in the middle
    assert [len(load.points) for load in read(p).loads] == [12, 12]


def test_loads_beside_a_held_edge():
    """The supports take the forces at the edge. What is left of a border there is no load."""
    p, x, y, z = block(24, 20, 10)
    p.force(p.domain.faces("xmax", where=y < 10), total=(-1, 0, 0))
    p.force(p.domain.faces("xmax", where=y > 10), total=(0.5, 0, 0.8))
    first, second = sorted(read(p).loads, key=lambda load: load.points[:, 1].mean())
    assert extent(first.outlines[0]) == [[24, 0, 1], [24, 10, 10]]
    assert extent(second.outlines[0]) == [[24, 10, 1], [24, 20, 10]]


def side_by_side(seed, sides, equal):
    """A box with faces cut into regions, each with a force of its own or all with one of the same
    size along an axis. For every region its nodes and its direction. Nothing acts on rests
    narrower than three cells."""
    rng, regions = np.random.default_rng(seed), []
    p = topo.Problem(topo.Box(24, 20, 14), volume_fraction=0.3)
    y, x, z = np.indices(p.domain.shape) + 0.5
    for side in sides:
        axis, layer = "xyz".index(side[0]), [slice(None)] * 3
        layer["yxz".index(side[0])] = -1 if side.endswith("max") else 0
        a, b = [q[tuple(layer)] for i, q in enumerate((x, y, z)) if i != axis]
        names = np.zeros(a.shape, int)
        for k in range(1, rng.integers(2, 5)):
            u, v, r, slope = *rng.uniform(2, 20, 2), rng.uniform(3, 9), rng.uniform(-1, 1)
            kinds = np.hypot(a - u, b - v) < r, np.maximum(abs(a - u), abs(b - v)) < r, a < u, b + slope * (a - u) > v
            names[kinds[rng.integers(4)]] = k
        for k in np.unique(names):
            flat, count = label(binary_opening(names == k, np.ones((3, 3))))
            for i in range(1, count + 1):
                where = np.zeros(p.domain.shape, bool)
                where[tuple(layer)] = flat == i
                face, on = p.domain.faces(side, where=where), np.zeros(p.fixed_dofs.shape[:3], bool)
                on[tuple(face.nodes[:, [1, 0, 2]].T)] = True
                beside = [way for other, way in regions if (on & other).any()]
                ways = np.eye(3)[rng.integers(3, size=5000)] * rng.choice([-1, 1], (5000, 1))
                ways = ways if equal else unit(rng.normal(size=(5000, 3)))
                way = next((way for way in ways if all(way @ other < 0.7 for other in beside)), None)
                if way is None:
                    return p, None  # all axes are taken
                p.force(face, total=way * where.sum() * (1 if equal else 10.0 ** rng.uniform(-0.5, 0.5)))
                regions.append((on, way))
    return p, regions


@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize("sides, seeds", [(("zmax",), range(40)), (("zmax", "xmax", "ymin"), range(20))])
def test_every_load_shows_and_no_other(sides, seeds, equal):
    for seed in seeds:
        p, regions = side_by_side(seed, sides, equal)
        if regions is None:
            continue
        shown = []
        for load in read(p).loads:
            x, y, z = np.round(load.points).astype(int).T
            fits = [on[y, x, z].mean() >= 0.5 and (load.directions @ way).min() > 1 - 1e-6 for on, way in regions]
            assert sum(fits) == 1, seed
            shown.append(fits.index(True))
            if load.outlines:
                nodes = np.argwhere(regions[shown[-1]][0])[:, [1, 0, 2]]
                around = np.concatenate(load.outlines)
                off = np.abs([around.min(0) - nodes.min(0), around.max(0) - nodes.max(0)])
                assert off.max() < 0.75, seed
        assert sorted(shown) == list(range(len(regions))), seed


def test_a_torque_is_one_curved_arrow_in_the_outline_of_its_face():
    for size, inside in (((24, 24, 10), None), ((24, 24, 10), lambda x, y, z: np.hypot(x - 12, y - 12) < 12)):
        for way in (3, -3):
            p, x, *_ = block(*size, inside=inside)
            p.torque(p.domain.faces("zmax"), (0, 0, way))
            c = read(p)
            (turn,) = c.turns
            assert not c.loads and not c.reserved and c.caption == "1 load + 1 support"
            np.testing.assert_allclose(turn.centre, [12, 12, 10])
            np.testing.assert_allclose(turn.axis, [0, 0, np.sign(way)])
            assert 7 < turn.radius < 10 and turn.normal is turn.start is turn.ends is None and turn.size == 1
            (outline,) = turn.outlines
            np.testing.assert_allclose(extent(outline), [[0, 0, 10], [24, 24, 10]], atol=0.1)
            for view in VIEWS:  # by the right-hand rule, whoever looks at it
                shown, real, _ = Stage(c, view).arc(turn)
                np.testing.assert_allclose(real[:, 2], 10)
                for arc in (shown, real):
                    steps = np.cross(arc[:-1] - turn.centre, arc[1:] - turn.centre)
                    assert (steps @ turn.axis > 0).all()
                    np.testing.assert_allclose(np.linalg.norm(arc - turn.centre, axis=1), turn.radius)


def test_the_arrow_of_a_ring_lies_on_it():
    p, x, y, _ = block(30, 30, 8, inside=lambda x, y, z: np.abs(np.hypot(x - 15, y - 15) - 11) < 3)
    p.torque(p.domain.faces("zmax"), (0, 0, 1))
    (turn,) = read(p).turns
    assert 10 < turn.radius < 12 and len(turn.outlines) == 1  # dashes tell the inner edge
    p, x, y, _ = block(30, 30, 8)
    p.torque(p.domain.faces("zmax", where=np.abs(np.hypot(x - 15, y - 15) - 11) < 3), (0, 0, 1))
    (turn,) = read(p).turns
    assert 10 < turn.radius < 12 and len(turn.outlines) == 2


def test_a_torque_on_some_cells_beside_other_loads():
    p, x, y, _ = block(24, 24, 10)
    top = lambda where: p.domain.faces("zmax", where=where)
    p.torque(top(x < 12), (0, 0, 1))
    p.force(top(x > 12), total=(0, 0, -1))
    c = read(p)
    (turn,), (push,) = c.turns, c.loads
    assert extent(turn.outlines[0]) == [[0, 0, 10], [12, 24, 10]] and turn.radius < 6
    assert extent(push.outlines[0]) == [[12, 0, 10], [24, 24, 10]] and push.push and push.line is None
    assert len(push.points) == 12 and (push.points[:, 0] > 12).all() and c.counts[0] == 1
    # Four parts with a load of their own
    p, x, y, _ = block(24, 24, 10)
    p.torque(top((x < 12) & (y < 12)), (0, 0, 1))
    p.torque(top((x > 12) & (y > 12)), (0, 0, -1))
    p.torque(top((x < 12) & (y > 12)), (1, 0, 0))
    p.force(top((x > 12) & (y < 12)), total=(1, 0, 0))
    c = read(p)
    middles = {tuple(turn.centre[:2]): turn.axis.tolist() for turn in c.turns}
    assert middles == {(6, 6): [0, 0, 1], (18, 18): [0, 0, -1], (6, 18): [1, 0, 0]}
    (side,) = c.loads
    assert extent(side.outlines[0]) == [[12, 0, 10], [24, 12, 10]] and side.line is None
    # Pads that turn together are one load with one arrow between them.
    p, x, y, _ = block(40, 40, 6)
    p.torque(top(np.hypot(np.abs(x - 20) - 12, np.abs(y - 20) - 12) < 4), (0, 0, 1))
    c = read(p)
    (turn,) = c.turns
    assert c.counts[0] == 1 and len(turn.outlines) == 4 and turn.radius < 12 * 2**0.5 - 4


def test_a_force_on_turned_cells_has_one_arrow_at_their_middle():
    middle = [[12, 12, 10]]
    for case in ("turn", "push"):  # together, or at different times
        p, x, y, _ = block(24, 24, 10)
        top = p.domain.faces("zmax")
        p.torque(top, (0, 0, 1), case="turn")
        p.force(top, total=(0, 0, -1e4), case=case)  # by far the larger one
        c = read(p)
        (turn,), (push,) = c.turns, c.loads
        np.testing.assert_allclose(push.points, middle)
        assert push.push and push.size == 1 and push.outlines and c.counts[0] == (1 if case == "turn" else 2)
    assert len(read(p, "push").loads[0].points) == 12 and not read(p, "push").turns
    assert not read(p, "turn").loads and len(read(p, "turn").turns) == 1
    p.force(top, total=(3, 0, 0), case="turn")
    side = next(load for load in read(p, "turn").loads)
    np.testing.assert_allclose(side.points, middle)
    assert side.size * 0.115 * 24 < turn.radius  # it ends before the curved arrow
    beam, *_ = block(80, 12, 16)
    end = beam.domain.faces("xmax")
    beam.torque(end, (0, 1, 0))
    beam.force(end, total=(0, 0, -1))
    (arch,), (side,) = read(beam).turns, read(beam).loads
    assert 0.5 * arch.radius < side.size * 0.115 * 80 < arch.radius  # or before the foot of an arch
    # A larger load keeps its arrows around them.
    p, x, y, _ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax", where=np.hypot(x - 12, y - 12) < 6), (0, 0, 1))
    p.pressure(p.domain.faces("zmax"), 1)
    c = read(p)
    away = np.sort(np.hypot(*(c.loads[0].points[:, :2] - 12).T))
    assert len(c.turns) == 1 and away[0] == 0 and away[1] > 6 and len(away) > 8


def test_a_force_on_a_round_end_has_one_arrow_as_well():
    """The steps of its rim belong to it. In a tube there is no place in the middle."""
    for size, wide in ((16, 8), (22, 11), (25, 12.3), (30, 14.2)):
        for hole in (0, 0.6 * wide):
            away = lambda x, y, z: np.hypot(x - size / 2 - 0.2, y - size / 2)
            p, *_ = block(size, size, 8, inside=lambda *at: (away(*at) < wide) & (away(*at) > hole - 1e-9))
            p.torque(p.domain.faces("zmax"), (0, 0, 1))
            p.force(p.domain.faces("zmax"), total=(0, 0, -1))
            c = read(p)
            ((push,), (turn,)) = c.loads, c.turns
            gap = np.abs(np.linalg.norm(push.points - turn.centre, axis=1) - turn.radius)
            assert (len(push.points) == 1) if not hole else (len(push.points) > 4 and gap.min() > 0.4 * 0.06 * size)


def test_other_arrows_step_aside():
    p, x, y, _ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax", where=np.hypot(x - 10, y - 10) < 7), (0, 0, 1))
    p.force(p.domain.faces("zmax", where=(x > 10) & (y > 10)), total=(0, 0, -1))
    c = read(p)
    (turn,), (push,) = c.turns, c.loads
    away = np.linalg.norm(push.points - turn.centre, axis=1)
    assert np.abs(away - turn.radius).min() >= 0.5 * 0.06 * 24 and (push.points[:, :2] >= 10).all()


def test_a_torque_that_tilts_its_face_stands_on_it():
    p, x, y, _ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax"), (0, 1, 0))
    c = read(p)
    (turn,) = c.turns
    assert not c.loads and c.counts[0] == 1
    np.testing.assert_allclose(turn.normal, [0, 0, 1])
    for view in VIEWS:
        arc = Stage(c, view).arc(turn)[1]
        assert arc[1:-1, 2].min() > 10 and np.allclose(arc[[0, -1], 2], 10)
        assert (arc[[0, -1], :2] > 2).all() and (arc[[0, -1], :2] < 22).all()
        # It begins where the face is pulled and ends where it is pushed.
        at = np.round(arc[[0, -1]]).astype(int)
        pulled, pushed = p.nodal_forces[at[:, 1], at[:, 0], 10, 2]
        assert pulled > 0 > pushed
    p, *_ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax"), (0.1, 0, 1))  # so little that it lies on the face
    np.testing.assert_allclose(read(p).turns[0].axis, [0, 0, 1])


def test_an_arc_follows_the_cells_it_turns():
    p, x, y, _ = block(24, 24, 10)
    corner = (x < 10) | (y < 10)
    p.torque(p.domain.faces("zmax", where=corner), (0, 0, 1))
    c = read(p)
    (turn,) = c.turns
    assert turn.start is not None and turn.radius > 4
    for view in ((-55, 28), (0, 60), (90, 90), (200, 40)):
        assert corner[..., 0][cells_under(Stage(c, view).arc(turn)[1])].all()


def wall(p, beside, ways=((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))):
    """The surface between a problem's cells and these empty ones, as seen from them in these ways."""
    inside, nodes, normals = np.pad(p.domain.inside, 1), [], []
    cells = np.zeros(p.domain.shape, bool)
    for y, x, z in np.argwhere(np.pad(beside, 1)):
        for way in np.array(ways):
            behind = (y + way[1], x + way[0], z + way[2])
            if inside[behind]:
                cells[tuple(np.subtract(behind, 1))] = True
                a, b = np.eye(3, dtype=int)[way == 0]
                low = [x - 1, y - 1, z - 1] + (way > 0)
                nodes += [low, low + a, low + b, low + a + b]
                normals += [-way] * 4
    return Surface(np.array(nodes, int), np.full(len(nodes), 0.25), np.array(normals, float), cells)


def test_walls_of_holes_and_shafts():
    round_ = lambda x, y, r: np.hypot(x - 15, y - 15) < r
    p, x, y, _ = block(30, 30, 10, inside=lambda x, y, z: ~round_(x, y, 6))
    p.torque(wall(p, round_(x, y, 6)), (0, 0, 1))
    c = read(p)
    (turn,) = c.turns
    assert not c.loads and not turn.outlines and 3.5 < turn.radius < 5
    np.testing.assert_allclose(turn.ends, [-5, 5])
    for view, height in (((-55, 28), 10), ((-55, -28), 0)):  # at the end in sight
        np.testing.assert_allclose(Stage(c, view).arc(turn)[1][:, 2], height, atol=1e-9)
    p, x, y, z = block(30, 30, 20, inside=lambda x, y, z: round_(x, y, 7) | (z < 4))
    p.torque(wall(p, ~p.domain.inside), (0, 0, 1))
    c = read(p)
    (turn,) = c.turns
    assert not c.loads and turn.ends is None and 6.5 < turn.radius < 8.5  # around it
    np.testing.assert_allclose(turn.centre, [15, 15, 12])


def test_a_wall_hides_a_curved_arrow_in_every_view():
    """The arrow leans when it is seen from its side, and is not where the page shows it."""
    p, x, y, z = block(24, 24, 16, inside=lambda x, y, z: (z < 6) | (y < 5))
    p.torque(wall(p, (y > 6) & (np.abs(z - 6.5) < 0.1), [(0, 0, -1)]), (0, 0, 1))
    given = read(p)
    (turn,) = given.turns
    np.testing.assert_allclose(turn.centre, [12, 15, 6])
    for elevation in (0, 4, 16, 25):
        for azimuth, shade in ((-90, 0.45), (90, 0)):
            body = surface.shape(np.moveaxis(p.domain.inside.astype(float), 0, 1), (azimuth, elevation), lit=False)
            for shape in (body, None):
                picture = Picture(given, (azimuth, elevation), fine=1, shape=shape)
                assert head_of(picture, turn) == np.float32(shade), (azimuth, elevation, shape is None)


def test_two_torques_on_one_face():
    p, x, *_ = block(24, 24, 10)
    top = p.domain.faces("zmax")
    p.torque(top, (0, 0, 2), case="a")
    p.torque(top, (0, 0, -1), case="b")
    outer, inner = read(p).turns
    assert outer.axis @ inner.axis < 0 and inner.radius < 0.7 * outer.radius and read(p).counts[0] == 2
    p, *_ = block(24, 24, 10)
    p.torque(top, (0, 0, 2))
    p.torque(top, (2, 0, 0))  # together they are one about an axis between them
    (turn,) = read(p).turns
    np.testing.assert_allclose(turn.axis, unit([1, 0, 1]))
    for order in ((x > 0, x < 13), (x < 13, x > 0)):  # one is a part of the other
        p, *_ = block(24, 24, 10)
        p.force(top, total=(0, 0, -1))
        for where in order:
            p.torque(p.domain.faces("zmax", where=where), (0, 0, 1))
        (push,) = read(p).loads
        np.testing.assert_allclose(push.points, [[12, 12, 10]])  # in the middle of all that it pushes


def test_a_small_turned_face_can_be_read():
    p, x, y, z = block(80, 20, 20)
    where = (np.abs(y - 10) < 2) & (np.abs(z - 10) < 2)
    p.torque(p.domain.faces("xmax", where=where), (1, 0, 0))
    (turn,) = read(p).turns
    assert turn.radius == pytest.approx(0.06 * 80)  # it goes around the face
    p, *_ = block(12, 4, 6)
    for name in "abcdef":
        p.torque(p.domain.faces("xmax"), (1, 0, 0), case=name)
    p.force(p.domain.faces("xmax"), total=(-1, 0, 0), case="a")
    c = read(p)
    assert {mark.size for mark in [*c.turns, *c.loads]} == {0.75} and read(p, "a").loads[0].size == 1


@pytest.mark.parametrize("size", [1e-165, 1e-18, 1e-13, 1e155])
def test_a_torque_of_any_size_looks_the_same(size):
    for way in (1, -1):
        p, *_ = block(24, 24, 10)
        p.torque(p.domain.faces("zmax"), (0, 0, way * size))
        (turn,) = read(p).turns
        np.testing.assert_allclose(turn.axis, [0, 0, way])
        assert turn.normal is None and 7 < turn.radius < 10


@pytest.mark.parametrize("moments", [[(0, 0, 0.1), (0, 0, 0.2), (0, 0, -0.3)], [(0, 0, 2), (2, 0, 0), (-2, 0, -2)]])
def test_torques_that_cancel_leave_nothing(moments, tmp_path):
    """The first ones are not quite zero in binary numbers."""
    p, *_ = block(24, 24, 10)
    for moment in moments:
        p.torque(p.domain.faces("zmax"), moment)
    p.save(tmp_path / "none.json")
    for q in (p, topo.Problem.load(tmp_path / "none.json")):
        c = read(q)
        assert not c.turns and not c.loads and c.counts[0] == 0
        q.torque(q.domain.faces("zmax"), (0, 0, 1))
        c = read(q)
        assert len(c.turns) == 1 and not c.loads


def test_a_held_torque_has_no_arrow():
    p, *_ = block(24, 24, 10)
    p.torque(p.domain.faces("zmin"), (0, 0, 1))
    c = read(p)
    assert not c.turns and c.counts[0] == 0
    assert [extent(kept.vertices)[1] for kept in c.reserved] == [[24, 24, 1]]  # so the cells need a mark


def same_marks(a, b):
    assert (len(a.turns), len(a.loads), a.counts) == (len(b.turns), len(b.loads), b.counts)
    for s, t in zip(a.turns, b.turns):
        np.testing.assert_allclose([*s.centre, *s.axis, s.radius], [*t.centre, *t.axis, t.radius])
    for s, t in zip(a.loads, b.loads):
        np.testing.assert_allclose(s.points, t.points)
        np.testing.assert_allclose(s.directions, t.directions)
        assert (s.push, s.size, s.line is None, len(s.outlines)) == (t.push, t.size, t.line is None, len(t.outlines))


def test_a_saved_torque_is_drawn_as_before(tmp_path):
    p, x, y, _ = block(24, 24, 10)
    top = lambda where: p.domain.faces("zmax", where=where)
    p.torque(top(x < 12), (0, 0, 1), case="a")
    p.force(top(x > 12), total=(0, 0, -1), case="a")
    p.torque(top(y < 9), (0, 3, 0), case="b")
    p.torque(p.domain.faces("xmax"), (1, 0, 0), case="all")
    p.save(tmp_path / "new.json")
    q = topo.Problem.load(tmp_path / "new.json")
    for case in (None, "a", "b"):
        same_marks(read(p, case), read(q, case))
    q.torque(top(x < 12), (0, 0, 1), case="a")  # on the surface of the first one
    assert len(read(q, "a").turns) == 2
    # Version 0.8.0 kept no more than the sum of all forces. They still show without a pinwheel.
    meta = json.loads((tmp_path / "new.json").read_text())
    data = tmp_path / f"new-{meta['fingerprint']}.npz"
    with np.load(data) as arrays:
        kept = {name: arrays[name] for name in arrays.files if not name.startswith(("front", "torque"))}
        assert len(kept) == len(arrays.files) - 3 * 2 - 3 and "arrows0" in kept
        np.testing.assert_allclose(kept["arrows1"] + kept["arrows0"], p.cases["a"], atol=1e-12)
    np.savez_compressed(data, **kept)
    old = topo.Problem.load(tmp_path / "new.json")
    c = read(old, "a")
    assert not c.turns and len(c.loads) >= 3 and all(load.line is None for load in c.loads)
    old.torque(top(x < 12), (0, 0, 1), case="a")  # it adds up with the one that the file has
    old.torque(top(y < 9), (0, 0, 1), case="a")
    c = read(old, "a")
    assert len(c.turns) == 1 and all(load.line is None for load in c.loads)
    # To save it once more next to its archive brings the torques back.
    (tmp_path / "new.json").unlink()
    p.save(tmp_path / "new.json")
    same_marks(read(p), read(topo.Problem.load(tmp_path / "new.json")))


def test_a_problem_that_an_earlier_version_pickled():
    p, *_ = block(24, 24, 10)
    top = p.domain.faces("zmax")
    p.torque(top, (0, 0, 1))
    size = p._load_size("load")
    front = p._arrows[0]
    p._applied = {name: (applied, front, mark) for name, (applied, *_, mark) in p._applied.items()}  # as in 0.8.0
    (swirl,) = read(p).loads
    assert not read(p).turns and swirl.line is None and p._load_size("load") == size
    p.torque(top, (0, 0, 1))
    assert p._load_size("load") == pytest.approx(2 * size)


# Forces written by hand ----------------------------------------------------------------


def written(p):
    """The same forces as numbers in an array, without a word about where they come from."""
    q = topo.Problem(p.domain, volume_fraction=p.volume_fraction)
    q.fixed_dofs[:], q.excluded[:], q.nodal_forces[:] = p.fixed_dofs, p.excluded, sum(p.cases.values())
    return q


def test_forces_that_turn_from_node_to_node_are_spread_out():
    p, x, y, _ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax"), (0, 0, 1))
    (swirl,) = read(written(p)).loads
    assert swirl.line is None and not swirl.push and 8 <= len(swirl.points) <= 16
    (outline,) = swirl.outlines  # the node without a force in the middle is no hole
    assert extent(outline) == [[0, 0, 10], [24, 24, 10]]
    np.testing.assert_allclose(swirl.directions, unit(np.cross([0, 0, 1], swirl.points - [12, 12, 10])), atol=1e-9)
    p.nodal_forces *= -1  # what the array holds counts, also after a call of torque
    (swirl,) = read(p).loads
    assert not read(p).turns
    np.testing.assert_allclose(swirl.directions, unit(np.cross([0, 0, -1], swirl.points - [12, 12, 10])), atol=1e-9)
    # Beside an even load, which looks as it always does
    p, x, y, _ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax", where=x < 12), (0, 0, 100))
    p.force(p.domain.faces("zmax", where=x > 12), total=(0, 0, -5))
    swirl, push = sorted(read(written(p)).loads, key=lambda load: load.points[:, 0].mean())
    assert push.push and len(push.points) == 12 and extent(push.outlines[0])[1] == [24, 24, 10]
    assert swirl.line is push.line is None and extent(swirl.outlines[0])[0] == [0, 0, 10]
    # A push that turns as well
    p, *_ = block(24, 24, 10)
    p.torque(p.domain.faces("zmax"), (0, 0, 100))
    p.force(p.domain.faces("zmax"), total=(0, 0, -5))
    loads = read(written(p)).loads
    assert all(load.line is None for load in loads) and sum(len(load.outlines) for load in loads) == 1
    for load in loads:
        at = np.round(load.points).astype(int)
        np.testing.assert_allclose(load.directions, unit(p.nodal_forces[at[:, 1], at[:, 0], 10]), atol=1e-9)
        assert load.push == bool(load.directions[0, 2] < -0.45)


def test_no_force_gets_lost_beside_a_swirl():
    """Not one on a single node in it, whatever its direction, nor a rim next to it."""
    p, x, y, _ = block(40, 40, 8)
    p.torque(p.domain.faces("zmax", where=np.hypot(x - 20, y - 20) < 9), (0, 0, 1))
    usual = np.median(np.linalg.norm(p.nodal_forces[p.nodal_forces.any(-1)], axis=1))
    for at in ((20, 20), (24, 22), (27, 24), (29, 20)):
        for way in np.r_[np.eye(3), -np.eye(3), unit([[1, 1, 0], [1, 0, -1]])]:
            q = written(p)
            q.nodal_forces[at[1], at[0], 8] += 30 * usual * way
            loads = read(q).loads
            found = [load.directions @ way > 0.9 for load in loads if (load.points == [*at, 8]).all(1).any()]
            assert any(some.any() for some in found) and all(load.line is None for load in loads)
    # Nor one on a few nodes in it, which looks like an even load on the squares between them
    for much in (30, 600):
        q = written(p)
        q.nodal_forces[13:16, 22:24, 8, 2] -= much * usual
        (push,) = [load for load in read(q).loads if load.push and load.directions[0, 2] < -0.9]
        assert (np.abs(push.points - [22.5, 14, 8]) <= [0.5, 1, 0]).all()
    q = written(p)
    q.nodal_forces[[0, -1], :, 8, 2] = q.nodal_forces[:, [0, -1], 8, 2] = -usual
    assert any(load.line is not None and load.push for load in read(q).loads)
    # Nor one along an edge of it. Near the corners it points almost as the swirl does.
    y, x = np.indices((25, 25)) - 12.0
    for way in (*np.eye(3), -np.eye(3)[0], -np.eye(3)[1]):
        for much in (2, 4, 20):
            p, *_ = block(24, 24, 10)
            f = p.nodal_forces[:, :, 10]
            f[..., 0], f[..., 1] = -y, x
            f[0] += 9 * much * way
            swirl, *edge = read(p).loads
            points, ways = (np.concatenate([getattr(load, name) for load in edge]) for name in ("points", "directions"))
            assert len(points) > 2 and (points[:, 1] == 0).all() and (swirl.points[:, 1] > 0).all()
            assert ((ways * unit(f[0, np.round(points[:, 0]).astype(int)])).sum(1) > 0.95).all()


@pytest.mark.parametrize("shape", ["ring", "thin ring", "open ring", "frame"])
def test_a_swirl_on_a_ring_goes_around_it(shape):
    p, x, y, _ = block(60, 60, 6)
    away = np.hypot(x - 30, y - 30)
    where = {
        "ring": np.abs(away - 20) < 3,
        "thin ring": np.abs(away - 19.5) < 0.8,
        "open ring": (np.abs(away - 20) < 2) & (x < 40),
        "frame": np.abs(np.maximum(np.abs(x - 30), np.abs(y - 30)) - 20) < 1,
    }[shape]
    p.torque(p.domain.faces("zmax", where=where), (0, 0, 1))
    (load,) = read(written(p)).loads
    assert load.line is None and 5 <= len(load.points) <= 12 and load.outlines
    assert np.ptp(np.arctan2(*(load.points[:, 1::-1] - 30).T)) > 4  # not on one side only


def test_a_swirl_is_one_load_wherever_it_turns():
    """Its middle may lie beside a node, which has hardly any force, or outside the face. A mapped
    load may be a little rough."""
    rng = np.random.default_rng(0)
    for i in range(60):
        p, *_ = block(24, 24, 10)
        y, x = np.indices((25, 25))
        a, b = rng.uniform(-4, 28, 2)
        f = np.stack([b - y, x - a, np.full(x.shape, i % 3 * 3.0)], -1)
        p.nodal_forces[:, :, 10] = f * (1 + 0.03 * (i % 2) * rng.normal(size=f.shape))
        loads = read(p).loads
        assert all(load.line is None for load in loads) and sum(len(load.outlines) for load in loads) == 1
        assert sum(len(load.points) for load in loads) in range(9, 17)


def test_a_thin_plate_shows_a_swirl_on_both_sides():
    p, *_ = block(24, 24, 1)
    y, x = np.indices((25, 25)) - 12.0
    p.fixed_dofs[:] = False
    p.nodal_forces[..., 0], p.nodal_forces[..., 1] = -y[..., None], x[..., None]
    below, above = sorted(read(p).loads, key=lambda load: load.points[0, 2])
    for load, z in ((below, 0), (above, 1)):
        assert load.line is None and len(load.points) in range(9, 17) and (load.points[:, 2] == z).all()


def test_forces_that_turn_along_a_face():
    """They are the same across it, but they are no load on strips."""
    p, *_ = block(40, 24, 8)
    t = np.arange(41) / 8
    p.nodal_forces[:, :, 8, 0], p.nodal_forces[:, :, 8, 2] = np.sin(t), -np.cos(t)
    loads = read(p).loads
    assert all(load.line is None for load in loads) and len(loads) == 2  # one pushes and one pulls
    for load in loads:
        np.testing.assert_allclose(load.directions, unit(p.nodal_forces[0, load.points[:, 0].astype(int), 8]), atol=1e-9)


def test_forces_of_very_different_size():
    p, *_ = block(60, 60, 6)
    y, x = np.indices((61, 61)) - 30
    size = np.exp(-(x**2 + y**2) / 32)  # a vortex that fades to nothing
    p.nodal_forces[:, :, -1, 0], p.nodal_forces[:, :, -1, 1] = -y * size, x * size
    (load,) = read(p).loads
    assert load.line is None and len(load.points) >= 4
    assert np.linalg.norm(load.points[:, :2] - 30, axis=1).max() < 20  # where there is a force to speak of
    p, *_ = block(24, 24, 10)
    top = p.domain.faces("zmax")
    p.torque(top, (0, 0, 1))
    p.torque(top, (0, 0, -1))
    p.nodal_forces[3, 3, 10, 2] = -1  # beside what rounding left of the others
    assert any(load.push and (load.points == [3, 3, 10]).all(1).any() for load in read(p).loads)


def test_forces_in_the_volume_stay_as_they_are():
    p, *_ = block(16, 16, 16)
    y, x, _ = np.indices((17, 17, 17)) - 8
    p.nodal_forces[..., 0], p.nodal_forces[..., 1] = x, y  # the pull of a turning part
    assert len(read(p).loads) < 40


def test_even_forces_look_alike_however_they_came():
    """Nothing but a swirl may change where forces are written by hand."""
    ways = [(0, 0, -1), (0.87, 0, -0.5), (0.87, 0, 0.5), (0, 1, 0), (0, 0, 1)]
    for seed in range(40):
        rng = np.random.default_rng(seed)
        p, x, y, _ = block(24, 24, 10)
        wide = rng.uniform(1.5, 8)
        for k, way in enumerate(rng.permutation(ways)[: rng.integers(1, 5)]):
            where = [np.abs(x - 4 - k * wide) < wide / 2, np.hypot(x - 6 * k, y - 12) < wide, y > 5 * k][seed % 3]
            if where.any():
                p.force(p.domain.faces("zmax", where=where), total=way * where[..., -1].sum())
        same_marks(read(p), read(written(p)))


def test_torques_of_random_problems():
    """Any mix of loads on parts of a face: a curved arrow for every torque, and every straight
    arrow on its own load."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        p, x, y, _ = block(24, 24, 10)
        torques, pushed = [], np.zeros(x.shape[:2], bool)
        for _ in range(rng.integers(1, 5)):
            a, b, r = *rng.uniform(2, 22, 2), rng.uniform(2, 14)
            away = np.hypot(x - a, y - b)
            where = [away < r, np.abs(away - r) < 2, x < a, (x < a) | (y < b), np.abs(x - a) < r / 3, y > 0][rng.integers(6)]
            if where[..., -1].sum() < 4:
                continue
            top = p.domain.faces("zmax", where=where)
            if rng.random() < 0.6:
                torques.append((top, rng.normal(size=3) * [rng.random() < 0.3, rng.random() < 0.3, 1]))
                p.torque(*torques[-1])
            else:
                p.force(top, total=rng.choice([-1, 1]) * np.eye(3)[rng.integers(3)] * 10.0 ** rng.integers(-3, 3))
                pushed |= where[..., -1]
        c = read(p)
        assert len(c.turns) == len({top.nodes.tobytes() for top, _ in torques})
        for top, moment in torques:
            turn = min(c.turns, key=lambda turn: np.linalg.norm(turn.centre - top.centroid) - turn.axis @ unit(moment))
            np.testing.assert_allclose(turn.centre, top.centroid, atol=1e-9)
            assert turn.radius >= 0.6 * 0.06 * 24 and turn.outlines
            assert all((ring[:, 2] == 10).all() for ring in turn.outlines)
        near = incident_nodes(pushed[..., None])[..., 0]
        for load in c.loads:
            at = np.round(load.points).astype(int)
            on = binary_dilation(near, np.ones((3, 3)))[at[:, 1], at[:, 0]] | (load.points[:, 2] < 10)
            assert on.all()
