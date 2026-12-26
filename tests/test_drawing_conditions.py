"""The marks that topo.draw reads from the arrays of a problem."""

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

import pytopo3d as topo
from pytopo3d.drawing import surface
from pytopo3d.drawing.conditions import read
from pytopo3d.drawing.outline import unit
from pytopo3d.drawing.picture import Picture
from pytopo3d.utils.assembly import incident_nodes
from tests.test_drawing import beam, lesson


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
    rng, turn, near = np.random.default_rng(4), lambda a: np.moveaxis(a, 0, 1), np.ones((3, 3, 3))
    for _ in range(250):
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
