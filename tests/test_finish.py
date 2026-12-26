"""Parts trimmed with the drawn shape, and what they weigh and how far they give."""

import itertools
import json
import warnings
from dataclasses import replace

import numpy as np
import pytest
import trimesh
from scipy.ndimage import gaussian_filter

import pytopo3d as topo
from pytopo3d.finish import _short

warnings.filterwarnings("ignore", message="Setting the shape", category=DeprecationWarning)


def boolean(kind, *meshes):
    return getattr(trimesh.boolean, kind)(list(meshes), engine="manifold")


def rod(radius, start, end, sections=64):
    return trimesh.creation.cylinder(radius, segment=[start, end], sections=sections)


def plate():
    """40 x 24 x 9 with two holes along z, away from the origin."""
    body = trimesh.creation.box(bounds=[[0, 0, 0], [40, 24, 9]])
    holes = [rod(r, (x, 12, -1), (x, 12, 10)) for x, r in ((8, 3.3), (31, 4.1))]
    return boolean("difference", body, *holes).apply_translation((100, -30, 7))


@pytest.fixture
def drawn(tmp_path):
    """Read the plate as a problem that is held on the left and pulled down on the right."""

    def read(pitch=1.7):
        path = tmp_path / f"plate-{pitch}.stl"
        plate().export(path)
        part = topo.load_stl(path, pitch=pitch)
        problem = topo.Problem(part, volume_fraction=0.9)
        problem.fix(part.faces("xmin"))
        problem.force(part.faces("xmax"), total=(0, 0, -10), preserve=False)
        return problem

    return read


@pytest.fixture
def save(tmp_path):
    """Save a design and check what holds for every part. Returns mesh, file and warnings."""
    count = 0

    def run(problem, density, **options):
        nonlocal count
        count += 1
        path = tmp_path / f"part-{count}.stl"
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always", UserWarning)
            mesh = topo.export_part(problem, density, path, **options)
        assert mesh.is_volume and trimesh.load(path).is_volume
        return mesh, path, [str(w.message) for w in told if w.category is UserWarning]

    return run


def box_problem(x=20, y=10, z=10):
    box = topo.Box(x, y, z)
    problem = topo.Problem(box, volume_fraction=0.9)
    problem.fix(box.faces("xmin"))
    problem.force(box.faces("xmax"), total=(0, 0, -1), preserve=False)
    return problem


# The part -----------------------------------------------------------------------------


@pytest.mark.parametrize("pitch", [3.1, 1.7, 1.3])
def test_a_full_design_is_the_drawn_part(drawn, save, pitch):
    problem = drawn(pitch)
    mesh, _, told = save(problem, problem.domain.inside.astype(float))
    assert not told
    assert mesh.volume == pytest.approx(plate().volume, rel=2e-4)
    np.testing.assert_allclose(mesh.bounds, plate().bounds, atol=1e-4)


@pytest.mark.parametrize("pitch", [3.1, 1.7])
def test_kept_faces_and_holes_are_exact(drawn, save, pitch):
    problem = drawn(pitch)
    x = problem.domain.origin[0] + (np.indices(problem.domain.shape)[1] + 0.5) * pitch
    rho = np.where(x < 116, 1.0, 0.0) * problem.domain.inside
    rho[:, :, :2] = problem.domain.inside[:, :, :2]
    mesh, _, _ = save(problem, rho)
    # The left part is full, so it must be the drawn one. Nothing may lie outside.
    left = trimesh.creation.box(bounds=[[99, -31, 6], [114, 0, 20]])
    full, new = boolean("intersection", plate(), left), boolean("intersection", mesh, left)
    assert new.volume == pytest.approx(full.volume, rel=2e-4)
    assert boolean("difference", mesh, plate()).volume < 1e-6 * full.volume


def test_only_the_density_decides(drawn, save):
    """The list of kept cells steers the solver. The file must not depend on it."""
    problem, other = drawn(), drawn()
    problem.solid_mask[:4, :6] = problem.domain.inside[:4, :6]
    rho = np.where(problem.solid_mask, 1.0, 0.3) * problem.domain.inside
    rho[:, 3:, 1] = problem.domain.inside[:, 3:, 1]
    first, second = save(problem, rho)[0], save(other, rho)[0]
    # manifold3d 3.0 can split a face in another way on a busy machine.
    assert first.volume == pytest.approx(second.volume, rel=1e-9)
    np.testing.assert_allclose(first.bounds, second.bounds, atol=1e-6)


def test_loose_pieces_are_left_out_and_cavities_stay(save):
    problem = box_problem()
    rho = np.zeros(problem.domain.shape)
    rho[:3] = 1
    rho[7:9, 8:11, 7:9] = 1  # nothing touches this crumb
    problem.solid_mask[8, 9, 8] = True  # not even if a cell of it should be kept
    mesh, _, told = save(problem, rho)
    assert told == ["Left out 1 loose piece of 9.19 mm³ that no load or support touches"]
    assert mesh.bounds[1, 1] < 4
    rho = np.ones(problem.domain.shape)
    rho[3:7, 5:15, 3:7] = 0
    mesh, _, told = save(problem, rho)
    assert not told and 1800 < mesh.volume < 1870


def test_a_cavity_goes_with_the_piece_around_it(save):
    """A loose frame runs around a held block. Both have a cavity in the box of the frame."""
    problem = topo.Problem(topo.Box(20, 20, 9), volume_fraction=0.9)
    problem.fixed_dofs[10, 10, 9] = True
    problem.nodal_forces[10, 11, 9] = (0, 0, -1)
    rho = np.zeros(problem.domain.shape)
    rho[1:19, 1:19, 1:8] = 1
    rho[5:15, 5:15] = 0
    rho[6:14, 6:14] = 1
    solid = rho.copy()
    rho[2:4, 6:14, 3:6] = 0  # in the frame
    rho[8:12, 8:12, 3:6] = 0  # in the block
    mesh, _, told = save(problem, rho)
    assert len(told) == 1 and told[0].startswith("Left out 1 loose piece")
    solid[:, :5] = solid[:, 15:] = solid[:5] = solid[15:] = 0
    full, _, _ = save(problem, solid)
    np.testing.assert_allclose(mesh.bounds, full.bounds)
    assert mesh.volume == pytest.approx(full.volume - 4 * 4 * 3, abs=6)
    assert sorted(m.volume > 0 for m in mesh.split(only_watertight=False)) == [False, True]


def test_a_loose_shell_around_a_held_block_is_left_out(save):
    problem = topo.Problem(topo.Box(20, 20, 20), volume_fraction=0.9)
    problem.fixed_dofs[10, 10, 8] = True
    problem.nodal_forces[10, 10, 12] = (0, 0, -1)
    away = abs(np.indices(problem.domain.shape) + 0.5 - 10).max(0)
    mesh, _, told = save(problem, (away < 3) | (away > 7))
    assert len(told) == 1 and told[0].startswith("Left out 1 loose piece")
    np.testing.assert_allclose(mesh.bounds, [[7] * 3, [13] * 3], atol=0.01)


@pytest.mark.parametrize("gap", [(10, 11), (10.2, 10.9)])
def test_an_empty_wall_beside_a_gap_keeps_no_skin(save, tmp_path, gap):
    """The cells in the gap are as near to the full wall as to the empty one."""
    low, high = gap
    slot = trimesh.creation.box(bounds=[[low, -1, 2], [high, 13, 15]])
    walls = boolean("difference", trimesh.creation.box(bounds=[[0, 0, 0], [21, 12, 14]]), slot)
    walls.export(tmp_path / "walls.stl")
    part = topo.load_stl(tmp_path / "walls.stl", pitch=1)
    problem = topo.Problem(part, volume_fraction=0.9)
    problem.fix(part.faces("zmin"))
    rho = part.inside.astype(float)
    rho[:, :10, 4:] = 0
    mesh, _, told = save(problem, rho)
    assert not told
    above = mesh.vertices[mesh.vertices[:, 2] > 5]
    assert above[:, 0].min() == pytest.approx(high) and above[:, 0].max() == pytest.approx(21)
    rho[4:8, 7:10, 8:11] = 1  # hangs in the air, and only a skin could hold it
    again, _, told = save(problem, rho)
    assert len(told) == 1 and "Left out 1 loose piece" in told[0]
    assert again.volume == pytest.approx(mesh.volume)


def test_a_design_that_nothing_touches_is_reported(save):
    """Every piece stays in the file, since none is more loose than another."""
    problem, rho = box_problem(), np.zeros((10, 20, 10))
    rho[4:7, 8:11, 4:7] = 1
    mesh, _, told = save(problem, rho)
    assert told == ["No load or support touches the design"]
    rho[4:7, 13:15, 4:7] = 1
    more, _, told = save(problem, rho)
    assert told == ["No load or support touches the design", "The part is in 2 separate pieces"]
    assert more.volume > 1.5 * mesh.volume


def test_a_warning_names_the_line_that_calls(tmp_path):
    problem = box_problem(8, 4, 4)
    rho = np.ones(problem.domain.shape)
    rho[:, 3:5] = 0
    result = replace(topo.optimize(problem, topo.OptimizationSettings(maxloop=1)), density=rho)
    with pytest.warns(UserWarning, match="in 2 separate pieces") as told:
        topo.export_part(problem, rho, tmp_path / "a.stl")
        result.export_part(tmp_path / "b.stl")
    assert [w.filename for w in told if "pieces" in str(w.message)] == [__file__] * 2


@pytest.mark.parametrize("node", [(5, 20, 5), (5, 16, 5)])
def test_a_load_far_from_every_corner_holds_a_piece(save, node):
    """In the middle of a large face, and deep inside."""
    problem = topo.Problem(topo.Box(20, 10, 10), volume_fraction=0.9)
    problem.fix(problem.domain.faces("xmin"))
    problem.nodal_forces[node] = (0, 0, -1)
    rho = np.ones(problem.domain.shape)
    rho[:, 7:11] = 0
    mesh, _, told = save(problem, rho)
    assert told == ["The part is in 2 separate pieces"]
    assert mesh.body_count == 2


def test_samples_on_the_cutoff_leave_no_gap(save):
    problem = box_problem()
    rho = np.ones(problem.domain.shape)
    rho[2:8, 5:15, 2:8] = 0.5
    rho[4, 7:9, 4] = 0
    save(problem, rho)
    # They count as material, like in the summary of a density array.
    assert save(problem, np.full(problem.domain.shape, 0.5))[0].volume == pytest.approx(2000)


def test_full_and_empty_cells_in_any_order_leave_no_gap(save):
    """Every way to fill 2 x 2 x 2 cells, and a strut as wide as the hole it crosses."""
    box = topo.Box(2, 2, 2)
    problem = topo.Problem(box, volume_fraction=1.0)
    problem.fixed_dofs[:] = True
    for cells in itertools.product((0.0, 1.0), repeat=8):
        if any(cells):
            mesh, _, _ = save(problem, np.reshape(cells, box.shape))
            assert mesh.volume == pytest.approx(sum(cells), rel=0.35)
    problem = box_problem(20, 12, 4)
    drawn = boolean("difference", trimesh.creation.box(bounds=[[0, 0, 0], [20, 12, 4]]),
                    rod(2, (10, 6, -1), (10, 6, 5)))
    rho = np.zeros(problem.domain.shape)
    rho[4:8] = rho[:, :3] = rho[:, -3:] = 1
    save(problem, rho, trim_to=drawn)


def test_a_part_that_touches_itself_is_reported(tmp_path):
    """Two bars meet along a line. Cut to one length, they share an edge in the file."""
    bars = [[[0, 0, 0], [8, 4, 4]], [[1, 4, 4], [8, 8, 8]]]
    path = tmp_path / "bars.stl"
    trimesh.util.concatenate([trimesh.creation.box(bounds=b) for b in bars]).export(path)
    part = topo.load_stl(path, pitch=1)
    problem = topo.Problem(part, volume_fraction=0.9)
    problem.fix(part.faces("xmax"))
    problem.nodal_forces[2, 5, 2] = problem.nodal_forces[6, 5, 6] = (0, 0, -1)
    rho = part.inside * (np.indices(part.shape)[1] > 3.0)
    with pytest.warns(UserWarning, match="open along a line"):
        mesh = topo.export_part(problem, rho, tmp_path / "part.stl")
    assert mesh.volume == pytest.approx(2 * 4 * 4 * 4, rel=1e-3)


def test_trim_to_gives_one_layer_its_width(save, tmp_path):
    layer = topo.Box(20, 1, 10, origin=(0, 14, 0))
    problem = topo.Problem(layer, volume_fraction=0.9)
    problem.fix(layer.faces("xmin"))
    problem.force(layer.faces("xmax"), total=(0, 0, -1), preserve=False)
    block = trimesh.creation.box(bounds=[[0, 0, 0], [20, 30, 10]])
    block = boolean("difference", block, rod(1.7, (-1, 15, 5), (8, 15, 5)))
    mesh, _, _ = save(problem, np.ones(layer.shape), trim_to=block)
    assert mesh.volume == pytest.approx(block.volume, rel=1e-4)
    block.export(tmp_path / "block.stl")
    again, _, _ = save(problem, np.ones(layer.shape), trim_to=tmp_path / "block.stl")
    assert again.volume == pytest.approx(block.volume, rel=1e-4)


def test_trim_to_takes_a_rougher_file_of_the_same_part(save, tmp_path):
    """The flat facets of a bore lie inside the round one, some of them beyond a cell centre."""
    block = trimesh.creation.box(bounds=[[0, 0, 0], [30, 30, 8]])
    fine, rough = (
        boolean("difference", block, rod(6.8, (16.1, 14.3, -1), (16.1, 14.3, 9), sections=n))
        for n in (256, 20)
    )
    fine.export(tmp_path / "fine.stl")
    part = topo.load_stl(tmp_path / "fine.stl", pitch=1.25)
    problem = topo.Problem(part, volume_fraction=0.9)
    problem.fix(part.faces("xmin"))
    problem.force(part.faces("xmax"), total=(0, 0, -1), preserve=False)
    mesh, _, _ = save(problem, part.inside.astype(float), trim_to=rough)
    assert mesh.volume == pytest.approx(rough.volume, rel=1e-4)
    with pytest.raises(ValueError, match="cells that the grid leaves out"):
        save(problem, part.inside.astype(float), trim_to=block)


def test_overlapping_bodies_count_once(save, tmp_path):
    """Three boxes of one file overlap and form a block of 20 x 10 x 10."""
    problem = box_problem()
    ends = [(0, 8), (6, 14), (12, 20)]
    boxes = [trimesh.creation.box(bounds=[[a, 0, 0], [b, 10, 10]]) for a, b in ends]
    trimesh.util.concatenate(boxes).export(tmp_path / "three.stl")
    report = topo.summary(problem, tmp_path / "three.stl")
    assert report["pieces"] == 1 and report["design"]["volume_cm3"] == pytest.approx(2)
    full = np.ones(problem.domain.shape)
    mesh, _, told = save(problem, full, trim_to=tmp_path / "three.stl")
    assert not told and mesh.volume == pytest.approx(2000)
    # An overlap can be too small to hold the centre of a cell.
    pair = [trimesh.creation.box(bounds=b) for b in ([[0, 0, 0], [8, 8, 8]], [[7.9, 2, 2], [16, 6, 6]])]
    trimesh.util.concatenate(pair).export(tmp_path / "pair.stl")
    part = topo.load_stl(tmp_path / "pair.stl", pitch=1)
    problem = topo.Problem(part, volume_fraction=0.9)
    problem.fix(part.faces("xmin"))
    problem.nodal_forces[4, 4, 4] = (0, 0, -1)
    mesh, path, told = save(problem, part.inside.astype(float))
    assert not told and mesh.volume == pytest.approx(8**3 + 8 * 4 * 4)
    assert topo.summary(problem, path)["original"]["volume_cm3"] == pytest.approx(0.640)
    # A file with several bodies is a common export. Centres lie in two of them here.
    part = topo.load_stl(tmp_path / "three.stl", pitch=1)
    assert part.inside.shape == (10, 20, 10) and part.inside.all()
    problem = topo.Problem(part, volume_fraction=0.9)
    problem.fix(part.faces("xmin"))
    mesh, _, told = save(problem, full)
    assert not told and mesh.volume == pytest.approx(2000)
    boxes[2].invert()
    trimesh.util.concatenate(boxes[::2]).export(tmp_path / "inside-out.stl")
    with pytest.raises(ValueError, match="closed|inside out"):
        topo.summary(box_problem(), tmp_path / "inside-out.stl")
    boxes[2].invert()
    boxes[0].invert()
    trimesh.util.concatenate([boxes[0], *boxes[1:]]).export(tmp_path / "inside-out.stl")
    with pytest.raises(ValueError, match="Inconsistent"):
        topo.load_stl(tmp_path / "inside-out.stl", pitch=1)


@pytest.mark.parametrize("low", [5, 10])
def test_a_cavity_stays_with_the_body_around_it(save, tmp_path, low):
    """A bar through the block covers one corner of the cavity, either the first or another one."""
    pore = trimesh.creation.box(bounds=[[7] * 3, [13] * 3])
    pore.invert()
    block = trimesh.creation.box(bounds=[[0] * 3, [20] * 3])
    bar = trimesh.creation.box(bounds=[[low, low, 0], [low + 5, low + 5, 20]])
    path = tmp_path / "bodies.stl"
    trimesh.util.concatenate([block, pore, bar]).export(path)
    problem = box_problem(20, 20, 20)
    right = 20**3 - 6**3 + 3 * 3 * 6
    assert topo.summary(problem, path)["design"]["volume_cm3"] == pytest.approx(right / 1000)
    mesh, _, _ = save(problem, np.ones(problem.domain.shape), trim_to=path)
    assert mesh.volume == pytest.approx(right)


def test_a_wrong_shape_is_noticed(save):
    problem = box_problem()
    full = np.ones(problem.domain.shape)
    inch = trimesh.creation.box(extents=(0.8, 0.4, 0.4))
    with pytest.raises(ValueError, match="Check its place and unit"):
        save(problem, full, trim_to=inch)
    aside = trimesh.creation.box(bounds=[[0, -5, 0], [20, 5, 10]])
    with pytest.raises(ValueError, match="cuts off 50% of the design"):
        save(problem, full, trim_to=aside)
    _, _, told = save(problem, full, trim_to=aside.apply_translation((0, 4, 0)))
    assert told == ["trim_to cuts off 10% of the design. Check its place and unit"]
    half = topo.Problem(np.indices((10, 20, 10))[1] < 10, volume_fraction=0.9)
    with pytest.raises(ValueError, match="Pass it as trim_to$"):
        save(half, half.domain.inside.astype(float))
    with pytest.raises(ValueError, match="1000 cells that the grid leaves out"):
        save(half, half.domain.inside.astype(float), trim_to=trimesh.creation.box(bounds=problem.domain.bounds))
    in_mm = trimesh.creation.box(extents=(200, 100, 100))
    with pytest.raises(ValueError, match="along x, y and z. Check its unit"):
        save(problem, full, trim_to=in_mm)
    floor = trimesh.creation.box(bounds=[[-9e3, 0, 0], [9e3, 9e3, 10]])
    with pytest.raises(ValueError, match="far larger"):
        save(problem, full, trim_to=floor)
    # Most of a block can be excluded, so that the part fills the smaller share of it.
    corner = box_problem()
    corner.exclude((np.indices((10, 20, 10))[:2] >= 3).all(0))
    angle = trimesh.creation.box(bounds=[[3, 3, -1], [21, 11, 11]])
    angle = boolean("difference", trimesh.creation.box(bounds=corner.domain.bounds), angle)
    mesh, _, _ = save(corner, 1.0 - corner.excluded, trim_to=angle)
    assert mesh.volume == pytest.approx(2000 - 17 * 7 * 10)
    sheet = trimesh.Trimesh([[0, 0, 0], [9, 0, 0], [0, 9, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="one closed surface"):
        save(problem, full, trim_to=sheet)


def test_a_reloaded_problem_needs_the_part_again(drawn, save, tmp_path):
    """Even if the part fills its grid, since holes narrower than a cell leave no trace."""
    block = box_problem()
    block.save(tmp_path / "block.json")
    loaded = topo.Problem.load(tmp_path / "block.json")
    with pytest.raises(ValueError, match="for a plain block"):
        save(loaded, np.ones(loaded.domain.shape))
    whole = trimesh.creation.box(bounds=loaded.domain.bounds)
    assert save(loaded, np.ones(loaded.domain.shape), trim_to=whole)[0].volume == pytest.approx(2000)
    problem = drawn()
    problem.save(tmp_path / "plate.json")
    loaded, rho = topo.Problem.load(tmp_path / "plate.json"), problem.domain.inside.astype(float)
    assert loaded.domain.part is None and problem.domain.part.is_volume
    with pytest.raises(ValueError, match="trim_to"):
        save(loaded, rho)
    mesh, _, _ = save(loaded, rho, trim_to=tmp_path / "plate-1.7.stl")
    assert mesh.volume == pytest.approx(plate().volume, rel=2e-4)


def test_what_export_part_refuses(tmp_path):
    problem = box_problem()
    full = np.ones(problem.domain.shape)
    with pytest.raises(ValueError, match="as .stl"):
        topo.export_part(problem, full, tmp_path / "part.obj")
    with pytest.raises(ValueError, match="threshold"):
        topo.export_part(problem, full, tmp_path / "part.stl", threshold=1)
    with pytest.raises(ValueError, match="no material"):
        topo.export_part(problem, 0.2 * full, tmp_path / "part.stl")
    assert not list(tmp_path.iterdir())
    half = np.where(np.indices(full.shape)[1] < 10, 1.0, 0.0)
    low = topo.export_part(problem, half, tmp_path / "low.stl", threshold=1e-4)
    assert 1000 < low.volume < 1101
    topo.export_part(problem, full, tmp_path / "part.stl")
    with pytest.raises(FileExistsError):
        topo.export_part(problem, full, tmp_path / "part.stl")


@pytest.mark.parametrize("seed", range(12))
def test_random_parts(save, tmp_path, seed):
    """Turned bodies with holes, any pitch, and densities with and without a projection."""
    g = np.random.default_rng(seed)
    size = g.uniform(20, 50, 3)
    body = trimesh.creation.box(bounds=[[0, 0, 0], size])
    turned = trimesh.creation.box(extents=g.uniform(10, 40, 3))
    turned.apply_transform(trimesh.transformations.random_rotation_matrix(g.random(3)))
    body = boolean("union", body, turned.apply_translation(size * g.uniform(0.2, 0.8, 3)))
    axis = int(g.integers(3))
    ends = np.tile(size * g.uniform(0.3, 0.7, 3), (2, 1))
    ends[:, axis] = -99, 199
    body = boolean("difference", body, rod(g.uniform(1.5, 5), *ends))
    body.apply_translation(g.uniform(-50, 50, 3)).export(tmp_path / "body.stl")
    part = topo.load_stl(tmp_path / "body.stl", pitch=g.uniform(1.7, 4.5))
    rho = gaussian_filter(g.random(part.shape), g.uniform(0.6, 2.5))
    rho = (rho - rho.min()) / np.ptp(rho)
    if seed % 2:
        rho = np.clip(0.5 + np.tanh(16 * (rho - np.median(rho))) / 2, 0, 1)
    problem = topo.Problem(part, volume_fraction=1.0)
    problem.fixed_dofs[0] = True
    problem.nodal_forces[-1, ..., 2] = -1
    mesh, _, _ = save(problem, rho * part.inside)
    assert boolean("difference", mesh, body).volume < 1e-6 * body.volume


# What it weighs and how far it gives --------------------------------------------------


def bar(force=(100.0, 0, 0)):
    """20 x 4 x 4 mm that only stretches, since the Poisson ratio is zero."""
    box = topo.Box(20, 4, 4, pitch=2)
    problem = topo.Problem(box, volume_fraction=0.9, material=topo.Material(1000, 0.0))
    problem.fix(box.faces("xmin"), axes="x")
    problem.fix(box.faces("ymin"), axes="y")
    problem.fix(box.faces("zmin"), axes="z")
    problem.force(box.faces("xmax"), total=force, preserve=False)
    return problem


@pytest.mark.parametrize("matrix_free", [None, False])
def test_a_stretched_bar(tmp_path, matrix_free):
    problem = bar()
    path = tmp_path / "bar.stl"
    topo.export_part(problem, np.ones(problem.domain.shape), path)
    report = topo.summary(problem, path, g_per_cm3=2.5, matrix_free=matrix_free)
    longer = 100 * 20 / (1000 * 16)
    assert report["design"]["deflection"] == pytest.approx(longer, rel=1e-7)
    assert report["design"]["largest_displacement"] == pytest.approx(longer, rel=1e-7)
    assert report["design"]["largest_displacement_at"][0] == 20
    assert report["design"]["volume_cm3"] == pytest.approx(0.32)
    assert report["design"]["weight_g"] == pytest.approx(0.8)
    assert "original" not in report and report["pieces"] == 1
    json.dumps(report)
    # Half of the length at a density below the cutoff leaves nothing that holds the load.
    rho = np.ones(problem.domain.shape)
    rho[:, 5:] = 0.4
    report = topo.summary(problem, rho, matrix_free=matrix_free)
    assert report["notes"] == ["The design does not carry the load to a support."]
    assert set(report["design"]) == {"volume_cm3"}


def test_a_face_through_the_centres_counts_whichever_way_it_points(tmp_path):
    """The lower and the upper half of a bar 10 high both have half a layer of 2 mm cells."""
    beam = topo.Box(80, 10, 10, pitch=2)
    problem = topo.Problem(beam, volume_fraction=0.9, material=topo.Material(2000, 0.3))
    problem.fix(beam.faces("xmin"))
    deflections = []
    for low, nodes in ((0, slice(0, 3)), (5, slice(3, 6))):
        path = tmp_path / f"half-{low}.stl"
        trimesh.creation.box(bounds=[[0, 0, low], [80, 10, low + 5]]).export(path)
        problem.nodal_forces[:] = 0
        problem.nodal_forces[:, -1, nodes, 2] = -1 / 18
        deflections.append(topo.summary(problem, path)["design"]["deflection"])
    assert deflections[0] == pytest.approx(deflections[1])


def test_a_file_far_from_the_origin_still_fits_its_grid(save):
    """An STL rounds 12,000.1 mm by 0.002 of these cells."""
    box = topo.Box(4, 2, 2, pitch=0.2, origin=(12000.1, 0, 0))
    problem = topo.Problem(box, volume_fraction=0.9)
    problem.fix(box.faces("xmin"))
    problem.force(box.faces("xmax"), total=(0, 0, -1))
    _, path, _ = save(problem, np.ones(box.shape))
    assert "deflection" in topo.summary(problem, path)["design"]


def test_a_sag_needs_one_direction():
    problem = bar()
    problem.nodal_forces[0, 5, 0] = (0, 3, 0)
    report = topo.summary(problem, np.ones(problem.domain.shape))
    assert "deflection" not in report["design"] and report["design"]["largest_displacement"] > 0


@pytest.mark.parametrize("matrix_free", [True, False])
def test_the_displacement_does_the_work(matrix_free):
    """F.u is the compliance, for the solver's own numbering of the nodes."""
    from pytopo3d.core.optimizer import _boundary, _evaluator

    problem = box_problem(6, 4, 5)
    problem.nodal_forces[1, 3, 2] = (0.3, -0.7, 0.4)
    d = problem.domain
    _, _, ndof, F, free, _ = _boundary(
        *d.dimensions, None, None, None, None,
        nodal_forces=problem.nodal_forces, fixed_dofs=problem.fixed_dofs,
    )
    ev, _ = _evaluator(
        d.shape, 1.0, np.zeros(d.shape, bool), None, ndof, F, free, False, matrix_free=matrix_free
    )
    rho = 0.2 + 0.8 * np.random.default_rng(3).random(d.shape)
    work = ev.evaluate(rho, 3.0)[0]
    u = ev.displacement()
    assert u.shape == problem.nodal_forces.shape
    assert (u * problem.nodal_forces).sum() == pytest.approx(work, rel=1e-8)
    assert not u[problem.fixed_dofs].any()


def test_the_summary_compares_with_the_original(drawn, save):
    problem = drawn()
    x = np.indices(problem.domain.shape)[1]
    rho = problem.domain.inside * np.where((x < 6) | (x == x.max()), 1.0, 0.0)
    rho[:, :, :2] = problem.domain.inside[:, :, :2]  # a floor joins both ends
    problem.solid_mask[:, :, 3] = problem.domain.inside[:, :, 3]
    mesh, path, _ = save(problem, rho)
    report = topo.summary(problem, path, g_per_cm3=2)
    assert report["original"]["volume_cm3"] == pytest.approx(plate().volume / 1000)
    assert report["design"]["volume_cm3"] == pytest.approx(mesh.volume / 1000)
    assert report["design"]["deflection"] > 1.5 * report["original"]["deflection"]
    assert report["outside_original_cm3"] < 1e-8
    missing = np.count_nonzero(problem.solid_mask & (rho == 0))
    assert report["missing_kept_cells"] == missing > 0
    text = str(report)
    assert text.splitlines()[0].startswith(f"{path.name}: one closed piece, 40 × 24 × 9 mm")
    assert f"{missing} of the {problem.solid_mask.sum()} cells to keep are empty." in text
    assert "every hole is open to its drawn size" in text and "the 1.7 mm grid" in text
    thick = mesh.copy()
    thick.apply_translation((0, 0, -0.5))
    thick.export(path.with_name("moved.stl"))
    report = topo.summary(problem, path.with_name("moved.stl"))
    assert report["outside_original_cm3"] > 0.1 and "deflection" not in report["design"]
    assert "outside the original part" in str(report) and "beyond the grid" in str(report)
    rho[:, 5:15] = 0
    text = str(topo.summary(problem, rho))
    assert "does not carry the load" in text
    assert [line.split()[-1] for line in text.splitlines() if line.startswith("deflection")] == ["-"]


def test_a_part_with_gaps_has_no_volume(drawn):
    """A CAD kernel can fail to mesh a face. The cells of the grid are still known."""
    problem = drawn()
    torn = problem.domain.part.copy()
    torn.update_faces(np.arange(len(torn.faces)) > 0)
    problem.domain.part = torn
    report = topo.summary(problem, problem.domain.inside * 1.0, g_per_cm3=2)
    assert "volume_cm3" not in report["original"] and report["original"]["deflection"] > 0
    assert "has gaps" in str(report) and str(report).splitlines()[3].split()[1] == "-"


@pytest.mark.parametrize("third", [0.4979, 0.4999])
@pytest.mark.parametrize("kind", ["box", "part", "reloaded"])
def test_a_file_has_the_cells_of_its_density(drawn, save, tmp_path, kind, third):
    """The third layer lies just below the cutoff, so its centres almost touch the surface."""
    problem, options = box_problem() if kind == "box" else drawn(), {}
    problem.nodal_forces[:] = 0
    problem.nodal_forces[5, -1, 1] = (0, 0, -1)
    if kind == "reloaded":
        problem.save(tmp_path / "problem.json")
        problem, options = topo.Problem.load(tmp_path / "problem.json"), {"trim_to": plate()}
    rho = np.zeros(problem.domain.shape)
    rho[:, :, :2], rho[:, :, 2] = 1, third
    rho *= problem.domain.inside
    _, path, _ = save(problem, rho, **options)
    thin, full = topo.summary(problem, rho), topo.summary(problem, problem.domain.inside * 1.0)
    assert topo.summary(problem, path)["design"]["deflection"] == pytest.approx(thin["design"]["deflection"])
    assert thin["design"]["deflection"] > 3 * full["design"]["deflection"]


def test_result_shortcuts(tmp_path):
    problem = box_problem(8, 4, 4)
    result = topo.optimize(problem, topo.OptimizationSettings(maxloop=2))
    mesh = result.export_part(tmp_path / "part.stl", threshold=0.4)
    assert mesh.is_volume
    assert "one closed piece" in str(result.summary(tmp_path / "part.stl", g_per_cm3=1.24))
    assert "density of at least 0.5" in str(result.summary())
    with pytest.raises(ValueError, match="positive"):
        result.summary(g_per_cm3=0)


def test_numbers_are_short():
    values = [0, 1234.5, 156.5, 0.8126, 0.0081347, 3.2e-9]
    assert [_short(v) for v in values] == ["0", "1,234", "156", "0.813", "0.00813", "3.2e-09"]
