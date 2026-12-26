"""Rules for the shape: their gradients, and that the designs keep them."""

import numpy as np
import pytest

from pytopo3d.core._matrix_free_cpu import Cone
from pytopo3d.core.printing import PrintFilter, support_cells, unsupported
from pytopo3d.core.shaping import Shaping, sharpen

SHAPE = (6, 5, 7)  # y, x, z


def shaping(rng, symmetric="", extruded="", upward=None, r=1.8):
    void, solid = rng.random(SHAPE) < 0.08, rng.random(SHAPE) < 0.08
    for axis in (1, 0):
        void, solid = void | np.flip(void, axis), solid | np.flip(solid, axis)
    if extruded:
        axis = {"x": 1, "y": 0, "z": 2}[extruded]
        void, solid = (np.broadcast_to(m.any(axis=axis, keepdims=True), SHAPE) for m in (void, solid))
    solid = solid & ~void
    H = Cone(SHAPE, r)
    Hs = H @ (~solid).ravel(order="F").astype(float)
    Hs[Hs <= 1e-12] = 1
    return Shaping(H, Hs, void, solid, mirrored=symmetric, extruded=extruded, upward=upward)


@pytest.mark.parametrize(
    "rules",
    [{}, {"symmetric": "xy"}, {"extruded": "y"}, *({"upward": s + a} for s in "+-" for a in "xyz"),
     {"symmetric": "x", "upward": "+z"}],
)
@pytest.mark.parametrize("beta,cut", [(0.0, 0.5), (4.0, 0.5), (4.0, 0.7)])
def test_gradient_by_central_differences(rules, beta, cut):
    rng = np.random.default_rng(5)
    chain = shaping(rng, **rules)
    x = np.where(chain.free, rng.uniform(0.1, 0.9, SHAPE), 0.0)
    weights = rng.normal(size=SHAPE)
    gradient = chain.pull_back(weights, chain(x, beta, cut)[1])
    assert not gradient[~chain.free].any()
    for i in map(tuple, rng.choice(np.argwhere(chain.free), 12, replace=False)):
        up, down = x.copy(), x.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        slope = (weights * (chain(up, beta, cut)[0] - chain(down, beta, cut)[0])).sum() / 2e-6
        assert gradient[i] == pytest.approx(slope, abs=2e-6)


def test_mirrored_and_extruded_designs_are_exactly_alike():
    rng = np.random.default_rng(2)
    x = rng.random(SHAPE)
    rho = shaping(rng, "xy")(x, 4.0)[0]
    np.testing.assert_allclose(rho, np.flip(rho, 0), atol=1e-14)
    np.testing.assert_allclose(rho, np.flip(rho, 1), atol=1e-14)
    rho = shaping(rng, extruded="y")(x, 4.0)[0]
    np.testing.assert_allclose(rho, np.broadcast_to(rho[:1], SHAPE), atol=1e-14)


def test_sharpen_keeps_the_ends_and_the_middle():
    for cut in (0.3, 0.5, 0.75):
        rho, _ = sharpen(np.array([0.0, 1.0]), 8.0, cut)
        np.testing.assert_allclose(rho, [0, 1], atol=1e-12)
    # A higher cut takes material away.
    field = np.linspace(0, 1, 11)
    assert (sharpen(field, 8.0, 0.75)[0] <= sharpen(field, 8.0, 0.5)[0] + 1e-12).all()


def test_a_floating_block_is_not_printed_and_a_slope_of_45_degrees_is():
    cells = np.zeros((9, 12, 8))
    cells[3:6, 2:5, 4:6] = 1  # floats
    for k in range(8):
        cells[3:6, 6 + min(k, 5) // 1 : 8 + min(k, 5), k] = 1 if k < 5 else 0  # leans by one cell a layer
    empty = np.zeros(cells.shape, bool)
    printed = PrintFilter("+z", empty, empty)(cells)[0]
    assert printed[3:6, 2:5].max() < 0.02
    np.testing.assert_allclose(printed[cells.astype(bool) & (np.arange(8) < 4)], 1, atol=0.03)


@pytest.mark.parametrize("seed", range(5))
def test_a_solid_cell_always_has_a_solid_carrier(seed):
    """At the cutoff of 0.5, for any densities. Plenty of cells lie close to it."""
    rng = np.random.default_rng(seed)
    cells = np.clip(rng.normal(0.5, 0.02 if seed < 3 else 0.3, (7, 8, 40)), 0, 1)
    empty = np.zeros(cells.shape, bool)
    printed = PrintFilter("+z", empty, empty)(cells)[0]
    assert not unsupported(printed >= 0.5).any()
    full = np.ones(cells.shape)
    full[..., 0] = 0.49
    assert PrintFilter("+z", empty, empty)(full)[0].max() < 0.5


def test_reserved_material_stays_and_carries():
    cells = np.zeros((5, 5, 6))
    solid = np.zeros(cells.shape, bool)
    solid[1:4, 1:4, 3] = True
    cells[1:4, 1:4, 3:] = 1
    printed = PrintFilter("+z", np.zeros_like(solid), solid)(cells)[0]
    np.testing.assert_allclose(printed[1:4, 1:4, 3:], 1, atol=0.02)
    assert printed[..., :3].max() == 0


def test_a_column_of_kept_cells_stands_on_its_lowest_one():
    """Or the lower edge of a thick pad would be left in mid-air, with the upper cells on their neighbours."""
    kept = np.zeros((5, 9, 7), bool)
    kept[:, 2:, 4:] = True  # a pad three layers thick
    cells = kept.astype(float)
    cells[:, 4:, :4] = 1  # carried but for its first two columns, of which one can lean on the next
    empty = np.zeros_like(kept)
    leaning = PrintFilter("+z", empty, empty)(cells)[0]
    standing = PrintFilter("+z", empty, empty, kept)(cells)[0]
    assert (leaning[:, 2, 4:] > 0.9).tolist() == [[False, True, True]] * 5
    assert standing[:, 2, 4:].max() < 0.1 and standing[:, 3:, 4:].min() > 0.9


def test_gradient_with_kept_columns():
    rng = np.random.default_rng(3)
    cells, weight = rng.uniform(0.2, 0.9, (4, 5, 6)), rng.normal(size=(4, 5, 6))
    kept = np.zeros(cells.shape, bool)
    kept[1:3, 1:4, 2:5] = True
    layers = PrintFilter("+z", np.zeros_like(kept), np.zeros_like(kept), kept)
    slope = layers.pull_back(weight, layers(cells)[1])
    for at in zip(*(rng.integers(0, n, 12) for n in cells.shape)):
        step = np.zeros(cells.shape)
        step[at] = 1e-6
        rise = ((layers(cells + step)[0] - layers(cells - step)[0]) * weight).sum() / 2e-6
        assert slope[at] == pytest.approx(rise, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("up", ["+x", "-x", "+y", "-y", "+z", "-z"])
def test_the_plate_is_below_the_first_layer_that_can_have_material(up):
    """The grid of a drawn part is rounded up to whole cells, and then its last layer is empty."""
    rng = np.random.default_rng(3)
    rho, weights = rng.random(SHAPE), rng.normal(size=SHAPE)
    void = rng.random(SHAPE) < 0.1
    wide = [(1, 1) if axis == {"x": 1, "y": 0, "z": 2}[up[1]] else (0, 0) for axis in range(3)]
    inner = tuple(slice(a, a + n) for (a, _), n in zip(wide, SHAPE))
    small, large = (PrintFilter(up, np.pad(void, pad, constant_values=True), np.pad(0 * void, pad) > 0) for pad in (0, wide))
    (one, tape), (other, long_tape) = small(np.where(void, 0, rho)), large(np.pad(np.where(void, 0, rho), wide))
    np.testing.assert_array_equal(other[inner], one)
    np.testing.assert_array_equal(large.pull_back(np.pad(weights, wide), long_tape)[inner], small.pull_back(weights, tape))
    cells = np.where(void, 0, rho) > 0.5
    hanging = unsupported(np.pad(cells, wide), up, np.pad(void, wide, constant_values=True))
    np.testing.assert_array_equal(hanging[inner], unsupported(cells, up))


def test_an_empty_last_layer_does_not_move_the_middle():
    rng = np.random.default_rng(4)
    x, void = rng.random(SHAPE), np.zeros(SHAPE, bool)
    void[-1] = True
    H = Cone(SHAPE, 1.8)
    for rule in ({"mirrored": "y"}, {"extruded": "y"}):
        chain = Shaping(H, H @ np.ones(void.size), void, np.zeros(SHAPE, bool), **rule)
        rho = chain(x, 4.0)[0]
        assert not rho[-1].any()
        np.testing.assert_allclose(rho[:-1], np.flip(rho[:-1], 0), atol=1e-14)
        if "extruded" in rule:
            np.testing.assert_allclose(rho[:-1], np.broadcast_to(rho[:1], rho[:-1].shape), atol=1e-14)


def test_counting_what_needs_support():
    bridge = np.zeros((3, 9, 6), bool)
    bridge[:, :2] = bridge[:, -2:] = True
    bridge[:, :, 5] = True
    loose = unsupported(bridge)
    # The deck rests on the piers and may reach one cell beyond them.
    assert loose.sum() == 3 * 3 and loose[:, 3:6, 5].all()
    fill = support_cells(bridge)
    assert fill.sum() == 3 * 3 * 5 and not (fill & bridge).any()
    assert not unsupported(bridge, "-z").any()
    assert unsupported(np.flip(bridge, 2), "-z").sum() == 9
    tilted = np.moveaxis(bridge, 2, 0)
    assert unsupported(tilted, "+y").sum() == 9 and support_cells(tilted, "+y").sum() == 45
