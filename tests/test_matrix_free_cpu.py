"""Check the matrix-free CPU solver against assembled matrices and hand-computed cases."""

from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp

import pytopo3d as topo
from pytopo3d.core import _matrix_free_cpu as cpu
from pytopo3d.core.optimizer import OptimizationError, _boundary, _evaluator
from pytopo3d.utils.assembly import build_edof
from pytopo3d.utils.filter import build_filter
from pytopo3d.utils.stiffness import lk_H8
from tests.test_nodal_physics import bar


@pytest.fixture
def deep(monkeypatch):
    """Coarsen small test grids down to a few cells, so that CG and every level run."""
    monkeypatch.setattr(cpu, "EXACT_WORK", 4e3)
    monkeypatch.setattr(cpu, "EXACT_WORK_THIN", 4e3)


def supports(kind, shape):
    """Free components (component, z, y, x) for a clamp, three roller planes, three pins
    or a clamp with scattered fixed components.

    The pins sit on nodes that no coarse grid keeps.
    """
    free = np.ones((3,) + tuple(np.add(shape, 1)), bool)
    if kind in ("clamp", "scattered"):
        free[:, :, :, 0] = False
        if kind == "scattered":
            free &= np.random.default_rng(11).random(free.shape) > 0.2
            free[:, -1, -1, -1] = True
    elif kind == "rollers":
        free[0, :, :, 0] = free[1, :, 0] = free[2, 0] = False
    else:
        free[:, 0, 0, 1] = False
        free[1:, 0, 0, 3] = False
        free[2, 0, -1, 1] = False
    return free


def moduli(shape, seed=0):
    """Random cells over nine orders of magnitude, a third of them void."""
    rng = np.random.default_rng(seed)
    E = 1e-9 + rng.random(shape) ** 3
    E[rng.random(shape) < 1 / 3] = 1e-9
    return E


def assembled(shape, E, K, free):
    """The restrained matrix from a plain element loop over sorted unknowns."""
    nodes = np.arange(np.prod(np.add(shape, 1))).reshape(tuple(np.add(shape, 1)))
    corners = [nodes[tuple(slice(o, o + n) for o, n in zip(c, shape))] for c in cpu.CORNERS]
    nodes = np.stack(corners, -1).reshape(-1, 8)
    unknowns = (nodes[:, :, None] + free[0].size * np.arange(3)).reshape(-1, 24)
    A = np.zeros((free.size,) * 2)
    for e, u in zip(E.ravel(), unknowns):
        A[np.ix_(u, u)] += e * K
    A[~free.ravel()] = 0
    A[:, ~free.ravel()] = 0
    return A


def system(shape, kind="clamp", nu=0.3, F=None):
    free = supports(kind, shape)
    if F is None:
        F = np.zeros(free.shape)
        F[:, -1, -1, -1] = 0.5, 0.25, -1.0
    return cpu.H8System(shape, lk_H8(nu), F, free)


@pytest.mark.parametrize("kind", ["clamp", "rollers", "pins", "scattered"])
def test_product_matches_the_assembled_matrix(kind, monkeypatch):
    monkeypatch.setattr(cpu, "SLAB", 12)
    monkeypatch.setattr(cpu, "BATCH", 5)
    shape = (3, 2, 5)
    s = system(shape, kind)
    E = moduli(shape)
    A = assembled(shape, E, s.K, s.free.reshape(s.grid))
    x = np.random.default_rng(1).normal(size=s.free.size) * s.free
    np.testing.assert_allclose(s._apply(x, E), A @ x, rtol=0, atol=1e-13)
    np.testing.assert_allclose((s._diagonal(E) * s.free), A.diagonal(), rtol=0, atol=1e-13)


@pytest.mark.parametrize("kind", ["clamp", "rollers", "pins", "scattered"])
@pytest.mark.parametrize("shape", [(3, 4, 5), (1, 7, 6), (5, 1, 9)])
def test_coarse_matrix_is_the_galerkin_product(deep, kind, shape):
    s = system(shape, kind, nu=0.4)
    E = moduli(shape, 2)
    P, R, active = s.levels[0]
    assert (P.T != R).nnz == 0
    np.testing.assert_array_equal(active, s.free)
    # Fixed coarse components keep a row in the stored matrix, but P never reaches them.
    coarse = s.levels[1][2]
    np.testing.assert_array_equal(np.diff(P.tocsc().indptr) > 0, coarse)
    A = assembled(shape, E, s.K, s.free.reshape(s.grid))
    keep = np.ix_(coarse, coarse)
    want = (P.T @ A @ P)[keep]
    np.testing.assert_allclose(s.assemble(E).toarray()[keep], want, rtol=0, atol=1e-13)


@pytest.mark.parametrize("kind", ["clamp", "rollers", "pins", "scattered"])
def test_cycle_is_symmetric_and_positive_definite(deep, kind):
    shape = (3, 4, 5)
    s = system(shape, kind)
    E = moduli(shape, 3)
    assert len(s.levels) >= 3
    apply = s._cycle(E, s.free / s._diagonal(E))
    index = np.flatnonzero(s.free)
    scale = np.sqrt(s._diagonal(E)[index])  # compare entries on a common scale
    B = np.empty((index.size, index.size))
    for column, i in enumerate(index):
        unit = np.zeros(s.free.size)
        unit[i] = 1
        B[:, column] = apply(unit)[index]
    B *= scale[:, None] * scale
    np.testing.assert_allclose(B, B.T, atol=1e-9 * np.abs(B).max())
    assert np.linalg.eigvalsh(0.5 * (B + B.T))[0] > 0


@pytest.mark.parametrize("radius", [0.5, 1, 1.75, 3, 9.5])
def test_filter_matches_the_sparse_matrix_and_its_transpose(radius):
    op = cpu.Cone((3, 7, 2), radius)
    matrix, _ = build_filter(7, 3, 2, radius)
    for x in (0.3 * np.eye(1, 42)[0], np.linspace(-2, 1, 42)):
        np.testing.assert_allclose(op @ x, matrix @ x, atol=2e-13)
        np.testing.assert_allclose(op.T @ x, matrix.T @ x, atol=2e-13)
    for x in (0.3 * np.eye(1, 42)[0], np.full(42, 1e-6, np.float16) * (np.arange(42) == 40)):
        want = matrix @ x.astype(float)  # rounding must not leave a density in the void
        np.testing.assert_array_equal(op @ x == 0, want == 0)
        np.testing.assert_allclose(op @ x, want, rtol=1e-9)


@pytest.mark.parametrize("radius", [1.5, 2, 3.3])
def test_filter_adjoint_keeps_small_sensitivities(radius):
    """One FFT would bury everything below 1e-16 of the largest entry in rounding."""
    matrix, _ = build_filter(40, 3, 2, radius)
    op = cpu.Cone((3, 40, 2), radius)
    x = np.random.default_rng(13).uniform(1, 2, (3, 40, 2))
    x *= 10.0 ** np.linspace(0, -60, 40)[:, None]
    x = x.ravel(order="F")
    np.testing.assert_allclose(op.T @ x, matrix.T @ x, rtol=1e-5)
    x[7] = np.inf
    assert np.isnan((op.T @ x)[7])


def evaluators(nx, ny, nz, nu=0.3, obstacle=None, solid=None, **material):
    options = bar(nx, ny, nz)
    options["nodal_forces"][1, -1, 1] += [60, -120, -45]
    mask, _, ndof, F, free, _ = _boundary(nx, ny, nz, obstacle, None, None, solid, **options)
    for chosen in (False, True):
        yield _evaluator(
            mask.shape, 1.6, mask, solid, ndof, F, free, False,
            poisson_ratio=nu, matrix_free=chosen, **material,
        )


@pytest.mark.parametrize("grid", [(7, 5, 3), (9, 5, 1), (1, 6, 7), (12, 8, 5)])
@pytest.mark.parametrize("nu", [-0.15, 0.0, 0.3, 0.49])
def test_objective_and_sensitivities_match_the_direct_solver(deep, grid, nu):
    (direct, _), (ev, name) = evaluators(*grid, nu=nu)
    assert "matrix-free" in name and "CPU" in name
    rng = np.random.default_rng(4)
    for _ in range(2):  # the second solve starts from the first displacement
        rho = rng.uniform(0.05, 1, ev.shape)
        want, got = direct.evaluate(rho, 3.0), ev.evaluate(rho, 3.0)
        assert ev.residual <= cpu.TOLERANCE
        assert got[0] == pytest.approx(want[0], rel=1e-9)
        np.testing.assert_allclose(got[1], want[1], rtol=1e-7, atol=1e-8 * np.abs(want[1]).max())
        np.testing.assert_allclose(got[2], want[2], rtol=1e-12)
    assert ev.system.iterations > 1


@pytest.mark.parametrize("h", [1e-5, 1e-6])
def test_masked_gradient_matches_central_differences(deep, h):
    obstacle, solid = np.zeros((2, 5, 5, 4), bool)
    obstacle[2, 2, 1:3] = True
    solid[:2, -1, 1] = True
    _, (ev, _) = evaluators(5, 5, 4, obstacle=obstacle, solid=solid, young_modulus=7.0, pitch=0.5)

    def objective(x):
        filtered = ((ev.H @ x.ravel(order="F")) / ev.Hs).reshape(x.shape, order="F")
        filtered[obstacle], filtered[solid] = 0, 1
        return ev.evaluate(filtered, 3.0)

    # A pad thicker than the radius has no free neighbour, and 0 / 0 would spread.
    assert np.all(ev.Hs.reshape(ev.shape, order="F")[solid] == 1)
    x = np.random.default_rng(5).uniform(0.2, 0.9, ev.shape)
    x[obstacle | solid] = 0
    gradient = objective(x)[1]
    step = np.random.default_rng(6).normal(size=x.shape)
    step[obstacle | solid] = 0
    change = (objective(x + h * step)[0] - objective(x - h * step)[0]) / (2 * h)
    assert np.sum(gradient * step) == pytest.approx(change, rel=1e-5)


def test_masks_and_projection_match_the_direct_solver(deep):
    """The direct path filters with a stored matrix, so the normalisation is independent."""
    obstacle, solid = np.zeros((2, 5, 7, 6), bool)
    obstacle[1:3, 2:4, 2:5] = True
    solid[:, -3:, :3] = True
    solid &= ~obstacle
    (direct, _), (new, _) = evaluators(7, 5, 6, obstacle=obstacle, solid=solid)
    np.testing.assert_allclose(new.Hs, direct.Hs, rtol=1e-12)
    rng = np.random.default_rng(12)
    rho, slope = rng.uniform(0.05, 1, (2,) + obstacle.shape)
    rho[obstacle], rho[solid] = 0, 1
    want, got = direct.evaluate(rho, 3.0, slope), new.evaluate(rho, 3.0, slope)
    assert got[0] == pytest.approx(want[0], rel=1e-9)
    for a, b in zip(got[1:], want[1:]):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())


def spring(load, stiffness, radius=1.0, slope=None):
    """A single free component of one cell with nu = 0 is a spring of stiffness 2 E / 9."""
    free = np.zeros((2, 2, 2, 3), bool)
    free[1, 1, 1, 0] = True
    cells = np.zeros((1, 1, 1), bool)
    ev, _ = _evaluator(
        (1, 1, 1), radius, cells, None, 24, load * free.astype(float).ravel(),
        np.flatnonzero(free.transpose(2, 1, 0, 3)), False,
        young_modulus=stiffness, poisson_ratio=0.0, matrix_free=True,
    )  # fmt: skip
    return ev.evaluate(np.ones((1, 1, 1)), 3.0, None if slope is None else np.full((1, 1, 1), slope))


@pytest.mark.parametrize("load, stiffness", [(1.0, 1.0), (1e-70, 1e-60), (1e100, 1e120)])
def test_one_spring_at_extreme_scales(load, stiffness):
    c, dc, _ = spring(load, stiffness)
    assert c == pytest.approx(4.5 * load**2 / stiffness, rel=1e-12, abs=0)
    assert dc[0, 0, 0] == pytest.approx(-3 * (1 - 1e-9) * c, rel=1e-12, abs=0)


def test_results_down_to_the_smallest_float():
    """Four springs of stiffness 1 / 6 on one face, then two cells in tension."""
    free = np.zeros((3, 2, 2, 2), bool)
    free[0, :, :, 1] = True
    s = cpu.H8System((1, 1, 1), lk_H8(0.0), free * 2.0**-589, free)
    energy = s.solve(np.full((1, 1, 1), 2.0**-100))
    assert s.work == 2.0**-1074 == energy.item() * 2.0**-100
    free = np.zeros((3, 2, 2, 3), bool)
    free[0, 0, 0, 0] = free[0, 1, 1, 2] = True
    s = cpu.H8System((1, 1, 2), lk_H8(-1 / 6), free.astype(float), free)
    unit = s.solve(np.ones((1, 1, 2)))
    np.testing.assert_array_equal(s.solve(np.full((1, 1, 2), 2.0**537)), unit * 2.0**-1074)


def test_units_do_not_change_the_solution(deep):
    rho = np.random.default_rng(7).uniform(0.1, 1, (5, 7, 3))
    _, (plain, _) = evaluators(7, 5, 3)
    _, (steel, _) = evaluators(7, 5, 3, young_modulus=2.1e11, pitch=1e-3)
    base, scaled = plain.evaluate(rho, 3.0), steel.evaluate(rho, 3.0)
    for a, b in zip(base[:2], scaled[:2]):
        np.testing.assert_allclose(b * 2.1e8, a, rtol=1e-10)


@pytest.mark.parametrize(
    "load, before, after",
    [(1e-5, (1, 1), (1, 2e-9)), (1e-11, (1, 1), (1, 2e-9)), (5e-11, (1e-9, 1), (1e-9, 2e-9))],
)
def test_an_old_displacement_cannot_end_the_next_solve_early(deep, load, before, after):
    """Two separate springs with loads 1 and f. Weakening the second one leaves a residual
    of only f, although it now does 5% of the work in the first case. In the last case the
    first cell is void, so the weight says that a design depends on the second alone."""
    shape = (1, 1, 2)
    free = np.zeros((3, 2, 2, 3), bool)
    free[0, 0, 0, 0] = free[0, 1, 1, 2] = True
    F = np.zeros(free.shape)
    F[0, 0, 0, 0], F[0, 1, 1, 2] = 1, load
    K = lk_H8(0.0)
    s = cpu.H8System(shape, K, F, free)
    assert len(s.levels) == 2
    weight = np.reshape(np.greater(after, 1e-9), shape).astype(float)
    s.solve(np.reshape(before, shape), weight)
    energy = s.solve(np.reshape(after, shape), weight)
    assert s.iterations > 0
    assert s.work == pytest.approx((1 / after[0] + load**2 / after[1]) / K[0, 0], rel=1e-12)
    want = np.divide((1, load), after) ** 2 / K[0, 0]
    np.testing.assert_allclose(energy.ravel(), want, rtol=1e-7)


def bar_of_cells(loads, solid=()):
    """Both evaluators of a row of cells with nu = 0. loads holds the forces along x on
    each plane of nodes, None for a fixed plane. Nothing else moves."""
    n = len(loads) - 1
    free = np.zeros((2, n + 1, 2, 3), bool)
    free[..., 0] = np.array([load is not None for load in loads])[:, None]
    F = np.zeros(free.shape)
    F[..., 0] = np.array([load or 0.0 for load in loads])[:, None]
    return both(free, F, np.isin(np.arange(n), solid)[None, :, None])


def both(free, F, solid):
    """The direct and the matrix-free evaluator with nu = 0 and a mask of solid cells."""
    void = np.zeros(solid.shape, bool)
    for chosen in (False, True):
        yield _evaluator(
            void.shape, 1.0, void, solid, F.size, F.ravel(), np.flatnonzero(free), False,
            poisson_ratio=0.0, matrix_free=chosen,
        )[0]  # fmt: skip


@pytest.mark.parametrize(
    "case", ["small load", "no load", "loose cell", "weak loose cell", "loads across"]
)
def test_the_few_sensitivities_that_count_are_right(case):
    """Far larger loads act where nothing can change. They set the scale of the residual,
    and an unfinished displacement would pass although the cells that count are wrong."""
    if case == "small load":
        evaluators = bar_of_cells([2e4, None, 1e-6])
        before, after, want = (0, 1), (0, 0.001), {1: -12.0}
    elif case == "no load":
        evaluators = bar_of_cells([1e5, None, 1e3, 0, -1e3, None], solid=[1, 4])
        before, after, want = (0, 1, 0, 0, 1), (0, 1, 0, 0.001, 1), {3: -21.33333}
    elif case == "loose cell":  # the second cell moves with every correction
        evaluators = bar_of_cells([None, 0, 0, 0, 1, None, 1e5], solid=[1, 4, 5])
        before = after = (0.002, 1, 0, 0, 1, 1)
        want = {0: -5.318560e-7}
    elif case == "weak loose cell":  # 3e-5 as stiff as a solid, but far stiffer than void
        evaluators = bar_of_cells([1e4, None, 0, 0, 1, None, 1, None], solid=[0, 4, 5])
        before, after = (1, 0, 0.0315, 0.1, 1, 1, 0.1), (1, 0, 0.0315, 0.001, 1, 1, 0.0003)
        want = {3: -5.333106e-6, 6: -4.32e-6}
    else:  # opposite loads bend the first cell, and their forces cancel along the row
        free = np.zeros((2, 4, 2, 3), bool)
        free[:, 0, :, 1] = free[:, 1:3, :, 0] = True
        F = np.zeros(free.shape)
        F[:, 0, 0, 1], F[:, 0, 1, 1], F[:, 2, :, 0] = 16000, -16000, 1000
        evaluators = both(free, F, np.array([0, 0, 1], bool)[None, :, None])
        before, after, want = (0, 0.001, 1), (0, 0.001, 1), {1: -5.33333}
    for ev in evaluators:
        ev.evaluate(np.reshape(before, ev.shape).astype(float), 3.0)
        dc = ev.evaluate(np.reshape(after, ev.shape).astype(float), 3.0)[1].ravel()
        assert dc[list(want)] == pytest.approx(list(want.values()), rel=1e-6)
        assert np.abs(np.delete(dc, list(want))).max() < 1e-5 * np.abs(dc).max()


def test_a_cell_that_only_rounding_strains(deep):
    """Equal ends move the middle cell without straining it. Its energy is rounding, which
    no further iteration can settle, and the solve must not wait for that."""
    _, ev = bar_of_cells([None, 0.3, 0.3, None], solid=[0, 2])
    dc = ev.evaluate(np.reshape((1, 0.7, 1), ev.shape), 3.0)[1]
    assert np.abs(dc).max() < 1e-25


@pytest.mark.parametrize("held", [True, False])
def test_the_prediction_alone_settles_the_sensitivities(deep, monkeypatch, held):
    """With a loose limit on the residual, only the predicted change keeps the solver going.
    Without a support the block moves with the weak cells around it."""
    monkeypatch.setattr(cpu, "TOLERANCE", 0.3)
    monkeypatch.setattr(cpu, "ROUNDING_LIMIT", 0.3)
    shape = (4, 4, 9)
    E = np.full(shape, 1e-6)
    E[:, :, : 9 if held else 3] = 1
    E[1:3, 1:3, 6:8] = 1
    E *= np.random.default_rng(14).uniform(0.5, 1, shape)
    F = np.zeros((3, 5, 5, 10))
    F[2, 2, 2, 7] = 1.0
    s = system(shape, F=F)
    energy = s.solve(E, weight=E)
    index = np.flatnonzero(s.free)
    u = np.zeros(s.free.size)
    A = assembled(shape, E, s.K, s.free.reshape(s.grid))
    u[index] = np.linalg.solve(A[np.ix_(index, index)], s.F[index])
    want = E * s._energy(u)
    np.testing.assert_allclose(E * energy, want, rtol=0, atol=1e-5 * want.max())


def test_a_block_that_turns_about_an_edge(deep):
    """The upper right block hinges on the edge it shares with the other solid cells. Only
    the design cell, nearly void, resists that. Its sensitivity depends on the angle, which
    leaves no trace in the residual next to the large load."""
    free = np.zeros((2, 5, 3, 3), bool)
    F = np.zeros(free.shape)
    for (x, y), load in {(1, 0): 100, (3, 0): 1, (4, 1): 0, (4, 2): 0}.items():
        free[:, x, y, 1] = True
        F[:, x, y, 1] = load
    free[:, 3:, 2, 0] = True
    rho = np.array([[1, 1, 1, 0.001], [1, 1, 0, 1]])[:, :, None]
    for ev in both(free, F, rho == 1):
        assert ev.evaluate(rho, 3.0)[1][0, 3, 0] == pytest.approx(-1.866667e-5, rel=1e-6)


def test_a_long_void_between_moving_ends(deep):
    """Both ends move a hundred times farther than the void between them stretches, and
    its moduli change smoothly by 2%. The plain norm of the residual misses that."""
    loads = (None, 1, *[0] * 36, 1.01, None)
    shape = (1, 1, 39)
    free = np.zeros((3, 2, 2, 40), bool)
    free[0, :, :, 1:-1] = True
    F = np.zeros(free.shape)
    F[0] = [load or 0 for load in loads]
    s = cpu.H8System(shape, lk_H8(0.0), F, free)
    s.solve(np.reshape((1e-2, *[1e-9] * 37, 1e-2), shape))
    E = np.reshape((1e-2, *np.linspace(1e-9, 1.02e-9, 37), 1e-2), shape)
    energy = s.solve(E)
    index = np.flatnonzero(free)
    u = np.zeros(free.shape)
    u[free] = np.linalg.solve(assembled(shape, E, s.K, free)[np.ix_(index, index)], F[free])
    np.testing.assert_allclose(energy, s._energy(u.ravel()), rtol=2e-3)


def test_a_weak_restrained_cell_survives_a_stiff_neighbour(deep):
    """Adding a whole stiff block and subtracting its fixed part would lose the weak cell."""
    free = np.zeros((3, 2, 2, 3), bool)
    free[0, 0, 1, 0] = True
    K = lk_H8(1 / 3)
    s = cpu.H8System((1, 1, 2), K, free.astype(float), free)
    E = np.array([[[8e-9, 1.0]]])
    s.solve(E)
    assert s.work == pytest.approx(1 / (8e-9 * K[0, 0]), rel=1e-12)
    coarse = np.flatnonzero(s.levels[1][2])
    assert s.assemble(E)[coarse[0], coarse[0]] == pytest.approx(8e-9 * K[0, 0], rel=1e-12, abs=0)
    assert coarse.size == 1


def test_a_loaded_piece_that_hangs_in_void(deep):
    """Only void holds the block, so it moves about 1e9 times farther than a solid would."""
    shape = (4, 4, 9)
    E = np.full(shape, 1e-9)
    E[:, :, :3] = 1
    E[1:3, 1:3, 6:8] = 1
    F = np.zeros((3, 5, 5, 10))
    F[2, 1:4, 1:4, 6:9] = 1.0
    s = system(shape, F=F)
    energy = s.solve(E)
    A = assembled(shape, E, s.K, s.free.reshape(s.grid))
    index = np.flatnonzero(s.free)
    u = np.zeros(s.free.size)
    u[index] = np.linalg.solve(A[np.ix_(index, index)], s.F[index])
    assert s.work > 1e8  # rounding alone leaves about 1e-5 in either answer
    assert s.work == pytest.approx(s.F @ u, rel=1e-4)
    assert cpu.TOLERANCE < s.residual < cpu.ROUNDING_LIMIT
    assert np.all(energy >= 0) and np.sum(E * energy) == pytest.approx(s.work, rel=1e-6)
    assert s.iterations < 60  # plain multigrid CG needs hundreds


def test_a_loaded_cell_behind_void(deep):
    """Rounding alone keeps changing the energy of such a cell, which counts in a design.
    The solve must recognise that and return what the direct solver does."""
    direct, new = (ev for ev, _ in evaluators(3, 1, 1))
    rho = np.reshape((1.0, 0.0, 1.0), new.shape)
    want = direct.evaluate(rho, 3.0)[0]
    assert want > 1e9 and new.evaluate(rho, 3.0)[0] == pytest.approx(want, rel=1e-4)


@pytest.mark.parametrize(
    "shape, kind, seed",
    [
        ((3, 4, 6), "clamp", 474),
        ((3, 4, 6), "clamp", 1286),
        ((3, 4, 6), "clamp", 1354),
        ((5, 1, 9), "pins", 6106),
        ((5, 1, 9), "pins", 6189),
    ],
)
def test_random_cells_that_hinge_on_edges_and_corners(shape, kind, seed):
    """Void alone stops most of these pieces from turning. They move so far that rounding
    sets the residual, and only corrections of what lies above it reach that level."""
    E = np.where(np.random.default_rng(seed).random(shape) < 0.5, 1.0, 1e-9)
    F = np.zeros((3,) + tuple(np.add(shape, 1)))
    F[2, -1, -1, -1] = -1.0
    s = system(shape, kind, F=F)
    s.solve(E)
    assert s.residual < cpu.ROUNDING_LIMIT and s.iterations < 150
    A = assembled(shape, E, s.K, s.free.reshape(s.grid))
    index = np.flatnonzero(s.free)
    u = np.linalg.solve(A[np.ix_(index, index)], s.F[index])
    assert s.work == pytest.approx(s.F[index] @ u, rel=1e-2)


def test_motions_of_a_pinned_piece():
    """A block turns about its pin, and another one about the edge it shares with the
    clamped part. Only weak cells resist that, while moving the blocks off strains them."""
    shape = (4, 5, 9)
    free = supports("clamp", shape)
    free[:, 2, 2, 7] = False
    E = np.full(shape, 1e-9)
    E[:3, :, :3] = 1
    E[1:3, 1:4, 5:8] = 1
    E[3, :, 3] = 1
    F = np.zeros(free.shape)
    F[2, 0, 0, -1] = 1
    s = cpu.H8System(shape, lk_H8(0.3), F, free)
    Z, KZ, _ = s._loose_pieces(E)
    Z, KZ = Z.toarray(), KZ.toarray()
    assert Z.shape[1] == 12 and not Z[s.fixed].any()
    np.testing.assert_allclose(Z.T @ Z, np.eye(12), atol=1e-13)
    want = assembled(shape, E, s.K, free) @ Z
    np.testing.assert_allclose(KZ, want, rtol=0, atol=1e-13)
    stiffness = np.linalg.eigvalsh(Z.T @ want)
    assert np.all(stiffness[:4] < 1e-7) and np.all(stiffness[4:] > 1e-3)


def nearly_loose(n):
    """Six independent restraints, but the turn (n, 1, n^2) slips at only one of them, by
    one part in n^3. The part moves that much farther than it strains."""
    shape = (n, 1, n + 1)
    free = np.ones((3, n + 1, 2, n + 2), bool)
    free[:, 0, 0, 0] = False
    free[2, 0, 0, 1] = free[2, 0, 1, n] = free[1, n, 0, 1] = False
    E = np.ones(shape)
    E[:, :, n:] = 1e-9
    F = np.zeros(free.shape)
    F[:, n, 1, n // 2] = 1.0
    return cpu.H8System(shape, lk_H8(0.3), F, free), E


def test_supports_that_nearly_allow_a_motion():
    s, E = nearly_loose(12)
    s.solve(E)
    index = np.flatnonzero(s.free)
    A = assembled(E.shape, E, s.K, s.free.reshape(s.grid))[np.ix_(index, index)]
    assert s.work == pytest.approx(s.F[index] @ np.linalg.solve(A, s.F[index]), rel=1e-4)
    s, E = nearly_loose(32)
    assert np.sum(E * s.solve(E)) == pytest.approx(s.work, rel=1e-4)
    # At twice the length neither solver can balance the part any more. Say so.
    s, E = nearly_loose(64)
    with pytest.raises(RuntimeError, match="relative residual"):
        s.solve(E)


def test_energy_ignores_large_rigid_motions():
    """The tip of a slender part moves far more than it strains. Subtracting that motion
    first keeps the digits that the plain product u.K.u would lose."""
    s = system((3, 4, 5))
    node = np.indices(s.grid[1:]).reshape(3, -1)[::-1].T.astype(float)
    motion = cpu._rigid_modes(node) @ [3e7, -2e7, 5e7, 1e8, 2e8, -3e8]
    strain = np.random.default_rng(10).normal(size=s.free.size)
    want = s._energy(strain)
    np.testing.assert_allclose(s._energy(strain + motion.T.ravel()), want, rtol=1e-5)
    modulus = np.ones(s.shape)
    actual = s._apply(strain + motion.T.ravel(), modulus, relative=True)
    np.testing.assert_allclose(actual, s._apply(strain, modulus), rtol=1e-5, atol=1e-6)


def test_repeating_a_solve_needs_no_iterations(deep):
    s = system((4, 3, 6))
    E = moduli((4, 3, 6), 8) + 1e-3
    first = s.solve(E)
    np.testing.assert_allclose(s.solve(E), first, rtol=1e-7)
    assert s.iterations == 0


def test_unusable_results_are_refused(deep, monkeypatch):
    problem, settings = topo.benchmark("cantilever")
    settings = replace(settings, matrix_free=True)
    with monkeypatch.context() as patch:
        patch.setattr(cpu, "MAX_ITERATIONS", 1)
        with pytest.raises(OptimizationError, match="residual of .* Set matrix_free=False"):
            topo.optimize(problem, settings)
        design = np.where(problem.solid_mask, 1.0, 0.4)
        report = topo.evaluate(problem, design, matrix_free=True)
        assert report["physical"]["status"] == "solve_failed"
    s = system((2, 2, 3))
    for E in (np.zeros((2, 2, 3)), np.full((2, 2, 3), np.nan), np.ones((2, 3, 2))):
        with pytest.raises(ValueError, match="moduli"):
            s.solve(E)
    free = supports("clamp", (2, 2, 3))
    with pytest.raises(ValueError, match="load"):
        cpu.H8System((2, 2, 3), lk_H8(0.3), (~free).astype(float), free)
    free[:] = True
    with pytest.raises(ValueError, match="rigid"):
        cpu.H8System((2, 2, 3), lk_H8(0.3), np.ones(free.shape), free)


@pytest.mark.parametrize("work", [-1.0, 0.0, np.inf, np.nan])
def test_an_impossible_objective_is_refused(work):
    _, (ev, _) = evaluators(3, 2, 2)
    solve = ev.system.solve

    def broken(E, weight):
        energy = solve(E, weight)
        ev.system.work = work
        return energy

    ev.system.solve = broken
    with pytest.raises(RuntimeError, match="Invalid compliance"):
        ev.evaluate(np.ones(ev.shape), 3.0)


@pytest.mark.filterwarnings("ignore:overflow")
def test_overflowing_sensitivities_are_refused():
    """The compliance is 4.5, but three times the modulus exceeds the largest float. In
    the second case only the derivative of the volume does."""
    with pytest.raises(RuntimeError, match="or sensitivities"):
        spring(1e154, 1e308)
    with pytest.raises(RuntimeError, match="or sensitivities"):
        spring(0.1, 1.0, radius=0.1, slope=3e307)


@pytest.mark.parametrize("cells", [(16, 12, 12), (3, 2, 2), (40, 2, 2), (12, 9, 1)])
def test_the_default_never_assembles(cells):
    """Also on small and slender grids, which a direct solver factorizes quickly."""
    problem = topo.Problem.from_cells(topo.Box(*cells), volume_fraction=0.5)
    settings = topo.OptimizationSettings(maxloop=1)
    names = {
        option: topo.optimize(problem, replace(settings, matrix_free=option)).info["solver"]
        for option in (None, True, False)
    }
    assert names[None] == names[True] == cpu.NAME
    assert "matrix-free" not in names[False]


def test_whole_optimization_matches_the_direct_solver(deep):
    problem, settings = topo.benchmark("cantilever")
    settings = replace(settings, projection=True, projection_beta=8.0, continuation_interval=20)
    direct, new = (
        topo.optimize(problem, replace(settings, matrix_free=choice)) for choice in (False, True)
    )
    assert new.info["stop_reason"] == direct.info["stop_reason"] == "converged"
    assert new.info["iterations"] == direct.info["iterations"]
    assert new.info["compliance"] == pytest.approx(direct.info["compliance"], rel=1e-8)
    np.testing.assert_allclose(new.density, direct.density, atol=1e-6)
    report = topo.evaluate(problem, new, matrix_free=True)
    assert report["solver"] == cpu.NAME
    assert report["physical"]["compliance"] == pytest.approx(new.info["compliance"], rel=1e-8)


def test_package_assembly_agrees_with_the_test_matrix():
    """Tie the plain loop above to the numbering that the direct solver uses."""
    shape = (2, 3, 4)
    free = supports("rollers", shape)
    K, E = lk_H8(0.3), moduli(shape, 9)
    nz, ny, nx = shape
    edof = build_edof(nx, ny, nz)[0]
    edof = edof - edof.min()
    values = np.kron(E.transpose(1, 2, 0).ravel(order="F"), K.ravel())
    rows, columns = np.repeat(edof, 24, 1).ravel(), np.tile(edof, (1, 24)).ravel()
    A = sp.csr_matrix((values, (rows, columns)), shape=(free.size,) * 2).toarray()
    order = np.arange(free.size).reshape(nz + 1, nx + 1, ny + 1, 3).transpose(3, 0, 2, 1).ravel()
    A = A[np.ix_(order, order)]
    A[~free.ravel()] = 0
    A[:, ~free.ravel()] = 0
    np.testing.assert_allclose(assembled(shape, E, K, free), A, rtol=0, atol=1e-13)


def test_full_strain_correction_on_an_almost_free_tip():
    """A force clipped at every DOF need not balance each free piece."""
    shape = (2, 2, 9)
    free = supports("clamp", shape)
    load = np.zeros_like(free, float)
    load[2, -1, -1, -1] = 1
    E = np.where(np.random.default_rng(0).random(shape) < 0.35, 1., 1e-9)
    s = cpu.H8System(shape, lk_H8(0.38), load, free)
    energy = s.solve(E)
    take = np.flatnonzero(s.free)
    matrix = assembled(shape, E, s.K, free)[np.ix_(take, take)]
    u = np.linalg.solve(matrix, s.F[take])
    assert s.work == pytest.approx(s.F[take] @ u, rel=1e-4)
    assert (E * energy).sum() == pytest.approx(s.work, rel=1e-6)
    assert s.residual <= cpu.ROUNDING_LIMIT and s.iterations <= cpu.MAX_ITERATIONS
