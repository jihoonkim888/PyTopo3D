"""One design under several loads: both CPU solvers against each other and against single solves."""

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core.optimizer import _boundary, _evaluator


def problem():
    p = topo.Problem(topo.Box(12, 8, 10, pitch=2.0), volume_fraction=0.5, material=topo.Material(2000.0, 0.35))
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(1, -2, 3))
    return p


def evaluator(p, matrix_free):
    nx, ny, nz = p.domain.dimensions
    obstacle, _, ndof, F, free, _ = _boundary(
        nx, ny, nz, p.obstacle_mask, None, None, p.solid_mask, nodal_forces=p.nodal_forces, fixed_dofs=p.fixed_dofs
    )
    return _evaluator(
        p.domain.shape, 1.5, obstacle, p.solid_mask, ndof, F, free, False, young_modulus=2000.0, poisson_ratio=0.35,
        pitch=2.0, matrix_free=matrix_free,
    )[0]


@pytest.fixture(scope="module")
def setup():
    p = problem()
    rng = np.random.default_rng(3)
    rho = np.where(rng.random(p.domain.shape) < 0.3, 1e-3, rng.uniform(0.2, 1, p.domain.shape))
    quick, direct = evaluator(p, True), evaluator(p, False)
    modulus = quick.Emin + (quick.E0 - quick.Emin) * rho**3
    first = p.nodal_forces.transpose(3, 2, 0, 1)
    second = np.zeros_like(first)
    second[1, 5, 4, 6] = 7.0  # a point load inside the part
    return quick, direct, modulus, [first, second, np.zeros_like(first)]


def test_both_solvers_agree(setup):
    quick, direct, modulus, loads = setup
    a, b = (ev.respond(modulus, loads, [None] * 3) for ev in (quick, direct))
    for u, v in zip(a[:2], b[:2]):
        np.testing.assert_allclose(u, v, atol=1e-7 * np.abs(v).max())
    assert not a[2].any() and not b[2].any()
    for u, v in ((0, 0), (0, 1)):
        x, y = quick.mutual_energy(a[u], a[v]), direct.mutual_energy(b[u], b[v])
        np.testing.assert_allclose(x, y, atol=1e-7 * np.abs(y).max())


def test_the_number_of_threads_changes_no_digit(setup, monkeypatch):
    quick, _, modulus, loads = setup
    found = []
    for asked in ("1", "2", "8", ""):
        monkeypatch.setenv("OMP_NUM_THREADS", asked)
        found.append((quick.respond(modulus, loads, [None] * 3), quick.residual, quick.system.iterations))
    for fields, residual, iterations in found[1:]:
        assert all(np.array_equal(u, v) for u, v in zip(fields, found[0][0], strict=True))
        assert residual == found[0][1] and iterations == found[0][2]


def test_a_failure_in_one_of_several_threads_is_reported(setup, monkeypatch):
    quick, _, modulus, loads = setup
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises((RuntimeError, ValueError)):
        quick.respond(modulus, [loads[0], np.full_like(loads[0], np.inf)], [None] * 2)
    assert np.isfinite(quick.respond(modulus, loads, [None] * 3)[0]).all()


def test_a_starting_field_only_saves_iterations(setup):
    quick, _, modulus, loads = setup
    cold = quick.respond(modulus, loads, [None] * 3)
    needed = quick.system.iterations
    warm = quick.respond(modulus, loads, cold)
    assert quick.system.iterations < needed
    np.testing.assert_allclose(warm[1], cold[1], atol=1e-8 * np.abs(cold[1]).max())


def test_the_own_load_is_left_alone(setup):
    quick, _, modulus, loads = setup
    before = quick._energy(modulus)
    quick.respond(modulus, loads[::-1], [None] * 3)
    np.testing.assert_allclose(quick._energy(modulus), before, rtol=1e-9)


def test_energy_is_the_work_of_the_load(setup):
    quick, _, modulus, loads = setup
    u, v, _ = quick.respond(modulus, loads, [None] * 3)
    assert (modulus * quick.mutual_energy(u, u)).sum() == pytest.approx((loads[0] * u).sum(), rel=1e-9)
    # Betti: the work of each load on the displacement of the other is the same.
    assert (modulus * quick.mutual_energy(u, v)).sum() == pytest.approx((loads[0] * v).sum(), rel=1e-8)
    assert (loads[1] * u).sum() == pytest.approx((loads[0] * v).sum(), rel=1e-8)


@pytest.mark.parametrize("index", [0, 1])
def test_prepared_solve_is_a_snapshot_and_checks_each_rhs(setup, index):
    quick, direct, modulus, loads = setup
    ev = (quick, direct)[index]
    field = modulus.copy()
    solve = ev.prepare(field)
    first = solve(loads, [None] * len(loads))
    field *= 2
    other = ev.prepare(field)
    doubled = other(loads, [None] * len(loads))
    for u, v in zip(first, doubled):
        np.testing.assert_allclose(u, 2 * v, atol=1e-8 * np.abs(u).max())
    order = [1, 0, 2, 1]
    found = solve([loads[i] for i in order], [first[i] if i != 2 else first[0] for i in order])
    for i, u in zip(order, found):
        np.testing.assert_allclose(first[i], u, atol=1e-8 * np.abs(first[i]).max())
    assert len(ev.residuals) == 4 and ev.residuals[2] == 0.0
    assert max(ev.residuals) == ev.residual < 1e-7
    assert solve([], []) == [] and ev.residuals == () and ev.residual == 0.0


def test_adjoint_reuses_the_same_preparation(monkeypatch):
    from pytopo3d.core.general import Model, State
    p = problem()
    model = Model(p, topo.OptimizationSettings())
    system = model.ev.system
    share = system._share
    calls = []

    def prepare(E):
        calls.append(1)
        return share(E)

    monkeypatch.setattr(system, "_share", prepare)
    state = State(model, np.ones(p.domain.shape), 3.0, {})
    state.largest_displacement()
    assert calls == [1]
    assert model.counts == dict(preparations=1, load=1, adjoint=1)


def check_worst_switch(settings):
    """A tie and two orthogonal designs exchange the governing load."""
    from pytopo3d.core.general import Model

    box = topo.Box(7, 5, 5)
    p = topo.Problem(box, volume_fraction=0.5)
    p.fix(box.faces("xmin"))
    for name, force in (("down", (0, 0, -1)), ("side", (0, 1, 0))):
        p.force(box.faces("xmax"), total=force, case=name)
    model = Model(p, settings)
    rho = np.full(box.shape, 0.4)
    rho[[0, -1]] = 1
    rho[p.solid_mask] = 1
    values = []
    for density in (np.ones_like(rho), rho, rho.swapaxes(0, 2)):
        goal, cases, _, residual = model.report(density, 3.0)
        pair = [cases[k]["deflection"] for k in ("down", "side")]
        assert goal == max(pair) and residual <= 1e-4
        values.append(pair)
    assert values[0][0] == pytest.approx(values[0][1], rel=1e-7)
    # Values from the assembled reference. The weaker direction changes
    # when the outer layers move from the sides to the top and bottom.
    np.testing.assert_allclose(values[1], (6.46189389, 8.61504475), rtol=1e-7)
    assert values[1][0] < values[1][1] and values[2][0] > values[2][1]
    np.testing.assert_allclose(values[1], values[2][::-1], rtol=1e-7)


@pytest.mark.parametrize("matrix_free", [True, False])
def test_worst_switch(matrix_free):
    check_worst_switch(topo.OptimizationSettings(matrix_free=matrix_free))
