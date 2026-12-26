"""The optimizer behind limits and worst cases, against published and independent answers."""

import numpy as np
import pytest
from scipy.optimize import minimize

from pytopo3d.core.mma import MMA

BOXES = np.array([61, 37, 19, 7, 1.0])


def run(x, functions, lower, upper, steps=60, worst=(), move=1.0):
    """functions(x) returns the gradient of the goal, the limits and their gradients."""
    solver = MMA(np.full(x.size, lower), np.full(x.size, upper), move=move)
    for _ in range(steps):
        x = solver.step(x, *functions(x), worst=worst)
    return x, solver


def test_cantilever_of_five_boxes():
    """Svanberg (1987), section 5: weight 1.340 at (6.016, 5.309, 4.494, 3.502, 2.153)."""

    def beam(x):
        return np.full(5, 0.0624), [(BOXES / x**3).sum() - 1], -3 * BOXES / x**4

    x, _ = run(np.full(5, 5.0), beam, 1.0, 10.0, steps=25)
    np.testing.assert_allclose(x, [6.016, 5.309, 4.494, 3.502, 2.153], atol=1e-3)
    assert 0.0624 * x.sum() == pytest.approx(1.340, abs=5e-4)
    assert (BOXES / x**3).sum() == pytest.approx(1, abs=1e-7)


def test_two_limits_agree_with_slsqp():
    def beam(x):
        f = [(BOXES / x**3).sum() - 1, (x[0] + x[1]) / 11 - 1]
        return np.full(5, 0.0624), f, [-3 * BOXES / x**4, np.array([1, 1, 0, 0, 0]) / 11]

    x, solver = run(np.full(5, 5.0), beam, 1.0, 10.0)
    other = minimize(
        lambda y: 0.0624 * y.sum(), np.full(5, 5.0), method="SLSQP", bounds=[(1, 10)] * 5, tol=1e-14,
        constraints=[{"type": "ineq", "fun": lambda y, i=i: -beam(y)[1][i]} for i in range(2)],
    )
    np.testing.assert_allclose(x, other.x, atol=1e-4)
    assert (solver.multipliers > 1e-3).all()


@pytest.mark.parametrize("seed", range(6))
def test_worst_case_agrees_with_slsqp(seed):
    """Reciprocal responses under one budget, as in a structure with several loads."""
    rng = np.random.default_rng(seed)
    n, cases = 30, 3
    A = rng.uniform(0.1, 1, (cases, n)) * rng.uniform(0.3, 1, (cases, 1))
    A /= n

    def functions(x):
        return np.zeros(n), [*(A @ (1 / x)), x.mean() / 0.4 - 1], [*(-A / x**2), np.full(n, 1 / n / 0.4)]

    x, solver = run(np.full(n, 0.4), functions, 0.01, 1.0, worst=range(cases), move=0.2)
    other = minimize(
        lambda v: v[-1], np.r_[np.full(n, 0.4), 3.0], method="SLSQP", tol=1e-14, options={"maxiter": 500},
        bounds=[(0.01, 1)] * n + [(0, 100)],
        constraints=[
            {"type": "ineq", "fun": lambda v: v[-1] - A @ (1 / v[:-1])},
            {"type": "ineq", "fun": lambda v: 0.4 - v[:-1].mean()},
        ],
    )
    assert x.mean() == pytest.approx(0.4, abs=1e-6)
    assert (A @ (1 / x)).max() == pytest.approx(other.fun, rel=1e-5)
    assert solver.multipliers[:cases].sum() == pytest.approx(1, abs=1e-6)


def test_a_slack_limit_costs_nothing():
    def functions(x):
        return 2 * (x - 0.3), [x.sum() - 100], np.ones(x.size)

    x, solver = run(np.full(8, 0.9), functions, 0.0, 1.0, move=0.2)
    # The asymptotes never come closer than 1% of the range, so x swings by less than that.
    np.testing.assert_allclose(x, 0.3, atol=0.01)
    assert solver.multipliers[0] < 1e-6


def test_an_impossible_limit_is_broken_as_little_as_possible():
    def functions(x):
        return np.ones(x.size), [2 - x.mean()], np.full(x.size, -1 / x.size)

    x, _ = run(np.full(5, 0.5), functions, 0.0, 1.0, move=0.2)
    np.testing.assert_allclose(x, 1, atol=1e-6)


def test_a_large_problem_stays_quick_and_exact():
    n = 100_000
    rng = np.random.default_rng(1)
    a = rng.uniform(0.1, 1, n)

    def functions(x):
        return -a / x**2 / n, [x.mean() / 0.3 - 1], np.full(n, 1 / n / 0.3)

    x, _ = run(np.full(n, 0.3), functions, 0.001, 1.0, steps=30, move=0.2)
    # The answer is x = min(1, k sqrt(a)) with the k that spends the budget.
    lo, hi = 0.0, 10.0
    for _ in range(80):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if np.minimum(1, k * np.sqrt(a)).mean() < 0.3 else (lo, k)
    np.testing.assert_allclose(x, np.minimum(1, lo * np.sqrt(a)), atol=2e-3)
