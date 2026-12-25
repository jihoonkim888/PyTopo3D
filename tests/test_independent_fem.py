"""A small dense reference. No production assembly, filter, OC or solver in the oracle."""

from itertools import product

import numpy as np
import pytest

from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.stiffness import lk_H8
from tests.test_gradient_check import _build

CORNERS = np.array([(x, y, z) for z in (0, 1) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]])
CASE = dict(
    nelx=4, nely=3, nelz=2, volfrac=0.45, penal=3.0, rmin=1.6, disp_thres=0.5, maxloop=3, tolx=0.0
)


def gauss_h8(nu):
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1 / (2 * (1 + nu))
    signs = 2 * CORNERS - 1
    ke = np.zeros((24, 24))
    for pt in product([-1 / np.sqrt(3), 1 / np.sqrt(3)], repeat=3):
        # Physical derivatives on a unit cube, with two Gauss points per axis.
        grad = np.empty((8, 3))
        for a in range(3):
            other = [i for i in range(3) if i != a]
            grad[:, a] = signs[:, a] * (1 + signs * pt)[:, other].prod(axis=1) / 4
        du = np.einsum("ai,jk->ajki", grad, np.eye(3)).reshape(24, 3, 3)
        eps = (du + du.transpose(0, 2, 1)) / 2
        trace = eps.trace(axis1=1, axis2=2)
        ke += (lam * np.outer(trace, trace) + 2 * mu * np.einsum("aij,bij->ab", eps, eps)) / 8
    return ke


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.42])
def test_element_quadrature_and_rigid_modes(nu):
    ke = lk_H8(nu)
    np.testing.assert_allclose(ke, gauss_h8(nu), atol=1e-12, rtol=0)
    for axis in np.eye(3):
        for motion in [np.tile(axis, 8), np.cross(axis, CORNERS).ravel()]:
            assert np.max(np.abs(ke @ motion)) < 1e-12
    assert np.linalg.eigvalsh(ke)[6] > 1e-8


def dense_solve(rho, penal=3.0):
    ny, nx, nz = rho.shape
    nodes = [(x, y, z) for z in range(nz + 1) for x in range(nx + 1) for y in range(ny + 1)]
    K = np.zeros((3 * len(nodes),) * 2)
    F = np.zeros(len(K))
    free = []
    for n, (x, y, z) in enumerate(nodes):
        if x:
            free.extend(range(3 * n, 3 * n + 3))
        if x == nx and z == 0:
            F[3 * n + 2] = -1
    ke = gauss_h8(0.3)
    dofs = {}
    for y, x, z in np.ndindex(rho.shape):
        indices = [3 * nodes.index(tuple(c)) + i for c in CORNERS + [x, y, z] for i in range(3)]
        dofs[y, x, z] = indices
        K[np.ix_(indices, indices)] += (1e-9 + (1 - 1e-9) * rho[y, x, z] ** penal) * ke
    u = np.zeros_like(F)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    energy = np.empty_like(rho)
    for idx, ids in dofs.items():
        energy[idx] = u[ids] @ ke @ u[ids]
    return K, F, u, free, energy


def test_scatter_and_equilibrium():
    evaluator, _, _, shape = _build(4, 3, 2, 1.6)
    rho = np.random.default_rng(432).uniform(0.3, 0.7, shape)
    K, F, u, free, energy = dense_solve(rho)
    c, _, _ = evaluator.evaluate(rho, 3.0)
    np.testing.assert_allclose(evaluator.K.toarray(), K, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(evaluator.F, F)
    np.testing.assert_array_equal(evaluator.freedofs0, free)
    actual = np.zeros_like(u)
    actual[free] = evaluator.solver_func(evaluator.K[free, :][:, free], F[free])
    reaction = K @ actual - F
    assert np.linalg.norm(reaction[free]) < 1e-8 * np.linalg.norm(F)
    reaction[free] = 0
    assert np.linalg.norm((reaction + F).reshape(-1, 3).sum(axis=0)) < 1e-8
    for value in [F @ u, actual @ K @ actual, ((1e-9 + (1 - 1e-9) * rho**3) * energy).sum()]:
        assert value == pytest.approx(c, rel=1e-8)


@pytest.mark.parametrize("matrix_free", [None, False])
def test_three_updates_and_saved_objectives(matrix_free):
    out, hist = top3d(
        **CASE, preserve_loads=False, save_history=True, history_frequency=1,
        matrix_free=matrix_free,
    )
    coords = np.array(list(np.ndindex(out.shape)))
    H = np.maximum(0, 1.6 - np.linalg.norm(coords[:, None] - coords[None, :], axis=2))
    A = H / H.sum(axis=1)[:, None]
    x = np.full(out.size, 0.45)
    for i in range(4):
        rho = A @ x
        frame = hist["density_history"][i]
        np.testing.assert_allclose(frame.ravel(), rho, rtol=0, atol=0.002)
        _, F, u, _, _ = dense_solve(frame)
        assert hist["compliance_history"][i] == pytest.approx(F @ u, rel=1e-8)
        if i == 3:
            break
        *_, energy = dense_solve(rho.reshape(out.shape))
        gain = A.T @ (3 * (1 - 1e-9) * rho**2 * energy.ravel()) / A.sum(axis=0)
        lo, hi = 0.0, 100 * gain.max()
        for _ in range(70):
            mid = (lo + hi) / 2
            trial = np.clip(x * np.sqrt(gain / mid), x - 0.2, x + 0.2).clip(0, 1)
            if (A @ trial).mean() > 0.45:
                lo = mid
            else:
                hi = mid
        x = trial
    np.testing.assert_array_equal(out, frame)


@pytest.mark.parametrize("penal", [1.0, 3.0])
@pytest.mark.parametrize("h", [1e-5, 1e-6])
def test_masked_derivatives(penal, h):
    ev, H, Hs, shape = _build(4, 3, 2, 1.6)
    mask = ev.obstacle_mask
    mask[1, 2, 0] = True
    x = np.random.default_rng(45).uniform(0.35, 0.65, shape)
    x[mask] = 0

    def values(design):
        rho = ((H @ design.ravel(order="F")) / Hs).reshape(shape, order="F")
        rho[mask] = 0
        c, dc, dv = ev.evaluate(rho, penal)
        return c, rho.sum(), dc, dv

    _, _, dc, dv = values(x)
    assert (dc[mask] == 0).all() and (dv[mask] == 0).all()
    for idx in [(1, 1, 0), (1, 2, 1), (2, 3, 1), (0, 0, 0)]:
        step = np.zeros(shape)
        step[idx] = h
        a, b = values(x + step), values(x - step)
        assert dc[idx] == pytest.approx((a[0] - b[0]) / (2 * h), rel=1e-4)
        assert dv[idx] == pytest.approx((a[1] - b[1]) / (2 * h), abs=1e-7)
