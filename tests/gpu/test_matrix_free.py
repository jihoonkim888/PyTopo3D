"""Check products, boundary elimination and the multilevel transfer operators."""

import numpy as np
import pytest

from pytopo3d.core.optimizer import _boundary, _evaluator
from pytopo3d.utils.filter import build_filter
from tests.test_nodal_physics import bar

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("No CUDA runtime", allow_module_level=True)


@pytest.mark.parametrize("radius", [0.5, 1, 1.75, 3, 9.5])
def test_cone_corners_and_transpose(radius):
    from pytopo3d.core._matrix_free import Cone

    shape = (3, 7, 2)
    op = Cone(shape, radius)
    matrix, _ = build_filter(7, 3, 2, radius)
    for x in (np.eye(1, 42)[0], np.linspace(-2, 1, 42)):
        np.testing.assert_allclose(
            cp.asnumpy(op.T @ cp.asarray(x)), matrix.T @ x, atol=2e-13
        )


def make_case(nx, ny, nz, nu, **material):
    kwargs = bar(nx, ny, nz)
    kwargs["nodal_forces"][1, -1, 1] += [60, -120, -45]
    mask, _, ndof, f, free, _ = _boundary(nx, ny, nz, None, None, None, None, **kwargs)
    args = (mask.shape, 1.5, mask, None, ndof, f, free)
    ev, _ = _evaluator(*args, True, matrix_free=True, poisson_ratio=nu, **material)
    return ev, args


@pytest.mark.parametrize("nu", [-0.15, 0.3, 0.4, 0.45, 0.49, 0.499])
def test_displacement_and_oblique_load(nu):
    nx, ny, nz = 7, 5, 3
    ev, args = make_case(nx, ny, nz, nu)
    cpu, _ = _evaluator(*args, False, matrix_free=False, poisson_ratio=nu)
    rho = np.linspace(0.4, 0.8, nx * ny * nz).reshape(ev.shape)
    reference = cpu.evaluate(rho, 2.5)
    c, *_ = ev.evaluate(cp.asarray(rho), 2.5)
    assert c == pytest.approx(reference[0], rel=1e-4)
    system = ev.system
    assert not system.used_jacobi
    storage = system.pre.blocks.data.ptr
    rho = rho[::-1].copy()
    reference = cpu.evaluate(rho, 2.5)
    c, *_ = ev.evaluate(cp.asarray(rho), 2.5)
    assert c == pytest.approx(reference[0], rel=1e-4)
    assert storage == system.pre.blocks.data.ptr and system.pre.steps == 2
    # Compare all displacement components with the assembled reference.
    u = system.previous.reshape(3, *system.ss)[system.sl]
    actual = cp.asnumpy(u.transpose(1, 3, 2, 0)).ravel()
    free = cpu.freedofs0
    expected = np.zeros_like(actual)
    expected[free] = cpu.solver_func(cpu.K[free, :][:, free], cpu.F[free])
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-4


def test_restrained_parents_sum_their_children_in_h8_order():
    """Use the actual fine-grid supports to find restrained cells independently."""
    from pytopo3d.core._multigrid import children

    ev, _ = make_case(9, 5, 3, nu=0.3)
    ev.evaluate(cp.linspace(0.2, 0.9, 135).reshape(ev.shape), 3.0)
    level = ev.system.pre
    q = level.base.mat[level.base.cells].get()
    free = level.base.mask[:, 1:-1, 1:-1, 1:-1].get()
    fixed = [
        (z, y, x) for z, y, x in np.ndindex(q.shape)
        if not free[:, z:z+2, y:y+2, x:x+2].all()
    ]
    masked = dict(zip(fixed, level.restrained.get(), strict=True))
    parents = sorted({(z // 2, y // 2, x // 2) for z, y, x in fixed})
    assert len(parents) < len(fixed)
    indices = np.ravel_multi_index(np.array(parents).T, level.child.cellshape)
    np.testing.assert_array_equal(level.parents.get(), indices)
    expected = np.zeros(level.blocks.shape)
    full = level.bundle.get()
    for row, parent in enumerate(np.ndindex(level.child.cellshape)):
        for k, offset in enumerate(children()):
            cell = tuple(2 * np.array(parent) + offset)
            if all(i < n for i, n in zip(cell, q.shape)):
                expected[row] += q[cell] * masked.get(cell, full[k])
    for _ in range(3):
        level.setup()
        actual = level.blocks.get()
        # The other cells use a matrix product, which can fuse the multiply and add.
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(actual[indices], expected[indices])


@pytest.mark.parametrize("dims", [(9, 5, 1), (33, 17, 9)])
def test_odd_extents_and_galerkin(dims):
    ev, _ = make_case(*dims, nu=0.4)
    ev.evaluate(cp.full(ev.shape, 0.75), 3)
    assert ev.residual <= 1e-4 and not ev.system.used_jacobi
    level = ev.system.pre
    rng = cp.random.RandomState(8)
    while not level.last:
        v = level.child.mask * rng.random_sample(level.child.sz).astype(cp.float32)
        fine = level.extend(v, cp.zeros(level.sz, cp.float32))
        restricted = level.coarsen(level.mult(fine))
        diff = level.child.mult(v) - restricted
        assert float(cp.linalg.norm(diff) / cp.linalg.norm(restricted)) < 3e-5
        level = level.child


def test_rejected_residual_and_bounded_retries(monkeypatch):
    from pytopo3d.core import _multigrid

    ev, _ = make_case(3, 3, 2, nu=0.3)
    calls = []

    def false_success(operator, rhs, **kwargs):
        calls.append(kwargs["maxiter"])
        return cp.zeros_like(rhs), 0

    monkeypatch.setattr(_multigrid, "cg", false_success)
    with pytest.raises(RuntimeError, match="residual"):
        ev.evaluate(cp.ones(ev.shape), 3)
    assert calls == [1200, 1500, 5000]


@pytest.mark.parametrize("graph", [False, True])
def test_residual_work_on_nearly_floating_pieces(graph):
    from scripts.compare_cpu_solvers import random_problem

    # These two binary fields can pass the norm test but miss the work on
    # a component held only by the small void stiffness.
    rng = np.random.default_rng(0)
    index = 0
    while index < 265:
        problem = random_problem(rng, True)
        if problem is None:
            continue
        index += 1
        if index not in (247, 265):
            continue
        args, material, rho = problem
        cpu, _ = _evaluator(*args, matrix_free=True, **material)
        gpu, _ = _evaluator(*args[:-1], True, matrix_free=True, **material)
        gpu.system.use_graph = graph
        reference, _, _ = cpu.evaluate(rho, 3.0)
        value, _, _ = gpu.evaluate(cp.asarray(rho), 3.0)
        assert gpu.residual <= 1e-4
        assert value == pytest.approx(reference, rel=1e-4, abs=1e-6)


def test_rescaled_load_and_stiffness():
    opts = bar(tension=6e-10)
    mask, _, ndof, f, free, _ = _boundary(4, 2, 3, None, None, None, None, **opts)
    ev, _ = _evaluator(
        mask.shape,
        1.0,
        mask,
        None,
        ndof,
        f,
        free,
        True,
        matrix_free=True,
        young_modulus=1e12,
    )
    c, _, _ = ev.evaluate(cp.ones(mask.shape), 3)
    expected = (6e-10) ** 2 * 4 / (2 * 3 * 1e12)
    assert c == pytest.approx(expected, rel=1e-4, abs=0.0)


@pytest.mark.parametrize("code", [0, 1])
def test_cg_status_and_checked_residual(monkeypatch, code):
    from pytopo3d.core import _multigrid

    ev, _ = make_case(3, 3, 2, nu=0.3)
    rho = cp.ones(ev.shape)
    ev.evaluate(rho, 3)
    approximate = ev.system.previous * 1.00005

    def near_success(operator, rhs, **kwargs):
        return approximate, code

    monkeypatch.setattr(_multigrid, "cg", near_success)
    if code:
        with pytest.raises(RuntimeError, match="Matrix-free CG failed"):
            ev.evaluate(rho, 3)
    else:
        ev.evaluate(rho, 3)
        assert 1e-5 < ev.residual < 1e-4
        assert not ev.system.used_jacobi


@pytest.mark.parametrize("option", [{}, {"matrix_free": False}])
def test_full_density_and_gpu_selection(tmp_path, option):
    import pytopo3d as topo

    p = topo.Problem(topo.Box(4, 4, 4), volume_fraction=1.0)
    p.fixed_dofs[:, 0, :, :] = True
    p.nodal_forces[2, -1, 2, 2] = -1.0
    result = topo.optimize(p, topo.OptimizationSettings(use_gpu=True, **option))
    assert result.info["stop_reason"] == "converged"
    assert 0 <= result.density.min() <= result.density.max() <= 1
    assert "CuPy" in result.info["solver"]
    assert ("matrix-free" in result.info["solver"]) == option.get("matrix_free", True)
    path = tmp_path / "result.stl"
    result.export_stl(path)
    report = topo.evaluate(p, result, stl_path=path, use_gpu=True, **option)
    other = topo.compare(p, {"density": result.density}, use_gpu=True, **option)
    assert report["solver"] == other["density"]["solver"] == result.info["solver"]
    assert report["physical"]["compliance"] == pytest.approx(result.info["compliance"], rel=1e-4)
    assert report["stl"]["changed_cells"] == 0


@pytest.mark.parametrize("nx,ny,nz", [(1, 1, 1), (2, 1, 3), (7, 5, 1)])
@pytest.mark.parametrize("radius", [1.0, 9.5])
def test_default_cuda_on_one_cell_thick_grids(nx, ny, nz, radius):
    import pytopo3d as topo

    opts = bar(nx, ny, nz, tension=1.0)
    rho, info = topo.top3d(
        nx, ny, nz, 1.0, 3.0, radius, 0.5, use_gpu=True, return_info=True, **opts
    )
    cpu = topo.assess_design(rho, volfrac=1.0, **opts)
    gpu = topo.assess_design(rho, volfrac=1.0, use_gpu=True, **opts)
    assert "matrix-free" in info["solver"] == gpu["solver"]
    assert info["stop_reason"] == "converged"
    np.testing.assert_allclose(rho, 1.0, atol=1e-12, rtol=0)
    expected = nx / (ny * nz)
    assert cpu["physical"]["compliance"] == pytest.approx(expected, rel=1e-8)
    assert gpu["physical"]["compliance"] == pytest.approx(expected, rel=1e-4)
    assert info["compliance"] == pytest.approx(expected, rel=1e-4)
