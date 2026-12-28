"""Select a direct CPU or assembled CUDA solver only when requested."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve as seq_solve

from .optional import HAS_CUPY, cp, cusp


@lru_cache(maxsize=1)
def _direct():
    try:
        from pypardiso import spsolve
    except (ImportError, OSError):
        return seq_solve, "SciPy spsolve (single-core)"
    return spsolve, "PyPardiso (multi-core)"


def _gpu_cg_solver(A, b):
    """Symmetric CG with a Jacobi preconditioner."""
    from cupyx.scipy.sparse.linalg import LinearOperator, cg

    if isinstance(A, csr_matrix):
        A = cusp.csr_matrix(A)
    if isinstance(b, np.ndarray):
        b = cp.asarray(b)
    inverse = 1.0 / (A.diagonal() + 1e-20)
    M = LinearOperator(A.shape, matvec=lambda x: inverse * x)
    x, info = cg(A, b, M=M)
    if info != 0:
        raise RuntimeError(f"CG failed to converge: info={info}")
    return x


def _default_cpu(matrix, rhs):
    return _direct()[0](matrix, rhs)


# The lazy default must be distinct from an explicit SciPy override, even
# when the caller uses the same display name as the default SciPy solver.
solvers = {"cpu": _default_cpu, "cpu_name": "CPU direct"}
if HAS_CUPY:
    solvers.update(gpu=_gpu_cg_solver, gpu_name="CuPy CG + Jacobi (GPU)")


def get_solver(use_gpu=False):
    """Return (solver_func, solver_name)."""
    if use_gpu:
        if "gpu" not in solvers:
            raise RuntimeError("GPU solver unavailable. Check the CuPy sparse linear algebra installation.")
        return solvers["gpu"], solvers["gpu_name"]
    if solvers["cpu"] is _default_cpu:
        return _direct()
    return solvers["cpu"], solvers["cpu_name"]
