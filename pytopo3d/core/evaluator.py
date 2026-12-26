"""Assemble and solve the same masked SIMP problem on NumPy and CuPy."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from pytopo3d.core.compliance import element_compliance


class DensityEvaluator:
    """Common SIMP objective and filter adjoint for both stiffness operators."""

    def displacement(self):
        """Movement of every node [y, x, z, component] in the last state, as a NumPy array."""
        raise NotImplementedError

    def _adjoint(self, field):
        """Pull a physical derivative back through M D^-1 H M."""
        field[self.obstacle_mask] = 0.0
        gradient = (self.H.T @ (field.ravel(order="F") / self.Hs)).reshape(self.shape, order="F")
        gradient[self.obstacle_mask] = 0.0
        return gradient

    def evaluate(self, xPhys, penal: float, projection_derivative=None):
        """Return compliance and derivatives with respect to the design variables."""
        xp = self.xp
        delta = self.E0 - self.Emin
        modulus = self.Emin + delta * xPhys**penal
        energy = self._energy(modulus)
        c = float((modulus * energy).sum())
        if not np.isfinite(c) or c <= 0:
            raise RuntimeError(f"Invalid compliance: {c}. Check boundary conditions and rescale extreme loads.")
        dc = -penal * delta * xPhys ** (penal - 1) * energy
        if projection_derivative is None:
            dv = xp.ones_like(xPhys)
        else:
            dc *= projection_derivative
            dv = projection_derivative.copy()
        return c, self._adjoint(dc), self._adjoint(dv)


class ComplianceEvaluator(DensityEvaluator):
    """Assemble, solve, and return ``(c, dc, dv)`` on the selected array backend.

    Static problem data (element stiffness, the CSR scatter map and its preallocated
    structure, loads, supports, the density filter, and the obstacle mask) is built once
    and held. ``evaluate`` is then called per iteration with the current physical density
    and penalization.
    """

    def __init__(
        self,
        *,
        KE: np.ndarray,
        dup2uniq: np.ndarray,
        K: sp.csr_matrix,
        freedofs0: np.ndarray,
        F: np.ndarray,
        ndof: int,
        solver_func,
        edofMat: np.ndarray,
        shape: tuple[int, int, int],  # (nely, nelx, nelz) -- y first, per the array layout
        H: sp.csr_matrix,
        Hs: np.ndarray,
        obstacle_mask: np.ndarray,
        E0: float = 1.0,
        Emin: float = 1e-9,
        xp=np,
    ) -> None:
        self.xp = xp
        self.KE = KE
        self.dup2uniq = dup2uniq
        self.K = K
        self.freedofs0 = freedofs0
        self.F = F
        self.ndof = ndof
        self.solver_func = solver_func
        self.edofMat = edofMat
        self.shape = shape
        self.H = H
        self.Hs = Hs
        self.obstacle_mask = obstacle_mask
        self.E0 = E0
        self.Emin = Emin

    def _energy(self, modulus):
        xp = self.xp
        values = xp.kron(modulus.ravel(order="F"), self.KE.ravel())
        self.K.data.fill(0)
        xp.add.at(self.K.data, self.dup2uniq, values)
        free = self.freedofs0
        Kff = self.K[free, :][:, free]
        rhs = self.F[free]
        try:
            uf = self.solver_func(Kff, rhs)
        except Exception as exc:
            # Backends such as PyPardiso define their own exception types.
            # Keep the cause and let top3d attach the last saved snapshots.
            raise RuntimeError(f"Linear solve failed: {exc}") from exc
        # Check the true residual even if the iterative solver reported success.
        scale = xp.max(xp.abs(rhs))
        residual = float(xp.linalg.norm((Kff @ uf - rhs) / scale) / xp.linalg.norm(rhs / scale))
        self.residual = residual
        if not np.isfinite(residual) or residual > 1e-4:
            raise RuntimeError(f"Linear solve failed: relative residual {residual:.3g}")
        u = xp.zeros(self.ndof)
        u[free] = uf
        self.u = u
        energy = element_compliance(u, self.edofMat, self.KE).reshape(self.shape, order="F")
        return energy

    def displacement(self):
        ny, nx, nz = self.shape
        u = self.u if self.xp is np else self.xp.asnumpy(self.u)
        return u.reshape(nz + 1, nx + 1, ny + 1, 3).transpose(2, 1, 0, 3)
