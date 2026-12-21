"""Opt-in physical density mapping and continuation for the SIMP loop."""

from numbers import Integral, Real

import numpy as np

from pytopo3d.utils.filter import apply_filter


def stages(penal, projection, beta, beta_continuation, penal_continuation, interval):
    """Return (first update index, beta, SIMP power) for each distinct stage."""
    for flag in (projection, beta_continuation, penal_continuation):
        if not isinstance(flag, bool):
            raise ValueError("projection and continuation switches must be boolean")
    if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
        raise ValueError("continuation_interval must be a positive integer")
    if isinstance(beta, bool) or not isinstance(beta, Real) or not 1 <= beta <= 16:
        raise ValueError("projection_beta must be in [1, 16]")
    powers = np.linspace(1, penal, 5) if penal_continuation else [penal]
    betas = [0.0]
    if projection:
        betas = [float(beta)]
        if beta_continuation:
            betas = [b for b in (1.0, 2.0, 4.0, 8.0) if b < beta] + betas
    result = []
    for i in range(max(len(powers), len(betas))):
        pair = betas[min(i, len(betas) - 1)], float(powers[min(i, len(powers) - 1)])
        if not result or pair != result[-1][1:]:
            result.append((int(i * interval), *pair))
    return result


def project(filtered, beta, xp):
    """Normalized tanh at eta = 1/2, with its pointwise derivative."""
    if not beta:
        return filtered, None
    edge = np.tanh(0.5 * beta)
    t = xp.tanh(beta * (filtered - 0.5))
    return xp.clip(0.5 + t / (2 * edge), 0.0, 1.0), beta * (1 - t * t) / (2 * edge)


def initial_value(fraction, beta):
    if not beta or fraction in (0.0, 1.0):
        return fraction
    return 0.5 + np.arctanh((2 * fraction - 1) * np.tanh(beta / 2)) / beta


class DensityMap:
    """Free design variables are zero on both masks. Solids are set after filtering."""

    def __init__(self, H, Hs, excluded, solid, xp):
        self.H = H
        self.Hs = Hs
        self.excluded = excluded
        self.solid = solid
        self.xp = xp

    def __call__(self, x, beta):
        field = apply_filter(self.H, x, self.Hs, x.shape, use_gpu=self.xp is not np)
        # Both sparse and FFT weighted averages can round just outside [0, 1].
        # Restore the physical bounds here, before projection and SIMP.
        self.xp.clip(field, 0.0, 1.0, out=field)
        rho, derivative = project(field, beta, self.xp)
        rho[self.excluded] = 0.0
        if self.solid is not None:
            rho[self.solid] = 1.0
        return rho, derivative

    def feasible(self, x, beta, target):
        """Rebalance a beta transition before taking any OC moves at that stage."""
        if float(self(x, beta)[0].sum()) <= target:
            return x
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if float(self(x * mid, beta)[0].sum()) <= target:
                lo = mid
            else:
                hi = mid
        return x * lo
