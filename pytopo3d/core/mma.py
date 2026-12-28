"""The method of moving asymptotes for a goal and several limits.

Written from K. Svanberg, The method of moving asymptotes, Int. J. Numer. Methods Eng.
24 (1987) 359-373. Every step solves a separable convex approximation through its dual,
which has one unknown for each limit.
"""

import numpy as np

from ._timing import current

COST = 1000.0  # price of breaking a limit, for a goal and limits of order one
NEWTON = 60


class MMA:
    """Minimize f0(x) + z with f_i(x) <= z for the limits in worst and f_i(x) <= 0 for the others.

    z is the level of the worst case and appears only if worst names a limit. A limit
    that cannot be met is broken by as little as possible. The caller scales the
    goal and the limits to values of order one.
    """

    def __init__(self, lower, upper, move=0.2, reach=10.0):
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.span = self.upper - self.lower
        self.restart(move, reach)

    def restart(self, move, reach):
        """Forget the asymptotes, for example after the functions changed.

        move is the longest step and reach the most distant asymptote, both as parts
        of the range of a variable.
        """
        self.move, self.reach = move, reach
        self.past = []
        self.multipliers = None

    def _asymptotes(self, x):
        span = self.span
        if len(self.past) < 2:
            # Not far beyond the lower bound, or a variable close to it can drop out at once.
            left, right = np.clip(x - self.lower, 0.05 * span, 0.5 * span), 0.5 * span
        else:
            before, last = self.past
            turn = (x - last) * (last - before)
            # Closer after a variable turned round, further away while it keeps going.
            pace = np.where(turn < 0, 0.7, np.where(turn > 0, 1.2, 1.0))
            left = np.clip(pace * (last - self.low), 0.01 * span, self.reach * span)
            right = np.clip(pace * (self.high - last), 0.01 * span, self.reach * span)
        self.low, self.high = x - left, x + right
        self.past = [*self.past, x.copy()][-2:]

    def step(self, x, df0, f, df, worst=()):
        """Return the next x from the gradient of the goal and the limits at x."""
        f = np.asarray(f, float)
        df = np.asarray(df, float).reshape(f.size, x.size)
        self._asymptotes(x)
        low, high = self.low, self.high
        a = np.maximum.reduce([self.lower, low + 0.1 * (x - low), x - self.move * self.span])
        b = np.minimum.reduce([self.upper, high - 0.1 * (high - x), x + self.move * self.span])
        up, down = (high - x) ** 2, (x - low) ** 2
        # A little curvature keeps every variable determined.
        flat = 1e-5 * max(np.abs(df0).max(initial=0.0), np.abs(df).max(initial=0.0), 1e-300)
        p0 = up * (np.maximum(df0, 0.0) + flat)
        q0 = down * (np.maximum(-df0, 0.0) + flat)
        P, Q = up * np.maximum(df, 0.0), down * np.maximum(-df, 0.0)
        profile = current.get()
        if profile is not None:
            profile.arrays("sensitivities", (df0, df))
            profile.arrays("mma_coefficients", (p0, q0, P, Q))
        rest = f - (P / (high - x) + Q / (x - low)).sum(axis=1)
        level = np.zeros(f.size)
        level[list(worst)] = 1.0

        def primal(m):
            """The minimizer for given multipliers and the total coefficients."""
            p, q = p0 + m @ P, q0 + m @ Q
            root = np.sqrt(q / p)
            return np.clip((low + high * root) / (1 + root), a, b), p, q

        def value(m):
            y, p, q = primal(m)
            over = np.maximum(m - COST, 0.0)
            return (p / (high - y) + q / (y - low)).sum() + m @ rest - 0.5 * over @ over

        def newton(m, weight):
            """Gradient and Hessian of the dual with a barrier at zero."""
            y, p, q = primal(m)
            r, s = 1 / (high - y), 1 / (y - low)
            g = P @ r + Q @ s + rest - np.maximum(m - COST, 0.0) + weight / m
            inner = (y > a) & (y < b)
            slope = (P * r**2 - Q * s**2)[:, inner]
            bend = 2 * (p * r**3 + q * s**3)[inner]
            return g, -(slope / bend) @ slope.T - np.diag((m > COST) + weight / m**2)

        def barrier(m, weight):
            return value(m) + weight * np.log(m).sum()

        m = self.multipliers
        if m is None or m.size != f.size:
            m = np.ones(f.size)
        m = np.maximum(m, 1e-3)
        tied = level.any()
        if tied:  # the multipliers of the worst case share one unit of the goal z
            m = np.where(level > 0, m / (level @ m), m)
        weight = 1e-2
        for _ in range(NEWTON):
            g, H = newton(m, weight)
            if tied:
                H = np.block([[H, level[:, None]], [level[None, :], np.zeros((1, 1))]])
                d = np.linalg.solve(H, np.r_[-g, 0.0])[:-1]
            else:
                d = np.linalg.solve(H, -g)
            gain = g @ d
            # Stay above zero and go up. The dual is concave, so this ends.
            t = 1.0
            shrink = d < 0
            if shrink.any():
                t = min(t, 0.99 * float((-m[shrink] / d[shrink]).min()))
            here = barrier(m, weight)
            while barrier(m + t * d, weight) < here + 1e-4 * t * gain - 1e-13 * abs(here) and t > 1e-12:
                t *= 0.5
            m = m + t * d
            if gain <= 1e-2 * weight * f.size:
                if weight <= 1e-10:
                    break
                weight *= 0.03
        self.multipliers = m
        return primal(m)[0]
