"""Opt-in CUDA CG for MMA loads and adjoints.

Keep the standard H8 hierarchy and CG recurrence. Preconditioning uses
the existing single precision V-cycle. The outer solve, stiffness product
and independent acceptance checks use double precision. Each graph runs
one complete iteration, including the small dense coarse solve.
"""

import math

from ..utils.optional import HAS_CUPY, cp
from ._cuda_graph import GraphCycle
from ._kcycle import HEAD, T, _CheckedCG, _Rejected, blocks, fine_operator, i32, residual_source


def _source(ke):
    return HEAD + residual_source(ke, double=True) + r"""
// One warp per row of the coarse inverse. Never capture cuBLAS or a
// replaceable inverse pointer. The six faces of the halo stay zero.
extern "C" __global__ void dense(int n, const long long* idx, const double* a,
                                const float* x, float* y) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x & 31;
    if (i >= n) return;
    double t = 0.;
    for (int j=lane; j<n; j+=32) t += a[i*n+j]*x[idx[j]];
    for (int k=16; k>0; k>>=1) t += __shfl_down_sync(0xffffffff,t,k);
    if (!lane) y[idx[i]] = (float)t;
}
// s = (rho, beta, alpha, stop^2, completed steps, ||r||^2)
extern "C" __global__ void products(int n, const float* z, const double* r, double* part) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    SUMS(1)
    if (i<n) loc[0] = z[i]*r[i];
    REDUCE(1,part)
}
extern "C" __global__ void beta(int n, const double* part, double* s, int begin) {
    TOTAL(1)
    if (!threadIdx.x) {
        if (begin) s[4] = 0.;
        s[1] = begin ? 0. : sh[0][0]/s[0];
        s[0] = sh[0][0];
    }
}
extern "C" __global__ void direction(int n, const double* s, const float* z, double* p) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    // Ignore the previous direction, even a NaN, on the first iteration.
    if (i<n) p[i] = s[1] == 0. ? z[i] : z[i] + s[1]*p[i];
}
extern "C" __global__ void alpha(int n, const double* part, double* s) {
    TOTAL(1)
    if (!threadIdx.x) s[2] = s[0]>0 && sh[0][0]>0 ? s[0]/sh[0][0] : nan("");
}
extern "C" __global__ void update(int n, const double* s, const double* p, const double* q,
                                  double* u, double* r, float* small, double* part) {
    // Polling several graph launches together must not advance past the
    // first stopping point or overwrite a nonfinite residual.
    if (s[4] && (!isfinite(s[5]) || s[5] <= s[3])) return;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    SUMS(1)
    if (i<n) {
        u[i] += s[2]*p[i];
        const double v = r[i] - s[2]*q[i];
        r[i] = v;
        small[i] = (float)v;
        loc[0] = v*v;
    }
    REDUCE(1,part)
}
extern "C" __global__ void norm2(int n, const double* part, double* s) {
    if (s[4] && (!isfinite(s[5]) || s[5] <= s[3])) return;
    TOTAL(1)
    if (!threadIdx.x) {
        s[4] += 1.;
        s[5] = sh[0][0];
    }
}
extern "C" __global__ void stiffness(int X, int Y, int Z, const double* e,
        const u8* mb, const double* x, double* q, double* part) {
    NODE SUMS(1)
    if (i<N && INSIDE(i)) {
#define G(k,t) (x[i+(t)+(k)*N]-x[i+(k)*N])
""" + fine_operator(ke, "double", centre=False) + "\n#undef G\n" + "".join(
        f"{{const double vq=((mb[i]>>{k})&1)?{z}:0.;q[i+{k}*N]=vq;loc[0]+=x[i+{k}*N]*vq;}}"
        for k, z in enumerate("uvw")
    ) + "} REDUCE(1,part)}"


class FusedCG(_CheckedCG):
    name = "fused CG"
    basis = False

    def __init__(self, system, tolerance, fallback):
        super().__init__(tolerance)
        if not HAS_CUPY:
            raise RuntimeError("CUDA fused CG requires CuPy")
        self.allow_fallback = fallback
        self.system = system
        self.dims = tuple(map(i32, system.ss[::-1]))
        mask = system.mask
        self.mb = (mask[0] + 2 * mask[1] + 4 * mask[2]).astype(cp.uint8)
        self.grid, self.vector = blocks(system.N), blocks(system.n3)
        self.s = cp.zeros(6)
        self.part = cp.empty(3 * self.vector[0])
        self.u, self.r, self.p, self.q = (cp.zeros_like(system.b) for _ in range(4))
        mod = cp.RawModule(code=_source(system.KE))
        names = "dense products beta direction stiffness alpha update norm2 true_resid"
        self.k = {name: mod.get_function(name) for name in names.split()}
        self.cycle = None

    def refresh(self):
        """All captured arrays have stable addresses, even across design changes."""
        m = self.system
        if self.cycle is None:
            self.use_graph = m.use_graph
            self.allow_graph_fallback = m.allow_graph_fallback
            self.cycle = m.graph if m.use_graph else GraphCycle(m.pre, capture=False)
            level = self.cycle.bottom.level
            self.idx = level.idx.astype(cp.int64, copy=False)
            self.inverse = cp.empty_like(level.exact, order="C")
        elif self.cycle is not m.graph:
            self.cycle.refresh()
        self.inverse[:] = self.cycle.bottom.level.exact

    def _step(self, begin):
        k, m, cycle = self.k, self.system, self.cycle
        fine, bottom = cycle.steps[0], cycle.bottom
        cycle._down()
        n = i32(self.idx.size)
        k["dense"](blocks(32 * self.idx.size), (T,), (n, self.idx, self.inverse, bottom.r, bottom.v))
        cycle._up()
        count, size = i32(self.vector[0]), i32(m.n3)
        k["products"](self.vector, (T,), (size, fine.v, self.r, self.part))
        k["beta"]((1,), (T,), (count, self.part, self.s, i32(begin)))
        k["direction"](self.vector, (T,), (size, self.s, fine.v, self.p))
        k["stiffness"](self.grid, (T,), (*self.dims, m.mat, self.mb, self.p, self.q, self.part))
        k["alpha"]((1,), (T,), (i32(self.grid[0]), self.part, self.s))
        k["update"](self.vector, (T,), (size, self.s, self.p, self.q, self.u, self.r, fine.r, self.part))
        k["norm2"]((1,), (T,), (count, self.part, self.s))

    def _resid(self, u):
        m = self.system
        self.k["true_resid"](self.grid, (T,), (*self.dims, m.mat, self.mb, u, m.b, self.r, self.part))
        norm2, error, work = cp.asnumpy(self.part[: 3 * self.grid[0]].reshape(3, -1).sum(axis=1))
        self.work = float(abs(error) / work) if work > 0 and math.isfinite(work) else math.inf
        self.cycle.steps[0].r[:] = self.r
        return math.sqrt(norm2) / self.nb

    def _iterate(self, stop2):
        # Only the host poll is batched. The same norm test runs on every
        # step. A new right-hand side or refinement resets the device count.
        # A small error can grow when several basis fields are combined.
        # Spend a little more on the independent loads, then check each
        # reconstructed field against the original tolerance as usual.
        if self.basis:
            stop2 *= 0.2**2
        self.s[3] = stop2
        if not self.use_graph or self.system.N > 65536:
            return super()._iterate(stop2)
        completed = 0
        while completed < 128:
            for i in range(4):
                self._run(completed + i == 0)
                if not self.use_graph:
                    break
            count, rr = cp.asnumpy(self.s[4:6])
            self.iterations += int(count) - completed
            self.cg_iterations += int(count) - completed
            completed = int(count)
            if not math.isfinite(rr):
                raise _Rejected("nonfinite CG")
            if rr <= stop2:
                break

    def solve_rhs(self):
        """Use only this right-hand side's own start. Leave it intact for a retry."""
        m = self.system
        self.nb = float(cp.linalg.norm(m.b))
        if m.previous is None:
            self.u.fill(0)
            self.r[:] = m.b
            self.cycle.steps[0].r[:] = m.b
            initial = 1.0
        else:
            self.u[:] = m.previous
            initial = self._resid(self.u)
        residual = self._refine(initial)
        self._accepted(residual)
        return self.u, residual
