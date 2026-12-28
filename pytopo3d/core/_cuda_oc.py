"""Fused double-precision filter and optimality criteria for the CUDA K-cycle.

Each evaluator owns its FFT plans, scratch arrays and derivative cache. The
OC search still brackets on the same grid as the ordinary array version.
"""

import math

import numpy as np

from ..utils.optional import HAS_CUPY, cp
from ..utils.oc_update import _choose_step
from ._kcycle import HEAD, T, KCycle, blocks
from ._matrix_free import MatrixFreeEvaluator
from .physical import DensityMap

i32 = np.int32
SRC = (
    HEAD
    + r"""
#define CELL const int t=blockIdx.x*blockDim.x+threadIdx.x,n=ny*nx*nz; const int z=t%nz,x=t/nz%nx,y=t/(nz*nx); const size_t w=z+(size_t)sz*(x+(size_t)sx*y);
#define DIMS int ny,int nx,int nz,int sy,int sx,int sz
extern "C" __global__ void candidate(DIMS,const double* __restrict__ d,const double* __restrict__ root,const double* __restrict__ cap,double s,double* __restrict__ R){ CELL if(t>=n)return;
 const double v=s<0.?(d[t]>0.&&root[t]>0.?1.:0.):d[t]*root[t]*s,lo=fmax(0.,d[t]-.2),hi=fmin(cap[t],d[t]+.2); R[w]=v<lo?lo:(v>hi?hi:v); }
extern "C" __global__ void linear(int n,const double* __restrict__ d,const double* __restrict__ root,const double* __restrict__ cap,const double* __restrict__ dv,double s,double* part){
 const int t=blockIdx.x*blockDim.x+threadIdx.x; SUMS(1) if(t<n){ const double v=s<0.?(d[t]>0.&&root[t]>0.?1.:0.):d[t]*root[t]*s,lo=fmax(0.,d[t]-.2),hi=fmin(cap[t],d[t]+.2); loc[0]=(v<lo?lo:(v>hi?hi:v))*dv[t]; } REDUCE(1,part) }
extern "C" __global__ void take(int n,const double* __restrict__ d,const double* __restrict__ root,const double* __restrict__ cap,double s,double* __restrict__ out,double* part){ // the chosen step and its largest change
 const int t=blockIdx.x*blockDim.x+threadIdx.x; double c=0.; if(t<n){ const double v=s<0.?(d[t]>0.&&root[t]>0.?1.:0.):d[t]*root[t]*s,lo=fmax(0.,d[t]-.2),hi=fmin(cap[t],d[t]+.2),u=v<lo?lo:(v>hi?hi:v); out[t]=u; c=fabs(u-d[t]); }
 __shared__ double sh[256]; sh[threadIdx.x]=c; __syncthreads(); for(int s2=128;s2>0;s2/=2){ if(threadIdx.x<s2)sh[threadIdx.x]=fmax(sh[threadIdx.x],sh[threadIdx.x+s2]); __syncthreads(); } if(threadIdx.x==0)part[blockIdx.x]=sh[0]; }
extern "C" __global__ void place(DIMS,const double* __restrict__ d,double* __restrict__ R){ CELL if(t<n)R[w]=d[t]; }
extern "C" __global__ void times(int n,const double* __restrict__ k,double* __restrict__ Z,double c){ const int t=blockIdx.x*blockDim.x+threadIdx.x; if(t<n){const double f=c*k[t];Z[2*t]*=f;Z[2*t+1]*=f;} }
extern "C" __global__ void volume(DIMS,const double* __restrict__ R,const double* __restrict__ hs,const double* __restrict__ cap,double beta,double edge,double* part){ CELL SUMS(1)
 if(t<n&&cap[t]>0.){ const double f=fmin(1.,fmax(0.,R[w]*hs[t])); loc[0]=beta==0.?f:fmin(1.,fmax(0.,.5+tanh(beta*(f-.5))/(2.*edge))); } REDUCE(1,part) }
extern "C" __global__ void density(DIMS,const double* __restrict__ R,const double* __restrict__ hs,const double* __restrict__ cap,const double* __restrict__ solid,double beta,double edge,double* __restrict__ rho,double* __restrict__ d){ CELL if(t>=n)return;
 const double f=fmin(1.,fmax(0.,R[w]*hs[t])); double g=f,e=1.; if(beta!=0.){const double h=tanh(beta*(f-.5)); g=fmin(1.,fmax(0.,.5+h/(2.*edge))); e=beta*(1.-h*h)/(2.*edge);} rho[t]=cap[t]>0.?g:solid[t]; d[t]=e; }
extern "C" __global__ void gather(DIMS,const double* __restrict__ R,const double* __restrict__ cap,double* __restrict__ g){ CELL if(t<n)g[t]=cap[t]>0.?R[w]:0.; }
extern "C" __global__ void pull(DIMS,const double* __restrict__ rho,const double* __restrict__ energy,const double* __restrict__ pd,const double* __restrict__ hs,const double* __restrict__ cap,double p,double delta,double* __restrict__ R,double* __restrict__ Q){
 CELL if(t>=n)return; const double a=cap[t]>0.?pd[t]*hs[t]:0.; R[w]=-p*delta*(p==3.?rho[t]*rho[t]:pow(rho[t],p-1.))*energy[t]*a; if(Q)Q[w]=a; }
extern "C" __global__ void gain(int n,const double* __restrict__ dc,const double* __restrict__ dv,const double* __restrict__ cap,double* __restrict__ g,double* part){
 const int t=blockIdx.x*blockDim.x+threadIdx.x; double c=0.; if(t<n){ c=cap[t]>0.?-dc[t]/dv[t]:0.; g[t]=c; if(!isfinite(c))c=__longlong_as_double(0x7ff0000000000000LL); } __shared__ double sh[256]; sh[threadIdx.x]=c; __syncthreads();
 for(int s2=128;s2>0;s2/=2){ if(threadIdx.x<s2)sh[threadIdx.x]=sh[threadIdx.x]>sh[threadIdx.x+s2]?sh[threadIdx.x]:sh[threadIdx.x+s2]; __syncthreads(); } if(threadIdx.x==0)part[blockIdx.x]=sh[0]; }
extern "C" __global__ void root(int n,const double* __restrict__ g,double scale,double eta,double* __restrict__ r){ const int t=blockIdx.x*blockDim.x+threadIdx.x; if(t<n){const double v=fmax(0.,g[t]/scale); r[t]=eta==.5?sqrt(v):pow(v,eta);} }
"""
)


class _Map(DensityMap):
    """x -> filtered -> projected density, its adjoint, and volumes of OC candidates."""

    def __init__(self, cone, Hs, excluded, solid):
        from cupyx.scipy.fft import get_fft_plan

        super().__init__(cone, Hs, excluded, solid, cp)
        shape = excluded.shape
        self.shape, self.n = shape, excluded.size
        mod = cp.RawModule(code=SRC)
        self.k = {
            name: mod.get_function(name)
            for name in (
                "candidate",
                "linear",
                "take",
                "place",
                "times",
                "volume",
                "density",
                "gather",
                "pull",
                "gain",
                "root",
            )
        }
        self.size = cone.size
        self.dims = tuple(i32(v) for v in (*shape, *self.size))
        self.R, self.Q = cp.zeros(self.size), cp.zeros(self.size)
        half = self.size[:2] + (self.size[2] // 2 + 1,)
        self.Z = cp.zeros(half, cp.complex128)
        self.kernel = cp.ascontiguousarray(cone.k)
        self.fwd = get_fft_plan(self.R, axes=(0, 1, 2), value_type="R2C")
        self.bwd = get_fft_plan(self.Z, shape=self.size, axes=(0, 1, 2), value_type="C2R")
        self.hs = cp.ascontiguousarray(1 / Hs.reshape(shape, order="F"))
        self.cap = cp.ascontiguousarray(~excluded, dtype=cp.float64)
        self.solid = cp.zeros(shape) if solid is None else cp.ascontiguousarray(solid, dtype=cp.float64)
        self.count = float(self.solid.sum())
        self.grid = blocks(self.n)
        self.part = cp.zeros(self.grid[0])
        self.root_, self.g = cp.zeros(shape), cp.zeros(shape)
        self.dv0 = None

    def convolve(self, R):
        from cupy.cuda import cufft

        self.fwd.fft(R, self.Z, cufft.CUFFT_FORWARD)
        self.k["times"](blocks(self.Z.size), (T,), (i32(self.Z.size), self.kernel, self.Z, 1.0 / R.size))
        self.bwd.fft(self.Z, R, cufft.CUFFT_INVERSE)

    def clear(self, R):  # the padding has to be empty again before the next transform
        R.fill(0)

    def __call__(self, x, beta):
        rho, d = cp.empty(self.shape), cp.empty(self.shape)
        self.clear(self.R)
        self.k["place"](self.grid, (T,), (*self.dims, cp.ascontiguousarray(x), self.R))
        self.convolve(self.R)
        self.k["density"](
            self.grid,
            (T,),
            (*self.dims, self.R, self.hs, self.cap, self.solid, float(beta), math.tanh(0.5 * beta), rho, d),
        )
        return rho, d if beta else None

    def adjoint(self, rho, energy, pd, p, delta):
        """Filtered derivatives of compliance and volume."""
        fixed = pd is None and self.dv0 is not None
        one = cp.ones(self.shape) if pd is None else pd
        self.clear(self.R)
        if not fixed:
            self.clear(self.Q)
        self.k["pull"](
            self.grid,
            (T,),
            (
                *self.dims,
                rho,
                energy,
                one,
                self.hs,
                self.cap,
                float(p),
                float(delta),
                self.R,
                np.uint64(0) if fixed else self.Q,
            ),
        )
        out = []
        for R in (self.R, None if fixed else self.Q):
            if R is None:
                out.append(self.dv0)
                continue
            self.convolve(R)
            g = cp.empty(self.shape)
            self.k["gather"](self.grid, (T,), (*self.dims, R, self.cap, g))
            out.append(g)
        if pd is None:
            self.dv0 = out[1]
        return out

    def update(self, x, dc, dv, target, beta, damping, search, profile):
        x = cp.ascontiguousarray(x)
        k, part = self.k, self.part
        k["gain"](self.grid, (T,), (i32(self.n), dc, dv, self.cap, self.g, part))
        scale = float(part.max())
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError("OC needs finite gradients and a positive descent direction")
        k["root"](self.grid, (T,), (i32(self.n), self.g, scale, float(damping), self.root_))
        edge = math.tanh(0.5 * beta)

        def volume(s):
            if profile is not None:
                profile.calls["volume_checks"] += 1
            if beta:
                self.clear(self.R)
                k["candidate"](self.grid, (T,), (*self.dims, x, self.root_, self.cap, float(s), self.R))
                self.convolve(self.R)
                k["volume"](self.grid, (T,), (*self.dims, self.R, self.hs, self.cap, float(beta), edge, part))
            else:
                k["linear"](self.grid, (T,), (i32(self.n), x, self.root_, self.cap, dv, float(s), part))
            estimate = self.count + float(part.sum())
            if not beta and self.count and abs(estimate - target) <= 1e-12 * self.n:
                # Match the ordinary physical-volume check near the budget.
                trial = cp.empty(self.shape)
                k["take"](self.grid, (T,), (i32(self.n), x, self.root_, self.cap, float(s), trial, part))
                return float(self(trial, beta)[0].sum())
            return estimate

        # -1 selects the largest admissible move, 0 the lower bound.
        # Avoid multiplying tiny positive gains by a large finite sentinel.
        def candidate(multiplier):
            return multiplier**-damping

        s = _choose_step(candidate, volume, target, 0.0, -1.0, search)
        out = cp.empty(self.shape)
        k["take"](self.grid, (T,), (i32(self.n), x, self.root_, self.cap, float(s), out, part))
        return out, float(part.max())


class KCycleEvaluator(MatrixFreeEvaluator):
    """The standard OC physics with a guarded single-load linear solver."""

    system_type = KCycle

    def __init__(self, shape, rmin, obstacle_mask, solid_mask, ndof, F, free, scale, nu):
        if not HAS_CUPY:
            raise RuntimeError("CUDA K-cycle requires CuPy")
        super().__init__(shape, rmin, obstacle_mask, solid_mask, ndof, F, free, scale, nu)
        self.density_map = None
        # With only one nontrivial axis the padded arrays are both C- and
        # F-contiguous. CuPy's explicit real FFT plans reject them. Keep
        # the standard filter and update while accelerating elasticity.
        if rmin > 1 and sum(n > 1 for n in shape) >= 2:
            solid = None if solid_mask is None else cp.asarray(solid_mask)
            self.density_map = _Map(self.H, self.Hs, self.obstacle_mask, solid)

    def evaluate(self, rho, penal, projection_derivative=None):
        if self.density_map is None:
            return super().evaluate(rho, penal, projection_derivative)
        rho = cp.ascontiguousarray(rho, dtype=cp.float64)
        if projection_derivative is not None:
            projection_derivative = cp.ascontiguousarray(projection_derivative, dtype=cp.float64)
        delta = self.E0 - self.Emin
        modulus = self.Emin + delta * (rho * rho * rho if penal == 3 else rho**penal)
        energy = cp.ascontiguousarray(self._energy(modulus))
        c = float(cp.vdot(modulus, energy))
        if not np.isfinite(c) or c <= 0:
            raise RuntimeError(
                f"Invalid compliance: {c}. Check boundary conditions and rescale extreme loads."
            )
        return (c, *self.density_map.adjoint(rho, energy, projection_derivative, penal, delta))
