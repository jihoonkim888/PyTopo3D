"""Geometric multigrid preconditioner for a double-precision H8 solve.
All corrections are checked using the original double-precision full stiffness operator.
No coarsening is applied to the physical design, energies or returned derivatives.
"""

import inspect
import logging
import math
import weakref

import numpy as np

try:
    import cupy as cp
    from cupyx.scipy.sparse.linalg import LinearOperator, cg

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

from ._matrix_free import V, stencil
from ._timing import measure

if HAS_CUPY:
    _TOL = "rtol" if "rtol" in inspect.signature(cg).parameters else "tol"
    D = cp.float64
    S = cp.float32

common = r"""
extern "C" __global__ void restrict3(int X,int Y,int Z,int U,int V,int W,const float* fine,float* coarse){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int m=U*V*W,n=X*Y*Z;
 if(i>=m)return;
 int x=i%U,y=i/U%V,z=i/(U*V);
 float a=0,b=0,c=0;
 if(x>0&&x<U-1&&y>0&&y<V-1&&z>0&&z<W-1){
  const int cx=x*2-1,cy=y*2-1,cz=z*2-1;
  #pragma unroll
  for(int t=0;t<27;t++){
   int dx=t%3-1,dy=t/3%3-1,dz=t/9-1;
   int j=cx+dx+(cy+dy+(cz+dz)*Y)*X;
   if(cx+dx>=X-1||cy+dy>=Y-1||cz+dz>=Z-1)continue;
   float f=(dx?.5f:1.f)*(dy?.5f:1.f)*(dz?.5f:1.f);
   a+=fine[j]*f;b+=fine[j+n]*f;c+=fine[j+n*2]*f;
  }
 }
 coarse[i]=a;coarse[i+m]=b;coarse[i+2*m]=c;
}
extern "C" __global__ void prolong3(int X,int Y,int Z,int U,int V,int W,const float* coarse,float* fine,const float* mask){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int m=U*V*W,n=X*Y*Z;
 if(i>=n)return;
 int x=i%X,y=i/X%Y,z=i/(X*Y);
 float a=0,b=0,c=0;
 if(x>0&&x<X-1&&y>0&&y<Y-1&&z>0&&z<Z-1){
  int lo=(x+1)/2+U*((y+1)/2+V*((z+1)/2));
  int dx=(x+1)&1,dy=((y+1)&1)*U,dz=((z+1)&1)*U*V;
  #pragma unroll
  for(int t=0;t<8;t++){
   int j=lo+((t&1)?dx:0)+((t&2)?dy:0)+((t&4)?dz:0);
   a+=coarse[j];b+=coarse[m+j];c+=coarse[2*m+j];
  }
 }
 fine[i]+=.125f*a*mask[i];fine[i+n]+=.125f*b*mask[i+n];fine[i+2*n]+=.125f*c*mask[i+2*n];
}
"""
if HAS_CUPY:
    down = cp.RawKernel(common, "restrict3")
    up = cp.RawKernel(common, "prolong3")


# Symmetric 24 by 24 element blocks have 300 distinct entries. Store
# the lower triangle in row order and unpack only a bounded batch for
# the next Galerkin product. The first coarse grid dominates storage.
_TRI = np.tril_indices(24)
_i, _j = np.indices((24, 24))
_hi = np.maximum(_i, _j)
_UNPACK = _hi * (_hi + 1) // 2 + np.minimum(_i, _j)


def kernel_assembly():
    # Element matrices ordered (z,y,x,300), write node-centric 27-point stencil.
    src = r"""
    extern "C" __global__ void build(int X,int Y,int Z,const double* E,float* A,float* inv,double* dense){
      int i=blockIdx.x*blockDim.x+threadIdx.x;
      const int N=X*Y*Z;
      if(i>=N*243)return;
      int m=i/N,s=i%N, x=s%X-1,y=s/X%Y-1,z=s/(X*Y)-1;
      const int dx=m/9%3-1,dy=m/27%3-1,dz=m/81-1, a=m/3%3,b=m%3;
      double val=0.;
      int n=X-3,v=Y-3,w=Z-3;
      if(x>=0&&x<=n&&y>=0&&y<=v&&z>=0&&z<=w){
        #pragma unroll
        for(int k=0;k<8;k++){
          int px=k%2,py=k/2%2,pz=k/4;
          int u=px+dx,t=py+dy,r=pz+dz;
          int cx=x-px,cy=y-py,cz=z-pz;
          if((unsigned)u>1||(unsigned)t>1||(unsigned)r>1||(unsigned)cx>=n||(unsigned)cy>=v||(unsigned)cz>=w)continue;
          int q=(px^py)+2*py+4*pz, j=(u^t)+2*t+4*r;
          int el=cx+n*(cy+v*cz);
          int r0=3*q+a, r1=3*j+b;
          int hi=max(r0,r1), lo=min(r0,r1);
          val+=E[el*300+hi*(hi+1)/2+lo];
        }
      }
      A[i]=(float)val;
      if(m/9==13&&a==b)inv[s+N*a]=val>1.e-25?1./val:0.;
      if(dense && val!=0.){
        int d=s+dx+dy*X+dz*X*Y;
        dense[(s+a*N)*3*N+d+b*N]=val;
      }
    }
    """
    return cp.RawKernel(src, "build")


if HAS_CUPY:
    assembly = kernel_assembly()
    # One thread owns each coefficient of a restrained coarse element.
    # Sum the masked contributions directly in local H8 order. Subtracting
    # unmasked terms after assembly can lose precision at the supports.
    restrained_blocks = cp.RawKernel(r"""
    extern "C" __global__ void restrained_blocks(
        int count, const int* parents, const int* rows, const double* masked,
        const double* full, const double* weights, double* blocks) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count * 300) return;
        int group = i / 300, col = i % 300;
        int parent = parents[group];
        double value = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int row = rows[group * 8 + k];
            double entry = row < 0 ? full[k * 300 + col] : masked[300LL * row + col];
            value += __dmul_rn(entry, weights[parent * 8 + k]);
        }
        blocks[parent * 300 + col] = value;
    }
    """, "restrained_blocks")


def stencil27():
    code = [
        'extern "C" __global__ void mul(int X,int Y,int Z,const float* __restrict__ A,const float* __restrict__ x,float* y){',
        "int i=blockIdx.x*blockDim.x+threadIdx.x;int N=X*Y*Z;if(i>=N)return;",
        "float a=0.f,b=0.f,c=0.f;",
        "if(i%X>0 && i%X<X-1 && i/X%Y>0 && i/X%Y<Y-1 && i/(X*Y)>0 && i/(X*Y)<Z-1){",
        "#pragma unroll 3",
        "for(int d=0;d<27;d++){int j=i+(d%3-1)+(d/3%3-1)*X+(d/9-1)*X*Y;",
    ]
    for s, y in enumerate("abc"):
        for v in range(3):
            code.append(f"{y}+=A[i+(9*d+{3 * s + v})*N]*x[j+N*{v}];")
    code.append("}} y[i]=a;y[i+N]=b;y[i+N*2]=c;}")
    return cp.RawKernel("\n".join(code), "mul")


if HAS_CUPY:
    spmv = stencil27()


def grid(n):
    return ((int(n) + 255) // 256,)


def bounds(xyz):
    return tuple(np.int32(v) for v in xyz)


def trilinear(p):
    # Child-node displacement values from parent corner values, in the local H8 order.
    p = (V + p[None, :]) * 0.5
    return np.kron(
        np.prod(np.where(V[None, :, :], p[:, None, :], 1 - p[:, None, :]), axis=2),
        np.eye(3),
    )


def children():
    # corner order K uses 000,100,110,010,001,101,111,011
    return tuple((int(z), int(y), int(x)) for x, y, z in V)


class Level:
    """One V-cycle level. The fine level always transfers to at least one child.

    Pad odd extents to the next even count with zero-stiffness cells.
    P is trilinear interpolation masked at constrained fine degrees of
    freedom. Use its transpose for restriction and P.T @ K @ P on children.
    """

    def __init__(self, n, base=None):
        self.n = n  # X,Y,Z cells
        # A solve owns its levels. Avoid keeping CUDA buffers alive through
        # a reference cycle when running many independent problems.
        self.base = None if base is None else weakref.proxy(base)
        self.dims = bounds([v + 3 for v in n])
        self.N = math.prod(n + 3 for n in n)
        self.sz = 3 * self.N
        self.cellshape = n[::-1]
        self.ss = tuple(v + 3 for v in self.cellshape)
        self.mask = cp.zeros(self.ss, S)
        self.mask[1:-1, 1:-1, 1:-1] = 1
        self.mask = (
            cp.tile(self.mask.ravel(), 3)
            if base is None
            else base.mask.ravel().astype(S)
        )
        self.inv = cp.empty(self.sz, S)
        self.last = base is None and math.prod(k + 1 for k in n) <= 520
        if self.last:
            self.idx = cp.nonzero(self.mask)[0]
            self.dense = cp.empty((self.sz, self.sz), D)
        else:
            self.child = Level(tuple((k + 1) // 2 for k in n))
        self.tri = tuple(cp.asarray(k) for k in _TRI)
        self.unpack = cp.asarray(_UNPACK)
        if base is not None:
            # Reserve the dominant contiguous work array once. Otherwise
            # short-lived allocations in CG can fragment it between updates.
            self.blocks = cp.empty((math.prod(self.child.cellshape), 300), D)
            # K_e <= lambda_max * diag(K_e) also bounds the assembled
            # operator after positive weighting and Dirichlet restriction.
            bound = np.linalg.eigvalsh(base.KE / base.KE[0, 0])[-1]
            self.omega = cp.float32(1 / max(6.1, 1.02 * bound))
            self.stencil = stencil(base.KE, *n, single=True)
            self.mat = cp.empty_like(base.mat, dtype=S)
            # For unrestrained elements only eight possible interpolation tables are needed.
            self.bundle = cp.asarray(
                np.stack([(trilinear(v).T @ base.KE @ trilinear(v))[_TRI] for v in V]),
                dtype=D, order="C",
            )
            # Form the actual block for each element touching a restraint.
            # Rollers need a different mask per axis.
            bc = base.mask[:, 1:-1, 1:-1, 1:-1]
            mx = [
                bc[:, z : z + n[2], y : y + n[1], x : x + n[0]]
                for z, y, x in children()
            ]
            fix = cp.nonzero(cp.any(sum(mx) != 8, axis=0))
            near = cp.stack([m[(slice(None),) + fix].T for m in mx], axis=1).reshape(
                -1, 24
            )
            z, y, x = fix
            which = (x % 2) ^ (y % 2)
            which += 2 * (y % 2) + 4 * (z % 2)
            T = cp.asarray(np.asarray([trilinear(v) for v in V]))[which]
            masked = T * near[:, :, None]
            reduced = masked.transpose(0, 2, 1) @ (cp.asarray(base.KE) @ masked)
            self.restrained = cp.ascontiguousarray(reduced[:, self.tri[0], self.tri[1]], dtype=D)
            # Each parent has eight slots in the same order as bundle and
            # values. Padding gets zero weight. Unrestrained cells use bundle.
            nx, ny, _ = self.child.n
            parent = ((z // 2) * ny + y // 2) * nx + x // 2
            self.parents, group = cp.unique(parent.astype(cp.int32), return_inverse=True)
            self.rows = cp.full((self.parents.size, 8), -1, dtype=cp.int32)
            self.rows[group.ravel(), which] = cp.arange(parent.size, dtype=cp.int32)
        else:
            self.A = cp.empty((243, self.N), S)
            self.power = cp.random.RandomState(321).standard_normal(self.sz, dtype=S)
        self.tab = [cp.asarray(trilinear(v)) for v in V]
        self.steps = 0

    def mult(self, x, out=None):
        b = cp.empty_like(x) if out is None else out
        if self.base is not None:
            self.stencil(grid(self.N), (256,), (self.mat, x, self.mask, b))
        else:
            spmv(grid(self.N), (256,), (*self.dims, self.A, x, b))
        return b

    def update_fine(self):
        """Copy the current fine operator and Jacobi weights in place."""
        self.mat[:] = self.base.mat
        self.inv[:] = (self.mask.reshape(3, *self.ss) * self.base.inv).ravel()

    def setup(self, E=None):
        self.steps += 1
        if self.base is None:
            if self.last:
                self.dense.fill(0)
            assembly(
                grid(self.N * 243),
                (256,),
                (
                    *self.dims,
                    E,
                    self.A,
                    self.inv,
                    self.dense if self.last else np.uint64(0),
                ),
            )
            if self.last:
                # Only the coarsest preconditioner block is regularised. No shift of the fine operator.
                K = self.dense[self.idx[:, None], self.idx]
                scale = cp.sqrt(cp.maximum(cp.diag(K), 1e-19))
                K = K / scale[:, None] / scale[None, :]
                K = 0.5 * (K.T + K) + cp.eye(len(scale)) * 1e-10
                self.exact = cp.linalg.inv(K) / scale[:, None] / scale[None, :]
                return
            w = self.power
            for k in range(20 if self.steps == 1 else 3):
                y = self.inv * self.mult(w)
                eig = cp.linalg.norm(y)
                w = y / cp.maximum(eig, 1e-30)
            self.power = w
            self.omega = cp.float32(1.0) / cp.maximum(
                cp.float32(6.4), eig * cp.float32(1.30)
            )
        else:
            self.update_fine()
        p = self.child
        if self.base is not None:
            q = self.base.mat[self.base.cells]
            values = cp.zeros(p.cellshape + (8,), D)
            for j, (z, y, x) in enumerate(children()):
                f = q[z::2, y::2, x::2]
                values[: f.shape[0], : f.shape[1], : f.shape[2], j] = f
            block = self.blocks
            cp.matmul(values.reshape(-1, 8), self.bundle, out=block)
            if self.parents.size:
                restrained_blocks(
                    grid(self.parents.size * 300), (256,),
                    (np.int32(self.parents.size), self.parents, self.rows, self.restrained, self.bundle, values, block),
                )
            parent = block.reshape(p.cellshape + (300,))
        else:
            parent = cp.zeros(p.cellshape + (300,), D)
            depth = max(1, 16384 // math.prod(p.cellshape[1:]))
            for T, (z, y, x) in zip(self.tab, children()):
                e = E[z::2, y::2, x::2]
                for offset in range(0, e.shape[0], depth):
                    slab = e[offset : offset + depth]
                    dest = parent[
                        offset : offset + slab.shape[0], : e.shape[1], : e.shape[2]
                    ]
                    self._accumulate(slab, T, dest)
        p.setup(parent)

    def _accumulate(self, slab, T, dest):
        # Keep scratch arrays local so they die before the next slab or level.
        R = slab[..., self.unpack].reshape(-1, 24)
        prod = (R @ T).reshape(-1, 24, 24)
        dest += (T.T @ prod)[:, self.tri[0], self.tri[1]].reshape(dest.shape)

    def coarsen(self, x, out=None):
        r = cp.empty(self.child.sz, S) if out is None else out
        down(grid(self.child.N), (256,), (*self.dims, *self.child.dims, x, r))
        return r

    def extend(self, x, v):
        up(grid(self.N), (256,), (*self.dims, *self.child.dims, x, v, self.mask))
        return v

    def cycle(self, r):
        if self.last:
            v = cp.zeros_like(r)
            v[self.idx] = self.exact @ r[self.idx].astype(D)
            return v
        a = self.inv * r
        v = a * (self.omega * cp.float32(1.12))
        v += (r - self.mult(v)) * self.inv * (self.omega * cp.float32(4.5))
        c = self.child.cycle(self.coarsen(r - self.mult(v)))
        self.extend(c, v)
        v += (r - self.mult(v)) * self.inv * (self.omega * cp.float32(4.5))
        v += (r - self.mult(v)) * self.inv * (self.omega * cp.float32(1.12))
        return v


def prepare(m):
    """Refresh the hierarchy once for a new modulus field."""
    if m.pre is None:
        m.pre = Level((m.nx, m.ny, m.nz), m)
    m.pre.setup()
    if m.use_graph:
        if m.graph is None:
            from ._cuda_graph import GraphUnsupported, capture

            try:
                m.graph = capture(m.pre)
            except GraphUnsupported as exc:
                if not m.allow_graph_fallback:
                    raise
                m.use_graph = False
                m.graph_unavailable = str(exc)
                logging.getLogger(__name__).warning("Using plain CUDA on this device: %s", exc)
        else:
            m.graph.refresh()


def solve(m, *, prepared=False, tolerance=1e-5):
    """Check the true FP64 residual, including after a warm start or retry."""
    if not prepared:
        measure("hierarchy", prepare, m)

    def cycle(z):
        return m.pre.cycle(z.astype(S)).astype(D)

    M = LinearOperator((m.n3, m.n3), matvec=m.graph if m.use_graph else cycle, dtype=D)
    operator = LinearOperator((m.n3, m.n3), matvec=m.mul, dtype=D)
    rhs_norm = cp.linalg.norm(m.b)

    def relative_operator():
        return LinearOperator(
            (m.n3, m.n3), matvec=lambda x: m.mul(x, relative=True), dtype=D
        )

    # Match the assembled solver: require successful CG termination and
    # a separate full-operator error check regardless of preconditioner.
    def rejected(code, residual):
        return code != 0 or not residual <= 1e-4

    def attempt(preconditioner, start, tolerance, limit):
        u, rc = cg(
            operator,
            m.b,
            M=preconditioner,
            x0=start,
            **{_TOL: tolerance},
            atol=0.0,
            maxiter=limit,
        )
        res = float(cp.linalg.norm(operator @ u - m.b) / rhs_norm)
        return u, rc, res

    m.used_jacobi = False
    u, rc, res = attempt(M, m.previous, tolerance, 1200)
    if rejected(rc, res):
        if rc == 0 and 1e-4 < res < 1:
            # Keep the same H8 equations and acceptance bound. On a nearly
            # detached piece, form forces from relative displacements during
            # the retries to avoid cancellation of large translations.
            operator = relative_operator()
        best, first = u, res
        u, rc, res = attempt(M, best if first < 1 else None, tolerance / 2, 1500)
        if rejected(rc, res):
            # The fine operator and Jacobi fallback both use double precision.
            jac = LinearOperator(
                (m.n3, m.n3),
                matvec=lambda x: (x.reshape(3, *m.ss) * m.inv[None]).ravel(),
                dtype=D,
            )
            if not first < 1:
                best, first = None, 1
            if res < first:
                best = u
            m.used_jacobi = True
            logging.getLogger(__name__).warning("Retrying matrix-free CG with Jacobi")
            u, rc, res = attempt(jac, best, 1e-5, 5000)
            # A successful iteration can still leave a large true residual
            # on near-rigid pieces. Solve for that small correction separately
            # before combining it with the much larger displacement.
            if rc != 0 or not res < 1:
                raise RuntimeError(
                    f"Matrix-free CG failed (code {rc}, relative residual {res:.3g})"
                )
    # A small residual on a nearly floating piece may still do substantial
    # work because its displacement is enormous. Test u' (b - K u) against
    # the external work. Solve once for the missing forces in that case.
    if res > 1e-5:
        stable = relative_operator()
        missing = m.b - stable @ u
        if res > 1e-4 or float(cp.abs(u @ missing)) > 1e-4 * float(cp.abs(u @ m.b)):
            correction, rc = cg(
                stable, missing, M=M, **{_TOL: tolerance}, atol=0.0, maxiter=1500
            )
            u = u + correction
            missing = m.b - stable @ u
            res = float(cp.linalg.norm(missing) / rhs_norm)
            if rejected(rc, res) or not float(cp.abs(u @ missing)) <= 1e-4 * float(cp.abs(u @ m.b)):
                raise RuntimeError(
                    f"Matrix-free CG failed the work check (code {rc}, relative residual {res:.3g})"
                )
    m.previous = u
    return u, res
