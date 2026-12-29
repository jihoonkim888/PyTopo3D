"""Single-device H8 operator and FFT cone. Imported for matrix-free CUDA solves.

The public array order is (y, x, z). CUDA uses contiguous x rows, a halo of
zeros and three separate displacement components. All physical cells are used.
"""

import itertools

import numpy as np

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

from scipy.fft import next_fast_len

from pytopo3d.utils.stiffness import lk_H8

from .evaluator import DensityEvaluator


class Cone:
    """Symmetric, unnormalised convolution. Pad by the support on each axis.

    Displacements beyond n-1 never contribute. At length n+support the
    wrapped kernel cannot alias a nonzero weight into the cropped output.
    """

    def __init__(self, shape, r):
        self.shape = tuple(shape)
        self.radius = r
        if r <= 1:
            return
        self.crop = tuple(slice(0, n) for n in shape)
        self.size = tuple(
            next_fast_len(n + min(n - 1, int(np.ceil(r)) - 1), real=True)
            for n in self.shape
        )
        rr = np.ogrid[tuple(slice(0, n) for n in self.size)]
        dist = sum(np.minimum(z, n - z) ** 2 for z, n in zip(rr, self.size))
        kernel = np.maximum(0.0, r - np.sqrt(dist))
        self.k = cp.fft.rfftn(cp.asarray(kernel)).real

    def __call__(self, x):
        if self.radius <= 1:
            return self.radius * x
        a = cp.fft.rfftn(x, s=self.size)
        a *= self.k
        return cp.fft.irfftn(a, s=self.size)[self.crop]

    def __matmul__(self, x):
        return self(x.reshape(self.shape, order="F")).ravel(order="F")

    @property
    def T(self):
        return self


V = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
)


def stencil(ke, nx, ny, nz, single=False, *, relative=False):
    """Generate the node gather and energy kernels for a cubic H8 grid.

    Group equal-magnitude entries by sign pattern. Each displacement and
    coefficient can be reused across the 3x3 block without storing CSR.
    """
    X = nx + 3
    Y = ny + 3
    Z = nz + 3
    N = X * Y * Z
    stride = np.array([1, X, X * Y])
    offsets = V @ stride
    code = [
        'extern "C" __global__ void op(const double* __restrict__ e, const double* __restrict__ x, const double* __restrict__ mask, double* __restrict__ y){',
        f"int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>={N})return;",
        *([f"x += (size_t)blockIdx.y*{3*N}; y += (size_t)blockIdx.y*{3*N};"] if relative else []),
        f"int a=i%{X},b=(i/{X})%{Y},c=i/{X * Y};",
        f"if(!a||a=={X - 1}||!b||b=={Y - 1}||!c||c=={Z - 1}){{y[i]=y[i+{N}]=y[i+{2 * N}]=0.;return;}}",
        "double u=0.,v=0.,w=0.;",
    ]
    for j, off in enumerate(offsets):
        code.append(f"const double m{j}=e[i-{off}];")
    # For each neighboring node, sum its 3 x 3 H8 blocks exactly over all shared cells.
    for d in itertools.product((-1, 0, 1), repeat=3):
        en = [(j, k) for j in range(8) for k in range(8) if np.all(V[k] - V[j] == d)]
        t = int(np.dot(d, stride))
        code.append("{")
        for k in range(3):
            # A uniform translation contributes zero force. Take differences
            # before summing blocks when checking a very large displacement.
            shift = f"-x[i+{k * N}]" if relative else ""
            code.append(f"const double x{k}=x[i+({t + k * N})]{shift};")
        sums = {}
        terms = []
        for j, z in enumerate(("u", "v", "w")):
            for k in range(3):
                factors = [(a, ke[3 * a + j, 3 * b + k]) for a, b in en]
                base = abs(factors[0][1])
                if not all(abs(abs(r) - base) < 1e-14 for a, r in factors):
                    raise ValueError(factors)
                signs = tuple(
                    (a, 1 if r * factors[0][1] >= 0 else -1) for a, r in factors
                )
                if signs not in sums:
                    var = f"s{len(sums)}"
                    code.append(
                        "const double "
                        + var
                        + "="
                        + "".join(
                            ("+" if sg == 1 else "-") + f"m{a}" for a, sg in signs
                        )
                        + ";"
                    )
                    sums[signs] = var
                terms.append(f"{z}+=({factors[0][1]:.17g}*{sums[signs]})*x{k};")
        code.extend(terms)
        code.append("}")
    for j, z in enumerate(("u", "v", "w")):
        code.append(f"y[i+{j * N}]={z}*mask[i+{j * N}];")
    code.append("}")
    code.extend(
        [
            'extern "C" __global__ void energy(const double* x, const double* v, const double* __restrict__ K, double* __restrict__ y){',
            f"int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>={nx * ny * nz})return;",
            f"int i=t%{nx}+1+(1+t/{nx}%{ny})*{X}+(1+t/{nx * ny})*{X * Y}; double s[24], a[24];",
        ]
    )
    for k, off in enumerate(offsets):
        for j in range(3):
            code.append(f"s[{3 * k + j}]=x[i+{off + j * N}];a[{3 * k + j}]=v[i+{off + j * N}];")
    # As in H8System._strained, remove the rigid part from both fields.
    # Computing u' K v directly loses strain energy on nearly floating pieces.
    for field in ("s", "a"):
        code.append("{")
        code.append(f"const double rx={field}[11]-{field}[2],ry={field}[2]-{field}[5],"
                    f"rz={field}[4]-{field}[1];")
        for k in range(7, -1, -1):
            x, y, z = V[k]
            for j, rotation in enumerate((f"ry*{z}-rz*{y}", f"rz*{x}-rx*{z}", f"rx*{y}-ry*{x}")):
                code.append(f"{field}[{3*k+j}]=({field}[{3*k+j}]-{field}[{j}])-({rotation});")
        code.append("}")
    code.extend(
        [
            "double z=0.;",
            "#pragma unroll 4",
            "for (int j=0;j<24;j++){double sum=0.;",
            "#pragma unroll",
            "for(int k=0;k<24;k++)sum+=s[k]*K[j*24+k];z+=sum*a[j];}",
            "y[t]=z;}",
        ]
    )
    src = "\n".join(code)
    if single:
        import re

        src = src[: src.index('extern "C" __global__ void energy')].replace(
            "double", "float"
        )
        src = re.sub(r"(?<![a-zA-Z_])([0-9]+[.][0-9]*(?:e[-+]?[0-9]+)?)", r"\1f", src)
        return cp.RawKernel(src, "op")
    return cp.RawKernel(src, "op"), cp.RawKernel(src, "energy")


class H8:
    def __init__(self, shape, nu, F, free):
        ny, nx, nz = shape
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.ss = (nz + 3, ny + 3, nx + 3)
        self.N = np.prod(self.ss).item()
        self.nodes = np.s_[1 : nz + 2, 1 : ny + 2, 1 : nx + 2]
        self.cells = np.s_[1 : nz + 1, 1 : ny + 1, 1 : nx + 1]
        # Coarse element blocks and CUDA stencil offsets use signed int32.
        coarse = tuple((v + 1) // 2 for v in (nx, ny, nz))
        if (
            max(3 * self.N, 576 * np.prod(coarse), 243 * np.prod(np.array(coarse) + 3))
            >= 2**31
        ):
            raise ValueError("Grid exceeds matrix-free CUDA indexing limits")
        self.KE = lk_H8(nu)
        self.devK = cp.asarray(np.ascontiguousarray(self.KE))
        self.kernel, self.ekern = stencil(self.KE, nx, ny, nz)
        self.relative_kernel = None
        self.mat = cp.zeros(self.ss)
        self.mask = cp.zeros((3,) + self.ss)
        self.rhs = cp.zeros_like(self.mask)
        self.sl = np.s_[:, 1 : nz + 2, 1 : ny + 2, 1 : nx + 2]
        self.mask[self.sl] = cp.asarray(free)
        self.rhs[self.sl] = cp.asarray(F)
        self.rhs *= self.mask
        self.b = self.rhs.ravel()
        self.n3 = self.N * 3
        self.previous = None
        self.pre = None
        self.use_graph = False
        self.allow_graph_fallback = False
        self.graph_unavailable = None
        self.graph = None

    def mul(self, x, *, relative=False, batch=1):
        if batch != 1 and (not relative or x.size != batch * self.n3):
            raise ValueError("A batch requires one full field per relative operator evaluation")
        if relative and self.relative_kernel is None:
            self.relative_kernel, _ = stencil(self.KE, self.nx, self.ny, self.nz, relative=True)
        kernel = self.relative_kernel if relative else self.kernel
        dest = cp.empty_like(x)
        kernel(((self.N + 127) // 128, batch), (128,), (self.mat, x, self.mask, dest))
        return dest

    def set(self, q):
        self.mat[self.cells] = q.transpose(2, 0, 1)
        e = self.mat
        padded = cp.zeros_like(e)
        for x, y, z in V:
            padded[self.nodes] += e[
                1 - z : self.nz + 2 - z,
                1 - y : self.ny + 2 - y,
                1 - x : self.nx + 2 - x,
            ]
        self.inv = 1 / (padded * self.KE[0, 0] + 1.0e-20)
        self.inv[0] = 0
        self.inv[-1] = 0
        self.inv[:, 0] = 0
        self.inv[:, -1] = 0
        self.inv[:, :, 0] = 0
        self.inv[:, :, -1] = 0

    def solve(self, q, displacement_scale):
        self.set(q)
        from ._multigrid import solve

        u, residual = solve(self)
        if displacement_scale != 1:
            u = u * displacement_scale
        energy = cp.empty((self.nz, self.ny, self.nx))
        self.ekern(((energy.size + 127) // 128,), (128,), (u, u, self.devK, energy))
        return energy.transpose(1, 2, 0), residual


class MatrixFreeEvaluator(DensityEvaluator):
    """Full-grid elasticity with a Galerkin preconditioner, no assembled fine CSR."""

    system_type = H8

    def __init__(
        self, shape, rmin, obstacle_mask, solid_mask, ndof, F, free, scale, nu
    ):
        self.shape = shape
        self.xp = cp
        self.H = Cone(shape, rmin)
        solid = np.zeros(shape, bool) if solid_mask is None else solid_mask
        hs = self.H(cp.asarray(~solid, dtype=cp.float64))
        hs[cp.asarray(solid)] = 1
        self.Hs = hs.ravel(order="F")
        self.obstacle_mask = cp.asarray(obstacle_mask | solid)
        self.E0 = scale
        self.Emin = scale * 1e-9
        ny, nx, nz = shape
        dofs = np.zeros(ndof, bool)
        dofs[free] = True

        def reshape(a):
            return np.ascontiguousarray(
                a.reshape(nz + 1, nx + 1, ny + 1, 3).transpose(3, 0, 2, 1)
            )

        # Avoid overflowing or underflowing the float32 preconditioner
        # when the user changes units. Restore physical displacements
        # before forming the double-precision element energies.
        peak = float(np.max(np.abs(F[free])))
        if not (0 < peak < np.inf and 0 < scale < np.inf):
            raise ValueError(
                "Matrix-free elasticity requires positive finite load and stiffness scales"
            )
        self.load_scale = peak if not 1e-8 <= peak <= 1e8 else 1.0
        self.stiffness_scale = scale if not 1e-8 <= scale <= 1e8 else 1.0
        # Reaction-only loads must not overflow when scaling the free RHS.
        rhs = np.zeros_like(F, dtype=float)
        rhs[free] = F[free] / self.load_scale
        self.system = self.system_type(shape, nu, reshape(rhs), reshape(dofs))

    def _energy(self, modulus):
        if self.stiffness_scale != 1:
            modulus = modulus / self.stiffness_scale
        energy, self.residual = self.system.solve(
            modulus, self.load_scale / self.stiffness_scale
        )
        return energy

    def displacement(self):
        s = self.system
        u = cp.asnumpy(s.previous.reshape((3,) + s.ss)[s.sl])  # without the halo
        return u.transpose(2, 3, 1, 0) * (self.load_scale / self.stiffness_scale)
