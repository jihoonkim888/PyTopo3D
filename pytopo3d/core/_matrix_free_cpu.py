"""Matrix-free elasticity on the CPU with NumPy and SciPy alone.

Preconditioned conjugate gradients on the H8 grid, in double precision
throughout. The preconditioner is a geometric multigrid V-cycle with Galerkin
coarse matrices. Public arrays are (y, x, z). In this module cells are
(z, y, x) and nodal fields are flat (component, z, y, x) vectors.

The hot loops avoid threaded BLAS. Waking its threads for thousands of small
products costs far more than the arithmetic.
"""

import copy
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.sparse as sp
from scipy.fft import next_fast_len
from scipy.sparse.linalg import splu

from pytopo3d.utils.stiffness import lk_H8

from .evaluator import DensityEvaluator
from ._timing import measure

NAME = "NumPy CG + Galerkin multigrid (CPU), matrix-free H8, FFT cone"

# Relative residual of an accepted solve, in two norms. Only a loaded piece that
# hangs in void may stop higher, at its rounding level and never above the limit
# that the direct solvers have.
TOLERANCE = 1e-10
ROUNDING_LIMIT = 1e-4
# A small residual does not make every cell right. One more cycle predicts how much
# each sensitivity would still change, at most by this part of the largest one.
SENSITIVITY_TOLERANCE = 1e-6
MAX_ITERATIONS = 2000

# Corners of an element as (z, y, x) offsets, in the node order of lk_H8.
CORNERS = np.array(
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]]
)
# View of a nodal array that holds, for every cell, its value at one corner.
VIEWS = tuple(tuple(slice(i, None if i else -1) for i in corner) for corner in CORNERS)

# Coarsen until a factorization should cost at most this many operations. V-cycles
# deteriorate on grids of one or two cells, which also fill in less.
EXACT_WORK = 2e7
EXACT_WORK_THIN = 2e8

SLAB = 6000  # cells per block of whole layers, so that the work arrays stay in cache
BATCH = 448  # OpenBLAS keeps a product of up to 2**18 multiplications on one thread

CONTACTS = 2**17  # corners of strained cells per step of K Z, about 80 MB
# Loose pieces are solved together. Beyond this many entries, about 2,000 pieces that
# all touch, the iteration has to find their motions by itself.
MAX_COUPLING = 2e6
EPS = np.finfo(float).eps
STRICT = dict(over="raise", divide="raise", invalid="raise")


def _threads():
    """How many loads to solve at once. Schedulers and users limit it as they limit BLAS."""
    asked = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    if asked.isdigit() and int(asked) > 0:
        return int(asked)
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def _factor_work(shape):
    """Operations of a banded factorization along the longest axis of a grid."""
    a, b, c = sorted(n + 1 for n in shape)
    return 3 * a * b * c * (3 * a * b) ** 2


class Cone:
    """Distance-weighted filter sum by FFT. The padding keeps wrapped weights out."""

    def __init__(self, shape, r):
        self.shape = tuple(shape)
        self.radius = r
        if r <= 1:
            return
        self.crop = tuple(slice(0, n) for n in self.shape)
        self.size = tuple(
            next_fast_len(n + min(n - 1, int(np.ceil(r)) - 1), real=True) for n in self.shape
        )
        axes = np.ogrid[tuple(slice(0, n) for n in self.size)]
        distance = np.sqrt(sum(np.minimum(z, n - z) ** 2 for z, n in zip(axes, self.size)))
        self.weights = scipy.fft.rfftn(np.maximum(0.0, r - distance)).real
        self.reach = scipy.fft.rfftn((distance < r).astype(float)).real

    def _sum(self, x, kernel):
        spectrum = scipy.fft.rfftn(x, s=self.size)
        return scipy.fft.irfftn(spectrum * kernel, s=self.size, overwrite_x=True)[self.crop]

    def __matmul__(self, x):
        """Filter densities. A sum that rounding alone could leave counts as void."""
        x = np.asarray(x, dtype=float)
        if self.radius <= 1:
            return self.radius * x
        x = x.reshape(self.shape, order="F")
        y = self._sum(x, self.weights)
        y[np.abs(y) < 1e-14 * self.weights.flat[0] * np.abs(x).max()] = 0
        return y.ravel(order="F")

    @property
    def T(self):
        return ConeAdjoint(self)


class ConeAdjoint:
    """The same sum for sensitivities, which can spread over many orders of magnitude.

    An FFT spreads rounding of the largest entry over the whole grid. Filter entries of
    similar size together and count their sum only within the radius of one of them.
    """

    def __init__(self, cone):
        self.cone = cone

    def __matmul__(self, x):
        cone = self.cone
        x = np.asarray(x, dtype=float)
        if cone.radius <= 1:
            return cone.radius * x
        x = x.reshape(cone.shape, order="F")
        total = np.where(np.isfinite(x), 0.0, np.nan)  # the evaluator refuses these
        x = np.where(np.isfinite(x), x, 0.0)
        while (top := np.abs(x).max()) > 0:
            band = np.abs(x) >= 1e-8 * top
            near = cone._sum(band.astype(float), cone.reach) > 0.5
            total += np.where(near, cone._sum(np.where(band, x, 0.0), cone.weights), 0.0)
            x[band] = 0
        return total.ravel(order="F")


def _dot(a, b):
    return float(np.einsum("i,i->", a, b))


def _product(K, v, out):
    for i in range(0, v.shape[1], BATCH):
        np.matmul(K, v[:, i : i + BATCH], out=out[:, i : i + BATCH])
    return out


def _cell_nodes(shape):
    nodes = np.arange(np.prod(np.add(shape, 1))).reshape(tuple(np.add(shape, 1)))
    return np.stack([nodes[view] for view in VIEWS], axis=-1).reshape(-1, 8)


def _rigid_modes(xyz):
    """Three translations and three small rotations, shaped (node, component, mode)."""
    x, y, z = xyz.T
    modes = np.zeros((len(xyz), 3, 6))
    modes[:, :, :3] = np.eye(3)
    modes[:, 1, 3], modes[:, 2, 3] = -z, y
    modes[:, 0, 4], modes[:, 2, 4] = z, -x
    modes[:, 0, 5], modes[:, 1, 5] = -y, x
    return modes


ROTATIONS = _rigid_modes(CORNERS[:, ::-1].astype(float)).reshape(24, 6)[:, 3:]


def _piece_motions(xyz, piece, count):
    """Rigid motions of nodes, about the middle of their piece in units of its spread."""
    size = np.maximum(np.bincount(piece, minlength=count), 1)
    middle = np.column_stack([np.bincount(piece, x, count) / size for x in xyz.T])
    offset = xyz - middle[piece]
    spread = np.ones(count)
    np.maximum.at(spread, piece, np.abs(offset).max(axis=1))
    return _rigid_modes(offset / spread[piece, None])


def _factorize(A, active):
    """Solve on the active unknowns, after scaling the diagonal to one."""
    A = sp.csc_matrix(A)
    diagonal = A.diagonal()
    if not np.all(diagonal > 0):
        raise RuntimeError("Matrix-free setup found a nonpositive stiffness")
    s = 1 / np.sqrt(diagonal)
    A.data *= s[A.indices] * np.repeat(s, np.diff(A.indptr))
    lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def apply(b):
        x = np.zeros_like(b)
        x[active] = s * lu.solve(s * b[active])
        return x

    return apply


def _transfers(shape, free, order):
    """List (P, P.T, active unknowns) from the finest to the coarsest level.

    Coarse nodes are a subset of the finer ones, including the last node of an
    odd axis. A coarse component is active when the same fine component is
    free, so P has full rank and every Galerkin matrix is positive definite.
    """
    axes = [np.arange(n + 1) for n in shape]
    mask = free.reshape(tuple(np.add(shape, 1)) + (3,))
    active = mask.ravel()[order]
    levels = []
    while True:
        cells = [len(a) - 1 for a in axes]
        cheap = _factor_work(cells) <= (EXACT_WORK_THIN if min(cells) <= 2 else EXACT_WORK)
        if cheap and levels:  # the fine matrix itself is never assembled
            break
        keep = [np.r_[np.arange(0, len(a) - 1, 2), len(a) - 1] for a in axes]
        coarse = [a[k] for a, k in zip(axes, keep)]
        P = sp.eye(1, format="csr")
        for fine, nodes in zip(axes, coarse):
            j = np.minimum(np.arange(len(fine)) // 2, len(nodes) - 2)
            t = (fine - nodes[j]) / (nodes[j + 1] - nodes[j])
            weights = np.column_stack((1 - t, t)).ravel()
            columns = (j[:, None] + np.arange(2)).ravel()
            line = sp.csr_matrix(
                (weights, columns, 2 * np.arange(len(fine) + 1)), shape=(len(fine), len(nodes))
            )
            line.eliminate_zeros()
            P = sp.kron(P, line, format="csr")
        P = sp.kron(P, sp.eye(3), format="csr")
        if not levels:
            P = P[order]
        mask = mask[np.ix_(*keep)]
        P.data *= mask.ravel()[P.indices] & np.repeat(active, np.diff(P.indptr))
        P.eliminate_zeros()
        levels.append((P, P.T.tocsr(), active))
        active, axes = mask.ravel(), coarse
    levels.append((None, None, active))
    return levels


def _first_coarse(shape, nodes, free, K):
    """Return a function that builds the first Galerkin matrix from the moduli.

    A cell contributes T' K T to its parent, where T interpolates the parent's
    corners and skips fixed components. Few distinct products occur, so they
    are computed once. Fixing components before the product, not after, keeps
    a weak cell from being lost in the rounding of its stiff neighbours.
    """
    cells = np.asarray(shape)
    parents = (cells + 1) // 2
    ijk = np.indices(shape).reshape(3, -1).T
    parent = np.ravel_multi_index(tuple((ijk // 2).T), tuple(parents))
    place = ijk % 2
    place[(place == 0) & (ijk == cells - 1)] = 2  # alone in its parent on an odd axis
    flags = free[nodes].reshape(-1, 24)
    pattern = np.packbits(flags, axis=1) @ np.array([1, 256, 65536])
    key = 27 * pattern + place @ np.array([9, 3, 1])
    _, sample, code = np.unique(key, return_index=True, return_inverse=True)
    code = code.ravel()
    table = np.empty((len(sample), 576))
    for start in range(0, len(sample), 2048):
        some = sample[start : start + 2048]
        p = place[some, None, :]
        t = np.where(p == 2, CORNERS, (p + CORNERS) * 0.5)
        weights = np.where(CORNERS[None, None], t[:, :, None], 1 - t[:, :, None])
        T = np.kron(weights.prod(axis=-1), np.eye(3)) * flags[some, :, None]
        blocks = T.transpose(0, 2, 1) @ (K @ T)
        blocks = blocks.reshape(-1, 8, 3, 8, 3).transpose(0, 1, 3, 2, 4)
        table[start : start + len(some)] = blocks.reshape(-1, 576)

    parent_nodes = _cell_nodes(parents)
    count = int(np.prod(parents + 1))
    pairs = (parent_nodes[:, :, None] * count + parent_nodes[:, None, :]).ravel()
    unique, position = np.unique(pairs, return_inverse=True)
    gather = sp.csr_matrix(
        (np.ones(pairs.size), (position.ravel(), np.arange(pairs.size))),
        shape=(unique.size, pairs.size),
    )
    columns = unique % count
    rows = np.r_[0, np.bincount(unique // count, minlength=count).cumsum()]

    def assemble(E):
        mix = sp.csr_matrix((E.ravel(), (parent, code)), shape=(len(parent_nodes), len(table)))
        data = gather @ (mix @ table).reshape(-1, 9)
        return sp.bsr_matrix(
            (data.reshape(-1, 3, 3), columns, rows), shape=(3 * count, 3 * count)
        ).tocsr()

    return assemble


class H8System:
    """K(E) u = F on a grid with fixed supports and loads and changing moduli.

    F and free are (component, z, y, x) arrays over the nodes.
    """

    def __init__(self, shape, K, F, free):
        self.shape = tuple(shape)
        self.metal = None
        self.grid = (3,) + tuple(np.add(self.shape, 1))
        self.K = np.ascontiguousarray(K, dtype=float)
        self.free = np.asarray(free, dtype=bool).ravel().copy()
        self.fixed = np.flatnonzero(~self.free)
        self._load(F)

        count = self.F.size // 3
        self.nodal_free = self.free.reshape(3, -1).T
        node = np.unravel_index(self.fixed % count, self.grid[1:])
        held = _rigid_modes(np.column_stack(node[::-1]).astype(float))
        held = held[np.arange(self.fixed.size), self.fixed // count]
        if self.fixed.size < 6 or np.linalg.matrix_rank(held) < 6:
            raise ValueError("The supports must restrain all six rigid motions")

        # Position of each (component, node) entry in a (node, component) vector.
        self.order = np.arange(self.F.size).reshape(-1, 3).T.ravel()
        self.nodes = _cell_nodes(self.shape)
        self.unrestrained = self.nodal_free[self.nodes].all(axis=(1, 2))
        self.levels = _transfers(self.shape, self.nodal_free, self.order)
        self.assemble = _first_coarse(self.shape, self.nodes, self.nodal_free, self.K)
        # K_e <= bound * diag(K_e) also holds for the assembled, restrained matrix.
        d = np.sqrt(self.K.diagonal())
        self.bound = 1.01 * np.linalg.eigvalsh(self.K / d[:, None] / d)[-1]

        self.layer = self.shape[1] * self.shape[2]
        height = min(self.shape[0], max(1, SLAB // self.layer))
        self.slabs = [(a, min(a + height, self.shape[0])) for a in range(0, self.shape[0], height)]
        self._work = threading.local()  # two arrays for every thread, see _buffers

    @property
    def _buffers(self):
        if not hasattr(self._work, "arrays"):
            height = self.slabs[0][1] - self.slabs[0][0]
            self._work.arrays = np.empty((2, 24 * height * self.layer))
        return self._work.arrays

    def _load(self, F, start=None):
        """Set the forces and the displacement to start from."""
        self.F = np.where(self.free, np.asarray(F, dtype=float).ravel(), 0.0)
        self.peak = np.max(np.abs(self.F))
        if not 0 < self.peak < np.inf:
            raise ValueError("Matrix-free elasticity requires a finite load on a free component")
        self.b = self.F / self.peak
        self.previous = start

    def _gather(self, x, a, b):
        """Corner values of the cells in layers a to b, as a (24, cells) work array."""
        x = x[:, a : b + 1]
        v = self._buffers[0, : 24 * (b - a) * self.layer].reshape((8, 3, b - a) + self.shape[1:])
        for corner, view in zip(v, VIEWS):
            corner[:] = x[(slice(None),) + view]
        return v.reshape(24, -1)

    def _apply(self, x, E, K=None, *, relative=False):
        """Stiffness times a nodal field, restricted to the free components."""
        K = self.K if K is None else K
        x = x.reshape(self.grid)
        y = np.zeros(self.grid)
        for a, b in self.slabs:
            v = self._strained(x, a, b) if relative else self._gather(x, a, b)
            f = _product(K, v, self._buffers[1, : v.size].reshape(v.shape))
            f *= E[a:b].ravel()
            part = y[:, a : b + 1]
            for corner, view in zip(f.reshape((8, 3, b - a) + self.shape[1:]), VIEWS):
                part[(slice(None),) + view] += corner
        y = y.ravel()
        y[self.fixed] = 0
        return y

    def _diagonal(self, E):
        d = np.zeros(self.grid)
        for k, view in zip(self.K.diagonal().reshape(8, 3), VIEWS):
            d[(slice(None),) + view] += k[:, None, None, None] * E
        return d.ravel()

    def _cycle(self, E, scale, level=0, A=None):
        """Return a symmetric positive definite V-cycle for the current moduli.

        Two damped Jacobi steps leave (1 - t)(1 - 4t) of an error component,
        below one in size for 0 < t <= 1. The step lengths keep t in that range:
        by the element bound on the fine grid, by absolute row sums below it.
        """
        P, R, active = self.levels[level]
        if P is None:
            index = np.flatnonzero(active)
            return _factorize(A[index][:, index], index)
        if level == 0:
            coarse = self.assemble(E)
            d = scale / self.bound

            def multiply(x):
                return self._apply(x, E)

        else:
            coarse = (R @ (A @ P)).tocsr()
            s = np.zeros(active.size)
            s[active] = 1 / np.sqrt(A.diagonal()[active])
            d = np.zeros(active.size)
            d[active] = s[active] / (abs(A) @ s)[active]
            multiply = A.dot
        below = self._cycle(E, scale, level + 1, coarse)
        if level == 0 and self.metal is not None:
            return self.metal(E, d, P, R, below)
        d4 = 4 * d

        def apply(r):
            x = d * r
            x += d4 * (r - multiply(x))
            x += P @ below(R @ (r - multiply(x)))
            x += d4 * (r - multiply(x))
            x += d * (r - multiply(x))
            return x

        return apply

    def _place(self, node):
        return np.column_stack(np.unravel_index(node, self.grid[1:])[::-1]).astype(float)

    def _firm(self, owner, count):
        """Whether the supports on the nodes of each piece alone hold it. Piece 0 is void."""
        total = owner.size
        node, component = self.fixed % total, self.fixed // total
        held = _piece_motions(self._place(node), owner[node], count)
        held = held[np.arange(node.size), component]
        gram = np.zeros((count, 6, 6))
        np.add.at(gram, owner[node], held[:, :, None] * held[:, None, :])
        return np.linalg.eigvalsh(gram)[:, 0] > 1e-6

    def _loose_pieces(self, E):
        """Orthonormal rigid motions Z of pieces without a firm support, with K Z.

        Much weaker cells, hinges and single supports hardly resist some of these motions.
        Interpolation cannot represent them, so plain iterations would need long to find
        them and the residual would hardly show that they are missing.
        """
        weakest = E.min()
        if weakest >= 1e-4:
            return None
        # Stiffness may fall in steps. A node goes with the stiffest piece it touches, and
        # the rim of a piece can move against its core. Any choice gives a valid space.
        total = self.F.size // 3
        piece = np.zeros(total, dtype=np.int64)
        for limit in (1e5 * weakest, 1e3 * weakest, 10 * weakest):
            labels, count = scipy.ndimage.label(E > limit)  # pieces that share an edge can turn
            owner = np.zeros(self.grid[1:], dtype=np.int64)
            for view in VIEWS:
                np.maximum(owner[view], labels, out=owner[view])
            owner = owner.ravel()
            firm = self._firm(owner, count + 1)[owner]
            new = (piece == 0) & (owner > 0)
            piece[new] = np.where(firm, -1, owner + piece.max())[new]
        node = np.flatnonzero(piece > 0)
        if node.size == 0:
            return None
        _, g = np.unique(piece[node], return_inverse=True)
        count = g.max() + 1
        modes = _piece_motions(self._place(node), g, count)
        modes[~self.nodal_free[node]] = 0

        # Make the motions of each piece orthonormal. Few free nodes allow fewer than six.
        gram = np.zeros((count, 6, 6))
        np.add.at(gram, g, modes.transpose(0, 2, 1) @ modes)
        size, axes = np.linalg.eigh(gram)
        keep = size > 1e-9 * np.maximum(size[:, -1:], EPS)
        modes = modes @ (axes / np.sqrt(np.where(keep, size, np.inf))[:, None])[g]
        rows = np.r_[0, (piece > 0).cumsum()]
        Z = sp.bsr_matrix((modes, g, rows), shape=(3 * total, 6 * count))

        # Cells that move as a whole stay unstrained. Summing the others alone gives K Z
        # without the cancellation of the full product.
        corners = piece[self.nodes]
        whole = self.unrestrained & (corners == corners[:, :1]).all(axis=1)
        cells, places = np.nonzero(~whole[:, None] & (corners > 0))
        KZ = sp.csr_matrix(Z.shape)
        for start in range(0, cells.size, CONTACTS):
            cell, corner = cells[start : start + CONTACTS], places[start : start + CONTACTS]
            order = np.argsort(self.nodes[cell, corner])
            cell, corner = cell[order], corner[order]
            blocks = self.K.reshape(8, 3, 8, 3).transpose(0, 2, 1, 3)[corner]
            blocks *= E.ravel()[cell, None, None, None]
            rows = np.bincount(self.nodes[cell, corner], minlength=total).cumsum()
            coupling = sp.bsr_matrix(
                (blocks.reshape(-1, 3, 3), self.nodes[cell].ravel(), np.r_[0, 8 * rows]),
                shape=(3 * total, 3 * total),
            )
            KZ = KZ + (coupling.T @ Z).tocsr()
        KZ = KZ[self.order][:, keep.ravel()]
        Z = Z.tocsr()[self.order][:, keep.ravel()]
        KZ.data *= np.repeat(self.free, np.diff(KZ.indptr))
        KZ.eliminate_zeros()
        Z.eliminate_zeros()
        coupling = (Z.T @ KZ).tocsc()
        if coupling.nnz > MAX_COUPLING:
            return None
        return Z, KZ, splu(coupling, permc_spec="MMD_AT_PLUS_A").solve

    def _strained(self, u, a, b):
        """Corner values in the layers a to b without the rigid motion of each cell."""
        v = self._gather(u.reshape(self.grid), a, b)
        # Take out the motion of the first corner and three edge rotations.
        # Strain does not change and large displacements no longer cancel.
        corners = v.reshape(8, 3, -1)
        corners[1:] -= corners[0]
        corners[0] = 0
        turn = v[[11, 5, 4]]
        turn[1] *= -1
        v -= _product(ROTATIONS, turn, np.empty_like(v))
        return v

    def _energy(self, u, other=None):
        """u_e' K v_e per cell, where v is u unless there is another field."""
        energy = np.empty(self.shape)
        for a, b in self.slabs:
            v = self._strained(u, a, b)
            f = _product(self.K, v, np.empty_like(v))
            if other is not None:
                v = self._strained(other, a, b)
            energy[a:b] = np.einsum("ij,ij->j", v, f).reshape(energy[a:b].shape)
        return energy

    def solve(self, E, weight=None):
        """Return u_e' K u_e per cell for positive moduli E shaped (z, y, x).

        weight turns these energies into sensitivities, up to a constant, and is
        zero for cells that do not count. Sets work (F.u), residual (relative, of
        the returned displacement) and iterations. The previous displacement is
        the starting point.
        """
        return self._guarded(lambda shared: self._solve(shared, weight), E)

    def prepare(self, E):
        """Freeze a stiffness field for primal and subsequent adjoint loads."""
        shared = self._guarded(lambda data: data, np.array(E, dtype=float, order="C", copy=True))

        def respond(loads, starts):
            return self.respond(shared[0], loads, starts, _shared=shared)

        return respond

    def respond(self, E, loads, starts, *, _shared=None):
        """Displacements under several loads on the same moduli, as flat fields.

        starts holds a displacement to begin from for each load, or None. residual is
        then the largest of all loads and iterations their sum. The loads share the
        processors, unless OMP_NUM_THREADS says otherwise. That changes no digit.
        """
        if len(loads) != len(starts):
            raise ValueError("Pass one start for every load")

        def each(shared):
            if len(loads) == 0:
                self.residuals, self.residual, self.iterations = (), 0.0, 0
                return []

            def one(load, start):
                if not np.any(np.ravel(load)[self.free]):
                    return np.zeros(self.free.size), 0.0, 0
                own = copy.copy(self)  # its own load and result on the same grid
                with np.errstate(**STRICT):  # holds for one thread only
                    own._load(load, start)
                    own._solve(shared, None)
                return own.previous, own.residual, own.iterations

            workers = min(len(loads), _threads())
            if workers < 2:
                found = [one(*pair) for pair in zip(loads, starts)]
            else:
                with ThreadPoolExecutor(workers) as pool:
                    found = list(pool.map(one, loads, starts))
            fields, residuals, iterations = zip(*found)
            self.residuals = tuple(residuals)
            self.residual, self.iterations = max(residuals), sum(iterations)
            return list(fields)

        return self._guarded(each, E, _shared)

    def _guarded(self, work, E, shared=None):
        E = np.ascontiguousarray(E, dtype=float)
        if E.shape != self.shape or not (E.min() > 0 and np.isfinite(E.max())):
            raise ValueError(f"Expected finite positive moduli of shape {self.shape}")
        try:
            with np.errstate(**STRICT):
                return work(measure("hierarchy", self._share, E) if shared is None else shared)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            raise RuntimeError("Matrix-free elasticity left the floating-point range") from exc

    def _share(self, modulus):
        """What all loads on one design have in common."""
        E = modulus / modulus.max()
        diagonal = self._diagonal(E)
        scale = self.free / diagonal
        largest = diagonal[self.free].max()
        return modulus, E, scale, largest, self._cycle(E, scale), self._loose_pieces(E)

    def _solve(self, shared, weight):
        modulus, E, scale, largest, cycle, pieces = shared
        unit = self.peak / modulus.max()
        b = self.b
        if pieces is not None:
            Z, KZ, inner = pieces
        load = _dot(b, b), _dot(b, scale * b)

        def size(r):
            """Relative residual in the plain norm or, if larger, one fair to weak regions."""
            return np.sqrt(max(_dot(r, r) / load[0], _dot(r, scale * r) / load[1]))

        def orthogonal(v):
            """Take the loose rigid motions out of a field."""
            return v if pieces is None else v - Z @ (Z.T @ v)

        def multiply(v):
            """Stiffness once the loose pieces have settled into equilibrium."""
            y = self._apply(v, E)
            return y if pieces is None else orthogonal(y - KZ @ inner(KZ.T @ v))

        def precondition(r):
            return orthogonal(cycle(r))

        def iterate(r):
            """Conjugate gradients from zero until the goal or until rounding takes over."""
            x, p, last = np.zeros_like(r), None, 1.0
            while size(r) > goal and self.iterations < MAX_ITERATIONS:
                z = precondition(r)
                rho = _dot(r, z)
                p = z if p is None else z + (rho / last) * p
                q = multiply(p)
                curvature = _dot(p, q)
                if not (rho > 0 and curvature > 0):
                    break
                step = rho / curvature
                x += step * p
                r = r - step * q
                last = rho
                self.iterations += 1
            return x

        def correction(r, approximate):
            """Displacement under the forces r, exact in the motions of loose pieces."""
            if pieces is None:
                return approximate(r)
            push = Z.T @ r
            x = approximate(orthogonal(r - KZ @ inner(push)))
            return x + Z @ inner(push - KZ.T @ x)

        # Start from the last displacement, in the length that fits best.
        settled, r = np.zeros_like(b), b
        if self.previous is not None:
            guess = self.previous / unit
            q = self._apply(guess, E)
            curvature = _dot(guess, q)
            if curvature > 0:
                step = _dot(guess, b) / curvature
                settled, r = step * guess, b - step * q

        self.iterations = 0
        goal = 0.8 * TOLERANCE
        for refinement in range(5):
            settled = settled + correction(r, iterate)
            # Judge the result in the units of the problem.
            u = settled * unit
            r = (self.F - self._apply(u, modulus)) / self.peak
            self.residual = np.sqrt(_dot(r, r) / load[0])
            # Leave out what rounding may cause where these forces meet.
            forces = np.abs(b) + self._apply(np.abs(u), modulus, np.abs(self.K)) / self.peak
            # A loaded piece that hangs in void moves so far that rounding alone exceeds
            # the target. Accept that level, and only that.
            # Work with the normalized solution so changing units alone
            # cannot overflow or underflow the squared norm.
            reach = largest * np.sqrt(_dot(settled, settled) / load[0])
            level = min(ROUNDING_LIMIT, max(TOLERANCE, 128 * EPS * (1 + reach)))
            if self.residual > level and level == ROUNDING_LIMIT:
                # A stiff island may translate by millions of cell widths. H8
                # annihilates rigid motion. Subtract it before forming forces
                # so its roundoff does not swamp the true residual.
                r = (self.F - self._apply(u, modulus, relative=True)) / self.peak
                self.residual = np.sqrt(_dot(r, r) / load[0])
            rest = np.sign(r) * np.maximum(np.abs(r) - 64 * EPS * forces, 0)
            if self.residual <= level and size(rest) <= TOLERANCE:
                energy = self._energy(settled)
                if weight is None:
                    break
                ahead = self._energy(settled + correction(rest, precondition))
                change = np.abs(weight * (ahead - energy)).max()
                allowed = SENSITIVITY_TOLERANCE * (weight * energy).max()
                if change <= allowed:
                    break
                goal = 0.5 * size(rest) * allowed / change
            if self.residual > TOLERANCE:
                # Removing the roundoff allowance component by component
                # can leave a net force on a nearly free piece. If a clipped
                # correction failed, re-form the full imbalance from strains.
                if refinement and (size(rest) > TOLERANCE or self.residual > level):
                    r = (self.F - self._apply(u, modulus, relative=True)) / self.peak
                    goal = min(goal, 0.05 * TOLERANCE)
                else:
                    r = rest
        else:
            raise RuntimeError(
                f"Matrix-free CG stalled after {self.iterations} iterations at a relative "
                f"residual of {self.residual:.1e} (roundoff-adjusted {size(rest):.2e}, "
                f"target {TOLERANCE:.1e}, iteration limit {MAX_ITERATIONS}). "
                "Set matrix_free=False to use the direct solver."
            )

        self.work = self.peak * _dot(b, u)
        self.previous = u
        # Units come last, so that no intermediate product underflows before its result.
        return energy * unit * unit


class MatrixFreeEvaluator(DensityEvaluator):
    """The SIMP objective with full-grid elasticity and no assembled fine matrix."""

    def __init__(self, shape, rmin, obstacle_mask, solid_mask, ndof, F, free, scale, nu):
        self.shape = shape
        self.xp = np
        self.H = Cone(shape, rmin)
        solid = np.zeros(shape, bool) if solid_mask is None else solid_mask
        self.Hs = self.H @ (~solid).ravel(order="F").astype(float)
        self.Hs[solid.ravel(order="F")] = 1
        self.obstacle_mask = obstacle_mask | solid
        self.E0 = scale
        self.Emin = scale * 1e-9
        ny, nx, nz = shape
        moves = np.zeros(ndof, bool)
        moves[free] = True

        def nodal(a):
            return a.reshape(nz + 1, nx + 1, ny + 1, 3).transpose(3, 0, 2, 1)

        self.system = H8System((nz, ny, nx), lk_H8(nu), nodal(F), nodal(moves))
        self.weight = None

    def _energy(self, modulus):
        energy = self.system.solve(modulus.transpose(2, 0, 1), self.weight)
        self.residual = self.system.residual
        return energy.transpose(1, 2, 0)

    def displacement(self):
        ny, nx, nz = self.shape
        return self.system.previous.reshape(3, nz + 1, ny + 1, nx + 1).transpose(2, 3, 1, 0)

    def prepare(self, modulus):
        solve = self.system.prepare(modulus.transpose(2, 0, 1))

        def respond(loads, starts):
            guesses = [None if u is None else np.ravel(u) for u in starts]
            fields = solve(loads, guesses)
            self.residual, self.residuals = self.system.residual, self.system.residuals
            return [u.reshape(self.system.grid) for u in fields]

        return respond

    def load_checker(self, modulus):
        from ._load_basis import check

        e = np.ascontiguousarray(modulus.transpose(2, 0, 1))
        diagonal = self.system._diagonal(e)

        def verify(load, u):
            applied = self.system._apply(u, e, relative=True)
            return check(load, u, applied, TOLERANCE, diagonal)

        return verify

    def mutual_energy(self, u, v):
        return self.system._energy(u, None if v is u else v).transpose(1, 2, 0)

    def evaluate(self, xPhys, penal, projection_derivative=None):
        # Cells without material cannot grow and masked cells do not change. Neither counts.
        count = ~self.obstacle_mask & (xPhys > 0)
        weight = np.where(count, np.where(count, xPhys, 1.0) ** (penal - 1), 0.0)
        if projection_derivative is not None:
            weight *= projection_derivative
        self.weight = weight.transpose(2, 0, 1)
        c, dc, dv = super().evaluate(xPhys, penal, projection_derivative)
        # The energies sum to u.K.u. The error of 2 F.u - u.K.u is of second
        # order in the error of u, the error of either term alone is not.
        work = self.system.work
        c = work + (work - c)
        if not (np.isfinite(c) and c > 0 and np.isfinite(dc).all() and np.isfinite(dv).all()):
            raise RuntimeError(f"Invalid compliance {c} or sensitivities. Rescale extreme loads.")
        return c, dc, dv
