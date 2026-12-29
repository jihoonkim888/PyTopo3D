"""CUDA elasticity for MMA. NumPy owns the design, responses and callbacks.

One independent workspace per device. A device solves one RHS at a time, so
the CUDA working set does not scale with the number of loads or adjoints.
"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import numpy as np

from ..utils.optional import HAS_CUPY, cp
from ._matrix_free import H8
from ._matrix_free_cpu import Cone
from ._timing import current, measure
from .evaluator import DensityEvaluator

_TARGET = 1e-9  # Keep the existing MMA tolerance for both loads and adjoints.


class _Worker:
    def __init__(self, device, shape, nu, free, scale, fused_cg=False, fallback=True):
        self.device, self.free, self.scale = device, free, scale
        self.active = None
        self.fast = None
        self.by_role = {}
        self.reuse_coarse = False
        self._reference = None
        self._age = self.coarse_uses = self.coarse_retries = 0
        with cp.cuda.Device(device):
            args = (shape, nu, np.zeros_like(free, dtype=float), free)
            self.system = H8(*args)
            if fused_cg:
                from ._fused_cg import FusedCG

                self.fast = FusedCG(self.system, _TARGET, fallback)
            # A later solve may run in a worker thread on another stream.
            cp.cuda.get_current_stream().synchronize()

    def _standard(self):
        from ._multigrid import solve

        if self._age:
            # The standard retry always sees a fresh hierarchy at the
            # current modulus, including a newly factored coarsest level.
            self.coarse_retries += 1
            self._refresh(None)
        return solve(self.system, prepared=True, tolerance=_TARGET)

    def _guarded(self, counters):
        from ._kcycle import _Rejected

        fast = self.fast
        try:
            field, residual = fast.solve_rhs()
        except _Rejected as exc:
            fast.reject(str(exc))
            counters["retried"] += 1
            field, residual = self._standard()
            fast.worst_residual = max(fast.worst_residual, residual)
        else:
            counters["accepted"] += 1
        counters["max_residual"] = max(counters["max_residual"], residual)
        return field, residual

    def _solve(self, load, start, role):
        m = self.system
        if self.fast is not None:
            counts = self.by_role.setdefault(role, {"accepted": 0, "retried": 0, "zero": 0, "max_residual": 0.0})
        rhs = np.where(self.free, load, 0.0)
        peak = float(np.abs(rhs).max())
        if peak == 0:
            if self.fast is not None:
                counts["zero"] += 1
            return np.zeros_like(rhs), 0.0
        if not np.isfinite(peak):
            raise ValueError("Nonfinite right-hand side")
        m.rhs[m.sl] = measure("to_device", cp.asarray, rhs / peak)
        m.previous = None
        if start is not None:
            guess = np.where(self.free, start, 0.0) * (self.scale / peak)
            if np.isfinite(guess).all():
                u = cp.zeros_like(m.rhs)
                u[m.sl] = measure("to_device", cp.asarray, guess)
                m.previous = u.ravel()
        field, residual = self._standard() if self.fast is None else self._guarded(counts)
        # An owned host copy is also the synchronization point for the MMA loop.
        u = measure("to_host", cp.asnumpy, field.reshape(m.rhs.shape)[m.sl]) * (peak / self.scale)
        if not np.isfinite(u).all():
            raise RuntimeError("Nonfinite CUDA displacement")
        return u, residual

    def _refresh(self, modulus):
        from ._multigrid import prepare

        measure("hierarchy", prepare, self.system)
        if self.fast is not None:
            measure("fused_refresh", self.fast.refresh)
        self._age = 0
        self._reference = modulus if self.reuse_coarse and self.fast is not None else None

    def _prepare(self, modulus):
        self.system.set(measure("to_device", cp.asarray, modulus))
        # Lag only the coarse preconditioner. A pointwise stiffness bound
        # also bounds the relative strain energy for every displacement.
        # Always compare to the last full build, never the previous step.
        ref = self._reference
        if (self.fast is not None and ref is not None and self._age < 3
                and not np.any((modulus > 4 * ref) | (ref > 4 * modulus))):
            self.system.pre.update_fine()
            self._age += 1
            self.coarse_uses += 1
        else:
            self._refresh(modulus)

    def respond(self, token, modulus, batch, role):
        with cp.cuda.Device(self.device):
            if self.active is not token:
                self.active = None
                self._prepare(modulus)
                self.active = token
            result = [(i, *self._solve(load, start, role)) for i, load, start in batch]
            # A batch of zero loads skips the blocking displacement copy.
            # Finish setup before another thread can reuse the hierarchy.
            if all(residual == 0.0 for _, _, residual in result):
                cp.cuda.get_current_stream().synchronize()
            return result

    def energy(self, u, v):
        with cp.cuda.Device(self.device):
            m = self.system
            first = cp.zeros_like(m.rhs)
            first[m.sl] = measure("to_device", cp.asarray, u)
            second = first
            if u is not v:
                second = cp.zeros_like(first)
                second[m.sl] = measure("to_device", cp.asarray, v)
            energy = cp.empty((m.nz, m.ny, m.nx))
            m.ekern(((energy.size + 127) // 128,), (128,), (first, second, m.devK, energy))
            return measure("to_host", cp.asnumpy, energy).transpose(1, 2, 0)


class CudaResponses(DensityEvaluator):
    """The same prepared response interface as the two CPU implementations."""

    def __init__(self, shape, radius, solid, free, scale, nu, devices, *, fused_cg=False, fallback=True):
        if not HAS_CUPY:
            raise RuntimeError("CuPy is required for CUDA elasticity")
        self.devices = (cp.cuda.Device().id,) if devices is None else devices
        if max(self.devices) >= cp.cuda.runtime.getDeviceCount():
            raise ValueError("cuda_devices must refer to visible CUDA devices")
        self.E0, self.Emin = scale, scale * 1e-9
        self.H = Cone(shape, radius)
        self.Hs = self.H @ (~solid).ravel(order="F").astype(float)
        self.Hs[solid.ravel(order="F")] = 1
        self.workers = [_Worker(device, shape, nu, free, scale, fused_cg, fallback) for device in self.devices]
        self.loads_by_device = [0] * len(self.workers)

    def prepare(self, modulus):
        # H8.set moves the public (y, x, z) field into its padded CUDA layout.
        field = np.ascontiguousarray(modulus / self.E0)
        if not (field.min() > 0 and np.isfinite(field.max())):
            raise ValueError("CUDA elasticity requires positive finite moduli")
        # Identity distinguishes preparations. Keep the host field so a
        # later basis check can also confirm the actual coefficients.
        token = field

        def respond(loads, starts, *, role="load", basis=False):
            if len(loads) != len(starts):
                raise ValueError("Expected one starting field for each load")
            jobs = [(i, load, starts[i]) for i, load in enumerate(loads)]
            n = min(len(self.workers), len(jobs))
            if not n:
                self.residuals, self.residual = (), 0.0
                return []

            def run(i):
                batch = jobs[i::n]
                if self.workers[i].fast is not None:
                    self.workers[i].fast.basis = basis
                return self.workers[i].respond(token, field, batch, role)

            if n == 1:
                batches = [run(0)]
            else:
                with ThreadPoolExecutor(max_workers=n) as pool:
                    if current.get() is None:
                        batches = list(pool.map(run, range(n)))
                    else:
                        jobs_in_flight = [pool.submit(copy_context().run, run, i) for i in range(n)]
                        batches = [job.result() for job in jobs_in_flight]
            for i, batch in enumerate(batches):
                self.loads_by_device[i] += len(batch)
            ordered = sorted(item for batch in batches for item in batch)
            self.residuals = tuple(r for _, _, r in ordered)
            self.residual = max(self.residuals)
            return [u for _, u, _ in ordered]

        return respond

    def fused_totals(self):
        """Counters at a batch boundary, including all load and adjoint workers."""
        return (sum(w.fast.accepted for w in self.workers),
                sum(sum(w.fast.retries.values()) for w in self.workers))

    def finish_fused_trial(self, step=0, *, replay=None, before=None):
        """At an update boundary, check all workers, including adjoints.

        The first check includes any preliminary solve of the full part.
        Later, require three consecutive wholly rejected batches. A partial
        success or a batch of zero loads breaks the streak.
        """
        if replay is None:
            accepted, retried = self.fused_totals()
            good, bad = before if before is not None else getattr(self, "_totals", (0, 0))
            self._totals = accepted, retried
            if accepted != good or retried == bad:
                self._streak = 0
                return None
            self._streak = getattr(self, "_streak", 0) + 1
            if step and self._streak < 3:
                return None
        elif step != replay:
            return None
        trial = self.fused_cg_summary()
        if step:
            trial["standard_after"] = step
        trial["graph_calls"] = sum(w.fast.calls for w in self.workers)
        trial["graph_fallback"] = {
            w.device: w.fast.graph_unavailable for w in self.workers if w.fast.graph_unavailable
        }
        for w in self.workers:
            w.fast = None
        return trial

    def fused_cg_summary(self):
        workers = self.workers
        results = [w.fast.summary() for w in workers]
        retries = {}
        for result in results:
            for reason, count in result["retries"].items():
                retries[reason] = retries.get(reason, 0) + count
        return dict(
            target=_TARGET, fallback_allowed=workers[0].fast.allow_fallback,
            accepted=sum(row["accepted"] for row in results),
            cg_iterations=sum(row["cg_iterations"] for row in results),
            refinements=sum(row["refinements"] for row in results),
            retries=retries,
            max_residual=max(row["max_residual"] for row in results),
            max_accepted_work_error=max(row["max_accepted_work_error"] for row in results),
            devices=[dict(device=w.device, roles=w.by_role, **row) for w, row in zip(workers, results)],
        )

    def load_checker(self, modulus):
        """The first device has just prepared this design for the basis."""
        from ._load_basis import check

        worker = self.workers[0]
        m = worker.system
        prepared = worker.active
        if prepared is None or not np.array_equal(prepared, modulus / self.E0):
            raise ValueError("Load basis requires the currently prepared modulus")
        with cp.cuda.Device(worker.device):
            inverse = measure("to_host", cp.asnumpy, m.inv[m.sl[1:]])
        # The common physical stiffness scale cancels in the ratio of
        # the weighted squared residual to the weighted squared load.
        diagonal = np.broadcast_to(1.0 / inverse, (3, *inverse.shape)).ravel()

        def batch(loads, fields):
            if worker.active is not prepared:
                raise ValueError("Load basis belongs to a different design")
            checked = []
            # Only a bounded chunk lives on the device. Recheck every field
            # with K itself, including combinations with substantial cancellation.
            width = min(8, max(1, (1 << 20) // m.n3))
            with cp.cuda.Device(worker.device):
                for start in range(0, len(fields), width):
                    group = fields[start:start + width]
                    x = cp.zeros((len(group), *m.rhs.shape), dtype=m.rhs.dtype)
                    region = (slice(None), *m.sl)
                    x[region] = measure("to_device", cp.asarray, np.asarray(group) * worker.scale)
                    force = m.mul(x, relative=True, batch=len(group))
                    host = measure("to_host", cp.asnumpy, force[region])
                    checked.extend(check(loads[start + i], u, host[i], _TARGET, diagonal)
                                   for i, u in enumerate(group))
            return checked

        def verify(load, u):
            return batch([load], [u])[0]

        verify.batch = batch
        return verify

    def mutual_energy(self, u, v):
        return self.workers[0].energy(u, v)
