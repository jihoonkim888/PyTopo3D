"""Opt-in CUDA graphs for the two halves of a multigrid V-cycle.

All pointers recorded by capture must stay valid across coefficient changes.
The changing dense inverse and cuBLAS calls stay outside capture. A workspace
belongs to one H8 system on one device, never to a process-wide cache.
"""

from ..utils.optional import HAS_CUPY, cp


class GraphUnsupported(RuntimeError):
    """The CUDA runtime or CuPy lacks graph capture on this device."""


def capture(root):
    if not HAS_CUPY:
        raise RuntimeError("CUDA graph capture requires CuPy")
    if not all(hasattr(cp.cuda.Stream, method) for method in ("begin_capture", "end_capture")):
        raise GraphUnsupported("CuPy does not provide stream capture")
    try:
        return GraphCycle(root)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        # Capture invalidation, memory, launch and driver errors remain fatal.
        name = str(exc).partition(":")[0]
        if name in ("cudaErrorNotSupported", "cudaErrorStreamCaptureUnsupported"):
            raise GraphUnsupported(name) from exc
        raise


class _Buffers:
    def __init__(self, level):
        self.level = level
        self.r = cp.zeros(level.sz, cp.float32)
        self.v = cp.zeros_like(self.r)
        if not level.last:
            self.image = cp.empty_like(self.r)
            self.omega = cp.asarray(level.omega, dtype=cp.float32).copy()


class GraphCycle:
    def __init__(self, root, *, capture=True):
        if not HAS_CUPY:
            raise RuntimeError("CUDA graph capture requires CuPy")
        self.steps = []
        while not root.last:
            self.steps.append(_Buffers(root))
            root = root.child
        self.bottom = _Buffers(root)
        self.calls = 0
        self.relax = cp.ElementwiseKernel(
            "float32 r, float32 image, float32 inv, float32 omega, float32 weight",
            "float32 v", "v += ((r - image) * inv) * (omega * weight)", "h8_jacobi_step",
        )
        self.first = cp.ElementwiseKernel(
            "float32 r, float32 inv, float32 omega, float32 weight",
            "float32 v", "v = (inv * r) * (omega * weight)", "h8_jacobi_first",
        )
        # Fused CG can execute both passes directly without graph support.
        if not capture:
            return
        # Capture needs a non-default stream. Complete setup before switching,
        # and warm up kernel compilation and launches outside capture.
        cp.cuda.get_current_stream().synchronize()
        with cp.cuda.Stream(non_blocking=True) as stream:
            self._down()
            self._up()
            stream.synchronize()
            self.down = self._capture(stream, self._down)
            self.up = self._capture(stream, self._up)

    @staticmethod
    def _capture(stream, operation):
        stream.begin_capture()
        try:
            operation()
        except BaseException:
            # Complete an invalidated capture without masking its original error.
            try:
                stream.end_capture()
            except cp.cuda.runtime.CUDARuntimeError:
                pass
            raise
        return stream.end_capture()

    def refresh(self):
        # Level.setup writes matrices and inverse diagonals in place, but
        # replaces each coarse relaxation coefficient with a new scalar.
        for step in self.steps:
            step.omega[...] = step.level.omega

    def _smooth(self, step, factor):
        step.level.mult(step.v, out=step.image)
        self.relax(step.r, step.image, step.level.inv, step.omega, cp.float32(factor), step.v)

    def _down(self):
        for step, child in zip(self.steps, self.steps[1:] + [self.bottom]):
            self.first(step.r, step.level.inv, step.omega, cp.float32(1.12), step.v)
            self._smooth(step, 4.5)
            step.level.mult(step.v, out=step.image)
            cp.subtract(step.r, step.image, out=step.image)
            step.level.coarsen(step.image, out=child.r)

    def _up(self):
        child = self.bottom
        for step in reversed(self.steps):
            step.level.extend(child.v, step.v)
            self._smooth(step, 4.5)
            self._smooth(step, 1.12)
            child = step

    def __call__(self, z):
        stream = cp.cuda.get_current_stream()
        fine = self.steps[0]
        fine.r[:] = z
        self.down.launch(stream)
        self.bottom.v[:] = self.bottom.level.cycle(self.bottom.r)
        self.up.launch(stream)
        self.calls += 1
        return fine.v.astype(cp.float64)
