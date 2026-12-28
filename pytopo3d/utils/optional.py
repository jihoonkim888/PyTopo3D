"""Optional solver libraries. Never initialize CUDA to run a NumPy calculation."""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from .later import Later


def _installed(name):
    try:
        return find_spec(name) is not None
    except (ImportError, OSError, ValueError):
        return False


HAS_CUPY = _installed("cupy")
cp = Later("cupy")
cusp = Later("cupyx.scipy.sparse")


def cuda_input(*arrays):
    """CuPy has to be loaded already for one of its arrays to exist."""
    if not HAS_CUPY or "cupy" not in sys.modules:
        return False
    dense = getattr(sys.modules["cupy"], "ndarray", ())
    sparse = getattr(sys.modules.get("cupyx.scipy.sparse"), "csr_matrix", ())
    return any(isinstance(a, dense) or isinstance(a, sparse) for a in arrays)


def show_config(*, probe_gpu=False):
    """Return a portable diagnostic dictionary. Only probe_gpu=True starts CUDA."""
    packages = {}
    for name in ("pytopo3d", "numpy", "scipy", "torch", "pypardiso", "cupy", "cupy-cuda11x", "cupy-cuda12x",
                 "cupy-cuda13x", "cadquery-ocp", "cadquery-ocp-novtk", "nanocct"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    report = dict(python=platform.python_version(), system=platform.system(),
                  machine=platform.machine(), packages=packages, default_solver="auto (matrix-free)",
                  cuda="not probed" if HAS_CUPY else "CuPy not found")
    if probe_gpu and HAS_CUPY:
        try:
            runtime = cp.cuda.runtime
            count = runtime.getDeviceCount()
            report.update(cuda="available" if count else "no visible device",
                          devices=count, driver=runtime.driverGetVersion(),
                          runtime=runtime.runtimeGetVersion())
        except (ImportError, OSError, RuntimeError) as exc:
            report["cuda"] = f"initialization failed ({type(exc).__name__})"
    return report
