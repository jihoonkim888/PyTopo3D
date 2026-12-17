"""Compute the archived solver's traces in an isolated interpreter for CI."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


# PyPI pytopo3d-0.4.0-py3-none-any.whl. Verify before importing any package code.
WHEEL_SHA256 = "ec5f2a466ec97d87067c81911e251ff45ed516a1b93269f15ea74dab15a5b53b"


def run(wheel, output):
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise ValueError("Unexpected PyTopo3D 0.4.0 wheel digest")
    sys.path.insert(0, str(wheel))
    from pytopo3d.core import optimizer

    if not Path(optimizer.__file__).is_relative_to(wheel):
        raise RuntimeError("The reference must come from the pinned wheel")
    traces = {}
    for nx, ny, nz, vf, r in [(30, 2, 10, 0.5, 1.2), (12, 8, 6, 0.3, 3.0)]:
        _, info = optimizer.top3d(
            nx, ny, nz, vf, 3.0, r, 0.5, maxloop=200, save_history=True, history_frequency=1
        )
        if "SciPy" not in info["solver"] or info["stop_reason"] != "converged":
            raise RuntimeError("Expected a converged SciPy reference")
        traces[f"n{nx}"] = np.asarray(info["density_history"])[[1, 10, -1]]
        traces[f"i{nx}"] = info["iterations"]
    np.savez(output, **traces)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
