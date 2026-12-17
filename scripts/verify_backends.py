"""Measure one fixed case per fresh process. Run from the repo with PYTHONPATH=."""

import argparse
import json
import os
import platform
import time
from importlib.metadata import version

import numpy as np
import psutil

from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.filter import build_filter
from pytopo3d.utils.solver import get_solver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--save", help="Optional path for the final .npy density")
    args = parser.parse_args()
    shape = (30, 15, 10) if args.large else (12, 8, 6)
    data = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=version("scipy"),
        threads=os.getenv("OMP_NUM_THREADS"),
        grid=shape,
        radius=3.0,
        maxloop=12,
    )
    if args.gpu:
        import cupy as cp

        data.update(cupy=cp.__version__, cuda=cp.cuda.runtime.runtimeGetVersion())
        cp.arange(1).sum().item()
    elif "Pardiso" in get_solver()[1]:
        data["pypardiso"] = version("pypardiso")

    start = time.perf_counter()
    H, _ = build_filter(*shape, data["radius"])
    data.update(filter_seconds=time.perf_counter() - start, nonzeros=H.nnz)
    del H
    start = time.perf_counter()
    rho, info = top3d(
        *shape,
        0.3,
        3.0,
        data["radius"],
        0.5,
        maxloop=data["maxloop"],
        preserve_loads=False,  # Match the published v0.4.0 benchmark.
        tolx=0.01,
        use_gpu=args.gpu,
        return_info=True,
    )
    data.update(info, seconds=time.perf_counter() - start)
    if args.gpu:
        if "CuPy" not in info["solver"]:
            raise RuntimeError("GPU run fell back to CPU")
        data["pool_reserved_bytes"] = cp.get_default_memory_pool().total_bytes()
    data["rss_bytes_after_solve"] = psutil.Process().memory_info().rss
    if args.save:
        np.save(args.save, rho)
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
