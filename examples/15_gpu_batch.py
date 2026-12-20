"""Run independent benchmark problems on visible CUDA devices, one solve per worker."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter


def partition(names, devices):
    if not devices or len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("Choose distinct nonnegative visible device indices")
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose distinct benchmark names")
    if len(names) < len(devices):
        raise ValueError("Select at most one device per case")
    return [(device, names[i :: len(devices)]) for i, device in enumerate(devices)]


def worker(device, cases, root):
    # Spawn fresh interpreters and honor the caller's CUDA_VISIBLE_DEVICES.
    import cupy as cp
    import numpy as np

    import pytopo3d as topo

    with cp.cuda.Device(device):
        for name in cases:
            problem, settings = topo.benchmark(name)
            cfg = replace(settings, use_gpu=True, matrix_free=True)
            start = perf_counter()
            result = topo.optimize(problem, cfg)
            cp.cuda.Device().synchronize()
            record = dict(
                case=name,
                device=device,
                problem_id=result.problem_id,
                seconds=perf_counter() - start,
                **result.info,
            )
            with (root / f"{name}.npy").open("xb") as stream:
                np.save(stream, result.density, allow_pickle=False)
            (root / f"{name}.json").write_text(
                json.dumps(record, allow_nan=False, indent=2)
            )
            print(name, device, record["stop_reason"], record["iterations"], flush=True)


def main():
    import pytopo3d as topo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=topo.benchmarks(), default=["cantilever", "mbb"]
    )
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for densities and reports",
    )
    args = parser.parse_args()
    jobs = partition(args.cases, args.devices)
    import cupy as cp

    if max(args.devices) >= cp.cuda.runtime.getDeviceCount():
        parser.error("A requested device is outside the visible CUDA device range")
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(worker, device, names, args.out) for device, names in jobs
        ]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
