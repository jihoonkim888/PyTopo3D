"""Optimize a cantilever around a cylindrical clearance along x."""

import argparse
import json
from pathlib import Path

import numpy as np

import pytopo3d as topo
from pytopo3d.cli.parser import add_gpu_options, resolve_gpu_backend


def channel():
    """Select cells by their center distance to the axis at y=7, z=9."""
    y, _, z = np.indices((14, 32, 18))
    return (y - 6.5) ** 2 + (z - 8.5) ** 2 <= 3.5**2


def run(out, gpu, *, matrix_free=None):
    out.mkdir(parents=True, exist_ok=False)
    void = channel()
    ny, nx, nz = void.shape
    rho, info = topo.top3d(
        nx,
        ny,
        nz,
        0.22,
        3.0,
        1.6,
        0.5,
        obstacle_mask=void,
        preserve_loads=False,  # Match the original README animation.
        use_gpu=gpu,
        matrix_free=matrix_free,
        save_history=True,
        history_frequency=1,
    )
    if gpu and "CuPy" not in info["solver"]:
        raise RuntimeError("CUDA was requested but not used")
    if not np.isfinite(rho).all() or rho[void].any() or rho[~void].mean() > 0.225:
        raise RuntimeError("Invalid density, clearance or volume")
    np.savez_compressed(
        out / "states.npz",
        inside=~void,
        **{
            k: info.pop(k)
            for k in ("density_history", "iteration_history", "compliance_history")
        },
    )
    mesh = topo.voxel_to_stl(rho, level=0.5, smooth_mesh=False)
    mesh.export(str(out / "channel.stl"))
    (out / "summary.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    print(info, "Watertight:", mesh.is_watertight, "Bodies:", mesh.body_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_gpu_options(parser)
    parser.add_argument(
        "--out", type=Path, default=Path("channel"), help="New directory"
    )
    args = parser.parse_args()
    resolve_gpu_backend(parser, args)
    run(args.out, args.gpu, matrix_free=args.matrix_free)
