"""Explore how the location of fixed and loaded patches shapes a structure."""

import argparse
import json
from pathlib import Path

import numpy as np

import pytopo3d as topo
from pytopo3d.cli.parser import add_gpu_options, resolve_gpu_backend

# x, y, z element counts, available volume fraction and filter radius.
CASES = {
    "vault": (32, 32, 16, 0.14, 1.7),
    "canopy": (32, 32, 20, 0.13, 1.7),
    "bridge": (56, 12, 20, 0.16, 1.6),
}


def patches(name):
    nx, ny, nz, _, _ = CASES[name]
    y, x = np.indices((ny, nx))
    x = np.minimum(x, nx - 1 - x)
    y = np.minimum(y, ny - 1 - y)
    corners = (x <= 1) & (y <= 1)
    if name == "vault":
        base = corners
        # Sixteen small patches carry one simultaneous vertical load.
        top = np.isin(x, [2, 3, 11, 12]) & np.isin(y, [2, 3, 11, 12])
    elif name == "canopy":
        base = (x >= 14) & (y >= 14)
        top = corners | ((x >= 15) & (y <= 1)) | ((x <= 1) & (y >= 15))
    else:
        base = corners
        top = (y <= 1) & np.isin(x, [4, 5, 12, 13, 20, 21, 27])
    fixed = np.zeros((ny, nx, nz), bool)
    fixed[:, :, 0] = base
    force = np.zeros((*fixed.shape, 3))
    force[:, :, -1, 2] = -top.astype(float) / top.sum()
    return fixed, force


def run(name, out, gpu, *, matrix_free=None):
    nx, ny, nz, volume, radius = CASES[name]
    out.mkdir(parents=True, exist_ok=False)
    fixed, force = patches(name)
    rho, info = topo.top3d(
        nx,
        ny,
        nz,
        volume,
        3.0,
        radius,
        0.5,
        support_mask=fixed,
        force_field=force,
        save_history=True,
        history_frequency=5,
        use_gpu=gpu,
        matrix_free=matrix_free,
    )
    if gpu and "CuPy" not in info["solver"]:
        raise RuntimeError("CUDA was requested but not used")
    if not np.isfinite(rho).all() or rho.mean() > volume + 0.005:
        raise RuntimeError("Invalid density or volume")
    np.savez_compressed(
        out / "states.npz",
        fixed=fixed,
        force=force,
        **{
            k: info.pop(k)
            for k in ("density_history", "iteration_history", "compliance_history")
        },
    )
    mesh = topo.voxel_to_stl(rho, smooth_mesh=False)
    mesh.export(str(out / f"{name}.stl"))
    print(name, info, "Watertight:", mesh.is_watertight, "Bodies:", mesh.body_count)
    (out / "summary.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    add_gpu_options(parser)
    parser.add_argument("--out", type=Path, help="New directory for this run")
    args = parser.parse_args()
    resolve_gpu_backend(parser, args)
    run(args.case, args.out or Path(args.case), args.gpu, matrix_free=args.matrix_free)
