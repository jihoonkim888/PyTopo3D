"""A three-bore mounting bracket. Generate the input STL and solve from it.

Run in a new directory. The reference run uses --gpu. Two attachment bands
are fixed, and the lower half of the right bore carries one downward load.
All material, including the bands, is designable. No stress or bolt model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.import_design_space import stl_to_design_space


def blank():
    # Tangentially tapered stock with three through bores. Distances in grid units.
    x, z = np.mgrid[0:60, 0:36] + 0.5
    section = (x <= 50) & (np.abs(z - 18) <= 18 - 0.16 * x)
    section |= np.hypot(x - 50, z - 18) <= 10
    for cx, cz, radius in [(7, 7, 3), (7, 29, 3), (50, 18, 4)]:
        section &= np.hypot(x - cx, z - cz) >= radius
    return voxel_to_stl(np.repeat(section[None], 12, axis=0), smooth_mesh=False)


def boundary_conditions(inside):
    ny, nx, nz = inside.shape
    if (nx, ny, nz) != (61, 13, 37):
        raise ValueError(
            "Check voxelization of the bundled bracket before using its loads"
        )
    # With this unit-pitch input the voxel centres start at (0, 0, 0).
    y, x, z = np.indices(inside.shape)
    fixed = inside & ((np.hypot(x - 7, z - 7) <= 4) | (np.hypot(x - 7, z - 29) <= 4))
    loaded = inside & (np.hypot(x - 50, z - 18) <= 5) & (z < 18)
    if not fixed.any() or not loaded.any():
        raise ValueError("Empty mounting or loading band")
    force = np.zeros((*inside.shape, 3))
    force[loaded, 2] = -1.0 / loaded.sum()
    return fixed, force


def run(folder, gpu):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "stock.stl"
    blank().export(str(path))
    inside = stl_to_design_space(str(path), pitch=1)
    fixed, force = boundary_conditions(inside)
    ny, nx, nz = inside.shape
    rho, info = top3d(
        nx,
        ny,
        nz,
        0.35,
        3.0,
        2.1,
        0.5,
        obstacle_mask=~inside,
        support_mask=fixed,
        force_field=force,
        use_gpu=gpu,
        save_history=True,
        history_frequency=5,
    )
    if gpu and "CuPy" not in info["solver"]:
        raise RuntimeError("CUDA was requested but not used")
    if rho[~inside].any() or not np.isfinite(rho).all() or rho[inside].mean() > 0.355:
        raise RuntimeError("Check the density and the available volume")
    np.savez_compressed(
        folder / "states.npz",
        inside=inside,
        fixed=fixed,
        force=force,
        **{
            k: info.pop(k)
            for k in ("density_history", "iteration_history", "compliance_history")
        },
    )
    mesh = voxel_to_stl(rho, smooth_mesh=False)
    mesh.export(str(folder / "bracket.stl"))
    print(info, "Watertight:", mesh.is_watertight)
    (folder / "summary.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("bracket"))
    args = parser.parse_args()
    run(args.out, args.gpu)
