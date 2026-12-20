"""Optimize the supplied perforated STL, or a compatible cantilever."""

import argparse
from pathlib import Path

import pytopo3d as topo


def solve(path, pitch):
    # True means inside the STL. The optimizer expects True for excluded cells.
    inside = topo.stl_to_design_space(str(path), pitch=pitch)
    ny, nx, nz = inside.shape
    rho, info = topo.top3d(
        nx,
        ny,
        nz,
        0.4,
        3.0,
        1.5,
        0.5,
        obstacle_mask=~inside,
        return_info=True,
    )
    assert not rho[~inside].any()
    print(info)
    return topo.voxel_to_stl(rho, level=0.5, smooth_mesh=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path, default=Path(__file__).with_name("beam.stl")
    )
    parser.add_argument("--pitch", type=float, default=1.0)
    parser.add_argument("--out", type=Path, help="New output STL path, in grid units")
    args = parser.parse_args()
    mesh = solve(args.path, args.pitch)
    print("Watertight:", mesh.is_watertight, "Bounds:", mesh.bounds)
    if args.out:
        with args.out.open("xb") as stream:
            stream.write(mesh.export(file_type="stl"))
