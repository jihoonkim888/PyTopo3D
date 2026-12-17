"""Reproduce one output-quality comparison. Run with PYTHONPATH=. from a checkout."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pytopo3d.core.optimizer import top3d
from pytopo3d.core.quality import assess_design
from pytopo3d.utils.export import voxel_to_stl


INPUTS = Path(__file__).resolve().parents[1] / "examples" / "quality"
CASES = json.loads((INPUTS / "cases.json").read_text())
CASES["cantilever"] = dict(grid=[12, 4, 6], vf=0.4, rmin=1.6)


def settings(mode):
    return dict(
        projection=mode != "A", beta_continuation=mode != "B", penal_continuation=mode == "D"
    )


def run(case, mode, folder, gpu=False, *, preserve_boundaries=False):
    if preserve_boundaries and mode == "A":
        raise ValueError("Boundary interpolation requires a projected solve (B through E)")
    config = CASES[case]
    masks = {}
    if case != "cantilever":
        with np.load(INPUTS / (case + ".npz"), allow_pickle=False) as data:
            masks = dict(data)
    if mode == "E":
        if "support_mask" not in masks or "force_field" not in masks:
            raise ValueError("E needs explicit support and force arrays")
        masks["solid_mask"] = masks["support_mask"] | np.any(masks["force_field"] != 0, axis=-1)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    rho, info = top3d(
        *config["grid"],
        config["vf"],
        3.0,
        config["rmin"],
        0.5,
        **masks,
        **settings(mode),
        return_info=True,
        use_gpu=gpu,
    )
    elapsed = time.perf_counter() - start
    if gpu and "CuPy" not in info["solver"]:
        raise RuntimeError("Requested GPU unavailable")
    np.save(folder / "density.npy", rho)
    stl = folder / "raw.stl"
    voxel_to_stl(rho, str(stl), smooth_mesh=False)
    if preserve_boundaries:
        stl = folder / "preserved.stl"
        voxel_to_stl(
            rho, str(stl), preserve_boundaries=True, projection_beta=info["projection_beta"],
            obstacle_mask=masks.get("obstacle_mask"), solid_mask=masks.get("solid_mask"),
        )
    report = assess_design(
        rho, volfrac=config["vf"], penal=info["penal"], stl_path=stl, **masks, use_gpu=gpu
    )
    report.update(
        stop_reason=info["stop_reason"],
        iterations=info["iterations"],
        seconds=elapsed,
        orig=info["compliance"],
        projection_beta=info["projection_beta"],
        assessed_stl=stl.name,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("mode", choices=list("ABCDE"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--preserve-boundaries", action="store_true",
        help="Also write preserved.stl and use it for the independent check (modes B to E)",
    )
    args = parser.parse_args()
    result = run(args.case, args.mode, args.out, args.gpu, preserve_boundaries=args.preserve_boundaries)
    print(result["stop_reason"], result["flags"])
