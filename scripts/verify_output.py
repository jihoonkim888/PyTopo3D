"""Reproduce one output-quality comparison. Run with PYTHONPATH=. from a checkout."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pytopo3d.core.optimizer import top3d
from pytopo3d.core.preservation import resolve_solid_mask
from pytopo3d.core.quality import assess_design, verification_summary
from pytopo3d.utils.export import voxel_to_stl


INPUTS = Path(__file__).resolve().parents[1] / "examples" / "quality"
CASES = json.loads((INPUTS / "cases.json").read_text())
CASES["cantilever"] = dict(grid=[12, 4, 6], vf=0.4, rmin=1.6)


def settings(mode, case=None):
    """Keep A through E fixed. F reserves loads and retains two existing support pads."""
    if mode not in tuple("ABCDEF"):
        raise ValueError("Unknown output study mode")
    return dict(
        preserve_loads=mode == "F",
        preserve_supports=mode == "F" and case in ("portal", "spire"),
        projection=mode != "A",
        beta_continuation=mode != "B",
        penal_continuation=mode == "D",
    )


def run(case, mode, folder, gpu=False, *, preserve_boundaries=False, convergence_steps=3):
    if preserve_boundaries and mode == "A":
        raise ValueError("Boundary interpolation requires a projected solve (B through F)")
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
        **settings(mode, case),
        return_info=True,
        convergence_steps=convergence_steps,
        use_gpu=gpu,
    )
    elapsed = time.perf_counter() - start
    if gpu and "CuPy" not in info["solver"]:
        raise RuntimeError("Requested GPU unavailable")
    if mode == "F":
        masks["solid_mask"] = resolve_solid_mask(
            rho.shape, **masks, preserve_supports=info["preserve_supports"]
        )
    np.save(folder / "density.npy", rho)
    stl = folder / "raw.stl"
    voxel_to_stl(rho, str(stl), smooth_mesh=False)
    if preserve_boundaries:
        stl = folder / "preserved.stl"
        voxel_to_stl(
            rho,
            str(stl),
            preserve_boundaries=True,
            projection_beta=info["projection_beta"],
            obstacle_mask=masks.get("obstacle_mask"),
            solid_mask=masks.get("solid_mask"),
        )
    report = assess_design(
        rho, volfrac=config["vf"], penal=info["penal"], stl_path=stl, **masks, use_gpu=gpu
    )
    report.update(
        verification=verification_summary(report, info["stop_reason"], require_stl=True),
        solid_elements=info["solid_elements"],
        preserve_loads=info["preserve_loads"],
        preserve_supports=info["preserve_supports"],
        stop_reason=info["stop_reason"],
        iterations=info["iterations"],
        stable_steps=info["stable_steps"],
        convergence_steps=info["convergence_steps"],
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
    parser.add_argument("mode", choices=list("ABCDEF"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--preserve-boundaries",
        action="store_true",
        help="Also write preserved.stl and use it for the independent check (modes B to F)",
    )
    parser.add_argument("--convergence-steps", type=int, default=3,
                        help="Consecutive final updates within tolx (1 for historical runs)")
    args = parser.parse_args()
    result = run(
        args.case, args.mode, args.out, args.gpu, preserve_boundaries=args.preserve_boundaries,
        convergence_steps=args.convergence_steps,
    )
    print(result["stop_reason"], result["flags"])
