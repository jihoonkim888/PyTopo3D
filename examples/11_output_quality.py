"""Preserve two interfaces, then independently check binary and STL outputs."""

import json
from pathlib import Path

import numpy as np

from pytopo3d.core.optimizer import top3d
from pytopo3d.core.preservation import resolve_solid_mask
from pytopo3d.core.quality import assess_design, verification_summary
from pytopo3d.utils.export import voxel_to_stl


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    nx, ny, nz = 12, 4, 6
    pads = resolve_solid_mask((ny, nx, nz), preserve_supports=True)
    rho, info = top3d(
        nx,
        ny,
        nz,
        0.4,
        3.0,
        1.6,
        0.5,
        preserve_supports=True,
        projection=True,
        continuation_interval=20,
        return_info=True,
    )
    np.save(folder / "density.npy", rho)
    mesh = folder / "design.stl"
    voxel_to_stl(
        rho,
        str(mesh),
        preserve_boundaries=True,
        projection_beta=info["projection_beta"],
        solid_mask=pads,
    )
    quality = assess_design(
        rho,
        volfrac=0.4,
        penal=info["penal"],
        solid_mask=pads,
        stl_path=mesh,
    )
    report = {
        "optimization": info,
        "quality": quality,
        "verification": verification_summary(quality, info["stop_reason"], require_stl=True),
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    result = run("quality-example")
    print(result["optimization"]["stop_reason"], result["quality"]["flags"])
