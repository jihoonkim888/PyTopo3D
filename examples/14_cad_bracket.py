"""Generate one STEP bracket, apply conditions by CAD face and check its output."""

import argparse
import json
from pathlib import Path

import cadquery as cq
import numpy as np

import pytopo3d as topo
from pytopo3d.cli.parser import add_gpu_options, resolve_gpu_backend


def stock():
    """Two mounting bores and a flat load pad, in mm."""
    sketch = [(0, -8), (8, -8), (20, -4), (20, 4), (8, 8), (0, 8)]
    return (
        cq.Workplane("XY")
        .polyline(sketch)
        .close()
        .extrude(4)
        .faces(">Z")
        .workplane()
        .pushPoints([(4, -4), (4, 4)])
        .hole(4)
    )


def setup(step, *, collars=False, pitch=1.0):
    part = topo.load_step(step, pitch=pitch, unit="mm")
    mounts = part.faces(type="cylinder", radius=2.0, all=True)
    tip = part.faces("xmax")
    problem = topo.Problem(part, material=topo.Material(210000.0, 0.3), volume_fraction=0.4)
    problem.fix(mounts)
    if collars:
        # Separate control. Keep the CAD ring up to R3 around each R2 bore.
        for y in (-4, 4):
            collar = cq.Workplane("XY", origin=(4, y, 0)).circle(3).circle(2).extrude(4)
            problem.preserve(part.mask(collar))
    else:
        problem.preserve(mounts, depth=1.0)
    problem.force(tip, total=(0.0, 0.0, -100.0))
    problem.preserve(tip, depth=1.0)
    return problem, {"mounts": mounts.mapping, "tip": tip.mapping}


def run(folder, *, collars=False, pitch=1.0, use_gpu=False, matrix_free=None, convergence_steps=3):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    step = folder / "bracket.step"
    stock().val().exportStep(str(step))
    problem, mapping = setup(step, collars=collars, pitch=pitch)
    problem.save(folder / "problem.json")
    print("Force [N] and moment about the origin [N mm]", problem.resultant())
    settings = topo.OptimizationSettings(
        rmin=1.5 / pitch, projection=True, use_gpu=use_gpu,
        matrix_free=matrix_free, convergence_steps=convergence_steps
    )
    result = topo.optimize(problem, settings)
    if use_gpu and "CuPy" not in result.info["solver"]:
        raise RuntimeError("GPU requested but unavailable")
    np.save(folder / "density.npy", result.density, allow_pickle=False)
    output = folder / "design.stl"
    result.export_stl(output)
    report = topo.evaluate(
        problem, result, stl_path=output, use_gpu=use_gpu, matrix_free=matrix_free
    )
    data = {
        "mounting": "cad_collars" if collars else "adjacent_cells",
        "pitch_mm": pitch,
        "solid_elements": int(problem.solid_mask.sum()),
        "updates": int(result.info["iterations"]),
        "settings": result.settings.to_dict(),
        "mapping": mapping,
        "assessment": report,
    }
    (folder / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(report["verification"], report["flags"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cad-bracket"))
    parser.add_argument(
        "--collars", action="store_true", help="Run the separate CAD collar control"
    )
    parser.add_argument("--pitch", choices=[1.0, 0.5], type=float, default=1.0)
    add_gpu_options(parser)
    parser.add_argument("--convergence-steps", type=int, default=3,
                        help="Consecutive final updates within tolx (1 for historical runs)")
    args = parser.parse_args()
    resolve_gpu_backend(parser, args)
    run(args.out, collars=args.collars, pitch=args.pitch, use_gpu=args.gpu, matrix_free=args.matrix_free,
        convergence_steps=args.convergence_steps)
