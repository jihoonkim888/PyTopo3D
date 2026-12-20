"""Reassess archived mode F designs. Never rerun or retune the optimizer."""

import argparse
import json
from pathlib import Path

import numpy as np

import pytopo3d as topo
from pytopo3d.cli.parser import add_gpu_options, resolve_gpu_backend


def check(source, out, use_gpu=False, *, matrix_free=None):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name in ("vault", "rotor", "bow", "spire", "channel", "portal", "canopy", "fork", "dome"):
        case = source / name
        p, _ = topo.benchmark(name)
        if (case / "density.npy").is_file():
            rho = np.load(case / "density.npy", allow_pickle=False)
        else:
            with np.load(case / "frames.npz", allow_pickle=False) as f:
                rho = f["rho"][-1]
                np.testing.assert_array_equal(f["solid_mask"], p.solid_mask)
        ref = json.loads((case / "report.json").read_text())
        folder = out / name
        folder.mkdir()
        p.save(folder / "problem.json")
        np.save(folder / "density.npy", rho, allow_pickle=False)
        raw = folder / "raw.stl"
        topo.export_stl(p, rho, raw)
        report = topo.evaluate(p, rho, stl_path=raw, use_gpu=use_gpu, matrix_free=matrix_free)
        if use_gpu and "CuPy" not in report["solver"]:
            raise RuntimeError("GPU requested but unavailable")
        c = report["physical"]["compliance"]
        baseline = ref["physical"]["compliance"]
        row = {
            "problem_id": p.fingerprint(),
            "reference_work": baseline,
            "grid_work": c,
            "relative_change": c / baseline - 1,
            "flags": report["flags"],
        }
        smooth = folder / "smooth.stl"
        topo.export_stl(p, rho, smooth, smooth=True)
        for label, path in (
            ("raw", raw),
            ("smooth", smooth),
            ("preserved", case / "preserved.stl"),
        ):
            g = topo.inspect_stl(
                path,
                p.domain.shape,
                nodal_forces=p.nodal_forces,
                fixed_dofs=p.fixed_dofs,
                solid_mask=p.solid_mask,
                obstacle_mask=p.obstacle_mask,
                pitch=p.domain.pitch,
                stl_origin=p.domain.origin,
            )
            if label == "preserved":
                (folder / path.name).write_bytes(path.read_bytes())
            row[label] = g
        (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        summary[name] = row
        print(name, row["relative_change"], row["flags"], row["smooth"]["flags"], flush=True)
    (out / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    add_gpu_options(parser)
    args = parser.parse_args()
    resolve_gpu_backend(parser, args)
    check(args.source, args.out, args.gpu, matrix_free=args.matrix_free)
