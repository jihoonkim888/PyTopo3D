"""Re-evaluate saved densities and STL files without a CAD kernel or optimization."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import pytopo3d as topo


def replay(folder):
    problem = topo.Problem.load(folder / "problem.json")
    field = np.load(folder / "density.npy", allow_pickle=False)
    if (folder / "reports.json").is_file():
        report = json.loads((folder / "reports.json").read_text())["optimized"]
    else:
        data = json.loads((folder / "report.json").read_text())
        report = data.get("assessment", data)
    if problem.fingerprint() != report["problem_id"]:
        raise ValueError("The problem and report fingerprints differ")
    path = folder / "design.stl"
    if not path.exists():
        path = folder / "raw.stl"
    if not path.is_file():
        raise FileNotFoundError(path)
    gpu = "CuPy" in report["solver"]
    new = topo.evaluate(
        problem,
        field,
        penal=report["penal"],
        threshold=report["threshold"],
        use_gpu=gpu,
        matrix_free="matrix-free" in report["solver"],
        stl_path=path,
    )
    if new["solver"] != report["solver"]:
        raise RuntimeError(f"Expected {report['solver']}, got {new['solver']}")
    if sorted(new["flags"]) != sorted(report["flags"]):
        raise ValueError(f"Different assessment flags for {folder.name}")
    for key in ["physical", "binary", "stl"]:
        before, after = report[key], new[key]
        if before["status"] != after["status"]:
            raise ValueError(f"Changed solve status for {key}")
        if before["compliance"] is not None:
            np.testing.assert_allclose(after["compliance"], before["compliance"], rtol=1e-7)
        if key != "physical":
            for k in (
                "components",
                "missing_load_nodes",
                "missing_solid_cells",
                "lost_support_patches",
            ):
                np.testing.assert_equal(after[k], before[k])
    np.testing.assert_equal(new["stl"]["changed_cells"], report["stl"]["changed_cells"])
    np.testing.assert_allclose(
        new["stl"]["enclosed_volume"], report["stl"]["enclosed_volume"], rtol=1e-10
    )
    return {
        "problem_id": new["problem_id"],
        "solver": new["solver"],
        "flags": new["flags"],
        "physical_compliance": new["physical"]["compliance"],
        "enclosed_volume": new["stl"]["enclosed_volume"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="A case folder or tree of cases with saved geometry"
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    files = sorted(args.root.rglob("problem.json"))
    if not files:
        parser.error("Missing problem manifests")
    checked = {str(path.parent.relative_to(args.root)): replay(path.parent) for path in files}
    print(json.dumps(checked, indent=2, allow_nan=False))
