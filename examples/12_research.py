"""Replay a translated, loaded cantilever and compare an external candidate."""

import json
from pathlib import Path

import numpy as np

import pytopo3d as topo


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    grid = topo.Box(24, 8, 12, pitch=2, origin=(-12, 4, 10))
    problem = topo.Problem(grid, volume_fraction=0.4, material=topo.Material(210000.0, 0.3))
    root = grid.faces("xmin")
    problem.fix(root)
    problem.preserve(root)
    patch = grid.faces("xmax", where=np.indices(grid.shape)[2] == 0)
    problem.force(patch, total=(0, 0, -100))
    print("Force [N], moment about the root centre [N mm]", problem.resultant(root.centroid))
    problem.save(folder / "problem.json")

    model = topo.Problem.load(folder / "problem.json")
    result = topo.optimize(model, topo.OptimizationSettings(projection=True))
    np.save(folder / "density.npy", result.density, allow_pickle=False)
    path = folder / "design.stl"
    result.export_stl(path)
    checked = topo.evaluate(model, result, stl_path=path)
    # An intentionally simple full block illustrates a volume violation.
    # Replace it with a physical field from another method on this grid.
    external = np.ones(grid.shape)
    comparison = topo.compare(model, {"solid": external, "mesh": path})
    reports = {"optimized": checked, **comparison}
    (folder / "reports.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    for name, report in reports.items():
        print(name, report["flags"])
    return reports


if __name__ == "__main__":
    run("research-case")
