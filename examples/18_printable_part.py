"""A bracket that a 3D printer can build upright without supports."""

from pathlib import Path

import numpy as np

import pytopo3d as topo

SPACE = topo.Box(80, 30, 60, pitch=5)  # mm. Use pitch=2.5 for a usable part


def bracket():
    problem = topo.Problem(SPACE, volume_fraction=0.25, material=topo.materials["PLA"])
    end = np.zeros(SPACE.shape, bool)
    end[:, -2:] = True
    problem.fix(SPACE.faces("xmin"))
    problem.preserve(SPACE.faces("xmin"))
    problem.force(SPACE.faces("zmax", where=end), total=(0, 0, -50))
    return problem


def run(folder="."):
    settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)
    plain, upright = bracket(), bracket()
    upright.self_supporting("+z")
    upright.mirror("y")
    results = {"plain": topo.optimize(plain, settings), "upright": topo.optimize(upright, settings)}
    supports = {}
    for name, result in results.items():
        report = topo.printability(result.problem, result)
        supports[name] = report["directions"]["+z"]["support_cm3"]
        print(f"{name}: {supports[name]:.1f} cm³ of supports when printed upright")
    path = Path(folder) / "bracket.stl"
    results["upright"].export_part(path)
    print(results["upright"].summary(path))
    return results, supports


if __name__ == "__main__":
    run()
