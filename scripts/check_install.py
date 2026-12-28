"""Check an installed copy of the package: solve, draw, compare two solvers and save a part.

CI runs this on Windows, ARM Linux and Apple silicon. It refuses the source tree, which
would hide files that are missing from the package. An install with -e uses that tree.

    python -m pip install .
    python scripts/check_install.py
"""

import argparse
import platform
import tempfile
from pathlib import Path

import numpy as np

import pytopo3d as topo


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--machine", help="fail unless Python runs on this machine, such as arm64")
    args = parser.parse_args()
    checkout, package = Path(__file__).resolve().parents[1], Path(topo.__file__).resolve()
    assert checkout not in package.parents, f"{package} belongs to the source tree"
    assert args.machine in (None, platform.machine()), f"Python runs on {platform.machine()}"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        problem, settings = topo.benchmark("mbb")
        result = topo.optimize(problem, settings)
        assert "matrix-free" in result.info["solver"]
        plan = result.execution
        assert plan.requested == "auto" and plan.device in ("cpu", "cuda")
        replay = plan.to_settings()
        assert replay.acceleration == plan.device and replay.solver.method == plan.method
        assert result.info["execution"]["settings"] == replay.to_dict()
        pinned = topo.optimize(problem, replay)
        assert pinned.execution.device == plan.device
        np.testing.assert_allclose(pinned.density, result.density, rtol=1e-5, atol=1e-6)
        assert result.info["stop_reason"] == "converged"
        assert topo.evaluate(problem, result)["physical"]["status"] == "solved"
        # The viewer script and the fonts are data files of the package.
        for name in ("design.png", "design.html"):
            assert result.draw().save(folder / name).stat().st_size > 20_000

        # Compare the default solver with a direct one, which is SciPy unless PyPardiso is there.
        problem = topo.Problem.from_cells(topo.Box(16, 12, 12), volume_fraction=0.35)
        new, direct = (
            topo.optimize(
                problem, topo.OptimizationSettings(rmin=2.0, maxloop=5, matrix_free=choice)
            )
            for choice in (None, False)
        )
        assert direct.info["solver"].startswith(("SciPy", "PyPardiso"))
        np.testing.assert_allclose(new.density, direct.density, atol=1e-6)

        # Exercise the optional-device boundary on an ordinary CPU install.
        box = topo.Box(8, 4, 4)
        arm = topo.Problem(box, volume_fraction=0.4)
        arm.fix(box.faces("xmin"))
        for case, load in (("down", (0, 0, -1)), ("side", (0, 0.6, 0))):
            arm.force(box.faces("xmax"), total=load, case=case)
        arm.limit_displacement(1000)
        results = [topo.optimize(arm, topo.OptimizationSettings(maxloop=2, matrix_free=choice))
                   for choice in (True, False)]
        for design in results:
            assert design.info["update"] == "MMA"
            assert set(design.info["cases"]) == {"down", "side"}
            assert len(design.info["limits"]) == 3
            assert design.info["analysis_counts"]["adjoint"] > 0
        np.testing.assert_allclose(results[0].density, results[1].density, atol=0.002, rtol=0)

        # End a projected optimization between two regular measurements.
        box = topo.Box(10, 3, 8)
        part = topo.Problem(box, material=topo.Material(2000.0, 0.3))
        part.fix(box.faces("xmin"))
        part.force(box.faces("xmax"), total=(0, 0, -10))
        solid = topo.summary(part, np.ones(box.shape))["design"]
        part.limit_displacement(5 * solid["largest_displacement"])
        short = topo.OptimizationSettings(maxloop=21, projection=True, projection_beta=8.0, beta_continuation=False)
        result = topo.optimize(part, short)
        assert result.info["limits"][0]["met"]
        actual = topo.summary(part, result.density)["design"]["largest_displacement"]
        assert actual <= 1.001 * result.info["limits"][0]["at_most"]

        # Save a part, read it back and print the table with its symbols.
        beam = topo.optimize(topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=0.4))
        beam.export_part(folder / "part.stl")
        print(beam.summary(folder / "part.stl", g_per_cm3=1.24))
    print(f"{package.parent} works with Python {platform.python_version()} on {platform.machine()}")


if __name__ == "__main__":
    main()
