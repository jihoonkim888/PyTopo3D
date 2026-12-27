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

        # Save a part, read it back and print the table with its symbols.
        beam = topo.optimize(topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=0.4))
        beam.export_part(folder / "part.stl")
        print(beam.summary(folder / "part.stl", g_per_cm3=1.24))
    print(f"{package.parent} works with Python {platform.python_version()} on {platform.machine()}")


if __name__ == "__main__":
    main()
