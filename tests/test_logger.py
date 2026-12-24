"""The lines of a solve appear once on the console, whoever prints them."""

import subprocess
import sys
from pathlib import Path

import pytest

SOLVE = """
import logging
{before}
import pytopo3d as topo
{after}
problem = topo.Problem.from_cells(topo.Box(4, 2, 2), volume_fraction=0.4)
topo.optimize(problem, topo.OptimizationSettings(maxloop=2))
"""


@pytest.mark.parametrize(
    "before, after",
    [
        ("", ""),
        ("logging.basicConfig()", ""),  # as in Google Colab
        ("", "logging.basicConfig()"),
        ("logging.basicConfig(filename='other.log')", ""),
        ("logging.basicConfig(); logging.getLogger().handlers[0].setLevel('ERROR')", ""),
        ("logging.basicConfig()", "logging.getLogger('pytopo3d').propagate = False"),
    ],
    ids=["alone", "root before", "root after", "root file", "root errors only", "no propagation"],
)
def test_every_line_appears_once(before, after, tmp_path):
    code = SOLVE.format(before=before, after=after)
    options = dict(cwd=tmp_path, env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, timeout=120)
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, **options)
    assert done.returncode == 0, done.stderr
    assert (done.stdout + done.stderr).count("State 1:") == 1
