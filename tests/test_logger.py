"""The lines of a solve appear once on the console, whoever prints them."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOLVE = """
import io, logging
{before}
import pytopo3d as topo
{after}
problem = topo.Problem.from_cells(topo.Box(4, 2, 2), volume_fraction=0.4)
topo.optimize(problem, topo.OptimizationSettings(maxloop=2))
"""
LINES = ("Linear solver:", "State 0:", "State 1:", "State 2:", "Stopped at update 2")


def console(code, folder):
    options = dict(cwd=folder, env={"PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=120)
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], **options)
    assert done.returncode == 0, done.stderr
    return done.stdout + done.stderr


@pytest.mark.parametrize(
    "before, after",
    [
        ("", ""),
        ("logging.basicConfig()", ""),  # as in Google Colab
        ("", "logging.basicConfig()"),
        ("logging.basicConfig(filename='other.log')", ""),
        ("logging.basicConfig(stream=io.StringIO())", ""),
        ("logging.basicConfig(stream=open('stdout', 'w'))", ""),
        ("import sys; sys.stderr = io.StringIO(); logging.basicConfig()", ""),
        ("logging.basicConfig(format='%(levelname)s')", ""),
        ("logging.basicConfig(); logging.getLogger().handlers[0].setLevel('ERROR')", ""),
        ("logging.basicConfig(); logging.getLogger().handlers[0].addFilter(logging.Filter('other'))", ""),
        ("logging.basicConfig()", "logging.getLogger('pytopo3d').propagate = False"),
    ],
    ids=["alone", "root", "later", "file", "memory", "named file", "redirected", "no text", "errors", "filter", "cut off"],
)
def test_every_line_appears_once(before, after, tmp_path):
    shown = console(SOLVE.format(before=before, after=after), tmp_path)
    assert {line: shown.count(line) for line in LINES} == dict.fromkeys(LINES, 1)


def test_loggers_of_any_name_print(tmp_path):
    code = """
import logging
from pytopo3d.utils.logger import setup_logger
logging.basicConfig()
setup_logger("mine").info("root prints it")
logging.getLogger("apart").propagate = False
setup_logger("apart.solve").info("root never gets it")
setup_logger("root").info("root itself")
"""
    shown = console(code, tmp_path)
    assert [shown.count(line) for line in ("root prints it", "root never gets it", "root itself")] == [1, 1, 1]
