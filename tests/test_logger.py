"""Who prints the lines of a solve. None gets lost, and a notebook shows each of them once."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = """
import sys, types
class OutStream:  # stands for the one of Jupyter and Colab. stdout and stderr share a cell
    cell = open("cell", "w")
    def write(self, text): self.cell.write(text)
    def flush(self): self.cell.flush()
sys.modules["ipykernel.iostream"] = types.SimpleNamespace(OutStream=OutStream)
sys.stdout, sys.stderr = OutStream(), OutStream()
"""
SOLVE = """
import io, logging, sys
{before}
import pytopo3d as topo
{after}
problem = topo.Problem.from_cells(topo.Box(4, 2, 2), volume_fraction=0.4)
topo.optimize(problem, topo.OptimizationSettings(maxloop=2))
"""
LINES = ("Linear solver:", "State 0:", "State 1:", "State 2:", "Stopped at update 2")


def run(code, folder):
    options = dict(cwd=folder, env={"PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=120)
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], **options)
    assert done.returncode == 0, done.stderr
    return done.stdout, done.stderr


def cell(code, folder):
    run(NOTEBOOK + code, folder)
    return (folder / "cell").read_text()


@pytest.mark.parametrize(
    "before, after",
    [
        ("", ""),
        ("logging.basicConfig()", ""),  # as in Google Colab
        ("", "logging.basicConfig()"),
        ("logging.basicConfig(filename='other.log')", ""),
        ("logging.basicConfig(stream=io.StringIO())", ""),
        ("logging.basicConfig(stream=sys.__stderr__)", ""),
        ("sys.stderr = io.StringIO(); logging.basicConfig()", ""),
        ("logging.basicConfig(); logging.getLogger().handlers[0].setLevel('ERROR')", ""),
        ("logging.basicConfig(); logging.getLogger().handlers[0].addFilter(logging.Filter('other'))", ""),
        ("logging.basicConfig()", "logging.getLogger('pytopo3d').propagate = False"),
    ],
    ids=["alone", "root", "later", "file", "memory", "server", "redirected", "errors", "filter", "cut off"],
)
def test_a_notebook_shows_every_line_once(before, after, tmp_path):
    shown = cell(SOLVE.format(before=before, after=after), tmp_path)
    assert {line: shown.count(line) for line in LINES} == dict.fromkeys(LINES, 1)


@pytest.mark.parametrize("form", ["%(message).5s", "%(levelname)s", "%(run)s %(message)s"])
def test_a_notebook_shows_the_whole_line(form, tmp_path):
    """Also if the root logger cuts it short, leaves it out or fails."""
    code = f"""
import logging
from pytopo3d.utils.logger import setup_logger
logging.basicConfig(format={form!r})
setup_logger("mine").info("a line of some length")
"""
    assert cell(code, tmp_path).count("INFO     - a line of some length") == 1


def test_elsewhere_both_outputs_have_every_line(tmp_path):
    """So none is lost when one of them goes to a file or nowhere."""
    for shown in run(SOLVE.format(before="logging.basicConfig()", after=""), tmp_path):
        assert {line: shown.count(line) for line in LINES} == dict.fromkeys(LINES, 1)


def test_loggers_of_any_name_print(tmp_path):
    code = """
import io, logging
from contextlib import redirect_stdout
from pytopo3d.utils.logger import setup_logger
logging.basicConfig()
setup_logger("mine").info("root prints it")
logging.getLogger("apart").propagate = False
setup_logger("apart.solve").info("root never gets it")
with redirect_stdout(io.StringIO()) as kept:
    setup_logger("kept").info("kept as well")
assert "kept as well" in kept.getvalue()
setup_logger("root").info("root itself")
"""
    shown = cell(code, tmp_path)
    lines = ("root prints it", "root never gets it", "kept as well", "root itself")
    assert [shown.count(line) for line in lines] == [1, 1, 1, 1]
