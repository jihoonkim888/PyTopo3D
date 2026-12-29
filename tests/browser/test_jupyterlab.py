"""Drawings in a real JupyterLab: run, turn, save, open again, a notebook from elsewhere, dark theme."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("jupyterlab")
nbformat = pytest.importorskip("nbformat")
ROOT = Path(__file__).resolve().parents[2]

SOLVE = """import logging
import pytopo3d as topo
logging.disable(logging.CRITICAL)
problem = topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=.4)
settings = topo.OptimizationSettings(save_history=True, history_frequency=1, maxloop=12)
topo.draw(problem)"""


def book(path, *cells):
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    notebook.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    nbformat.write(notebook, path)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lab")
    book(folder / "one.ipynb", SOLVE, "result = topo.optimize(problem, settings)\nresult.draw()")
    book(folder / "many.ipynb", SOLVE, *["topo.draw(problem)"] * 19)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    private = {f"JUPYTER_{n}_DIR": str(folder / n.lower()) for n in ("CONFIG", "DATA", "RUNTIME")}
    environment = dict(os.environ, PYTHONPATH=str(ROOT), **private, JUPYTERLAB_SETTINGS_DIR=str(folder / "settings"))
    options = ["--no-browser", f"--port={port}", "--IdentityProvider.token=", "--ServerApp.password="]
    command = [sys.executable, "-m", "jupyterlab", *options, f"--ServerApp.root_dir={folder}"]
    with open(folder / "server.log", "w") as log:
        server = subprocess.Popen(command, cwd=folder, env=environment, stdout=log, stderr=log)
    address = f"http://127.0.0.1:{port}/lab"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(address, timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        yield folder, address
    finally:
        server.terminate()
        server.wait(20)


def open_book(open_page, lab, name, workspace):
    page = open_page(f"{lab[1]}/workspaces/{workspace}/tree/{name}?reset")
    page.set_viewport_size(dict(width=1300, height=1000))
    page.wait_for_selector(".jp-NotebookPanel", timeout=60000)
    page.wait_for_selector(".jp-Cell", timeout=60000)
    # Until its kernel is connected JupyterLab ignores a run or asks which kernel to use.
    for _ in range(120):
        with urllib.request.urlopen(lab[1].replace("/lab", "/api/sessions"), timeout=10) as answer:
            if any(s["path"] == name and s["kernel"]["connections"] for s in json.load(answer)):
                break
        page.wait_for_timeout(500)
    page.wait_for_timeout(1000)
    return page


def run_all(page, count):
    page.get_by_role("menuitem", name="Run", exact=True).click()
    page.get_by_text("Run All Cells", exact=True).click()
    page.wait_for_function(
        f"document.querySelectorAll('.pt3d canvas[style]').length == {count}", timeout=120000
    )
    page.wait_for_timeout(500)


def ink(page, number):
    """Dark pixels of a drawing."""
    return page.locator(".pt3d canvas").nth(number).evaluate(
        "c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;"
        " for (let i = 3; i < d.length; i += 4) if (d[i] > 128 && d[i - 1] < 128) n++; return n; }"
    )


def turn(page, number):
    canvas = page.locator(".pt3d canvas").nth(number)
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    page.mouse.move(box["x"] + 300, box["y"] + 150)
    page.mouse.down()
    page.mouse.move(box["x"] + 200, box["y"] + 190, steps=4)
    page.mouse.up()
    page.wait_for_timeout(300)


def test_run_save_and_open_again(open_page, lab):
    page = open_book(open_page, lab, "one.ipynb", "first")
    run_all(page, 2)
    before = ink(page, 1)
    turn(page, 1)
    assert before > 1000 and ink(page, 1) != before
    page.locator(".pt3d").nth(1).get_by_role("button", name="replay").click()
    page.wait_for_function("[...document.querySelectorAll('.count')].some(e => e.textContent.startsWith('update'))")
    page.wait_for_function(
        "[...document.querySelectorAll('.count')].every(e => !e.textContent.startsWith('update'))", timeout=30000
    )
    page.keyboard.press("ControlOrMeta+s")
    path = lab[0] / "one.ipynb"
    for _ in range(40):
        page.wait_for_timeout(250)
        if "pt3d" in path.read_text(encoding="utf-8"):
            break
    assert "pt3d" in path.read_text(encoding="utf-8")
    assert path.stat().st_size < 2_500_000
    assert not [e for e in page.errors if "pt3d" in e or "WebGL" in e]

    # Open again without running. The same account signed it, so the drawings work.
    again = open_book(open_page, lab, "one.ipynb", "second")
    again.wait_for_function("document.querySelectorAll('.pt3d canvas[style]').length == 2", timeout=30000)
    before = ink(again, 1)
    turn(again, 1)
    assert ink(again, 1) != before

    # A notebook from somebody else is not trusted. Scripts stay off, the picture and the words remain.
    data = json.loads(path.read_text(encoding="utf-8"))
    data["cells"][0]["source"] = "# from elsewhere\n" + "".join(data["cells"][0]["source"])
    for cell in data["cells"]:
        cell["metadata"].pop("trusted", None)
        for output in cell["outputs"]:
            for kind in ("text/html",):
                if kind in output.get("data", {}):
                    html = "".join(output["data"][kind])
                    output["data"][kind] = html.replace("pt3d-", "pt3d-x")
    (lab[0] / "theirs.ipynb").write_text(json.dumps(data), encoding="utf-8")
    theirs = open_book(open_page, lab, "theirs.ipynb", "third")
    image = theirs.locator(".jp-OutputArea-output img").last
    image.scroll_into_view_if_needed()
    assert image.is_visible() and image.bounding_box()["width"] > 400
    assert "stopped after 12 updates" in theirs.locator(".jp-OutputArea-output").last.inner_text()
    assert theirs.locator(".pt3d canvas[style]").count() == 0


def test_many_drawings_on_a_dark_theme(open_page, lab):
    page = open_book(open_page, lab, "many.ipynb", "dark")
    page.get_by_role("menuitem", name="Settings", exact=True).click()
    page.get_by_text("Theme", exact=True).hover()
    page.wait_for_timeout(400)
    page.get_by_text("JupyterLab Dark", exact=True).click()
    page.wait_for_timeout(1500)
    run_all(page, 20)
    count = "[...document.querySelectorAll('.pt3d')].filter(e => e.classList.contains('dark')).length"
    assert page.evaluate(count) == 20
    light = (
        "c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;"
        " for (let i = 3; i < d.length; i += 4) if (d[i] > 128 && d[i - 1] > 128) n++; return n; }"
    )
    assert all(page.locator(".pt3d canvas").nth(i).evaluate(light) > 1000 for i in range(20))
    assert not [e for e in page.errors if "WebGL" in e]
