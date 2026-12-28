"""Validate the public small examples against the source tree in CPU CI."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.mark.parametrize(
    "name",
    [
        "01_cantilever",
        "02_custom_loads",
        "03_custom_supports",
        "04_obstacles",
        "07_export_stl",
    ],
)
def test_cpu_example(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runpy.run_path(str(EXAMPLES / f"{name}.py"))
    rho, info = result["rho"], result["info"]
    assert rho.shape == (4, 12, 6)
    assert np.isfinite(rho).all()
    assert info["stop_reason"] == "converged" and info["compliance"] > 0
    assert abs(info["volume_fraction"] - 0.4) <= 0.005
    if name == "07_export_stl":
        assert trimesh.load(str(tmp_path / "cantilever.stl")).is_volume


def test_stl_example():
    example = runpy.run_path(str(EXAMPLES / "05_optimize_stl.py"))
    mesh = example["solve"](EXAMPLES / "beam.stl", 1.0)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [17, 5, 9]], atol=1e-5)


def test_bracket_input(tmp_path):
    from pytopo3d.utils.import_design_space import stl_to_design_space

    example = runpy.run_path(str(EXAMPLES / "08_bracket.py"))
    stock = tmp_path / "stock.stl"
    example["blank"]().export(str(stock))
    inside = stl_to_design_space(str(stock), pitch=1)
    fixed, force = example["boundary_conditions"](inside)
    assert fixed.any() and not fixed[~inside].any()
    assert not force[fixed | ~inside].any()
    np.testing.assert_allclose(force.sum(axis=(0, 1, 2)), [0, 0, -1])


def test_initial_guess_example(capsys):
    example = runpy.run_path(str(EXAMPLES / "16_initial_guess.py"))
    with pytest.warns(UserWarning, match="volume budget allows"):
        refined, refinement, budget = example["run"]()
    assert refined.info["iterations"] <= 10
    # The other design and state zero are broken in two. Refinement reconnects them.
    connected = {name: report["binary"]["load_path"] for name, report in refinement.items()}
    assert connected == {
        "other design": False, "first state": False, "refined": True, "full run": True
    }
    work = {name: report["physical"]["compliance"] for name, report in refinement.items()}
    assert work["other design"] != work["first state"]
    assert work["refined"] < 1.1 * work["full run"]
    assert all(report["binary"]["load_path"] for report in budget.values())
    printed = capsys.readouterr().out
    assert all(name in printed for name in (*refinement, *budget))


def test_load_cases_example(capsys):
    example = runpy.run_path(str(EXAMPLES / "17_load_cases.py"))
    designs, deflections = example["run"]()
    assert all(d.info["stop_reason"] in ("converged", "settled") for d in designs.values())
    worst = {name: max(cases.values()) for name, cases in deflections.items()}
    assert worst["own cases"] < 0.8 * worst["one case"]
    assert "one case" in capsys.readouterr().out


def test_printable_part_example(tmp_path, capsys):
    pytest.importorskip("manifold3d")
    example = runpy.run_path(str(EXAMPLES / "18_printable_part.py"))
    results, supports = example["run"](tmp_path)
    assert supports["plain"] > 1 and supports["upright"] == 0
    np.testing.assert_allclose(results["upright"].density, results["upright"].density[::-1], atol=1e-9)
    assert "safety factor" in capsys.readouterr().out


def test_own_limit_example():
    example = runpy.run_path(str(EXAMPLES / "19_own_limit.py"))
    free, held = example["run"]()
    assert held.info["limits"][1]["name"] == "tilt" and held.info["limits"][1]["met"]
    assert free.info["compliance"] < held.info["compliance"] < 1.3 * free.info["compliance"]


def test_array_api_documents_the_current_defaults():
    import ast
    import inspect

    import pytopo3d as topo

    page = (ROOT / "docs/python-api.md").read_text(encoding="utf-8")
    example = page.split("```python\n", 1)[1].split("```", 1)[0]
    signature = example.strip().removeprefix("topo.")
    args = ast.parse(f"def {signature}: pass").body[0].args
    names = [p.arg for p in args.args + args.kwonlyargs]
    defaults = [ast.literal_eval(value) for value in args.defaults + args.kw_defaults]
    params = inspect.signature(topo.top3d).parameters
    assert names == list(params)
    assert [p.arg for p in args.kwonlyargs] == [p.name for p in params.values() if p.kind == p.KEYWORD_ONLY]
    assert defaults == [p.default for p in params.values() if p.default is not p.empty]


def test_notebook_sources():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) >= 6
    for path in notebooks:
        book = json.loads(path.read_text(encoding="utf-8"))
        assert book["nbformat"] == 4
        for cell in book["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            if not code.startswith("%pip install "):
                compile(code, str(path), "exec")
            assert not cell["outputs"]
            assert "plotly" not in code  # no longer installed with the package


@pytest.mark.parametrize("name", ["canopy", "vault", "bridge"])
def test_load_path_conditions(name):
    example = runpy.run_path(str(EXAMPLES / "09_load_paths.py"))
    nx, ny, nz, _, _ = example["CASES"][name]
    fixed, force = example["patches"](name)
    assert fixed.shape == (ny, nx, nz)
    assert fixed[:, :, 0].any() and not fixed[:, :, 1:].any()
    assert not force[:, :, :-1].any()
    np.testing.assert_allclose(force.sum(axis=(0, 1, 2)), [0, 0, -1])


def test_channel_geometry():
    example = runpy.run_path(str(EXAMPLES / "10_channel.py"))
    mask = example["channel"]()
    assert mask.shape == (14, 32, 18) and mask.dtype == bool
    assert mask[6, :, 8].all() and not mask[:, :, 0].any()
    assert np.array_equal(mask, mask[::-1, :, ::-1])
    assert (mask == mask[:, :1, :]).all()
