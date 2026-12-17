"""Control problems small enough to repeat in CPU CI."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

from pytopo3d.core.optimizer import _iterate
from pytopo3d.core.physical import stages
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.stl_sampling import sample_stl
from tests.test_release_cases import beam


@pytest.mark.parametrize("mode", list("ABCD"))
def test_mbb_outputs(mode, tmp_path):
    # The MBB roller constraints are only available on the verification fixture.
    ev = beam(True)[0]
    schedule = stages(3.0, mode != "A", 16.0, mode != "B", mode == "D", 50)
    rho, h = _iterate(
        ev, "CPU", schedule, 0.45, ev.obstacle_mask.size, None, 0.01, 2000, False, 10, True
    )
    full = beam(False)[0]
    mirrored = np.concatenate([rho[:, ::-1, :], rho], axis=1)
    work = full.evaluate(mirrored, 3.0)[0]
    assert work == pytest.approx(2 * h["compliance"], rel=1e-8)
    assert h["volume_fraction"] <= 0.45 + 1e-12 and h["final_stage"]
    path = tmp_path / "mbb.stl"
    voxel_to_stl(mirrored, str(path), smooth_mesh=False)
    cells, meta = sample_stl(path, mirrored.shape)
    np.testing.assert_array_equal(cells, mirrored >= 0.5)
    assert not meta["ambiguous_centres"]
    c_bin = full.evaluate(cells.astype(float), 3.0)[0]
    assert h["stop_reason"] == "converged"
    if mode != "A":
        assert np.mean((rho > 0.1) & (rho < 0.9)) < 0.05
        assert abs(cells.mean() / 0.45 - 1) <= 0.02
        assert c_bin <= 1.1 * work
        assert label(cells)[1] == 1
    print(
        "MBB",
        mode,
        h["stop_reason"],
        h["iterations"],
        work,
        c_bin,
        cells.mean(),
        np.mean((rho > 0.1) & (rho < 0.9)),
    )


def test_example(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples/11_output_quality.py"
    result = runpy.run_path(str(script))["run"](tmp_path / "case")
    assert result["optimization"]["stop_reason"] == "converged"
    assert result["quality"]["binary"]["load_path"]
    assert result["quality"]["stl"]["changed_cells"] == 0
    assert result["quality"]["stl"]["missing_solid_cells"] == 0
