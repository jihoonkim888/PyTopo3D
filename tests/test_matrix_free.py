"""The optional backend must never turn a CPU run into a CUDA allocation."""

import pytest

import pytopo3d as topo
from pytopo3d.core import optimizer


def test_explicit_device_required(monkeypatch):
    problem, _ = topo.benchmark("mbb")
    with pytest.raises(ValueError, match="use_gpu"):
        topo.optimize(problem, topo.OptimizationSettings(matrix_free=True))
    monkeypatch.setattr(optimizer, "HAS_CUPY", False)
    with pytest.raises(RuntimeError, match="CuPy"):
        topo.optimize(
            problem, topo.OptimizationSettings(use_gpu=True, matrix_free=True)
        )
    with pytest.raises(ValueError, match="boolean"):
        topo.optimize(problem, topo.OptimizationSettings(matrix_free="false"))


def test_gpu_batch_partition():
    import runpy
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "examples" / "15_gpu_batch.py"
    partition = runpy.run_path(str(script))["partition"]
    assert partition(["a", "b", "c"], [2, 0]) == [(2, ["a", "c"]), (0, ["b"])]
    for names, devices in (
        (["a", "b"], [0, 0]),
        (["a", "a"], [0]),
        (["a"], [-1]),
        (["a"], [0, 1]),
    ):
        with pytest.raises(ValueError):
            partition(names, devices)


def test_cli_device_selection():
    from pytopo3d.cli.parser import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--matrix-free"])
    args = parse_args(["--matrix-free", "--gpu"])
    assert args.matrix_free and args.gpu
