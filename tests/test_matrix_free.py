"""The optional backend must never turn a CPU run into a CUDA allocation."""

import pytest

import pytopo3d as topo
from pytopo3d.core import optimizer


def test_explicit_device_required(monkeypatch):
    problem, _ = topo.benchmark("mbb")
    result = topo.optimize(problem, topo.OptimizationSettings(matrix_free=True, maxloop=1))
    assert "CPU" in result.info["solver"]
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

    args = parse_args(["--matrix-free"])
    assert args.matrix_free and not args.gpu
    args = parse_args(["--matrix-free", "--gpu"])
    assert args.matrix_free and args.gpu


def test_gpu_defaults_and_archived_settings(tmp_path):
    import json
    from dataclasses import replace

    cpu = topo.benchmark("mbb")[1]
    gpu = replace(cpu, use_gpu=True)
    assert cpu.matrix_free is None and gpu.matrix_free is None
    # A saved record names the solver that None selects on either device.
    assert cpu.to_dict()["matrix_free"] is True
    assert gpu.to_dict()["matrix_free"] is True
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cpu.to_dict()))
    assert topo.OptimizationSettings.load(path) == replace(cpu, matrix_free=True)
    # False names the direct solver on the CPU. A replay must not drop that choice.
    direct = replace(cpu, matrix_free=False)
    path.write_text(json.dumps(direct.to_dict()))
    assert topo.OptimizationSettings.load(path) == direct
    path.write_text(json.dumps(gpu.to_dict()))
    pinned = topo.OptimizationSettings.load(path)
    assert pinned.matrix_free is True
    assert replace(pinned, use_gpu=None, matrix_free=None) == cpu
    assert replace(pinned, use_gpu=False, matrix_free=None) == replace(cpu, use_gpu=False)
    # 0.6.1 wrote null for its CPU default, which was a direct solver.
    path.write_text('{"use_gpu": false, "matrix_free": null}')
    assert topo.OptimizationSettings.load(path).matrix_free is False
    path.write_text('{"use_gpu": true}')
    legacy = topo.OptimizationSettings.load(path)
    assert legacy.matrix_free is False and legacy.convergence_steps == 1
    for use_mf in (True, False):
        config = replace(gpu, matrix_free=use_mf)
        path.write_text(json.dumps(config.to_dict()))
        assert topo.OptimizationSettings.load(path) == config


@pytest.mark.parametrize("option", [{}, {"matrix_free": True}, {"matrix_free": False}])
def test_requested_gpu_cannot_silently_run_on_cpu(monkeypatch, option):
    problem, _ = topo.benchmark("mbb")
    monkeypatch.setattr(optimizer, "HAS_CUPY", False)
    with pytest.raises(RuntimeError, match="CuPy"):
        topo.optimize(problem, topo.OptimizationSettings(use_gpu=True, **option))
    with pytest.raises(RuntimeError, match="CuPy"):
        topo.evaluate(problem, problem.domain.inside, use_gpu=True, **option)


def test_cli_gpu_default_and_explicit_assembled():
    from pytopo3d.cli.parser import parse_args

    assert parse_args([]).matrix_free is True
    assert parse_args(["--assembled"]).matrix_free is False
    assert parse_args(["--gpu"]).matrix_free
    assert parse_args(["--gpu", "--assembled"]).matrix_free is False
    with pytest.raises(SystemExit):
        parse_args(["--gpu", "--assembled", "--matrix-free"])


def test_no_cuda_rejected_even_when_geometry_skips_solve(monkeypatch, tmp_path):
    monkeypatch.setattr(optimizer, "HAS_CUPY", False)
    problem, _ = topo.benchmark("cantilever")
    problem.excluded[1, 5, 2] = True
    invalid = problem.domain.inside.astype(float)
    assert topo.evaluate(problem, invalid)["physical"]["status"] == "invalid_design"
    with pytest.raises(RuntimeError, match="CuPy"):
        topo.compare(problem, {}, use_gpu=True)
    for design in (invalid, tmp_path / "missing.stl"):
        with pytest.raises(RuntimeError, match="CuPy"):
            topo.evaluate(problem, design, use_gpu=True)


def test_device_visibility_and_dispatch(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    class DriverError(Exception):
        pass

    def broken_driver():
        raise DriverError

    runtime = SimpleNamespace(CUDARuntimeError=DriverError, getDeviceCount=broken_driver)
    cuda = SimpleNamespace(runtime=runtime)
    monkeypatch.setattr(optimizer, "cp", SimpleNamespace(cuda=cuda), raising=False)
    monkeypatch.setattr(optimizer, "HAS_CUPY", True)
    with pytest.raises(RuntimeError, match="initialize CUDA"):
        optimizer._resolve_backend(True, None)
    runtime.getDeviceCount = lambda: 0
    for flag in (None, True, False):
        with pytest.raises(RuntimeError, match="visible CUDA device"):
            optimizer._resolve_backend(True, flag)
    runtime.getDeviceCount = lambda: 1
    assert optimizer._resolve_backend(True, None)
    assert optimizer._resolve_backend(True, True)
    assert not optimizer._resolve_backend(True, False)
    assert not optimizer._resolve_backend(np.bool_(True), np.bool_(False))
    assert optimizer._resolve_backend(False, None) is True
    assert optimizer._resolve_backend(np.bool_(False), np.bool_(True)) is True
    config = topo.OptimizationSettings(use_gpu=np.bool_(True), matrix_free=np.bool_(False))
    assert config.to_dict()["use_gpu"] is True
    assert config.to_dict()["matrix_free"] is False
    with pytest.raises(ValueError, match="use_gpu"):
        optimizer._resolve_backend(1, None)


def test_packaged_benchmarks_inherit_gpu_default():
    for case in topo.benchmarks():
        assert topo.benchmark(case)[1].matrix_free is None


def test_unavailable_gpu_cli_creates_no_experiment(monkeypatch, tmp_path, capsys):
    import sys

    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(optimizer, "HAS_CUPY", False)
    monkeypatch.setattr(sys, "argv", ["main.py", "--gpu"])
    assert main.main() == 1
    error = capsys.readouterr().err
    assert "requires CuPy" in error and 'pip install "pytopo3d[gpu]"' in error
    assert "To solve on the CPU, set use_gpu=False or pass --acceleration cpu" in error
    assert not list(tmp_path.iterdir())
