"""Every module must import on CPU. Default CPU runs must leave optional solvers alone."""

import importlib
import pkgutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest

import pytopo3d


def _all_submodules():
    return sorted(
        info.name
        for info in pkgutil.walk_packages(pytopo3d.__path__, prefix="pytopo3d.")
    )


@pytest.mark.parametrize("module_name", _all_submodules())
def test_module_imports_on_cpu(module_name):
    importlib.import_module(module_name)


def test_import_leaves_slow_libraries_alone():
    """Each takes up to a second to load, and more in a hosted notebook. See pytopo3d.utils.later."""
    slow = ["matplotlib.pyplot", "trimesh", "networkx", "scipy.signal", "scipy.stats", "pandas"]
    code = f"import sys, pytopo3d; print([name for name in {slow} if name in sys.modules])"
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


def test_slow_libraries_are_there_when_they_are_used():
    import trimesh

    from pytopo3d import finish
    from pytopo3d.utils import export, import_design_space, stl_sampling

    for module in (export, finish, import_design_space, stl_sampling):
        assert module.trimesh.Trimesh is trimesh.Trimesh
    assert trimesh.Trimesh in typing.get_args(typing.get_type_hints(pytopo3d.voxel_to_stl)["return"])
    with pytest.raises(AttributeError):
        export.trimesh.no_such_name


def test_cpu_does_not_import_optional_solvers():
    import subprocess
    import sys

    program = """
import sys
touched = []
class Broken:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('cupy', 'pypardiso'):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, self)
    def create_module(self, spec):
        touched.append(spec.name)
        raise OSError('missing shared library')
    def exec_module(self, module):
        raise AssertionError()
sys.meta_path.insert(0, Broken())
import pytopo3d as topo
p, settings = topo.benchmark('cantilever')
topo.optimize(p, topo.OptimizationSettings(maxloop=1))
assert topo.show_config()['cuda'] == 'not probed'
assert not touched, touched
from pytopo3d.utils.solver import get_solver
assert 'SciPy' in get_solver()[1]
assert touched == ['pypardiso']
for options in (dict(use_gpu=True), dict(acceleration='cuda')):
    try:
        topo.optimize(p, topo.OptimizationSettings(**options))
    except RuntimeError as error:
        assert 'CuPy' in str(error)
    else:
        raise AssertionError('GPU must never fall back silently')
assert 'failed' in topo.show_config(probe_gpu=True)['cuda']
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=90)
