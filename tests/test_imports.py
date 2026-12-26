"""Import smoke tests.

Every module must import on a CPU-only machine (no CuPy installed). GPU-only
names such as `cp` / `cusp` are defined only inside a `try: import cupy` block, so
any code that references them outside a `HAS_CUPY` guard fails to import (or, worse,
crashes at call time -- see issue #7). Importing every module is the cheapest guard
against that whole class of regression.
"""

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
