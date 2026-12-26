"""Packaging guards for issue #6.

The published 0.1.0 build shipped a package containing NO modules (and therefore no
`gpu` extra): the packaging files lived in `build-tools/`, so `find_packages()` ran
there and discovered nothing. These tests guard both halves of that regression.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PYPROJECT = ROOT / "pyproject.toml"


def test_build_discovers_the_package():
    """Regression for #6: a build must actually include the pytopo3d package, not ship
    an empty distribution."""
    from setuptools import find_packages

    packages = find_packages(where=str(ROOT), include=["pytopo3d*"])
    assert "pytopo3d" in packages, (
        f"build would ship an empty package (issue #6); discovered {packages}"
    )
    for sub in ("pytopo3d.core", "pytopo3d.utils"):
        assert sub in packages, f"missing subpackage {sub} (issue #6)"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib requires Python 3.11+")
def test_gpu_extra_declared():
    """The [gpu] extra must stay declared so `pip install pytopo3d[gpu]` resolves."""
    import tomllib

    data = tomllib.loads(PYPROJECT.read_text())
    extras = data["project"]["optional-dependencies"]
    assert "gpu" in extras, "the [gpu] extra regressed (issue #6)"
    assert any("cupy" in dep for dep in extras["gpu"]), "gpu extra must require cupy"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib requires Python 3.11+")
def test_cad_extra_is_the_step_kernel_alone():
    """CadQuery adds about 30 packages that reading STEP does not need."""
    import tomllib

    from packaging.requirements import Requirement

    extras = tomllib.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]
    assert [Requirement(dep).name for dep in extras["cad"]] == ["cadquery-ocp"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib requires Python 3.11+")
def test_tools_for_a_checkout_are_not_extras():
    """Every pip user sees the extras, but the package has no notebooks and no scripts."""
    import tomllib

    from packaging.requirements import Requirement

    data = tomllib.loads(PYPROJECT.read_text())
    assert set(data["project"]["optional-dependencies"]) == {"cad", "gpu", "pardiso"}
    groups = data["dependency-groups"]
    names = {group: {Requirement(dep).name for dep in groups[group]} for group in groups}
    assert names == {"notebooks": {"jupyter", "jupyterlab"}, "validation": {"scikit-fem", "tetgen"}}


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib requires Python 3.11+")
def test_notices_ship_with_the_package():
    """The licence of Top3d asks for its notice in every copy."""
    import tomllib

    files = tomllib.loads(PYPROJECT.read_text())["project"]["license-files"]
    assert {"LICENSE", "THIRD_PARTY_NOTICES.txt"} <= set(files)
    assert all((ROOT / name).is_file() for name in files)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib requires Python 3.11+")
@pytest.mark.parametrize(
    "machine, offered",
    [("x86_64", True), ("AMD64", True), ("arm64", False), ("aarch64", False)],
)
def test_pardiso_is_an_extra_that_installs_everywhere(machine, offered):
    """MKL is large and has no ARM wheels. Requiring it broke `pip install` on Apple
    silicon, and the [pardiso] extra must not break it there either."""
    import tomllib

    from packaging.requirements import Requirement

    project = tomllib.loads(PYPROJECT.read_text())["project"]
    required = {Requirement(dep).name for dep in project["dependencies"]}
    assert not required & {"pypardiso", "mkl"}
    (extra,) = [Requirement(dep) for dep in project["optional-dependencies"]["pardiso"]]
    assert extra.name == "pypardiso"
    assert extra.marker.evaluate({"platform_machine": machine}) is offered


@pytest.mark.parametrize(
    "platform, machine, skipped",
    [
        ("linux", "x86_64", set()),
        ("win32", "AMD64", set()),
        ("linux", "aarch64", set()),
        ("darwin", "x86_64", {"cupy-cuda12x"}),
        ("darwin", "arm64", {"cupy-cuda12x"}),
    ],
)
def test_conda_setup_skips_packages_without_a_build(platform, machine, skipped):
    """One package without a build for the machine stops the whole conda setup. CuPy
    has none for macOS."""
    from packaging.requirements import Requirement

    pip_section = (ROOT / "environment.yml").read_text().split("- pip:\n")[1]
    lines = [line.strip() for line in pip_section.splitlines()]
    deps = [Requirement(line[2:]) for line in lines if line.startswith("- ")]
    env = {"sys_platform": platform, "platform_machine": machine}
    wanted = {dep.name for dep in deps if dep.marker is None or dep.marker.evaluate(env)}
    assert {"cupy-cuda12x"} - wanted == skipped
    assert "pypardiso" not in wanted
