"""Small analytic controls and frozen input arrays from the output studies."""

import json
from pathlib import Path

import numpy as np

from .geometry import Box, Grid
from .problem import Problem
from .research import OptimizationSettings

_DATA = Path(__file__).with_name("data")
_ALIASES = {"arch": "bow", "clearance": "channel"}


def _cases():
    return json.loads((_DATA / "cases.json").read_text(encoding="utf-8"))


def benchmarks():
    """List case names without constructing grids or invoking a solver."""
    return ("cantilever", "mbb", *(case["title"].lower() for case in _cases().values()))


def benchmark(name):
    """Return a fresh (problem, settings). Optimization selects a device automatically."""
    name = _ALIASES.get(name, name)
    if name == "cantilever":
        p = Problem.from_cells(Box(12, 4, 6), volume_fraction=0.4)
        return p, OptimizationSettings(rmin=1.5)
    if name == "mbb":
        # Half-span and half-thickness model. Same nodal forces as the mirrored control.
        p = Problem(Box(9, 2, 4), volume_fraction=0.45)
        p.fix(p.domain.faces("ymin"), axes="y")
        p.fix(p.domain.faces("xmin"), axes="x")
        p.fixed_dofs[:, -1, 0, 2] = True
        p.nodal_forces[:, 0, -1, 2] = -0.5 / 3.0
        return p, OptimizationSettings(rmin=1.5)
    cases = _cases()
    if name not in cases:
        raise ValueError(f"Unknown benchmark {name!r}. Choose from {benchmarks()}")
    case = cases[name]
    nx, ny, nz = case["grid"]
    with np.load(_DATA / (name + ".npz"), allow_pickle=False) as data:
        masks = dict(data)
    inside = ~masks.pop("obstacle_mask", np.zeros((ny, nx, nz), bool))
    # The archived gallery and pedestal were solved on unit H8 cells.
    p = Problem.from_cells(
        Box(nx, ny, nz) if inside.all() else Grid(inside),
        volume_fraction=case["vf"],
        preserve_supports=name in ("spire", "portal", "pedestal"),
        **masks,
    )
    p.validate()
    return p, OptimizationSettings(rmin=case["rmin"], projection=True)
