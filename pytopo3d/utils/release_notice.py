"""Transition notices for changed behaviour. Each stays for one release."""

import warnings

_CHANGES = {
    # Retire these three in 0.8.0.
    "cpu_solver": (
        "0.7.0",
        "solves on the CPU with a new, usually faster method by default. Nothing needs to change. "
        "The earlier direct solver is only needed to repeat an old run: matrix_free=False or --assembled.",
    ),
    "cad_loads": (
        "0.7.0",
        "spreads a load on a slanted or round CAD face, or on one between two planes of the grid, over "
        "all eight nodes of a cell. The design can differ from that of an earlier version. See "
        "docs/verification/migration.md.",
    ),
    "stl_cells": (
        "0.7.0",
        "counts every cell that an STL design space reaches into and leaves closed cavities empty. "
        "A mask can differ from that of an earlier version. See the migration notes.",
    ),
}
_warned = set()


def warn_once(feature):
    if feature in _warned:
        return
    _warned.add(feature)  # first, so that a program that turns warnings into errors can go on
    version, change = _CHANGES[feature]
    warnings.warn(f"PyTopo3D {version} {change}", UserWarning, stacklevel=3)
