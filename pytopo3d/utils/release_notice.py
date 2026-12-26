"""Transition notices for changed behaviour. Each stays for one release."""

import warnings

_CHANGES = {
    # Retire these two in 0.7.0.
    "stopping": (
        "0.6.0",
        "requires three consecutive small updates by default. "
        "Use convergence_steps=1 or --convergence-steps 1 for the previous stopping rule.",
    ),
    "export": (
        "0.6.0",
        "exports standard STL without smoothing by default. "
        "Use smooth_mesh=True or --smooth-stl for the previous surface treatment.",
    ),
    # Retire these two in 0.8.0.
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
