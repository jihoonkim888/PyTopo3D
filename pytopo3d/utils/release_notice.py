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
    # Retire this one in 0.8.0.
    "stl_cells": (
        "0.7.0",
        "leaves closed cavities of an STL design space empty and counts every cell that the "
        "part touches. A mask can differ from that of an earlier version. See the migration notes.",
    ),
}
_warned = set()


def warn_once(feature):
    if feature in _warned:
        return
    version, change = _CHANGES[feature]
    warnings.warn(f"PyTopo3D {version} {change}", UserWarning, stacklevel=3)
    _warned.add(feature)
