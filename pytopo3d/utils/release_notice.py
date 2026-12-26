"""Transition notices for changed behaviour. Each stays for one release."""

import warnings

_CHANGES = {
    # Retire this one in 0.8.0.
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
