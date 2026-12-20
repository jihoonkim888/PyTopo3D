"""Transition notices for 0.6.0. Retire in the following release."""

import warnings

_warned = set()


def warn_060_once(feature):
    if feature in _warned:
        return
    changes = {
        "stopping": (
            "requires three consecutive small updates by default. "
            "Use convergence_steps=1 or --convergence-steps 1 for the previous stopping rule."
        ),
        "export": (
            "exports standard STL without smoothing by default. "
            "Use smooth_mesh=True or --smooth-stl for the previous surface treatment."
        ),
    }
    warnings.warn(f"PyTopo3D 0.6.0 {changes[feature]}", UserWarning, stacklevel=3)
    _warned.add(feature)
