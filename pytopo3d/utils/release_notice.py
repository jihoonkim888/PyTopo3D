"""Transition notice for 0.4.0. Retire in the following release."""
import warnings

_warned = False


def warn_040_once():
    global _warned
    if not _warned:
        warnings.warn(
            "PyTopo3D 0.4.0 changes the OC update, masked and GPU gradients, "
            "obstacle placement, history and STL coordinates. TPMS now returns a mesh "
            "by default. Recheck earlier "
            "designs before comparing results. See "
            "https://github.com/jihoonkim888/PyTopo3D/blob/v0.4.0/docs/verification/migration.md",
            UserWarning,
            stacklevel=3,
        )
        _warned = True
