"""Transition notice for 0.5.0. Retire in the following release."""

import warnings

_warned = False


def warn_050_once():
    global _warned
    if not _warned:
        warnings.warn(
            "PyTopo3D 0.5.0 reserves loaded cells within the volume budget by default. "
            "Designs may change. Use preserve_loads=False or --no-preserve-loads "
            "for the previous design space. See "
            "https://github.com/jihoonkim888/PyTopo3D/blob/v0.5.0/docs/verification/migration.md",
            UserWarning,
            stacklevel=3,
        )
        _warned = True
