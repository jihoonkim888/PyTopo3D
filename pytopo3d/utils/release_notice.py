"""Transition notices for changed behaviour. Each stays for one release."""

import warnings

_CHANGES = {
    # Retire this notice in the next release.
    "automatic_device": (
        "0.8.0",
        'selects CPU or CUDA automatically for optimization. To keep the earlier CPU settings, '
        'pass use_gpu=False. On the command line use --acceleration cpu. '
        'See docs/verification/migration.md for replay settings.',
    ),
}
_warned = set()


def warn_once(feature):
    if feature in _warned:
        return
    _warned.add(feature)  # first, so that a program that turns warnings into errors can go on
    version, change = _CHANGES[feature]
    warnings.warn(f"PyTopo3D {version} {change}", UserWarning, stacklevel=3)
