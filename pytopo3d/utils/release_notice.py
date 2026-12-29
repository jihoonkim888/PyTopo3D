"""Transition notices for changed behaviour. Each stays for one release."""

import warnings

_CHANGES = {
    # Retire this notice in the next release.
    "separate_limits": (
        "0.9.0",
        "checks limits separately on the supplied density, thresholded cells, sampled STL "
        "and enclosed volume. A limit failed outside the passing cell check. "
        "Inspect report.failed_limits and see docs/verification/migration.md.",
    ),
}
_warned = set()


def warn_once(feature):
    if feature in _warned:
        return
    _warned.add(feature)  # first, so that a program that turns warnings into errors can go on
    version, change = _CHANGES[feature]
    warnings.warn(f"PyTopo3D {version} {change}", UserWarning, stacklevel=4)
