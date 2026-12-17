"""Resolve the non-design material shared by the solve, export and checks."""

from numbers import Integral

import numpy as np


def resolve_solid_mask(
    shape,
    *,
    force_field=None,
    support_mask=None,
    solid_mask=None,
    obstacle_mask=None,
    preserve_loads=True,
    preserve_supports=False,
):
    """Return a new boolean [y, x, z] mask, counting overlapping pads once.

    Explicit forces are defined on cells. The default line load and clamp
    reserve their one-cell-thick footprints inside the available domain.
    Both switches are independent of user-specified solid cells.
    """
    if not isinstance(preserve_loads, bool) or not isinstance(preserve_supports, bool):
        raise ValueError("preserve_loads and preserve_supports must be boolean")
    shape = tuple(shape)
    if len(shape) != 3 or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape
    ):
        raise ValueError("shape must contain three positive grid dimensions")
    for name, mask in (
        ("solid_mask", solid_mask),
        ("support_mask", support_mask),
        ("obstacle_mask", obstacle_mask),
    ):
        if mask is not None and (
            not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != shape
        ):
            raise ValueError(f"{name} must be a boolean array matching the grid")
    result = np.zeros(shape, dtype=bool)
    if preserve_loads:
        if force_field is None:
            result[:, -1, 0] = True
        else:
            forces = np.asarray(force_field)
            if (
                forces.shape != shape + (3,)
                or forces.dtype.kind not in "fiu"
                or not np.isfinite(forces).all()
            ):
                raise ValueError("force_field must be a finite real array of shape [y,x,z,3]")
            result |= np.any(forces != 0, axis=-1)
            if obstacle_mask is not None and np.any(result & obstacle_mask):
                raise ValueError("force_field applies loads to excluded cells")
    if preserve_supports:
        if support_mask is None:
            result[:, 0, :] = True
        else:
            if obstacle_mask is not None and np.any(support_mask & obstacle_mask):
                raise ValueError("Cannot preserve support_mask inside obstacle_mask")
            result |= support_mask
    if obstacle_mask is not None:
        result[obstacle_mask] = False
        if solid_mask is not None and np.any(solid_mask & obstacle_mask):
            raise ValueError("solid_mask overlaps obstacle_mask")
    if solid_mask is not None:
        result |= solid_mask
    return result
