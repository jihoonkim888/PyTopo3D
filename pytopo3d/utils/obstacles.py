"""
Utilities for creating obstacle masks for topology optimization.

This module provides functions to create various obstacle shapes and to parse
obstacle configuration files.
"""

import json
import numpy as np
from pytopo3d.utils.release_notice import warn_040_once
from typing import Dict, Tuple


def _offsets(shape, center):
    """Cell-centre offsets and side lengths in physical (x,y,z) order."""
    ny, nx, nz = shape
    lengths = np.array([nx, ny, nz])
    y, x, z = np.ogrid[:ny, :nx, :nz]
    offsets = tuple(grid + 0.5 - c * n for grid, c, n in zip((x, y, z), center, lengths))
    return offsets, lengths


def create_cube_obstacle(shape, center, size) -> np.ndarray:
    """Box with fractional centre and fractional side lengths in x,y,z order."""
    offsets, lengths = _offsets(shape, center)
    half = lengths * np.asarray(size) / 2
    mask = np.ones(shape, dtype=bool)
    for offset, extent in zip(offsets, half):
        mask &= np.abs(offset) <= extent
    return mask


def create_sphere_obstacle(shape, center, radius) -> np.ndarray:
    """Radius is measured relative to the shortest domain dimension."""
    offsets, lengths = _offsets(shape, center)
    return sum(d**2 for d in offsets) <= (radius * lengths.min()) ** 2


def create_cylinder_obstacle(shape, center, radius, height, axis=2) -> np.ndarray:
    """Radius uses the shorter transverse length. Height uses the axial length."""
    if type(axis) is not int or axis not in (0, 1, 2):
        raise ValueError("Cylinder axis must be an integer 0, 1 or 2")
    offsets, lengths = _offsets(shape, center)
    r = radius * np.delete(lengths, axis).min()
    radial_sq = sum(d**2 for i, d in enumerate(offsets) if i != axis)
    return (radial_sq <= r**2) & (np.abs(offsets[axis]) <= height * lengths[axis] / 2)


def create_obstacle_from_config(shape: Tuple[int, int, int], config: Dict) -> np.ndarray:
    """
    Create an obstacle mask from a configuration dictionary.

    Parameters
    ----------
    shape : tuple of int
        Shape of the design domain (nely, nelx, nelz).
    config : dict
        Configuration dictionary describing the obstacle.
        Must contain 'type' and other required parameters for that type.

    Returns
    -------
    np.ndarray
        Boolean mask with True values where the obstacle is located.
    """
    if not isinstance(config, dict) or not isinstance(config.get("type"), str):
        raise ValueError("Each obstacle needs a type")
    obstacle_type = config["type"].lower()
    center = np.asarray(config.get("center", [0.5] * 3), dtype=float)
    if center.shape != (3,) or not ((center >= 0) & (center <= 1)).all():
        raise ValueError("Obstacle center requires three fractions in [0, 1]")
    for key in ("size", "height", "radius"):
        if key in config:
            values = np.asarray(config[key], dtype=float)
            if values.shape != () and (key != "size" or values.shape != (3,)):
                raise ValueError(f"Invalid obstacle {key} dimensions")
            if not (np.isfinite(values) & (values > 0)).all():
                raise ValueError(f"Obstacle {key} must be positive and finite")
    if obstacle_type == "cube":
        return create_cube_obstacle(shape, center, config.get("size", 0.2))
    radius = config.get("radius", 0.2)
    if obstacle_type == "sphere":
        return create_sphere_obstacle(shape, center, radius)
    if obstacle_type == "cylinder":
        return create_cylinder_obstacle(
            shape, center, radius, config.get("height", 0.5), config.get("axis", 2)
        )
    raise ValueError(f"Unknown obstacle type: {obstacle_type}")


def parse_obstacle_config_file(config_file: str, shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Parse a JSON configuration file and create an obstacle mask.

    Parameters
    ----------
    config_file : str
        Path to the JSON configuration file.
    shape : tuple of int
        Shape of the design domain (nely, nelx, nelz).

    Returns
    -------
    np.ndarray
        Combined boolean mask with True values where any obstacle is located.
    """
    warn_040_once()
    with open(config_file, "r") as f:
        config = json.load(f)

    # Create a mask with all False (no obstacles)
    combined_mask = np.zeros(shape, dtype=bool)

    # Process each obstacle in the config
    if not isinstance(config, dict) or not isinstance(config.get("obstacles"), list):
        raise ValueError("Expected a JSON object with an obstacles list")
    obstacles = config["obstacles"]
    for obstacle_config in obstacles:
        mask = create_obstacle_from_config(shape, obstacle_config)
        if not mask.any():
            raise ValueError("Obstacle covers no cells at this grid resolution")
        # Combine with OR operation
        combined_mask = np.logical_or(combined_mask, mask)

    return combined_mask
