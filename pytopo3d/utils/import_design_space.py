"""
Functions for importing STL files and converting them to voxel representations
for topology optimization.

This module enables the use of STL geometry to define the design space.
"""

from __future__ import annotations

import os

import numpy as np

from .later import Later
from .release_notice import warn_once
from .stl_sampling import windings

trimesh = Later("trimesh")
STEPS = 4  # between the points of a voxel along each axis
EDGE = 1e-3  # of a voxel. The outer points lie this far inside it, so a body that only touches it is out


def import_stl(stl_file: str) -> trimesh.Trimesh:
    """
    Import an STL file and return a trimesh object.

    Parameters
    ----------
    stl_file : str
        Path to the STL file.

    Returns
    -------
    trimesh.Trimesh
        Loaded mesh from the STL file.
    """
    if not os.path.exists(stl_file):
        raise FileNotFoundError(f"STL file not found: {stl_file}")

    try:
        mesh = trimesh.load(stl_file)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not np.isfinite(mesh.vertices).all():
            raise ValueError("STL must contain a nonempty mesh with finite vertices")
        return mesh
    except Exception as e:
        raise ImportError(f"Failed to load STL file: {e}")


def voxelize_mesh(mesh: trimesh.Trimesh, pitch: float = 1.0) -> np.ndarray:
    """
    Convert a mesh to a voxel representation.
    Resolution is determined entirely by the mesh and the pitch value.

    A cell belongs to the body if one of 5 x 5 x 5 points in it lies inside. They reach
    almost from border to border. A cell that the body only touches does not count. Closed
    cavities stay empty, and bodies may overlap. Openings narrower than a cell do no harm.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh to voxelize.
    pitch : float
        The distance between voxel centers (smaller values create finer detail).

    Returns
    -------
    np.ndarray
        Boolean array [x, y, z] where True values represent the interior of the mesh.
    """
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch must be finite and positive")
    # Get and print the mesh extents
    mesh_extents = mesh.extents  # [x_extent, y_extent, z_extent]
    print(f"Mesh extents: {mesh_extents}")
    print(f"Mesh bounds: {mesh.bounds}")

    # Voxel centers lie at whole multiples of the pitch. Measure from the corner of the grid.
    low = np.round(mesh.bounds[0] / pitch).astype(int)
    nx, ny, nz = np.round(mesh.bounds[1] / pitch).astype(int) - low + 1
    triangles = mesh.triangles / pitch - (low - 0.5)
    inside = np.zeros((nx, ny, nz), dtype=bool)
    readable = np.zeros((nx, ny), dtype=bool)
    places = np.arange(STEPS + 1) / STEPS
    places[[0, -1]] += EDGE, -EDGE
    for x in places:
        for y in places:
            for side in (-1, 1):
                # Points along z at every step, all moved down or all moved up by a hair.
                lines = (triangles - [x - 0.5, y - 0.5, side * EDGE]) * [1, 1, STEPS] + [0, 0, 0.5]
                winding = windings(lines, (nx, ny, STEPS * nz + 1), 1e-8)
                closed = winding[:, :, -1] == 0
                hit = (winding[:, :, :-1] != 0) & closed[:, :, None]
                hit = hit[:, :, 1:] if side < 0 else hit[:, :, :-1]
                inside |= hit.reshape(nx, ny, nz, STEPS).any(axis=-1)
                readable |= closed
    if not readable.all():
        raise ValueError(
            "The STL surface is open, or some of its faces point the wrong way. "
            "Repair it in a CAD or mesh program"
        )
    if not inside.any():
        raise ValueError("The STL is thinner than a quarter of the pitch. Use a smaller pitch")
    # The outermost layer is empty if the body only touches it or reaches it with a sharp tip.
    for axis in range(3):
        used = np.flatnonzero(inside.any(axis=tuple({0, 1, 2} - {axis})))
        inside = inside.take(np.arange(used[0], used[-1] + 1), axis=axis)

    print(f"Voxel grid shape: {inside.shape}")
    print(f"Voxel grid resolution determined by mesh and pitch: {inside.shape}")

    return inside


def stl_to_design_space(
    stl_file: str, pitch: float = 1.0, invert: bool = False
) -> np.ndarray:
    """
    Convert an STL file to a design space mask.
    The resolution is determined entirely by the mesh geometry and pitch value.

    Parameters
    ----------
    stl_file : str
        Path to the STL file.
    pitch : float
        The distance between voxel centers (smaller values create finer detail).
    invert : bool, optional
        If True, invert the mask (i.e., True becomes False and vice versa).
        This is useful when the STL represents a void space rather than the design space.

    Returns
    -------
    np.ndarray
        Boolean array where True values represent the design space.
    """
    warn_once("stl_cells")
    # Import the STL file
    mesh = import_stl(stl_file)

    # Voxelize the mesh with specified pitch
    voxels = voxelize_mesh(mesh, pitch)

    # trimesh returns the voxel grid in CAD axis order (x, y, z), but the solver
    # and every mask in PyTopo3D use (nely, nelx, nelz) == (y, x, z). Swap the
    # first two axes so an STL's x maps to the domain's x (not its y). Without
    # this the design space, default supports/loads, and obstacles all land on
    # the wrong faces for any non-cube part.
    voxels = voxels.swapaxes(0, 1)

    # Invert if requested
    if invert:
        voxels = ~voxels

    return voxels
