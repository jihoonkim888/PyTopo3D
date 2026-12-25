"""
Functions for importing STL files and converting them to voxel representations
for topology optimization.

This module enables the use of STL geometry to define the design space.
"""

from __future__ import annotations

import os

import numpy as np

from .later import Later
from .stl_sampling import occupied

trimesh = Later("trimesh")
POINTS = 4  # per voxel and axis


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

    A cell belongs to the body if one of 4 x 4 x 4 points spread over it lies inside.
    Closed cavities stay empty, and bodies may overlap. Anything thinner than a
    quarter of the pitch can fall between the points.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh to voxelize. Its surface must be closed.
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

    # Voxel centers lie at whole multiples of the pitch.
    low = np.round(mesh.bounds[0] / pitch).astype(int)
    shape = np.round(mesh.bounds[1] / pitch).astype(int) - low + 1
    triangles = mesh.triangles / pitch - (low - 0.5)
    inside = np.zeros(shape, dtype=bool)
    places = (np.arange(POINTS) + 0.5) / POINTS - 0.5
    for x in places:
        for y in places:
            columns = (triangles - [x, y, 0]) * [1, 1, POINTS]
            try:
                hit = occupied(columns, (*shape[:2], shape[2] * POINTS))
            except ValueError as exc:
                raise ValueError(
                    "The STL surface is open, or some of its faces point the wrong way. "
                    "Repair it in a CAD or mesh program"
                ) from exc
            inside |= hit.swapaxes(0, 1).reshape(*shape, POINTS).any(axis=-1)
    if not inside.any():
        raise ValueError("The STL is thinner than a quarter of the pitch. Use a smaller pitch")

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
