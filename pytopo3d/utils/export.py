from __future__ import annotations

import logging
import time
from numbers import Integral, Real
from typing import Optional, Union

import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage import measure

from .later import Later

plt = Later("matplotlib.pyplot")
trimesh = Later("trimesh")


def cell_surface(rho):
    """Triangulate only exposed faces of binary cells in world axis order."""
    from ..core.feasibility import pinches

    if not rho.any() or not np.array_equal(rho, rho > 0):
        raise ValueError("Cell faces require a nonempty binary field of zeros and ones")
    if next(pinches(rho.astype(bool)), None) is not None:
        raise ValueError("Nonmanifold cell faces. Check for edge-only or vertex-only contacts")
    cells = rho.transpose(1, 0, 2).astype(np.int8)
    triangles = []
    axes = np.eye(3, dtype=int)
    for axis in range(3):
        # Empty padding on the two ends makes boundary faces count too.
        pad = np.zeros((3, 2), int)
        pad[axis] = 1
        jump = np.diff(np.pad(cells, pad), axis=axis)
        a, b = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
        corners = np.array([a * 0, a, a + b, b])
        for sign in (-1, 1):
            quads = np.argwhere(jump == sign)[:, None, :] + corners
            # Entering solid material means the normal points backwards.
            if sign > 0:
                quads = quads[:, ::-1]
            triangles.extend([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    xyz = np.concatenate(triangles).reshape(-1, 3)
    vertices, indices = np.unique(xyz, axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=indices.reshape(-1, 3), process=False)
    if not mesh.is_volume:
        raise ValueError("Nonmanifold cell faces. Check for edge-only contacts")
    return mesh


def _free_cells(rho, obstacle_mask, solid_mask, padding):
    """Match the physical masks before switching from array to STL axis order."""
    if rho.min() < 0 or rho.max() > 1:
        raise ValueError("Projected densities must be in [0, 1]")
    free = np.ones(rho.shape, dtype=bool)
    for name, mask, value in (("obstacle_mask", obstacle_mask, 0), ("solid_mask", solid_mask, 1)):
        if mask is None:
            continue
        if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != rho.shape:
            raise ValueError(f"{name} must be a boolean array matching the density field")
        if np.any(rho[mask] != value):
            raise ValueError(f"{name} requires density {value} at every marked cell")
        free[mask] = False
    return np.pad(free.swapaxes(0, 1), padding, constant_values=False)


def _interpolate_free_edges(vertices, rho, free, beta):
    """Keep the physical triangulation and relocate only free/free edge crossings."""
    lo = np.floor(vertices).astype(np.intp)
    hi = np.ceil(vertices).astype(np.intp)
    # Lewiner can introduce interior vertices in ambiguous cubes. Leave them
    # and any hits exactly at sample centres at their physical positions.
    edge = (hi - lo).sum(axis=1) == 1
    move = edge & free[tuple(lo.T)] & free[tuple(hi.T)]
    lo, hi = lo[move], hi[move]
    # Inverse normalized tanh, centred on 0.5. The common beta divisor
    # cancels in the linear interpolation fraction.
    scale = np.tanh(float(beta) / 2)
    a = np.arctanh((2 * rho[tuple(lo.T)] - 1) * scale)
    b = np.arctanh((2 * rho[tuple(hi.T)] - 1) * scale)
    # If a coordinate rounded onto an unrelated edge, leave it alone.
    crossing = (a < 0) != (b < 0)
    fraction = a[crossing] / (a[crossing] - b[crossing])
    vertices[np.flatnonzero(move)[crossing]] = (
        lo[crossing] + (hi[crossing] - lo[crossing]) * fraction[:, None]
    )


def voxel_to_stl(
    input_file: Union[str, np.ndarray],
    output_file: Optional[str] = None,
    level: float = 0.5,
    padding: int = 1,
    fix_mesh: bool = True,
    smooth_mesh: bool = False,
    smooth_iterations: int = 5,
    upscale_factor: Optional[int] = None,
    *,
    preserve_boundaries: bool = False,
    projection_beta: float | None = None,
    obstacle_mask: np.ndarray | None = None,
    solid_mask: np.ndarray | None = None,
) -> Union[str, trimesh.Trimesh]:
    """
    Convert a voxel representation (.npy file or np.ndarray) to an STL mesh file or trimesh object.

    Parameters:
    -----------
    input_file : Union[str, np.ndarray]
        Path to the input .npy file containing voxel data or a NumPy array.
    output_file : Optional[str]
        Path where the output STL file will be saved. If None, the trimesh object is returned.
        Defaults to None.
    level : float, optional
        Contour level for the marching cubes algorithm (default: 0.5)
    padding : int, optional
        Nonnegative number of zero-voxel layers to pad around the volume (default: 1)
    fix_mesh : bool, optional
        Whether to apply mesh repair operations (default: True)
    smooth_mesh : bool, optional
        Apply Laplacian smoothing (default False, incompatible with preserve_boundaries).
    smooth_iterations : int, optional
        Number of iterations for mesh smoothing (default: 5)
    upscale_factor : Optional[int], optional
        Positive integer factor to upscale voxel resolution before meshing (default: None)
    preserve_boundaries : bool, optional
        For projected physical densities at level 0.5, interpolate free edges
        before projection. Keep physical crossings at masks and exterior padding.
        Requires the original grid without smoothing.
    projection_beta : float, optional
        Actual beta of this state from top3d, required with preserve_boundaries.
    obstacle_mask, solid_mask : np.ndarray, optional
        Pass the same boolean [y, x, z] masks used in the projected solve.

    Returns:
    --------
    Union[str, trimesh.Trimesh]
        The path to the saved STL file if output_file is provided, otherwise the generated trimesh.Trimesh object.
    """
    if isinstance(padding, bool) or not isinstance(padding, Integral) or padding < 0:
        raise ValueError("padding must be a nonnegative integer")
    if upscale_factor is not None and (
        isinstance(upscale_factor, bool) or not isinstance(upscale_factor, Integral) or upscale_factor < 1
    ):
        raise ValueError("upscale_factor must be a positive integer or None")
    if not isinstance(preserve_boundaries, bool):
        raise TypeError("preserve_boundaries must be boolean")
    if preserve_boundaries:
        if (isinstance(projection_beta, bool) or not isinstance(projection_beta, Real)
                or not 1 <= projection_beta <= 16):
            raise ValueError("preserve_boundaries requires the actual projection_beta in [1, 16]")
        if level != 0.5 or smooth_mesh or upscale_factor not in (None, 1):
            raise ValueError("preserve_boundaries requires level=0.5, no smoothing and no upscaling")
    elif any(value is not None for value in (projection_beta, obstacle_mask, solid_mask)):
        raise ValueError("STL projection_beta and masks require preserve_boundaries=True")
    # 1. Load the voxel data from the .npy file or use the provided array
    if isinstance(input_file, str):
        voxel_data: np.ndarray = np.load(input_file)
    elif isinstance(input_file, np.ndarray):
        voxel_data = input_file
    else:
        raise TypeError("input_file must be a string path or a NumPy array.")

    # PyTopo3D stores densities as (nely, nelx, nelz). Swap the first two axes so the
    # exported mesh's x corresponds to the domain's x (nelx), mirroring the import
    # convention in import_design_space.stl_to_design_space. Without this an STL that is
    # imported and then exported comes back with its x and y transposed.
    if voxel_data.ndim != 3 or voxel_data.size == 0 or not np.isfinite(voxel_data).all():
        raise ValueError("Expected a finite three-dimensional density field")
    if preserve_boundaries:
        free = _free_cells(voxel_data, obstacle_mask, solid_mask, padding)
    voxel_data = voxel_data.swapaxes(0, 1).astype(float, copy=False)

    # 2. Pad the voxel data with zeros to ensure a closed mesh
    if padding > 0:
        padded_data: np.ndarray = np.pad(
            voxel_data, padding, mode="constant", constant_values=0
        )
    else:
        padded_data = voxel_data

    # 3. Upscale the voxel data if requested
    if upscale_factor and upscale_factor > 1:
        # Subdivide intervals between sample centres, keeping both endpoints.
        new_shape = (np.asarray(padded_data.shape) - 1) * upscale_factor + 1
        padded_data = ndimage.zoom(
            padded_data, new_shape / np.asarray(padded_data.shape), order=1
        )

    # 4. Generate a triangulated mesh using marching cubes algorithm
    if not np.isfinite(level) or not padded_data.min() <= level < padded_data.max():
        raise ValueError("No STL surface at this level. Check the density range and padding.")
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    vertices, faces, normals, _ = measure.marching_cubes(padded_data, level=level, gradient_direction="ascent")
    if preserve_boundaries:
        _interpolate_free_edges(vertices, padded_data, free, projection_beta)

    # 5. Create a mesh object
    mesh: trimesh.Trimesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, normals=normals
    )

    # Unconstrained Laplacian averaging keeps vertices inside the input
    # bounds. A global volume-restoring rescale can expand beyond the grid.
    if smooth_mesh and smooth_iterations > 0:
        trimesh.smoothing.filter_laplacian(
            mesh, iterations=smooth_iterations, lamb=0.5, volume_constraint=False
        )

    # 7. Fix mesh if requested (fill holes, remove duplicate vertices, etc.)
    if fix_mesh:
        # Make sure mesh is watertight
        if not mesh.is_watertight:
            print("Attempting to fix non-watertight mesh...")
            # Keep the orientation of internal cavities. Global normal
            # repair can turn every closed shell outward, filling a void.
            mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
            mesh.remove_unreferenced_vertices()
            if not mesh.is_watertight:
                mesh.fill_holes()

    # Marching cubes uses sample indices. FE cell i has centre i + 0.5.
    scale = upscale_factor if upscale_factor and upscale_factor > 1 else 1
    mesh.vertices = mesh.vertices / scale - padding + 0.5

    # 9. Save the mesh as an STL file or return the mesh object
    if output_file:
        mesh.export(output_file)
        if mesh.is_watertight:
            print(f"Conversion complete! Watertight mesh saved as '{output_file}'")
        else:
            print(
                f"Conversion complete! Mesh saved as '{output_file}' (note: mesh may not be completely watertight)"
            )
        return output_file
    else:
        if mesh.is_watertight:
            print("Conversion complete! Watertight mesh generated.")
        else:
            print("Conversion complete! Mesh generated (note: mesh may not be completely watertight)")
        return mesh




# Define the main conversion function
def voxel_to_stl_tpms(
    input_npy_path: Union[str, np.ndarray],
    output_stl_path: Optional[str] = None,
    vox_len: float = 4.0,
    unit_len: float = 4.0,
    C_min: float = 0.0,
    C_max: float = 1.0,
    res_factor: int = 4,
    t_shell: float = 2,
    zero_thresh: float = 1e-6,
    plot_mapping: bool = False,
) -> Union[str, trimesh.Trimesh]:
    """
    Converts a 3D density mask from a numpy array or file to a STL mesh with a TPMS infill and a shell.

    This is an illustrative construction. The result keeps neither the volume nor
    the stiffness of the optimized design. Check the mesh before you print it.

    The map from density to κ is a stiffness law for gyroid lattices by N. Strömberg,
    Optimal grading of TPMS-based lattice structures with transversely isotropic elastic
    bulk properties, Engineering Optimization 53(11), 1871-1883, 2021,
    https://doi.org/10.1080/0305215X.2020.1837790. Here it sets the level κ of the gyroid.

    Args:
        input_npy_path: Path to the input numpy file containing the 3D density array or the array itself.
        output_stl_path: Path for the output STL file. If None, the trimesh object is returned.
                         The default is None. An explicit path can replace an existing file.
        vox_len: Voxel length in mm.
                 Increasing this value means each voxel in the input array represents a larger physical space,
                 leading to a coarser representation of the input density. Decreasing it leads to a finer representation.
                 Defaults to 4.0.
        unit_len: Unit cell length in mm. This defines the size of the repeating TPMS unit cell.
                  Increasing this value makes the TPMS features (e.g., pores, struts) larger and more sparse.
                  Decreasing it makes the TPMS features smaller and denser. Defaults to 4.0.
        C_min: κ mapping range minimum. This, along with C_max, defines the range of the iso-surface constant κ,
               which is mapped from the input density ρ and controls TPMS thickness.
               Increasing C_min (appropriately with C_max) generally leads to thicker TPMS structures.
               Decreasing C_min allows for thinner TPMS structures or finer features at lower densities.
               Defaults to 0.0.
        C_max: κ mapping range maximum.
               Increasing C_max (appropriately with C_min) allows for a wider range of TPMS thicknesses,
               potentially leading to thicker structures at high densities. Decreasing C_max limits the
               maximum thickness. Defaults to 1.0.
        res_factor: Interpolation resolution factor for the TPMS generation grid.
                    Increasing this value increases the number of evaluation points for the TPMS field,
                    leading to higher resolution, finer details, and smoother surfaces in the generated TPMS structure,
                    but increases computation time and memory. Decreasing it results in a coarser, faster-to-compute TPMS.
                    Defaults to 4.
        t_shell: Shell thickness in mm.
                 Increasing this value creates a thicker solid shell around the TPMS-infilled core.
                 Decreasing it creates a thinner solid shell. Defaults to 2.
        zero_thresh: Zero density threshold for masking. Regions in the input density with values below this
                     threshold are considered empty and excluded from materialization.
                     Increasing this value means more of the low-density input is treated as empty, potentially
                     shrinking the design. Decreasing it allows material generation in lower-density regions.
                     Defaults to 1e-6.
        plot_mapping: Save the κ-ρ mapping to stromberg_mapping.png in the working directory,
                      replacing any existing plot. Defaults to False.

    Returns:
        Union[str, trimesh.Trimesh]: The path to the saved STL file if output_stl_path is provided, otherwise the generated trimesh.Trimesh object.
    """
    logging.info("Starting mat2stl conversion with shell from density mask...")
    t_start = time.time()

    # ── 1. Load voxel data and set parameters ───────────────────────────────
    logging.info("1. Loading input data...")
    t1 = time.time()
    if isinstance(input_npy_path, str):
        V = np.load(input_npy_path)  # Bounding-box cropped 3D density array
    elif isinstance(input_npy_path, np.ndarray):
        V = input_npy_path
    else:
        raise TypeError("input_npy_path must be a string path or a NumPy array.")
    # Match voxel_to_stl / stl_to_design_space: densities are (nely, nelx, nelz);
    # swap the first two axes so the TPMS mesh's x maps to the domain's x (nelx).
    if V.ndim != 3 or V.size == 0 or not np.isfinite(V).all():
        raise ValueError("TPMS requires a nonempty finite three-dimensional density field")
    V = V.swapaxes(0, 1)
    logging.debug(f"   Data shape: {V.shape}   (took {time.time() - t1:.2f}s)")

    # ── 2. Define regular & evaluation grids ─────────────────────────────────
    logging.info("2. Defining grids...")
    t1 = time.time()
    if isinstance(res_factor, bool) or not isinstance(res_factor, Integral) or res_factor < 1:
        raise ValueError("res_factor must be a positive integer")
    if not np.isfinite([vox_len, unit_len, t_shell, C_min, C_max]).all():
        raise ValueError("TPMS lengths and mapping parameters must be finite")
    if min(vox_len, unit_len) <= 0 or not 0 < zero_thresh <= 1 or t_shell < 0:
        raise ValueError("Invalid TPMS lengths, zero threshold or shell thickness")
    if V.max() < zero_thresh:
        raise ValueError("No TPMS material reaches zero_thresh")
    dx = vox_len / res_factor
    # Sample at subcell centres and extend edge values over their outer half cells.
    axes = [(np.arange(n * res_factor) + .5) * dx for n in V.shape]
    Xg, Yg, Zg = np.meshgrid(*axes, indexing="ij", sparse=True)
    density = ndimage.zoom(V.astype(float), res_factor, order=1,
                           mode="nearest", grid_mode=True)

    # ── 4. Strömberg nonlinear κ-mapping ─────────────────────────────────────
    logging.info("4. Applying Strömberg nonlinear κ-mapping...")
    t1 = time.time()
    alpha = np.array([0.1019, 0, 0.3790, 0, 0.5191, 0, 0])
    rho = density
    s = (
        alpha[0] * rho
        + alpha[1] * rho**2
        + alpha[2] * rho**3
        + alpha[3] * rho / (1 + (1 - rho))
        + alpha[4] * rho / (1 + 2 * (1 - rho))
        + alpha[5] * rho / (1 + 3 * (1 - rho))
        + alpha[6] * rho / (1 + 4 * (1 - rho))
    )
    kappa = C_min + s * (C_max - C_min)
    logging.debug(
        f"   κ range: {kappa.min():.4f} to {kappa.max():.4f}   (took {time.time() - t1:.2f}s)"
    )

    # Plot the κ–ρ mapping function once if requested
    if plot_mapping:
        plt.figure(figsize=(6, 4))
        x = np.linspace(0, 1, 500)
        s_plot = (
            alpha[0] * x
            + alpha[1] * x**2
            + alpha[2] * x**3
            + alpha[3] * x / (1 + (1 - x))
            + alpha[4] * x / (1 + 2 * (1 - x))
            + alpha[5] * x / (1 + 3 * (1 - x))
            + alpha[6] * x / (1 + 4 * (1 - x))
        )
        plt.plot(x, C_min + s_plot * (C_max - C_min), "b-", lw=2)
        plt.xlabel("Density ρ")
        plt.ylabel("κ(ρ)")
        plt.title("Strömberg nonlinear κ–mapping")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("stromberg_mapping.png", dpi=300)
        plt.close()

    # ── 5. Compute Gyroid scalar field φ(x,y,z) − κ(ρ) ───────────────────────
    logging.info("5. Calculating Gyroid scalar field...")
    t1 = time.time()
    omega = 2 * np.pi / unit_len
    phi = (
        np.sin(omega * Xg) * np.cos(omega * Yg)
        + np.sin(omega * Yg) * np.cos(omega * Zg)
        + np.sin(omega * Zg) * np.cos(omega * Xg)
    )
    scalar_field = phi - kappa
    logging.debug(
        f"   Scalar field range: {scalar_field.min():.4f} to {scalar_field.max():.4f}   (took {time.time() - t1:.2f}s)"
    )

    # A finite exterior layer closes full blocks, including single-voxel slabs.
    # Distances to the face are half a sample less than centre distances.
    domain = np.pad(density >= zero_thresh, 1)
    inside = (distance_transform_edt(domain) - .5) * dx
    shell = inside - t_shell
    combined_field = np.maximum(-inside, np.minimum(np.pad(scalar_field, 1), shell))
    combined_field[~domain] = dx / 2
    verts, faces, normals, _ = measure.marching_cubes(
        combined_field, level=0, spacing=(dx, dx, dx)
    )
    verts -= dx / 2
    logging.debug(
        f"   Mesh: {len(verts)} verts, {len(faces)} faces   (took {time.time() - t1:.2f}s)"
    )

    logging.info("Exporting to binary STL or returning mesh...")
    t1 = time.time()
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    if output_stl_path:
        mesh.export(output_stl_path)
        logging.info(f"   STL saved to {output_stl_path}   (took {time.time() - t1:.2f}s)")
        logging.info(f"All done in {time.time() - t_start:.2f}s.")
        return output_stl_path
    else:
        logging.info(f"   Mesh generated   (took {time.time() - t1:.2f}s)")
        logging.info(f"All done in {time.time() - t_start:.2f}s.")
        return mesh

# # Example usage
# if __name__ == "__main__":
#     voxel_to_stl(
#         input_file="results/pytopo3d_60x30x20_obstacles_config_cylinder/optimized_design.npy",
#         output_file="results/pytopo3d_60x30x20_obstacles_config_cylinder/output_mesh.stl",
#         padding=1,
#         smooth_mesh=True,
#         smooth_iterations=5,
#     )
