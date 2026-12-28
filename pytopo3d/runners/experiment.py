"""
Experiment setup and management for topology optimization.

This module contains functions for setting up and managing topology optimization experiments.
"""

import logging
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np

from pytopo3d.core.optimizer import top3d
from pytopo3d.drawing import Drawing
from pytopo3d.geometry import Grid
from pytopo3d.problem import Problem
from pytopo3d.utils.export import voxel_to_stl
from pytopo3d.utils.logger import setup_logger
from pytopo3d.utils.results_manager import ResultsManager


def setup_experiment(
    verbose: bool = False,
    quiet: bool = False,
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    experiment_name: Optional[str] = None,
    description: Optional[str] = None,
    nelx: int = 40,
    nely: int = 20,
    nelz: int = 10,
    volfrac: float = 0.3,
    penal: float = 3.0,
    rmin: float = 1.5,
) -> Tuple[logging.Logger, ResultsManager]:
    """
    Set up experiment name, logging, and results manager.

    Args:
        verbose: Whether to enable verbose logging
        quiet: Whether to enable quiet mode
        log_level: Logging level
        log_file: Path to log file
        experiment_name: Name of the experiment (if None, will be generated)
        description: Description of the experiment
        nelx: Number of elements in x direction (for name generation)
        nely: Number of elements in y direction (for name generation)
        nelz: Number of elements in z direction (for name generation)
        volfrac: Volume fraction (for name generation)
        penal: Penalization factor (for name generation)
        rmin: Filter radius (for name generation)

    Returns:
        Tuple containing configured logger and results manager
    """
    # Configure logging from parameters
    if verbose:
        log_level_value = logging.DEBUG
    elif quiet:
        log_level_value = logging.WARNING
    else:
        log_level_value = getattr(logging, log_level)

    # Setup logger
    logger = setup_logger(level=log_level_value, log_file=log_file)
    logger.debug("Logging configured successfully")

    # Generate experiment name if not provided
    if experiment_name is None:
        import hashlib
        from datetime import datetime

        # Generate a name based on parameters and timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create parameter string
        param_str = f"{nelx}x{nely}x{nelz}_vf{volfrac}_p{penal}_r{rmin}"

        # Generate a short hash of the parameters
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:6]

        experiment_name = f"topo3d_{timestamp}_{param_hash}"

    logger.info(f"Experiment name: {experiment_name}")

    # Create a results manager for this experiment
    results_mgr = ResultsManager(
        experiment_name=experiment_name, description=description
    )
    logger.debug(
        f"Results manager created with experiment directory: {results_mgr.experiment_dir}"
    )

    return logger, results_mgr


def execute_optimization(
    nelx: int,
    nely: int,
    nelz: int,
    volfrac: float,
    penal: float,
    rmin: float,
    disp_thres: float,
    force_field: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
    tolx: float = 0.01,
    maxloop: int = 2000,
    create_animation: bool = False,
    animation_frequency: int = 10,
    logger: logging.Logger = None,
    combined_obstacle_mask: Optional[np.ndarray] = None,
    use_gpu: bool | None = None,
    return_info: bool = False,
    *,
    solid_mask=None,
    preserve_loads=True,
    preserve_supports=False,
    projection=False,
    projection_beta=16.,
    beta_continuation=True,
    penal_continuation=False,
    continuation_interval=50,
    convergence_steps: int = 3,
    matrix_free: Optional[bool] = None,
    gain_tolerance: Optional[float] = None,
    acceleration: str = "auto",
) -> Tuple[np.ndarray, Optional[Dict], float]:
    """
    Run the topology optimization process.

    Args:
        nelx: Number of elements in x direction
        nely: Number of elements in y direction
        nelz: Number of elements in z direction
        volfrac: Volume fraction constraint
        penal: Penalization factor
        rmin: Filter radius
        disp_thres: Threshold for displaying elements
        force_field: Optional force field array (nely, nelx, nelz, 3)
        support_mask: Optional support mask array (nely, nelx, nelz)
        tolx: Convergence tolerance
        convergence_steps: Required consecutive final-stage updates within tolx
        gain_tolerance: Also stop when 50 updates improve the compliance by at most this share
        maxloop: Maximum number of iterations
        create_animation: Whether to save optimization history for animation
        animation_frequency: Frequency of saving frames for animation
        logger: Configured logger
        combined_obstacle_mask: Combined obstacle and design space mask
        use_gpu: Request CUDA acceleration (requires CuPy)
        matrix_free: None and True never assemble the stiffness matrix. False selects
            a direct solver, or assembled CUDA.

    Returns:
        Tuple containing density, optional history or solver info, and runtime in seconds
    """
    # Run the optimization with timing
    if logger:
        logger.info(f"Starting optimization with {nelx}x{nely}x{nelz} elements...")
    logger = logger or logging.getLogger(__name__)
    start_time = time.time()

    # Determine ndof needed for logging/debug (though top3d calculates it internally)
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    logger.debug(
        f"Optimization parameters: tolx={tolx}, maxloop={maxloop}, "
        f"save_history={create_animation}, history_frequency={animation_frequency}, "
        f"ndof={ndof}, use_gpu={use_gpu}"
    )
    if force_field is not None:
        logger.debug(f"Using provided force_field with shape {force_field.shape}")
    else:
        logger.debug("Using default force settings")
    if support_mask is not None:
        logger.debug(f"Using provided support_mask with shape {support_mask.shape}")
    else:
        logger.debug("Using default support settings")

    # Run the optimization with history if requested
    optimization_result = top3d(
        nelx,
        nely,
        nelz,
        volfrac,
        penal,
        rmin,
        disp_thres,
        force_field=force_field,
        support_mask=support_mask,
        obstacle_mask=combined_obstacle_mask,
        tolx=tolx,
        convergence_steps=convergence_steps,
        gain_tolerance=gain_tolerance,
        maxloop=maxloop,
        save_history=create_animation,
        history_frequency=animation_frequency,
        use_gpu=use_gpu,
        acceleration=acceleration,
        matrix_free=matrix_free,
        return_info=return_info,
        solid_mask=solid_mask,
        preserve_loads=preserve_loads,
        preserve_supports=preserve_supports,
        projection=projection,
        projection_beta=projection_beta,
        beta_continuation=beta_continuation,
        penal_continuation=penal_continuation,
        continuation_interval=continuation_interval,
    )

    # Check if we got history back
    history = None
    if create_animation or return_info:
        xPhys, history = optimization_result
        if create_animation:
            logger.info(
                f"Optimization history captured with {len(history['density_history'])} frames"
            )
    else:
        xPhys = optimization_result

    end_time = time.time()
    run_time = end_time - start_time
    if logger:
        logger.debug(f"Optimization finished in {run_time:.2f} seconds")

    return xPhys, history, run_time


def export_result_to_stl(
    export_stl: bool = False,
    stl_level: float = 0.5,
    smooth_stl: bool = False,
    smooth_iterations: int = 3,
    logger: logging.Logger = None,
    results_mgr: ResultsManager = None,
    result_path: str = None,
    *,
    preserve_boundaries: bool = False,
    projection_beta: float | None = None,
    obstacle_mask: np.ndarray | None = None,
    solid_mask: np.ndarray | None = None,
) -> bool:
    """
    Export the optimization result as an STL file if requested.

    Args:
        export_stl: Whether to export as STL
        stl_level: Threshold level for STL export
        smooth_stl: Whether to smooth the STL mesh
        smooth_iterations: Number of smoothing iterations
        logger: Configured logger
        results_mgr: Results manager instance
        result_path: Path to the saved optimization result
        preserve_boundaries: Interpolate only free edges before projection
        projection_beta: Beta of the returned state for this export mode
        obstacle_mask: Empty cells prescribed by the solve
        solid_mask: Full cells prescribed by the solve

    Returns:
        True if STL export was successful, False otherwise
    """
    if not export_stl:
        return False

    try:
        # Create the STL filename
        stl_filename = os.path.join(results_mgr.experiment_dir, "optimized_design.stl")

        # Export the result as an STL file
        if logger:
            logger.info("Exporting optimization result as STL file...")
        voxel_to_stl(
            input_file=result_path,
            output_file=stl_filename,
            level=stl_level,
            smooth_mesh=smooth_stl,
            smooth_iterations=smooth_iterations,
            preserve_boundaries=preserve_boundaries,
            projection_beta=projection_beta,
            obstacle_mask=obstacle_mask,
            solid_mask=solid_mask,
        )
        if logger:
            logger.info(f"STL file exported to {stl_filename}")
        return True

    except Exception as e:
        if logger:
            logger.error(f"Error exporting STL file: {e}")
        return False


def describe_problem(
    design_space_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    volfrac: float,
    force_field: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
    solid_mask: Optional[np.ndarray] = None,
    preserve_loads: bool = True,
    preserve_supports: bool = False,
) -> Problem:
    """
    Resolve the conditions of a run as a Problem, for its pictures.

    Obstacles stay apart from the design space, so that they show as regions to leave empty.
    """
    solved = Problem.from_cells(
        Grid(design_space_mask & ~obstacle_mask),
        volume_fraction=volfrac,
        force_field=force_field,
        support_mask=support_mask,
        solid_mask=solid_mask,
        preserve_loads=preserve_loads,
        preserve_supports=preserve_supports,
    )
    problem = Problem(Grid(design_space_mask), volume_fraction=volfrac)
    problem.excluded[:] = obstacle_mask & design_space_mask
    problem.solid_mask[:] = solved.solid_mask
    problem.fixed_dofs[:] = solved.fixed_dofs
    problem.nodal_forces[:] = solved.nodal_forces
    return problem


def _save_drawing(drawing, name, results_mgr, logger, **options) -> Optional[str]:
    """Write one picture. A picture that fails is reported and does not stop the run."""
    path = os.path.join(results_mgr.experiment_dir, "visualizations", name)
    try:
        drawing().save(path, **options)
    except Exception as e:
        logger.error(f"Error drawing {name}: {e}")
        logger.debug("Drawing error details", exc_info=True)
        return None
    logger.info(f"Picture saved to {path}")
    return path


def visualize_initial_setup(
    problem: Problem, results_mgr: ResultsManager, logger: logging.Logger
) -> Optional[str]:
    """Save a picture of the loads, supports and regions to leave empty."""
    name = "boundary_conditions_and_obstacles.png"
    return _save_drawing(lambda: Drawing(problem), name, results_mgr, logger)


def visualize_final_result(
    problem: Problem,
    xPhys: np.ndarray,
    history: Dict,
    disp_thres: float,
    results_mgr: ResultsManager,
    logger: logging.Logger,
    animation: Optional[Dict] = None,
) -> Optional[str]:
    """
    Save the design on its conditions as a picture and as a page that turns.

    Args:
        problem: Conditions of the run
        xPhys: Final physical density
        history: Solver info, with the saved states if there are any
        disp_thres: Density at which the surface is drawn
        results_mgr: Results manager instance
        logger: Configured logger
        animation: Frames per second and number of frames of a GIF, or None for no GIF

    Returns:
        Path of the GIF, or None without one
    """
    made = []

    def drawing():
        if not made:
            made.append(Drawing(problem, xPhys, info=history, level=disp_thres))
        return made[0]

    for name in ("optimized_design_with_boundary_conditions.png", "optimized_design.html"):
        _save_drawing(drawing, name, results_mgr, logger)
    if animation is None:
        return None
    return _save_drawing(drawing, "optimization_animation.gif", results_mgr, logger, **animation)
