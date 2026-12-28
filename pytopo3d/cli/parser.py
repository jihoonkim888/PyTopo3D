"""
Command-line argument parsing for the 3D topology optimization package.
"""

import argparse
import os
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

from pytopo3d.utils.release_notice import warn_once


def add_gpu_options(parser, *, automatic=False):
    devices = parser.add_mutually_exclusive_group()
    if automatic:
        devices.add_argument(
            "--acceleration", choices=("auto", "cpu", "cuda", "metal"), default="auto",
            help="Select a device automatically or require a specific one",
        )
    devices.add_argument(
        "--gpu", action="store_true",
        help="Use CUDA with matrix-free H8 and multigrid by default (requires CuPy)",
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--matrix-free", action="store_true", default=None,
        help="Never assemble the stiffness matrix. This is the default on the CPU and on CUDA",
    )
    backend.add_argument(
        "--assembled", dest="matrix_free", action="store_false", default=None,
        help="Assemble the stiffness matrix, for a direct solver on the CPU or "
        "Jacobi CG on CUDA",
    )


def resolve_gpu_backend(parser, args):
    """Record the default explicitly."""
    if args.matrix_free is None:
        if not args.gpu and getattr(args, "acceleration", None) != "cuda":
            warn_once("cpu_solver")
        args.matrix_free = True


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for the topology optimization.

    Parameters
    ----------
    args : Optional[List[str]], optional
        Command line arguments, by default None (uses sys.argv[1:])

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="3D Topology Optimization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Basic parameters
    basic_group = parser.add_argument_group("Basic parameters")
    basic_group.add_argument(
        "--nelx", type=int, default=60, help="Number of elements in x direction"
    )
    basic_group.add_argument(
        "--nely", type=int, default=30, help="Number of elements in y direction"
    )
    basic_group.add_argument(
        "--nelz", type=int, default=20, help="Number of elements in z direction"
    )
    basic_group.add_argument(
        "--volfrac", type=float, default=0.3, help="Volume fraction constraint"
    )
    basic_group.add_argument(
        "--penal", type=float, default=3.0, help="Penalty parameter"
    )
    basic_group.add_argument("--rmin", type=float, default=3.0, help="Filter radius")
    basic_group.add_argument(
        "--disp_thres",
        type=float,
        default=0.5,
        help="Threshold for displaying elements in visualization",
    )
    basic_group.add_argument(
        "--tolx",
        type=float,
        default=0.01,
        help="Convergence tolerance on design change",
    )
    basic_group.add_argument(
        "--convergence-steps",
        type=int,
        default=3,
        help="Consecutive final-stage updates within tolx (1 restores the old stopping rule)",
    )
    basic_group.add_argument(
        "--gain-tolerance",
        type=float,
        default=None,
        help="Also stop when 50 updates improve the compliance by at most this share, such as 0.001",
    )
    basic_group.add_argument(
        "--maxloop",
        type=int,
        default=2000,
        help="Maximum number of iterations",
    )

    physical = parser.add_argument_group("Physical density and assessment")
    physical.add_argument("--projection", action="store_true", help="Enable tanh projection")
    physical.add_argument("--projection-beta", type=float, default=16., help="Final beta in [1, 16]")
    physical.add_argument("--beta-continuation", action=argparse.BooleanOptionalAction,
                          default=True, help="Ramp beta when projection is enabled")
    physical.add_argument("--penal-continuation", action="store_true", help="Ramp SIMP power from 1")
    physical.add_argument("--continuation-interval", type=int, default=50, help="Updates per stage")
    physical.add_argument("--solid-mask", help="Boolean .npy mask [y, x, z] to keep solid")
    physical.add_argument("--preserve-loads", action=argparse.BooleanOptionalAction,
                          default=True, help="Reserve loaded cells within the volume budget")
    physical.add_argument("--preserve-supports", action=argparse.BooleanOptionalAction,
                          default=False, help="Reserve support cells within the volume budget")
    physical.add_argument("--verify", action="store_true",
                          help="Assess quality and exit 3 if convergence or output checks fail")
    physical.add_argument("--assess-quality", action="store_true",
                          help="Check binary cells and any exported STL at --stl-level")

    # Performance parameters
    performance_group = parser.add_argument_group("Performance parameters")
    add_gpu_options(performance_group, automatic=True)

    # Output parameters
    output_group = parser.add_argument_group("Output parameters")
    output_group.add_argument(
        "--output",
        type=str,
        default="optimized_design.npy",
        help="Output filename for the optimized design",
    )
    output_group.add_argument(
        "--export-stl",
        action="store_true",
        help="Export the final optimization result as an STL file",
    )
    output_group.add_argument(
        "--stl-level",
        type=float,
        default=0.5,
        help="Contour level for STL export (default: 0.5)",
    )
    output_group.add_argument(
        "--preserve-boundaries",
        action="store_true",
        help="Interpolate free STL edges before projection, keeping mask and exterior "
             "crossings (--projection --export-stl, level 0.5, disables smoothing)",
    )
    output_group.add_argument(
        "--smooth-stl",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply smoothing to the exported STL (default: off, may alter interfaces)",
    )
    output_group.add_argument(
        "--smooth-iterations",
        type=int,
        default=5,
        help="Number of smoothing iterations for STL export (default: 5)",
    )
    output_group.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Custom name for the experiment (optional)",
    )
    output_group.add_argument(
        "--description",
        type=str,
        default=None,
        help="Description of the experiment (optional)",
    )

    # Animation parameters
    animation_group = parser.add_argument_group("Animation parameters")
    animation_group.add_argument(
        "--create-animation",
        action="store_true",
        help="Create a GIF animation of the optimization process",
    )
    animation_group.add_argument(
        "--animation-frequency",
        type=int,
        default=10,
        help="Store every N iterations for the animation (default: 10)",
    )
    animation_group.add_argument(
        "--animation-frames",
        type=int,
        default=50,
        help="Target number of frames to include in the animation (default: 50)",
    )
    animation_group.add_argument(
        "--animation-fps",
        type=int,
        default=5,
        help="Frames per second in the animation (default: 5)",
    )

    # Design space parameters
    design_space_group = parser.add_argument_group("Design space parameters")
    design_space_group.add_argument(
        "--design-space-stl",
        type=str,
        help="Path to an STL file defining the design space geometry",
    )
    design_space_group.add_argument(
        "--pitch",
        type=float,
        default=1.0,
        help="Distance between voxel centers when voxelizing STL (smaller values create finer detail)",
    )
    design_space_group.add_argument(
        "--invert-design-space",
        action="store_true",
        help="Invert the design space (treat STL as void space rather than design space)",
    )

    # Obstacle related arguments
    obstacle_group = parser.add_argument_group("Obstacle parameters")
    obstacle_group.add_argument(
        "--obstacle-config", type=str, help="Path to a JSON file defining obstacles"
    )

    # Logging parameters
    log_group = parser.add_argument_group("Logging parameters")
    log_group.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )
    log_group.add_argument("--log-file", type=str, default=None, help="Log file path")
    log_group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output (DEBUG level)",
    )
    log_group.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress output (WARNING level)"
    )

    parsed = parser.parse_args(args)
    resolve_gpu_backend(parser, parsed)
    if parsed.convergence_steps < 1:
        parser.error("--convergence-steps must be positive")
    if parsed.gain_tolerance is not None and not 0 <= parsed.gain_tolerance < 1:
        parser.error("--gain-tolerance must be from 0 to below 1")
    if (not parsed.output.endswith(".npy") or os.path.basename(parsed.output) != parsed.output
            or parsed.output == "design_space_mask.npy"):
        parser.error("--output must be a .npy filename other than design_space_mask.npy")
    if not parsed.design_space_stl and min(parsed.nelx, parsed.nely, parsed.nelz) <= 0:
        parser.error("grid dimensions must be positive")
    if not math.isfinite(parsed.pitch) or parsed.pitch <= 0:
        parser.error("--pitch must be positive and finite")
    if parsed.animation_frequency < 1 or parsed.animation_frames < 2 or not 1 <= parsed.animation_fps <= 100:
        parser.error("animation requires positive frequency, at least two frames and 1-100 fps")
    if not 0 < parsed.stl_level < 1 or parsed.smooth_iterations < 0:
        parser.error("STL level must be in (0, 1) and smoothing iterations nonnegative")
    if not 1 <= parsed.projection_beta <= 16 or parsed.continuation_interval < 1:
        parser.error("projection beta must be in [1, 16] and continuation interval positive")
    if parsed.preserve_boundaries:
        if not parsed.export_stl or not parsed.projection:
            parser.error("--preserve-boundaries requires --export-stl and --projection")
        if parsed.stl_level != 0.5 or parsed.smooth_stl:
            parser.error("--preserve-boundaries requires --stl-level 0.5 and no smoothing")
    return parsed


def generate_experiment_name(args: argparse.Namespace) -> str:
    """
    Generate an experiment name from command-line arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.

    Returns
    -------
    str
        Generated experiment name.
    """
    if args.experiment_name:
        return args.experiment_name

    dims = f"{args.nelx}x{args.nely}x{args.nelz}"

    # Include obstacle info in experiment name
    obstacle_type = "no_obstacle"
    if args.obstacle_config:
        obstacle_type = os.path.basename(args.obstacle_config).replace(".json", "")

    # Include design space STL info in experiment name if provided
    design_space = ""
    if hasattr(args, "design_space_stl") and args.design_space_stl:
        stl_name = os.path.basename(args.design_space_stl).replace(".stl", "")
        pitch_info = f"_p{args.pitch}".replace(".", "p")
        design_space = f"_ds_{stl_name}{pitch_info}"

    return f"{dims}_{obstacle_type}{design_space}"


def create_config_dict(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Create a configuration dictionary from command-line arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.

    Returns
    -------
    Dict[str, Any]
        Configuration dictionary.
    """
    config = vars(args).copy()
    config["timestamp"] = datetime.now().isoformat()
    return config
