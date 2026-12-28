# Usage guide

Run checkout examples from the repository root. See also the [quickstart](quickstart.md) and [Python API](python-api.md).

This code performs 3D structural topology optimization using the SIMP (Solid Isotropic Material with Penalization) method. It is designed to be efficient by utilizing:

- A matrix-free multigrid solver on the CPU, with a direct solver as an option
- An optional CUDA solver
- Support for obstacle regions where no material can be placed
- Flexible obstacle configuration via JSON files
- [Pictures](drawing.md) of the conditions and the design, and an animation of the run

## Installation

These examples use the 0.8.0 checkout. Start with the [quickstart](quickstart.md).

**Install from the repository root**

```bash
# Basic installation
pip install .

# With GPU acceleration support
pip install ".[gpu]"
```

**Option 2: Clone the repository**

1. Clone this repository:
```bash
git clone https://github.com/jihoonkim888/PyTopo3D.git
cd PyTopo3D
```

2. Create and activate the conda environment:
```bash
# Create the environment from the environment.yml file
conda env create -f environment.yml

# Activate the environment
conda activate pytopo3d
```

3. For developers, install in development mode:
```bash
# Basic installation
pip install -e .

# With GPU acceleration support
pip install -e ".[gpu]"
```

**Licences of optional packages**

The code of PyTopo3D is under MIT and its two font files under the OFL. pip
installs the packages below from their owners, under their own terms.
`[pardiso]` brings Intel MKL and Intel's OpenMP runtime (proprietary, free of
charge). `[gpu]` brings NVIDIA CUDA libraries (proprietary). `[cad]` brings
Open CASCADE (LGPL-2.1 with an exception). In a checkout, the `validation`
group brings TetGen (AGPL-3.0) for the checks in `scripts/`. If you bundle
PyTopo3D in an app or a container, read these terms and keep the licence files
of every package.

## Basic Usage

### Configuration Parameters

The main optimization parameters are:

- `nelx`, `nely`, `nelz`: Number of elements in x, y, z directions (default: 60, 30, 20)
- `volfrac`: Upper bound on designable volume (0 < volfrac <= 1) (default: 0.3)
- `penal`: SIMP exponent (at least 1) (default: 3.0)
- `rmin`: Positive density filter radius in elements (default: 3.0)
- `disp_thres`: Density at which the saved pictures cut the design (default: 0.5). The solver does not use it.
- `tolx`: Maximum change per qualifying update (default: 0.01)
- `--convergence-steps` (default 3) counts consecutive qualifying updates in
  the final continuation stage. Set it to 1 for legacy runs. See the
  [stopping study](verification/stopping.md) for examples with a temporary dip.
- `maxloop`: Maximum number of iterations (default: 2000)

### Coordinate System and Axis Conventions

PyTopo3D uses a right-handed Cartesian `(x, y, z)` convention with `z` as the vertical axis. `x`, `y`, `z` mean the same thing across the whole public surface:

- `nelx`, `nely`, `nelz` count elements along x, y, z.
- JSON obstacle `center`/`size` and `force_field` components `[Fx, Fy, Fz]` are in `(x, y, z)` order.
- The default load is a downward `-z` force along the far-x bottom edge (`x = nelx`, `z = 0`, spanning all `y`); the default support fixes the entire `x = 0` face.

Internally, density and mask arrays are stored as `(nely, nelx, nelz)` — the y-axis comes first — a layout inherited from the MATLAB `top3d` reference. So when you build a mask by hand, index it as `mask[y, x, z]`. STL import and export transpose the first two axes for you, so an STL's x-axis maps to the domain's `x` (`nelx`).

> **Changed in 0.2.0:** STL import/export now map an STL's x-axis to the domain's x-axis. Before 0.2.0 they were transposed, so **any** STL import/export workflow now produces different results (identical to 0.1.x only for `x`<->`y`-symmetric parts); non-STL usage is unchanged. To reproduce pre-0.2.0 results, pin `pytopo3d==0.1.2`. 0.2.0 emits a one-time warning on first STL use. See the [CHANGELOG](../CHANGELOG.md).

#### Default load direction vs MATLAB `top3d`

The default load is `-z` (z-up), consistent with the CAD/STL convention used everywhere else in PyTopo3D. The MATLAB `top3d` reference instead loads in `-y`: its vertical axis is `y`, inherited from the 2D `top88`/`top99` lineage. The two default cantilevers are therefore related by a `y` <-> `z` swap (PyTopo3D bends in the `x-z` plane, `top3d` bends in `x-y`). PyTopo3D keeps `-z` on purpose, since z-up is the CAD/STL convention and stays internally consistent with the rest of the framework.

To set up a `top3d`-style cantilever (a downward `-y` load at the free-end tip, bending in the `x-y` plane), pass a `force_field`. The default supports already match `top3d`, so only the load differs:

```python
import numpy as np
import pytopo3d as topo

nelx, nely, nelz = 60, 20, 10
force_field = np.zeros((nely, nelx, nelz, 3))
force_field[0, nelx - 1, :, 1] = -1.0  # -y load on the far-x tip elements (y=0 row, all z)
result = topo.top3d(nelx, nely, nelz, 0.3, 3.0, 1.5, 0.5, force_field=force_field)
```

Note: `force_field` is **element**-based — `build_force_vector` spreads each element's force over its 8 corner nodes — so this loads the tip *elements* rather than the exact nodal edge that MATLAB `top3d` uses (the total magnitude also differs). It reproduces the load direction and bending plane, which is what matters for orientation comparison, not `top3d`'s exact nodal load.

### Command-line Interface

From a source checkout, run a basic optimization with the following command. The wheel provides the Python API.

```bash
python main.py --nelx 32 --nely 16 --nelz 16 --volfrac 0.3 --penal 3.0 --rmin 3.0
```

For full options:

```bash
python main.py --help
```

### Python Package API

```python
import numpy as np
import pytopo3d as topo

# Define parameters
nelx, nely, nelz = 32, 16, 16
volfrac = 0.3
penal = 3.0
rmin = 3.0
disp_thres = 0.5

# Run optimization
result = topo.top3d(nelx, nely, nelz, volfrac, penal, rmin, disp_thres)

# Save result
np.save("optimized_design.npy", result)
```

## Advanced Features

### Obstacle Configuration

PyTopo3D supports defining regions where material should not be placed during optimization.

#### Command Line Usage

```bash
python main.py --obstacle-config examples/obstacles_config_cylinder.json
```

#### Python API Usage

```python
import numpy as np
import pytopo3d as topo

mask = np.zeros((4, 12, 6), dtype=bool)
mask[:, 5:7, 2:4] = True
rho = topo.top3d(12, 4, 6, .4, 3., 1.5, .5, obstacle_mask=mask)
assert not rho[mask].any()
```

To combine a JSON obstacle list and an STL, use
`pytopo3d.preprocessing.geometry.load_geometry_data`. Its third
return value combines obstacles with excluded cells outside the STL.

#### Obstacle Configuration Format

The obstacle configuration file is a JSON file with the following structure:

```json
{
  "obstacles": [
    {
      "type": "cube",
      "center": [0.5, 0.5, 0.2],
      "size": 0.15
    },
    {
      "type": "sphere",
      "center": [0.25, 0.25, 0.6],
      "radius": 0.1
    },
    {
      "type": "cylinder",
      "center": [0.75, 0.5, 0.5],
      "radius": 0.08,
      "height": 0.7,
      "axis": 2
    },
    {
      "type": "cube",
      "center": [0.25, 0.75, 0.5],
      "size": [0.15, 0.05, 0.3]
    }
  ]
}
```

Supported obstacle types:
- `cube`: A cube or cuboid. Use `size` as a single value for a cube, or as `[x, y, z]` for a cuboid.
- `sphere`: A sphere. Use `radius` to set the size.
- `cylinder`: A cylinder. Use `radius`, `height`, and `axis` (0=x, 1=y, 2=z) to configure.

All positions are specified as fractions [0-1] of the domain size, making it easy to reuse configurations across different mesh resolutions.

### Design Space Customization

PyTopo3D allows using STL files to define the design space geometry, enabling complex shapes beyond the standard rectangular domain.

#### Command Line Usage

```bash
python main.py --design-space-stl examples/beam.stl --pitch 0.5
```

Command line options:
- `--design-space-stl`: Path to an STL file defining the design space geometry
- `--pitch`: Distance between voxel centers when voxelizing STL (default: 1.0, smaller values create finer detail)
- `--invert-design-space`: Flag to invert the design space (treat STL as void space rather than design space)

#### Python API Usage

```python
import pytopo3d as topo
import pytopo3d.preprocessing.geometry

# Load design space from STL
design_space_mask, obstacle_mask, combined_obstacle_mask = topo.preprocessing.geometry.load_geometry_data(
    nelx=60,
    nely=30,
    nelz=20,
    design_space_stl="examples/beam.stl",
    pitch=1.0,
    invert_design_space=False
)

# The shape of the mask is determined by the STL geometry and pitch
nely, nelx, nelz = design_space_mask.shape
print(f"Resolution from voxelization: {nely}x{nelx}x{nelz}")

# Use the mask in optimization
import pytopo3d as topo

result = topo.top3d(
    nelx=nelx,
    nely=nely,
    nelz=nelz,
    volfrac=0.3,
    penal=3.0,
    rmin=3.0,
    disp_thres=0.5,
    obstacle_mask=combined_obstacle_mask
)
```

#### Understanding Pitch and Resolution

The `pitch` parameter directly controls the resolution of the voxelized model:

- Smaller pitch values create higher resolution voxelizations
- The voxel count is approximately the physical length divided by pitch, subject to boundary rounding
- Choose pitch value based on the level of detail needed and computational resources available

### Exporting Results

Export an isosurface in unit grid coordinates. Check scale, geometry and structural performance separately. The original CAD origin and pitch are not reapplied.

#### Command Line Usage

```bash
python main.py --nelx 32 --nely 16 --nelz 16 \
               --volfrac 0.3 --penal 3.0 --rmin 3.0 \
               --export-stl \
               --stl-level 0.5 \
               --smooth-stl \
               --smooth-iterations 5
```

Options:
- `--export-stl`: Flag to enable STL export of the final optimization result
- `--stl-level`: Contour level for the marching cubes algorithm (default: 0.5)
- `--smooth-stl`: Opt into Laplacian smoothing. The default is off. Check the saved mesh for lost contact cells.
- `--smooth-iterations`: Number of iterations for mesh smoothing (default: 5)

Add `--preserve-boundaries` to a projected
STL export to keep mask and exterior crossings and interpolate free
edges before projection. This option automatically disables smoothing.
It requires `--projection --export-stl` and level 0.5. Use the actual
STL for [output checks](verification/output-quality.md#boundary-preserving-stl-comparison).

```bash
python main.py --nelx 12 --nely 4 --nelz 6 --volfrac 0.4 --rmin 1.6 \
    --projection --export-stl --preserve-boundaries --assess-quality
```

### Pictures and animation

Every run saves its pictures in the `visualizations` folder of its results.
They use the same marks as [`topo.draw`](drawing.md).

| File | Content |
|---|---|
| `boundary_conditions_and_obstacles.png` | Loads, supports and regions to leave empty, saved before the solve |
| `optimized_design_with_boundary_conditions.png` | The design on these conditions |
| `optimized_design.html` | The same design as a page that turns in a browser, without a network |
| `optimization_animation.gif` | The run, with `--create-animation` |
| `design_space_mask.png` | The space read from `--design-space-stl` |

Since 0.7.0 the PNG files and the GIF look different and the HTML page is new.
File names and options stayed the same. A picture that fails is reported in the
log and the run goes on. If it is the animation you asked for, the results are
saved and the exit code is 1.

Each frame of the animation shows one saved state as lines. The last frame
shows the design and stays for at least two seconds.

```bash
python main.py --nelx 32 --nely 16 --nelz 16 \
               --create-animation \
               --animation-frequency 10 \
               --animation-frames 50 \
               --animation-fps 5
```

Options:
- `--create-animation`: Flag to enable animation generation
- `--animation-frequency`: Store every N iterations for the animation (default: 10)
- `--animation-frames`: Largest number of frames. A longer history is thinned out. (default: 50)
- `--animation-fps`: Frames per second in the generated animation (default: 5)

### GPU Acceleration

PyTopo3D supports GPU acceleration using NVIDIA CUDA GPUs via the CuPy library. This can significantly speed up the optimization process, especially for large models.

#### Installation with GPU Support

To use GPU acceleration, install PyTopo3D with GPU support:

```bash
# Via pip
pip install ".[gpu]"

# For development installation
pip install -e ".[gpu]"
```

Use a supported NVIDIA GPU and a driver compatible with CUDA 12.
The `[gpu]` extra installs `cupy-cuda12x[ctk]`, which provides toolkit
libraries and headers as wheels. Run [the GPU check](../examples/06_gpu.py)
to confirm that the solve uses CuPy.

#### Enabling GPU Acceleration

The CLI chooses CPU or CUDA automatically. Use `--acceleration cpu` or
`--acceleration cuda` to require a device. The CLI records its choice
in `metrics.json`. The following examples request the original CUDA solver.

1. **Command Line Interface**:
   ```bash
   python main.py --gpu --nelx 64 --nely 32 --nelz 32
   ```

2. **Python API**:
   ```python
   import pytopo3d as topo

   # Enable GPU acceleration with the use_gpu parameter
   result, info = topo.top3d(
       nelx=64,
       nely=32,
       nelz=32,
       volfrac=0.3,
       penal=3.0,
       rmin=3.0,
       disp_thres=0.5,
       use_gpu=True, return_info=True
   )
   assert "CuPy" in info["solver"]
   ```

`--gpu` and `use_gpu=True` select matrix-free H8 and multigrid. Add
`--assembled` or `matrix_free=False` for the earlier assembled solver.
With `--acceleration cpu`, `--assembled` selects a direct solver.
Both CLI GPU modes require CuPy and a visible CUDA device. Install the GPU extra after creating a conda environment. The CLI uses CuPy for the linear solve and density filtering. For MMA, multiple devices or Apple GPU smoothing, use the [Python solver settings](matrix-free.md). Verify the backend reported in `info["solver"]`.

### Experiment Management

The CLI records each run in a separate directory under `results/`. It automatically:

- Creates a uniquely named directory for each optimization run
- Saves all relevant parameters, inputs, and outputs
- Generates detailed logs of the optimization process
- Records performance metrics and convergence data

#### Command Line Options

```bash
python main.py --experiment-name custom_name \
               --description "Detailed description of this experiment" \
               --log-level DEBUG \
               --log-file custom_log.log \
               --verbose
```

Options:
- `--experiment-name`: Custom name for the experiment (optional, auto-generated if not provided)
- `--description`: Description of the experiment stored in the results metadata
- `--log-level`: Set logging detail level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- `--log-file`: Path to a custom log file
- `--verbose`: Enable more detailed output (sets log level to DEBUG)
- `--quiet`: Reduce output verbosity (sets log level to WARNING)

### Physical density and output quality

```sh
python main.py --nelx 12 --nely 4 --nelz 6 --volfrac 0.4 --rmin 1.6 \
  --projection --projection-beta 16 --continuation-interval 20 \
  --assess-quality --export-stl --no-smooth-stl
```

Add `--solid-mask pads.npy` for a boolean array indexed [y,x,z] matching
the adopted grid. Set `--no-beta-continuation` to use a fixed projection.
Add `--penal-continuation` for an independent power ramp. Projection is off
by default. The CLI reserves the loaded edge within the volume
budget. Use `--no-preserve-loads` for the old design space, or add
`--preserve-supports` to reserve the clamped layer as well.

Every run saves `connectivity` for the final density at 0.5 in `metrics.json`.
For an exported STL the CLI also reads the actual file and records
`stl_geometry`, including missing contacts, or the full `quality.stl`
when reanalysis is enabled.

- `--assess-quality` records diagnostic results, including compliance at
  the physical density, the `--stl-level` binary grid and the exported
  STL if requested. Disconnected outputs have no compliance value.
- `--verify` includes that assessment and returns exit code 3 after saving
  results if the run stopped early or any [study check](verification/output-quality.md)
  failed. Without `--export-stl` the binary grid is the only geometric
  output verified. Runtime or export errors return 1. Argument parsing errors return 2.
  The study screens volume deviations in both directions. A valid slack
  solution can miss that target. Check `screening_flags` to see why.
  The CLI assesses the saved file with the requested smoothing. Use
  `--no-smooth-stl` to avoid eroding pads through Laplacian smoothing.
- Inspect `verification.optimization`, `geometry_passed`, `reanalysis_passed`,
  `screening_flags` and `verified` independently. A successful solve can
  still leave an isolated load pad or miss a volume target.
