# Python API for the development checkout

Start with the [working cantilever](quickstart.md). The public solve
function is [pytopo3d.core.optimizer.top3d](../pytopo3d/core/optimizer.py).

```python
top3d(nelx, nely, nelz, volfrac, penal, rmin, disp_thres,
      obstacle_mask=None, force_field=None, support_mask=None,
      tolx=0.01, maxloop=2000, save_history=False, history_frequency=10,
      use_gpu=False, *, return_info=False, solid_mask=None,
      projection=False, projection_beta=16.0, beta_continuation=True,
      penal_continuation=False, continuation_interval=50)
```

| Argument | Meaning |
|---|---|
| nelx, nely, nelz | Positive element counts in x, y, z. Unit cubes with z up. |
| volfrac | Positive upper limit at most 1, relative to the available cells. |
| penal, rmin | SIMP exponent at least 1 and positive filter radius in grid units. Radius at most 1 gives identity filtering. |
| disp_thres | Required display compatibility value in [0, 1]. This does not threshold the returned densities. |
| obstacle_mask | Boolean array of shape (nely, nelx, nelz). True excludes a cell from the design. |
| support_mask | Same shape and dtype. True fixes the eight corners of that cell in all three translations. None clamps the x = 0 face. |
| force_field | Finite real array of shape (nely, nelx, nelz, 3). A cell force [Fx, Fy, Fz] is shared equally among its eight nodes. None loads each far bottom edge node in negative z. |
| solid_mask | Boolean [y,x,z] cells reserved at density one within the same volume budget. |
| projection, projection_beta | Opt into a smooth tanh projection. Target sharpness is in [1, 16]. |
| beta_continuation | With projection enabled, start at 1 and double up to the target. False uses fixed beta from state zero. |
| penal_continuation | Independently ramp the SIMP power from 1 to penal in four equal increments. |
| continuation_interval | Positive update count between stages. Both ramps share the same clock. |
| tolx, maxloop | Stop at the final stage when design change and, with projection, physical change are at most tolx, or when the total update budget is spent. Use maxloop=3 and tolx=0.0 for a short run. |
| use_gpu | Request CuPy. Check the reported solver. The returned density is a NumPy array on both paths. |

## Interpret the result

The default return is the physical density `rho[y, x, z]`. With
`return_info=True` or `save_history=True`, unpack `rho, info`.
Both request one final objective evaluation.

| Field | Interpretation |
|---|---|
| solver | Backend actually used. Require "CuPy" for a GPU comparison. |
| stop_reason | `converged` means the update met the change tolerance. `maxloop` means the budget was reached. |
| iterations, change | Completed updates and final stopping measure. |
| compliance | Elastic work at the returned density. Compare only like loads, supports and material models. |
| volume_fraction | Mean physical density over available cells. A slack bound can be valid. |
| filter_capacity | With obstacles and projection or solids, connectivity at cutoff 0.5 if every free variable were one. |
| residual | Relative equilibrium residual at the last evaluated state. |
| final_stage, projection_beta, penal | Whether the last stage was reached, actual beta (zero for off) and actual power. |
| solid_elements, free_material_volume | Reserved cell count and remaining material used in free cells. |

Set `save_history=True` to add `density_history`, `iteration_history`,
`beta_history`, `penal_history`, `volume_history` and `compliance_history`. Each index refers to one state. State zero
and the final state are included, as are all stage transitions. Save less frequently with a larger
`history_frequency` to reduce host memory use. Invalid dimensions, masks and force shapes
raise `ValueError`. For a failed solve catch `OptimizationError`. The
`iterations` field in `error.history` identifies the failed state. Only
successful earlier snapshots are available, and only with `save_history=True`.

## STL to density to STL

In a checkout with [beam.stl](../examples/beam.stl), run from the root.

```python
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.import_design_space import stl_to_design_space
from pytopo3d.utils.export import voxel_to_stl

inside = stl_to_design_space("examples/beam.stl", pitch=1.0)
ny, nx, nz = inside.shape
rho, info = top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5,
                  obstacle_mask=~inside, return_info=True)
assert not rho[~inside].any()
mesh = voxel_to_stl(rho, level=0.5, smooth_mesh=False)
```

The importer samples and fills a surface. A 16 × 4 × 8 bounding box
at pitch 1 gives a 17 × 5 × 9 grid here. Derive counts from the mask.
Keep the original mesh, pitch and transform if coordinates matter.
Use this default loading only if the fixed face and loaded edge touch
material. See [custom boundaries](../examples/08_bracket.py) for an
example that supplies both arrays. An STL cannot specify supports or loads.

## Boundary-preserving STL export (development)

For a projected solution, use the beta that produced the returned field.
An early stop can leave it below the requested final beta.

```python
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl

rho, info = top3d(12, 4, 6, 0.4, 3.0, 1.6, 0.5,
                  projection=True, return_info=True)
mesh = voxel_to_stl(rho, preserve_boundaries=True,
                    projection_beta=info["projection_beta"])
```

Use the returned physical densities at full precision. Pass the same
`obstacle_mask` and `solid_mask` to the exporter if used in the solve.
Unmarked cells are considered free, even at density zero or one.
For a saved frame use its matching `beta_history` entry. A density
array alone does not identify the projection or the masks.

The option keeps the original grid, requires level 0.5 and disables
Laplacian smoothing. Explicit smoothing and upscaling are incompatible.
It retains the physical intersections on edges touching a mask or the
exterior padding. Mesh volume can change. See the
[measurements and limitations](verification/output-quality.md#boundary-preserving-stl-comparison).

## Independent output checks (development)

```python
from pytopo3d.core.quality import assess_design

report = assess_design(rho, volfrac=0.4, penal=info["penal"], obstacle_mask=~inside,
                       threshold=0.5, stl_path=None)
print(info["stop_reason"], report["binary"]["status"], report["flags"])
```

For custom problems also supply the same `force_field`, `support_mask`
and `solid_mask`. Pass `use_gpu=True` to request CuPy and set `stl_path`
to the actual exported file to check it. See [report fields and
limitations](verification/output-quality.md) and the [complete
example](../examples/11_output_quality.py). These additions require
the development checkout. The 0.4.0 package predates them.
