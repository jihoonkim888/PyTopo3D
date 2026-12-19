# Python API for the development checkout

For the installed 0.5.0 release, see the [versioned reference](https://github.com/jihoonkim888/PyTopo3D/blob/v0.5.0/docs/python-api.md).

Start with the [working cantilever](quickstart.md). The public solve
function is [pytopo3d.core.optimizer.top3d](../pytopo3d/core/optimizer.py).

```python
top3d(nelx, nely, nelz, volfrac, penal, rmin, disp_thres,
      obstacle_mask=None, force_field=None, support_mask=None,
      tolx=0.01, maxloop=2000, save_history=False, history_frequency=10,
      use_gpu=False, *, return_info=False, convergence_steps=3, solid_mask=None,
      preserve_loads=True, preserve_supports=False,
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
| preserve_loads | True by default. Keep all nonzero force cells full, or the available cells along the default line load. |
| preserve_supports | False by default. True reserves the supplied support cells, or the available layer at x = 0 for the default clamp. |
| solid_mask | Boolean [y,x,z] cells reserved at density one within the same volume budget. |
| projection, projection_beta | Opt into a smooth tanh projection. Target sharpness is in [1, 16]. |
| beta_continuation | With projection enabled, start at 1 and double up to the target. False uses fixed beta from state zero. |
| penal_continuation | Independently ramp the SIMP power from 1 to penal in four equal increments. |
| continuation_interval | Positive update count between stages. Both ramps share the same clock. |
| tolx, maxloop | Tolerance on maximum design change and, with projection, physical change. The total update budget includes continuation. |
| convergence_steps | Positive integer. Require three consecutive qualifying updates in the final stage by default. Set to 1 to recover the previous rule. |
| use_gpu | Request CuPy. Check the reported solver. The returned density is a NumPy array on both paths. |

## Interpret the result

The default return is the physical density `rho[y, x, z]`. With
`return_info=True` or `save_history=True`, unpack `rho, info`.
Both request one final objective evaluation.

| Field | Interpretation |
|---|---|
| solver | Backend actually used. Require "CuPy" for a GPU comparison. |
| stop_reason | `converged` means the [stopping condition](verification/stopping.md) held, even on the last allowed update. `maxloop` means the budget expired first. |
| stable_steps, convergence_steps | Current and required counts. Stage transitions and changes above tolerance reset the count. |
| fixed_design | True when reserved material exhausts the budget. The prescribed field is evaluated without free updates. |
| iterations, change | Completed updates and final stopping measure. |
| compliance | Elastic work at the returned density. Compare only like loads, supports and material models. |
| volume_fraction | Mean physical density over available cells. A slack bound can be valid. |
| connectivity | Final face connectivity at density 0.5, including missing load nodes, lost support patches and load paths. |
| preserve_loads, preserve_supports | Active automatic material reservations. |
| filter_capacity | With obstacles and projection or solids, connectivity at cutoff 0.5 if every free variable were one. |
| residual | Relative equilibrium residual at the last evaluated state. |
| final_stage, projection_beta, penal | Whether the last stage was reached, actual beta (zero for off) and actual power. |
| solid_elements, free_material_volume | Reserved cell count and remaining material used in free cells. |

Set `save_history=True` to add `density_history`, `iteration_history`,
`beta_history`, `penal_history`, `volume_history`, `change_history`, `stable_steps_history` and `compliance_history`. Each index refers to one state. State zero
and the final state are included, as are all stage transitions. Save less frequently with a larger
`history_frequency` to reduce host memory use. Invalid dimensions, masks and force shapes
raise `ValueError`. For a failed solve catch `OptimizationError`. The
`iterations` field in `error.history` identifies the failed state. Only
successful earlier snapshots are available, and only with `save_history=True`.

## Load and support material

The default changed after 0.4.0. A force on a cell reserves that cell at
density one. Overlaps with support cells or user solids count once. The
budget remains `volfrac * count(~obstacle_mask)`. A request that exceeds
the budget raises `ValueError`. If exactly exhausted, the fixed field can
converge at zero updates even when the load patch is isolated.

Use `preserve_loads=False` for historical comparisons or when a distributed
force should leave the source cells free to change. The force still applies.
Supply `solid_mask` independently for a larger mounting interface. Explicit
pads must avoid obstacles. The implicit edge and face footprints include
only available cells. See the [migration guide](verification/migration.md).

`top3d` checks face connectivity on the final grid even without history.
Warnings identify missing load paths, detached regions or lost support
patches. A supported patch can retain contact at just part of its surface.
Use `preserve_supports=True` if that entire footprint must remain solid.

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

## Boundary-preserving STL export

For a projected solution, use the beta that produced the returned field.
An early stop can leave it below the requested final beta.

```python
from pytopo3d.core.optimizer import top3d
from pytopo3d.core.preservation import resolve_solid_mask
from pytopo3d.utils.export import voxel_to_stl

rho, info = top3d(12, 4, 6, 0.4, 3.0, 1.6, 0.5,
                  projection=True, return_info=True)
pads = resolve_solid_mask(rho.shape)
mesh = voxel_to_stl(rho, "part.stl", preserve_boundaries=True,
                    projection_beta=info["projection_beta"], solid_mask=pads)
```

Use the returned physical densities at full precision. Pass the same
`obstacle_mask` and the full set of solids to the exporter. For a custom
problem pass the original `force_field`, `support_mask`, `obstacle_mask`,
`solid_mask` and preservation switches to `resolve_solid_mask`.
Unmarked cells are considered free, even at density zero or one.
For a saved frame use its matching `beta_history` entry. A density
array alone does not identify the projection or the masks.

The option keeps the original grid, requires level 0.5 and disables
Laplacian smoothing. Explicit smoothing and upscaling are incompatible.
It retains the physical intersections on edges touching a mask or the
exterior padding. Mesh volume can change. See the
[measurements and limitations](verification/output-quality.md#boundary-preserving-stl-comparison).

## Independent output checks

```python
from pytopo3d.core.quality import assess_design, verification_summary

report = assess_design(rho, volfrac=0.4, penal=info["penal"], solid_mask=pads,
                       threshold=0.5, stl_path="part.stl")
print(verification_summary(report, info["stop_reason"], require_stl=True))
print(report["binary"]["status"], report["stl"]["status"], report["flags"])
```

On the small SciPy cantilever both reanalyses solve, but the gray and
volume screens fail. See [measured values](verification/output-quality.md#automatic-load-preservation).
This snippet continues the projected export above. The assessment uses
the supplied densities as they are. For custom problems include the original
`force_field`, `support_mask`, `obstacle_mask` and resolved `solid_mask`.
For custom STL levels pass the matching `threshold` to both checks.
For geometry alone call `inspect_stl("part.stl", rho.shape, solid_mask=pads)`
from `pytopo3d.core.quality` with the same boundary inputs. Pass `use_gpu=True` to request CuPy and set `stl_path`
to the actual exported file to check it. See [report fields and
limitations](verification/output-quality.md) and the [complete
example](../examples/11_output_quality.py). These additions require
PyTopo3D 0.5.0 or later.
