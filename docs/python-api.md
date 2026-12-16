# Python API for PyTopo3D 0.4.0

Start with the [working cantilever](quickstart.md). The public solve
function is [pytopo3d.core.optimizer.top3d](../pytopo3d/core/optimizer.py).

```python
top3d(nelx, nely, nelz, volfrac, penal, rmin, disp_thres,
      obstacle_mask=None, force_field=None, support_mask=None,
      tolx=0.01, maxloop=2000, save_history=False, history_frequency=10,
      use_gpu=False, *, return_info=False)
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
| tolx, maxloop | Stop when the maximum change in design variables is at most tolx or the update budget is spent. Use maxloop=3 and tolx=0.0 for a short run. |
| use_gpu | Request CuPy. Check the reported solver. The returned density is a NumPy array on both paths. |

## Interpret the result

The default return is the physical density `rho[y, x, z]`. With
`return_info=True` or `save_history=True`, unpack `rho, info`.
Both request one final objective evaluation.

| Field | Interpretation |
|---|---|
| solver | Backend actually used. Require "CuPy" for a GPU comparison. |
| stop_reason | `converged` means the update met the change tolerance. `maxloop` means the budget was reached. |
| iterations, change | Completed updates and final maximum design change. |
| compliance | Elastic work at the returned density. Compare only like loads, supports and material models. |
| volume_fraction | Mean physical density over available cells. A slack bound can be valid. |

Set `save_history=True` to add `density_history`, `iteration_history`
and `compliance_history`. Each index refers to one state. State zero
and the final state are included. Save less frequently with a larger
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
