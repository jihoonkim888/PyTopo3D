# Python API

Run `python -m pip install pytopo3d==0.8.0` for the
[accelerator settings](verification/acceleration.md). For the problem-based API, see [research workflows](research.md).
For the development checkout see [preflight, solid candidates and mesh studies](verification/solid-design.md).
The following sections cover the array interface.

Start with the [working cantilever](quickstart.md). The array solve function is [pytopo3d.core.optimizer.top3d](../pytopo3d/core/optimizer.py).

```python
topo.top3d(nelx, nely, nelz, volfrac, penal, rmin, disp_thres,
      obstacle_mask=None, force_field=None, support_mask=None,
      tolx=0.01, maxloop=2000, save_history=False, history_frequency=10,
      use_gpu=None, *, return_info=False, matrix_free=None, convergence_steps=3, solid_mask=None,
      preserve_loads=None, preserve_supports=False,
      projection=False, projection_beta=16.0, beta_continuation=True,
      penal_continuation=False, continuation_interval=50,
      nodal_forces=None, fixed_dofs=None, young_modulus=1.,
      poisson_ratio=.3, pitch=1., callback=None, initial_guess=None,
      gain_tolerance=None, gain_steps=50, cuda_graph=False, metal_preconditioner=False,
      cuda_graph_fallback=False, cuda_kcycle=False, cuda_solver_fallback=True,
      acceleration="auto", solver=None)
```

| Argument | Meaning |
|---|---|
| nelx, nely, nelz | Positive element counts in x, y, z. Cubic elements with z up. |
| volfrac | Positive upper limit at most 1, relative to the available cells. |
| penal, rmin | SIMP exponent at least 1 and positive filter radius in grid units. Radius at most 1 gives identity filtering. |
| disp_thres | Required display compatibility value in [0, 1]. This does not threshold the returned densities. `topo.draw` always uses 0.5. |
| obstacle_mask | Boolean array of shape (nely, nelx, nelz). True excludes a cell from the design. |
| support_mask | Same shape and dtype. True fixes the eight corners of that cell in all three translations. None clamps the x = 0 face. |
| force_field | Finite real array of shape (nely, nelx, nelz, 3). A cell force [Fx, Fy, Fz] is shared equally among its eight nodes. None loads each far bottom edge node in negative z. |
| nodal_forces, fixed_dofs | Optional arrays of shape (nely+1, nelx+1, nelz+1, 3). Use one representation per condition. Nodal input needs explicit material pads. |
| pitch, young_modulus, poisson_ratio | Edge length, modulus in force per squared length and Poisson ratio. Defaults 1, 1, 0.3. |
| callback | Optional function receiving a snapshot including a copy of physical density at each evaluated state. |
| initial_guess | Density array [y, x, z] in [0, 1] to start near. None starts from an even layout. With projection it is read as the density before the projection. New in 0.7.0. See [starting from another design](research.md#start-from-another-design). |
| preserve_loads | None selects True for cell forces and False for explicit nodal forces. Keep all nonzero force cells full, or the available cells along the default line load. |
| preserve_supports | False by default. True reserves the supplied support cells, or the available layer at x = 0 for the default clamp. |
| solid_mask | Boolean [y,x,z] cells reserved at density one within the same volume budget. |
| projection, projection_beta | Opt into a smooth tanh projection. Target sharpness is in [1, 16]. |
| beta_continuation | With projection enabled, start at 1 and double up to the target. False uses fixed beta from state zero. |
| penal_continuation | Independently ramp the SIMP power from 1 to penal in four equal increments. |
| continuation_interval | Positive update count between stages. Both ramps share the same clock. |
| tolx, maxloop | Maximum accepted change per update and total update budget, including continuation. With projection the larger of the design and physical density changes is used. |
| convergence_steps | Positive integer. Require this many consecutive changes at or below `tolx` in the final stage (default 3). Set to 1 to reproduce the previous stopping rule. |
| gain_tolerance, gain_steps | Default None and 50. With `gain_tolerance=0.001` a run also stops once the last 50 updates of the final stage lowered the compliance by at most 0.1%. See [stopping on a small gain](verification/stopping.md#stop-on-a-small-gain). |
| acceleration | Default `"auto"`. Use `"cpu"`, `"cuda"` or `"metal"` to require a device. See [selection and replay](matrix-free.md). |
| solver | Optional `topo.SolverSettings(method="standard")` for a reference run. See the [solver controls](matrix-free.md) for research comparisons. |
| use_gpu | Legacy choice. False fixes CPU, True requires CUDA and CuPy. Omit for automatic selection. The density is a NumPy array. |
| matrix_free | Default None selects the [matrix-free solver](matrix-free.md) on both devices, like True. False assembles the stiffness matrix, for a direct CPU solver or Jacobi CG on CUDA. `info["solver"]` names the one that ran. |
| cuda_graph | Replay multigrid operations on matrix-free CUDA. Default False with legacy flags. |
| cuda_kcycle | K-cycle with double-precision checks and CUDA retries. Only for single-device matrix-free OC. Default False with legacy flags. |
| cuda_solver_fallback | Allow an accelerated solver to repeat a rejected linear solve with standard CUDA. Default True. Set False with `cuda_kcycle=True` to stop on the first rejection. |
| cuda_graph_fallback | With graphs enabled, allow ordinary CUDA when capture is unsupported. Default False. The result records the reason per device. |
| metal_preconditioner | Experimental Apple GPU smoothing with matrix-free CPU CG. Default False. Requires PyTorch with MPS shader support. |

## Interpret the result

The default return is the physical density `rho[y, x, z]`. With
`return_info=True` or `save_history=True`, unpack `rho, info`.
Both request one final objective evaluation.

| Field | Interpretation |
|---|---|
| solver | Backend actually used. Require "CuPy" for a GPU comparison. |
| stop_reason | `converged` means the stopping rule was met, including at the last allowed update. `settled` means that more updates hardly helped, as set by `gain_tolerance`. `maxloop` means the budget expired first. A completely prescribed design is evaluated at step zero. |
| stable_steps, convergence_steps | Current and required counts. Both appear in callback states too. The counter is zero at initialization and at stage transitions. Any larger change resets it. |
| fixed_design | True when prescribed material exhausts the budget. No free update is needed and `stable_steps` stays zero. |
| iterations, change | Completed updates and final stopping measure. |
| compliance | Elastic work at the returned density. Compare only like loads, supports and material models. |
| volume_fraction | Mean physical density over available cells. A slack bound can be valid. |
| connectivity | Final face connectivity at density 0.5, including missing load nodes, lost support patches and load paths. |
| preserve_loads, preserve_supports | Active automatic material reservations. |
| filter_capacity | With obstacles and projection or solids, connectivity at cutoff 0.5 if every free variable were one. |
| residual | Relative equilibrium residual at the last evaluated state. |
| final_stage, projection_beta, penal | Whether the last stage was reached, actual beta (zero for off) and actual power. |
| solid_elements, free_material_volume | Reserved cell count and remaining material used in free cells. |
| initial_guess | None after an even start or when `fixed_design` is true. Otherwise a record of the array and state zero, described below. |

Set `save_history=True` to add `density_history`, `iteration_history`,
`beta_history`, `penal_history`, `volume_history`, `change_history`, `stable_steps_history`
and `compliance_history`. Each index refers to one state. State zero
and the final state are included, as are all stage transitions. Save less frequently with a larger
`history_frequency` to reduce host memory use. Invalid dimensions, masks and force shapes
raise `ValueError`. For a failed solve catch `OptimizationError`. The
`iterations` field in `error.history` identifies the failed state. Only
successful earlier snapshots are available, and only with `save_history=True`.

The `initial_guess` record holds the `sha256` of the array as passed and
its `input_volume_fraction` over available cells. `obstacle_intrusions`
and `missing_solid_cells` count the cells that were cleared and filled,
as in `topo.evaluate`. `volume_fraction` belongs to state zero. `scale`
is the factor on the design variables that keeps state zero within the
volume limit, or 1 if none was needed.

To start from a projected array result, do not pass `rho` itself. Recover
the density before the projection with the beta of the returned state.

```python
import pytopo3d as topo
from pytopo3d.core.physical import unproject

rho, info = topo.top3d(12, 4, 6, 0.4, 3.0, 1.5, 0.5, projection=True, return_info=True)
start = unproject(rho, info["projection_beta"])
lighter, info = topo.top3d(12, 4, 6, 0.3, 3.0, 1.5, 0.5, projection=True,
                           beta_continuation=False, initial_guess=start, return_info=True)
print(info["initial_guess"])
```

## Draw the result

```python
topo.draw(problem, design=None, *, info=None, view=(-55, 28), theme="auto")
```

The call returns a `Drawing`. A notebook shows it, and `save` writes PNG,
HTML or GIF. For an array result describe the same conditions with
`topo.Problem.from_cells` and pass `rho` and `info`. A `Result` needs only
`result.draw()`. Without a design you see the conditions alone. Neither
input is changed. The option names, the marks and the difference from the
STL are in [drawing](drawing.md). `topo.draw` is new in 0.7.0.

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
import pytopo3d as topo

inside = topo.stl_to_design_space("examples/beam.stl", pitch=1.0)
ny, nx, nz = inside.shape
rho, info = topo.top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5,
                  obstacle_mask=~inside, return_info=True)
assert not rho[~inside].any()
mesh = topo.voxel_to_stl(rho, level=0.5, smooth_mesh=False)
```

The importer sends 20 lines through every cell along each axis. A cell counts if
one of them passes through the part there, so also if the part fills only some of
it. Thin walls stay, but a rod thinner than a quarter of the pitch can be missed.
Cavities stay empty. The cells are centered at whole multiples of the pitch, so a
16 × 4 × 8 bounding box at pitch 1 gives a 17 × 5 × 9 grid here. Derive counts
from the mask. An opening wider than a cell in the top or bottom raises an error.
A missing side wall counts as closed.
Keep the original mesh, pitch and transform if coordinates matter.
Use this default loading only if the fixed face and loaded edge touch
material. See [custom boundaries](../examples/08_bracket.py) for an
example that supplies both arrays. An STL cannot specify supports or loads.

## Several loads, limits and rules for the shape

`topo.optimize` takes a `Problem`. Beyond one load and one volume a problem can
hold the following. These problems use MMA. Set `use_gpu=True` in
`OptimizationSettings` for matrix-free CUDA elasticity. An optional
`cuda_devices=(0, 1)` shares independent loads between two visible devices.
For MMA only, `cuda_fused_cg=True` explicitly requests fused CG for
the loads and adjoints. This is a legacy switch. For a comparison that must
use this solver throughout, set `cuda_solver_fallback=False` as well.
Inspect `result.info["cuda_fused_cg"]` for the target, accepted solves,
refinements, residuals and retries. When automatic selection keeps standard
CUDA after every initial fused solve required a retry, the initial counters
are in `result.info["cuda_fused_cg_trial"]`. The combination of extrusion, symmetry
and minimum thickness still requires the standard solver.
See [the device and precision choices](matrix-free.md).
The guides on [loads and limits](loads-and-limits.md), [printing](printing.md) and
[own goals](own-goals.md) show it at work.

| Call | Meaning |
|---|---|
| `Problem(domain, volume_fraction=None, material=...)` | Without a volume fraction the design is as light as the limits allow. |
| `Material(E, nu, density=None, strength=None, unit=None)` | Density in g/cm³ for `gravity` and `summary`, strength for the safety factor. With `unit="mm"` the modulus and the strength are in MPa, and a grid in cm or m converts them. `topo.materials` holds a few. |
| `force(..., case="name")`, `pressure(..., case=...)`, `torque(surface, moment, case=...)` | Loads with the same case act together. `case="all"` acts in every case. Either all loads name a case or none does. |
| `cases`, `resultant(about=(0, 0, 0), case="name")` | The nodal forces `[y, x, z, component]` of every case by name, and the force and the moment that those of one case add up to. Both leave the own weight out. |
| `gravity(direction="-z", acceleration=9.80665)` | The own weight, in every case. Forces must be in newtons. |
| `combine_cases("worst")`, `combine_cases("sum", name=weight)` | Make the largest deflection of any case small (default), or the weighted sum of the compliances. |
| `limit_displacement(at_most, where=None, direction=None, case=None)` | No point of the design moves further than this, in one or all cases. `where="load"` bounds the deflection, `where=surface` the mean displacement of a surface, whose cells are then reserved unless `preserve=False`. |
| `minimize(function)`, `limit(function, at_most)` | [Your own goal or limit](own-goals.md). |
| `mirror("xy")`, `extrude("y")` | Both halves along x and along y alike, or one section all along y. The design space has to be alike as well. The solve is not faster. |
| `self_supporting("+z")` | Every cell rests on the layer below, for printing along this direction. |
| `min_thickness(length)` | No branches or walls thinner than this, in domain units, outside reserved cells. |

The deflection is the mean displacement of the loaded points along the load.

`result.info` then has the usual fields and these:

| Field | Interpretation |
|---|---|
| cases | For each case `deflection`, `largest_displacement`, `compliance` and `force` (the sum of the applied forces and the own weight). |
| limits | For each limit `name`, `value`, `at_most` and `met`. A limit counts as met up to 0.1% above its bound. |
| goal, objective | What was minimized and its value. |
| compliance | The largest compliance of any case. |
| stop_reason | `converged` or `settled`, since `gain_tolerance` is 0.001 here unless you set it. `infeasible` means that the run found no design within the limits. |
| returned_update | The update whose design came back. It is the last one unless that broke a limit which an earlier one met. |
| update | `MMA`, the [method of moving asymptotes](verification/general.md). |

`topo.optimize(problem, settings, callback=function)` calls the function in every
update with a dict: `iteration`, `density`, `objective`, `compliance`,
`volume_fraction`, `violation` (of the worst limit, as a share of its bound),
`change`, `stable_steps`, `penal` and `projection_beta`. With a projection the
objective and the compliance there are those of a [slightly thinned copy](verification/general.md#webs-that-hold-together-only-along-edges).
With projection, printing or a thickness rule, some callback values of
`violation` are [estimates](verification/general.md#between-two-comparisons).
Check `info["limits"]` on the returned design.
`logging.getLogger("pytopo3d").setLevel(logging.WARNING)` silences the log.

`topo.evaluate` reports every case under `cases`, puts the hardest one first and
checks the limits on the solid cells. `topo.printability(problem, design,
thickness=None)` counts material in mid-air for six printing directions, closed
hollows and thin places.

## Save a part

`export_part` saves a design as an STL or STEP file trimmed with the part it came from.
Every face and hole that the design reaches comes out as drawn. The other
surfaces show the cells of the grid, and a smaller pitch makes them finer.
`summary` weighs an STL and bends it under the loads of the problem. Both are
new in 0.7.0.

```python
import pytopo3d as topo

part = topo.load_step("bracket.step", pitch=4)  # the part of the guide below
problem = topo.Problem(part, volume_fraction=0.5, material=topo.Material(70000, 0.33))
problem.fix(part.faces("xmin"))
problem.force(part.faces(type="cylinder", radius=6), total=(0, 0, -490))
problem.preserve(part.faces("xmin"), depth=12)
problem.preserve(part.faces(type="cylinder", radius=6), depth=6)
settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)
result = topo.optimize(problem, settings)
result.export_part("bracket-light.stl")
print(result.summary("bracket-light.stl", g_per_cm3=2.7))
```

Reading a STEP file needs `python -m pip install "pytopo3d[cad]==0.8.0"`.
[The guide](lighten-a-part.md#start-with-the-part) makes `bracket.step`. An
existing file is kept and raises `FileExistsError`, so use a new name for every
run. For a density array use `topo.export_part(problem, density, path)` and
`topo.summary(problem, path)`.

A path that ends in `.step` cuts the drawn CAD part once with the design. Its
remaining faces stay exact, so a bolt hole is still a cylinder. Every triangle
of the new surface becomes one flat face. A file with 15,000 of them takes about
16 seconds and 34 MB, and 100,000 are the most. Other programs open and turn such a
file slowly. A larger pitch gives fewer faces, and an STL is quicker to look at. This
needs `pytopo3d[cad]` and a part from `load_step` or `from_cad`, a box, or a CAD solid
or STEP file in `trim_to`. `summary` does not read STEP. Pass it the result, or save
the design as STL as well.

| Argument of export_part | Meaning |
|---|---|
| trim_to | The shape to trim with, as a closed trimesh mesh, a CAD solid or the path of a STEP or STL file. A mesh or STL uses the coordinates of the problem. A CAD solid counts in mm and a STEP file in its own unit, and both are converted. By default a grid from `load_step`, `from_cad` or `load_stl` uses its own part and a `Box` its faces. A problem loaded from a file has lost its part and needs it again. It may be wider than the grid, which gives a design of one layer of cells its width. |
| threshold | Density at which material begins, 0.5 by default. |

Keep at least two cells around a hole. The outer border of a kept region
follows the grid, so a ring of one cell can come out thinner than drawn.
Excluded passages follow the grid too. To cut them exactly, pass the part
without these passages as `trim_to`. Loose pieces that no load or support
touches are left out with a warning. Another warning appears if the file is open
along a line, because the drawn part touches itself there or lies so far from
the origin that an STL rounds its points together. `summary` refuses such a file.
Pass it the result instead.

`summary` returns a dict that prints as a table.

| Key | Meaning |
|---|---|
| design, original | `volume_cm3`, `weight_g` with `g_per_cm3` or `Material.density`, `deflection`, `largest_displacement`, `largest_displacement_at`, `largest_stress`, `largest_stress_at`, and `solver`. With `Material.strength` the design also has a `safety_factor`. The original is the part that the grid came from. A `Box` and a problem loaded from a file have none. With several load cases all but the first two are under `cases`. |
| pieces, outside_original_cm3 | Separate bodies in the file and what lies outside the original. |
| missing_kept_cells | Reserved cells without material, including those that a load reserves. |
| notes | The sentences below the table. |

`deflection` is the displacement of the loaded places along the load, averaged by force.
It is absent if the forces point in different directions. The analysis takes
every cell of the problem as full or empty. The stress is the von Mises stress away
from supports and loads, see [how far to trust it](strength.md#how-far-to-trust-the-number).
`topo.stress(problem, design, *, case=None)` returns it for every node.
`topo.evaluate(..., stl_path=...)` compares an STL with the cells. A trimmed part
differs from them along its faces on purpose, so check it with `summary`. The
[study of saved parts](verification/parts.md) compares both functions with
finer grids and with tetrahedra.

## Boundary-preserving STL export

For a projected solution, use the beta that produced the returned field.
An early stop can leave it below the requested final beta.

```python
import pytopo3d as topo

rho, info = topo.top3d(12, 4, 6, 0.4, 3.0, 1.6, 0.5,
                  projection=True, return_info=True)
pads = topo.resolve_solid_mask(rho.shape)
mesh = topo.voxel_to_stl(rho, "part.stl", preserve_boundaries=True,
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
import pytopo3d as topo

report = topo.assess_design(rho, volfrac=0.4, penal=info["penal"], solid_mask=pads,
                       threshold=0.5, stl_path="part.stl")
print(topo.verification_summary(report, info["stop_reason"], require_stl=True))
print(report["binary"]["status"], report["stl"]["status"], report["flags"])
```

On this small cantilever both reanalyses solve, but the gray and
volume screens fail. See [measured values](verification/output-quality.md#automatic-load-preservation).
This snippet continues the projected export above. The assessment uses
the supplied densities as they are. For custom problems include the original
`force_field`, `support_mask`, `obstacle_mask` and resolved `solid_mask`.
Next to `nodal_forces` and `fixed_dofs` a `body_force=(0, 0, -7.7e-5)` adds the
weight of the material, here of steel in N/mm³.
For custom STL levels pass the matching `threshold` to both checks.
For geometry alone call `inspect_stl("part.stl", rho.shape, solid_mask=pads)`
from `pytopo3d.core.quality` with the same boundary inputs. Pass `use_gpu=True` to request CuPy and set `stl_path`
to the actual exported file to check it. See [report fields and
limitations](verification/output-quality.md) and the [complete
example](../examples/11_output_quality.py). These additions require
PyTopo3D 0.5.0 or later.
