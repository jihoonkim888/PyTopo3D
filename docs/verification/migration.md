# Migration notes

## From 0.8.0 to 0.9.0

- The defaults for optimization, clamping and contour export stay the same.
  Reserving a mounting layer with `fix(..., preserve=True)` changes the
  problem and consumes material. Save it as a new problem.
- `evaluate` can now report a failed limit on a supplied continuous density,
  a different sampled STL or its enclosed volume even when the thresholded
  field passes. Check `report.failed_limits` as well as `report["flags"]`.
  A user limit must return a finite value on every representation tested.
  In 0.9.0 the first such failure outside a passing cell check emits a
  `UserWarning`. The automatic device selection notice from 0.8.0 has expired.
- For automatic MMA runs save the execution settings along with the
  installed version. A replay may contain a `standard_after` update for
  fused CG. Older PyTopo3D versions cannot replay this new switch.
  See [solver checks](solver-checks.md) and [solid design checks](solid-design.md).

## From 0.7.0 to 0.8.0

- Omitting the device now selects `acceleration="auto"` for optimization.
  Pin `use_gpu=False` to keep the earlier CPU path or `use_gpu=True` for
  standard CUDA. In MMA, `acceleration="cpu"` can still reuse work between
  loads and adjoints. Use `use_gpu=False` when you need the legacy settings.
  Old settings files retain their device and solver choices.
  Save `result.execution.to_settings().to_dict()` when repeating a new run.
  [Selection and replay](../matrix-free.md) covers deployment and research settings.
  In 0.8.0 only, the first automatic device choice in a process emits a
  `UserWarning`. Specify the device to avoid the notice. In the CLI,
  use `--acceleration cpu` for CPU or `--gpu` for the earlier CUDA path.
  To reproduce a published result exactly, keep the original package,
  settings, dependencies and device. The selected solver alone cannot
  guarantee identical results on another machine.
- The deprecated `pytopo3d.visualization` module has been removed.
  Use `topo.draw(problem)` to show the conditions and
  `topo.draw(problem, result).save("design.png")` for the optimized design.
  See [drawing and animation](../drawing.md) for HTML and GIF output.
- Verification checks an explicit volume bound on the density and on
  its solid cells, including problems with no other constraints. A part
  can lose its verified status after thresholding even if its volume
  changes by less than the 2% screening threshold. The limit tolerance
  remains 0.1%. This check leaves the optimization and its stop reason
  unchanged. A failed limit now prevents a verified verdict even if it
  falls within the 2% change screen. Check the exported part separately.
  See [reading a report](../research.md).
- The extras `pytopo3d[dev]` and `pytopo3d[validation]` no longer exist. pip only
  warns about that and goes on without their packages. In a checkout, use pip 25.1
  or later and run `python -m pip install . --group notebooks` for Jupyter, or
  `python -m pip install . --group validation` for scikit-fem and TetGen. Anywhere
  else, install `jupyterlab`, or `scikit-fem` and `tetgen`, by name.
- A problem with limits and a projection, a printing direction or a minimum thickness
  can return another design if the run ends beyond a limit, as with a small `maxloop`.
  It now goes back only to a design that was
  [measured within the limits](general.md#between-two-comparisons). A run that ends
  within its limits returns the same design after the same updates. It takes more
  solves, 5% on average in small problems and 15% to 60% in short runs with a limit on
  the deflection. In callbacks `violation` changes in some updates.

## From 0.6.1 to 0.7.0

- The CPU no longer uses a direct solver by default. `matrix_free=None` now
  selects a [matrix-free solver](../matrix-free.md#on-the-cpu). In the
  [recorded comparisons](cpu-matrix-free.md) no thresholded design changed, and
  one of twelve benchmarks took one update less. To repeat an earlier CPU run
  with the same arithmetic, pass `matrix_free=False` or `--assembled`.
- `matrix_free=True` and the CLI options `--matrix-free` and `--assembled` no
  longer require a GPU request.
- `topo.OptimizationSettings.load(path)` selects the direct solver for CPU runs
  of 0.6.1 and earlier, which used it. A stored `matrix_free=false` stays as it
  is. When you move such settings to a GPU, `replace(settings, use_gpu=True,
  matrix_free=None)` selects the default CUDA solver.
- PyPardiso is no longer installed by default. With `matrix_free=False` an
  existing installation is still used. To add it on x86-64, install
  `pytopo3d[pardiso]`.
- `pytopo3d[cad]` now installs only `cadquery-ocp`, the kernel that reads STEP.
  A script that draws parts with CadQuery needs it by name, as in
  `python -m pip install "pytopo3d[cad]" cadquery`.
- `settings.to_dict()` records `matrix_free=true` for the default on the CPU
  too, so that a replay does not depend on the default of a later release.
- `topo.stl_to_design_space` and `--design-space-stl` now send lines through
  every cell instead of marking cells along the surface and filling between
  them. Closed cavities stay empty. All cells of `examples/beam.stl` and of the
  bracket in example 08 are the same. A round or slanted part gains cells that it
  only reaches at a corner, 3% for a ball of 20.6 mm at 1 mm pitch. A face on the
  border of two cells no longer adds the cells beyond it, which it did or not
  depending on its position. `examples/quality/pedestal.stl` has many such faces
  at pitch 2 and loses 2.3%. A grid can be a cell smaller along an axis for the
  same reason, or if only a sharp tip reaches into its last layer. So take the
  counts from the mask. An opening wider than a cell in the top or bottom raises
  an error where only a shell of cells came back before.
- Loads on slanted and round faces of a STEP or CAD part, and on faces between
  two planes of the grid, now spread over all eight nodes of each cell that the
  face crosses. Every share acts where the face is, no longer up to half a cell
  in front of it. The cells that such a load
  reserves now form one layer. Before, a round face could leave gaps where two of
  them only shared an edge. A design with such loads can change, and the first of
  them in a program brings a notice. Loads on grid planes and all supports stay
  the same.
- A saved problem with load cases, limits, own weight, rules for the shape, a
  density or a strength has the schema `pytopo3d.problem/2`. Earlier versions
  cannot read it. Other problems keep schema 1 and their fingerprint.
- The first CPU solve that does not name a solver gives a notice. So do the first STL
  design space and the first load on such a CAD face. The two notices of 0.6.0, on
  the stopping rule and on STL smoothing, have retired. Both defaults stay.

## From 0.5.0 to 0.6.0

- A free design now needs three consecutive final-stage updates within
  `tolx`. Earlier results, update counts and termination at a tight budget
  can change. Set `convergence_steps=1` in `top3d` or `OptimizationSettings`,
  or pass `--convergence-steps 1` in the CLI, for the old behavior. For saved
  JSON files `topo.OptimizationSettings.load(path)` assumes one update if
  the key is missing. When unpacking an old dictionary yourself, set the
  key explicitly.
  A prescribed design still needs zero updates. See the
  [stopping study](stopping.md) for the original comparison and new controls.

- Use `import pytopo3d as topo`. The previous submodule imports and
  positional `top3d` calls remain available. See the [new problem API](../research.md).
- **STL smoothing is now off by default** in Python and the CLI. To replay
  the old standard export set `smooth_mesh=True` in `voxel_to_stl`, or
  use `--smooth-stl`. Boundary interpolation still requires smoothing off.
  This changes the exported file and may change CLI verification outcomes.
  Changing the export option alone leaves the optimized densities unchanged.
- `topo.stl_to_design_space` keeps the old grid, which also counts cells that
  the part covers in part. The new `topo.load_stl` samples centres from the minimum bounding corner.
  These methods can produce different grids, volumes and supports. Avoid
  mixing an earlier mask or density with a new grid.
- Grid checks now flag a change in sampled occupancy when the original
  density is available. `topo.evaluate` also checks the closed STL volume. Keep the problem manifest with the output.
  STL alone cannot recover its units or the problem constraints.

- CPU remains the default. `use_gpu=True` and `--gpu` now select the
  [matrix-free solver](../matrix-free.md). Add `matrix_free=False` or
  `--assembled` to reproduce assembled CUDA. GPU requests now fail if
  CuPy or CUDA is unavailable. Omit the request to use CPU.
  Reanalysis has an independent backend selection. Different arithmetic
  can change the stopping update or topology.
- `topo.OptimizationSettings.load(path)` preserves explicit GPU selections.
  A GPU record without `matrix_free` replays as assembled. On CPU, the
  old `matrix_free=false` default loads as `None`. It selects no CUDA
  solver until you request a GPU.
  New settings use `None` for automatic selection. With
  `settings.to_dict()`, GPU runs record the selected solver and automatic
  CPU runs leave the CUDA choice open. To change devices and select the
  new default, use `replace(settings, use_gpu=..., matrix_free=None)`
  from `dataclasses`. When unpacking a legacy GPU dictionary directly,
  set `matrix_free=False` explicitly. Use booleans for both switches.
  Integer flags such as `use_gpu=1` are rejected.
- Physical density filtering now bounds roundoff at 0 and 1 on all
  backends. The research API accepts stored densities up to 1e-12
  outside those bounds and clips a copy before mask checks and export.
  Excluded and prescribed solid cells still require exactly 0 and 1
  respectively after bounding.
- On the first use of the new stopping rule or default standard STL
  treatment, 0.6.0 emits a separate warning for each change. The 0.5.0
  load preservation notice has retired. The load pads remain enabled.

## From 0.4.0 to 0.5.0

**The design space changed.** Version 0.5.0 reserves material
under loads by default. Results can change for otherwise identical calls.
The OC rule, array order and return shape are unchanged. New options are
keyword-only. For a 0.4.0 comparison in 0.5.0, set
`preserve_loads=False` in Python or pass `--no-preserve-loads` on the CLI.
Keep `preserve_supports`, `projection` and `penal_continuation` off and
`solid_mask=None`. The 0.4.0 package itself has none of these keywords.

A one-time `UserWarning` on the first solve with automatic load
preservation explains this change. If your test suite treats warnings
as errors, explicitly handle that warning. Each input cell with any
nonzero force component is reserved, even if its corners are constrained
or contributions cancel during assembly. Only nonzero loads on free
degrees of freedom count in the load path check.

For new designs check the combined budget, especially for a force spread
over much of the grid. Include the automatic pads when exporting a
projected surface and assessing its geometry. The CLI does this for you.
The [Python example](../../examples/11_output_quality.py) demonstrates
the same steps. Code that enumerates `info` fields must allow additional
diagnostics and per-state lists.
Check the actual power at early stops. Keep prior STL files if comparing
cavities, because repair now preserves the orientation of interior shells
when removing degenerate faces. See the [API](../python-api.md) and
[output study](output-quality.md).

The [boundary-preserving export](../python-api.md#boundary-preserving-stl-export)
is opt-in. Existing exports retain their smoothing defaults. With the new
option, omit smoothing or explicitly disable it. For comparisons keep both
files unsmoothed and use the same projected physical field and masks.

The CLI checks the file it actually saved. Default Laplacian smoothing
can remove load pads at corners, even on a fully dense grid. For an
unsmoothed comparison use `--export-stl --no-smooth-stl --verify`.
Enabling verification alone leaves the exported geometry unchanged.

Runtime errors exit with code 1. A numerical optimization failure records
the failed state in `metrics.json`. Invalid command syntax exits with 2.
With `--verify`, a capped run or a failed output check exits with 3 after
saving the results. Check the recorded solver and residuals. GPU iteration
limits and floating-point differences can affect reanalysis on difficult
binary geometries.

# Moving from 0.3.1 to 0.4.0

See the [external comparison](top3d.md) for a documented difference in the
final topology on the official 30 × 10 × 2 Top3d example.
Keep the old package, input files and results when comparing historical runs.
Use a new results directory for each version.

## Which designs should be rerun?

1. Recheck **GPU** runs, especially near boundaries. Both sensitivities now
   use the transpose of the normalized density operator (#32).
2. Recheck **obstacles and STL cutouts** on either backend. The volume
   derivative excludes masked physical cells (#31). This also fixes
   compliance derivatives for p = 1 at masked cells. JSON obstacles use
   cell centres instead of truncating coordinates and radii. Compare the
   masks before comparing designs. To isolate the solver change, pass the
   same saved boolean mask to both API versions.
3. Recheck earlier **history** analyses. Older records paired a new design
   with the preceding compliance and put zero in the first frame. Recompute
   compliance from each density or regenerate the history.
4. All designs can move slightly. The self-distance of each filter entry
   is now zero. The OC multiplier search scales with the gradient, uses the
   feasible side of the bracket and evaluates physical volume via its exact
   linear derivative. An inactive volume constraint can leave unused material.
   Compare objectives, volume and change as well as density fields.

## Python API

The positional signature and default density-only return are preserved.
Use this small example to record the actual solver and stop condition.

```python
import pytopo3d as topo
import pytopo3d.core.optimizer

try:
    rho, info = topo.core.optimizer.top3d(12, 8, 6, .3, 3., 3., .5, return_info=True)
except topo.core.optimizer.OptimizationError as error:
    print(error.history["iterations"])
    raise

print(info["solver"], info["stop_reason"], info["compliance"])
```

* Use `return_info=True` for a summary or `save_history=True` for a summary
  plus all requested snapshots. Both perform one final evaluation. State 0
  represents the initial design. A final off-cadence frame is included once.
  The summary names `converged` (maximum design change <= tolx) or `maxloop`.
  Neither is a proof of optimality. On numerical failure, catch
  `OptimizationError` for the last saved snapshots, if requested. On failure,
  `error.history` reports `stop_reason="failed"`, the failed state index
  in `iterations` and any requested history lists. The final objective
  and other success-only fields are unavailable.
* Use positive integral grid sizes, maxloop and history frequency, finite
  0 < volfrac <= 1, penal >= 1, rmin > 0, tolx >= 0 and 0 <= disp_thres <= 1.
  Radii at most 1 implement identity filtering. Use ordinary float64 force
  scales for which stiffness, displacement and squared work are representable.
* Use boolean masks shaped (nely, nelx, nelz). Inspect integer masks before
  casting. Use None for the default clamp. Empty explicit supports, empty
  designs, zero effective loads and loads on excluded elements now raise.
  Every loaded node and at least one supported node must touch designable
  material. This local check cannot certify connectivity or stability.
  Arbitrary STL domains may require custom loads and supports via Python.
* Low-level OC callers must pass the exact unguarded derivative of the
  **total** physical volume, zero on obstacles. Do not add a division offset.
  OC raises `ValueError` when the move limit makes the volume target
  unreachable.
* In 0.4.0, an incomplete CuPy installation raised an error and a
  missing installation triggered a logged CPU fallback. In 0.6.0 either
  condition raises an error for the requested GPU solver.

## CLI and geometry

* A repeated experiment name now gets a numeric suffix. Read the actual
  path printed by the CLI. Pass a plain .npy filename to --output.
  config.json records effective dimensions, options and dependency versions.
  metrics.json records solver, stop reason, final compliance and volume.
  An explicitly requested export or animation failure gives nonzero exit.
* Use a JSON object with an obstacles list. Centres use fractions of each
  extent in x,y,z order. Shapes include cells whose centres lie on or inside
  the boundary. An obstacle covering no cells raises an error. An empty
  list is valid. Save masks if subsequent comparisons require exact geometry.
* Regular STL export uses unit grid coordinates, cell centre i + 0.5 and
  outward winding. Smoothing can shrink features. Use --no-smooth-stl for
  comparison. Use a nonnegative integer for `padding` and a positive integer
  or `None` for `upscale_factor`. Upscaling interpolates linearly between
  samples. STL import does not preserve CAD units, origin or an inverse transform.
  Inversion only complements the voxelized bounding box.
* `voxel_to_stl_tpms(data)` now returns a mesh and leaves the working
  directory untouched. To request the old file outputs, call
  `voxel_to_stl_tpms(data, "gyroid_with_shell.stl", plot_mapping=True)`.
  This also writes `stromberg_mapping.png` in the working directory.
  Explicit outputs can replace files. Use a separate directory per run.
* TPMS is an illustrative gyroid and shell construction. Its threshold and
  thickness mapping can turn low densities into solid features. It has
  **no volume or stiffness equivalence guarantee**. Check the exported
  geometry separately before using it for downstream work.
