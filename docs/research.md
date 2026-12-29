# Define, solve and check a problem

Install the package with `python -m pip install pytopo3d==0.8.0`. The
[migration guide](verification/migration.md) covers what changed since
earlier versions. See the [quickstart](quickstart.md) for the array API.

The development checkout adds [checks before optimization and after export](verification/solid-design.md).
It can keep a mounting surface, propose a separate connected part and check
the same file against several loads on successively finer grids.

PyTopo3D [chooses the optimization device automatically](matrix-free.md).
Use `acceleration="cpu"` or `"cuda"` in `OptimizationSettings` to require one.
The default solver never assembles the stiffness matrix. For a direct
solver on the CPU set `matrix_free=False`. For matrix-free CUDA, pass
`use_gpu=True` to `OptimizationSettings` and to each call to `evaluate` or
`compare`. For assembled CUDA with the OC optimizer, also set `matrix_free=False`.
MMA optimization requires matrix-free CUDA for GPU work. Evaluation calls
default to CPU even for GPU-generated results. For solved solid grids with
displacement or custom limits, `report["limit_solver"]` identifies the separate
recheck. It uses the requested matrix-free backend. With assembled CUDA the
limit recheck uses the CPU direct solver.
Save `result.execution.to_settings().to_dict()` to JSON for replay and
load the file with `topo.OptimizationSettings.load(path)`. A saved
`matrix_free=False` stays in force on another device. To return to automatic
selection from a replay, keep the original `result.settings` if it used auto,
or create new settings with the same physical and optimization parameters.
The evaluation and STL APIs accept roundoff up to 1e-12 outside [0, 1]
and bound these values before checking masks. Larger excursions raise
`ValueError`. The original array stays unchanged.
See the [solver comparison](matrix-free.md) and the [industrial examples](industrial.md).

## Define one physical problem

```python
import numpy as np
import pytopo3d as topo

box = topo.Box(24, 8, 12, pitch=2, origin=(-12, 4, 10), unit="mm")
problem = topo.Problem(box, volume_fraction=.4, material=topo.Material(210000, .3))
root = box.faces("xmin")
tip = box.faces("xmax", where=np.indices(box.shape)[2] == 0)
problem.fix(root)
problem.preserve(root)
problem.force(tip, total=(0, 0, -100))
print(problem.resultant(about=root.centroid))
problem.save("beam.json")
```

Call [`topo.draw(problem)`](drawing.md) to see the loads, supports and
reserved regions before you solve.

This applies −100 N in z with moment +2400 N mm about y. The load is
distributed by area across the outer nodes. The older cell convention
places it half a pitch inward. See the [analytical checks](verification/independent-fem.md#analytical-load-transfer).

- Origin is the minimum corner of the outer box. Public coordinates are
  (x, y, z). Density and mask arrays use `[y, x, z]`. A `Grid` takes a
  boolean mask of available cells. The volume limit counts full cells
  against available cells after exclusions. Prescribed material consumes
  part of the same budget.
- Use one length unit (mm, cm or m) and one force unit throughout. With N
  and mm, the modulus and pressure are in N/mm² and compliance is in N mm.
  The unit label defines how to read the values. It does not rescale them.
- `problem.fix(face, axes="z")` restrains only the z translations. Other
  supports must collectively remove all rigid motion. The nodal arrays
  `fixed_dofs` and `nodal_forces` have shape (ny+1, nx+1, nz+1, 3).
  Direct edits bypass automatic material pads. Call `problem.validate()`.
- `problem.pressure(face, 2.5)` acts inward along local normals. Forces
  superpose into one static case unless they [name a case](loads-and-limits.md). The applied total includes loads on fixed components that are
  balanced directly by reactions. Pass `free_only=True` to `resultant` to omit those components.
- Loads reserve touching cells by default. Pass `preserve=False` to opt
  out. Fixing a support does not reserve material. `preserve` and
  `exclude` accept a surface or a boolean cell mask. Without `depth` only
  selected cells are affected. For a surface, depth includes its first
  layer and adds cells at centre distances strictly less than depth from
  that layer. On a flat face this gives ceil(depth/pitch) layers. For a
  mask it is an inclusive centre-to-centre dilation radius. Neither rule
  reconstructs a continuous offset on a curved face.
- `topo.load_stl("stock.stl", pitch=1)` samples centres from the minimum
  STL corner and rejects ambiguous samples. Overlapping bodies count as one.
  Bodies that only touch are refused, so join them in a CAD program first.
  A final partial interval can extend beyond the part. Inspect bounds and
  occupancy. Grid face selectors operate on the six outer planes. For bore
  walls and other CAD faces see [STEP, CadQuery and build123d](cad.md).

## Run or replay

```python
replay = topo.Problem.load("beam.json")
settings = topo.OptimizationSettings(rmin=1.5, projection=True)
result = topo.optimize(replay, settings)
result.export_stl("beam.stl")
checks = topo.evaluate(replay, result, stl_path="beam.stl")
print(checks["grid_verification"], checks["verification"], checks["flags"])
```

`result.draw()` shows the design on these conditions. For a part from STEP or
STL, [`result.export_part`](python-api.md#save-a-part) trims the design with the
part, so that its holes and faces keep their drawn size. A problem loaded from
a file needs the part again as `trim_to`.

Save the JSON and its neighbouring NPZ together under their original
names. Their fingerprint covers the material, grid, masks and resolved
boundary arrays. Loading reconstructs a numerical grid. Keep the source
CAD and selector code separately for a new resolution. No CAD kernel is
needed for replay. Save settings separately as in the [dataset example](../examples/13_benchmarks.py).
Use new paths for manifests and exports.

The filter radius is in cells. To study a fixed radius R, set
`rmin=R/grid.pitch`. Projection is opt-in. At a stop during continuation,
use the actual exponent in `result.info["penal"]`. The default requires three
successive updates with `change <= tolx` at the final beta and penalty.
A short budget can therefore end with `maxloop` even if the last update
was small. Read `result.info["stable_steps"]` and `result.info["stop_reason"]`.
History frequency has no effect. For a saved run, use
`topo.OptimizationSettings.load("settings.json")`. If the count is
absent, the loader restores the historical single-update rule. CPU runs saved
by 0.6.1 or earlier load with `matrix_free=False`, the solver they used. New
calls to `OptimizationSettings()` use three updates and the matrix-free solver.
See the [stopping study](verification/stopping.md) and the
[array reference](python-api.md) for continuation, solver and history.

## Compare another method

```python
other = np.ones(replay.domain.shape)  # deliberately exceeds the budget
reports = topo.compare(replay, {"reference": result, "other": other, "file": "beam.stl"})
for name, report in reports.items():
    print(name, report["source"], report["flags"])
```

External arrays are physical densities in [0, 1] on this grid. Match
orientation, origin and pitch before passing a bare array. No filtering,
threshold optimization or design update is applied. Use `topo.evaluate`
for a single candidate. A Result is tied to its original problem and final
state. For edited fields pass the array explicitly. Comparisons use the
Result's exponent, or 3 by default for external arrays. For Results at
different powers, pass their density arrays with a common `penal`.

An STL by itself has no continuous reference or optimization status.
It is sampled in the problem frame. With both a physical density and an STL
the report can also measure how many binary cells changed.

| Quantity | Meaning |
|---|---|
| `physical` | Compliance and grayness on the supplied physical field |
| `binary` | Face connectivity, load paths and grid reanalysis at the chosen cutoff |
| `thresholds` | Connectivity at 0.4, 0.5, 0.6 and any additional chosen cutoff |
| `stl.compliance` | Grid work after sampling the actual file at cell centres |
| `stl.mesh_volume` | Integral of the oriented surface in grid cells |
| `stl.enclosed_volume` | Same integral in cubic problem units |
| `grid_verification` | For a Result paired with STL, the checks before testing enclosed volume |
| `verification` | For a Result, stop reason and checks on the supplied representations only |

`verification["limits_met"]` checks every reported `met` value in
`physical_limits` (on the density) and `limits` (on the solid cells).
An explicit volume bound applies to both, even when it is the only
constraint. A design can meet it before thresholding and exceed it
afterwards. The bound allows 0.1% excess. A separate screening flag
marks a volume change above 2% in either direction.
Any failure makes `verified` false, even when there are no screening flags.
An empty set of limits passes this check. For a separate STL assessment,
call `topo.evaluate(problem, path)` and read its own `limits`.

Read `flags` even when optimization converged. The [grid screens](verification/output-quality.md)
flag lost load paths, disjoint bodies, changed occupancy, mask violations,
large changes in work, grayness and volume discrepancies. The research
workflow also flags a closed STL volume more than 2% above or below the
budget. Underspending a volume limit is feasible. This symmetric screen
measures comparability. It is an exploratory choice for these examples.

For a part that you want to make, these flags matter most.

| Flag | What it says | What to do |
|---|---|---|
| `binary.disconnected` | Cells at a density of 0.5 do not carry a load to a support | Do not use the design. Run it longer, on a finer grid or with more volume |
| `binary.components` | The cells form pieces without a common face | `export_part` leaves out loose crumbs and says so. Repeat `summary` of the saved file on a finer grid |
| `binary.limits` | A limit is broken by more than 2% as solid cells | Tighten the limit a little or refine the grid |
| `physical.gray` | At least 5% of the cells are neither full nor empty | Look at the saved surface. Alone it does no harm |
| `physical.volume`, `binary.volume`, `stl.volume` | The volume misses the target by more than 2% | Harmless for a part. It only makes comparisons unfair |

Grid work cannot establish actual contact area or continuum performance.
[Independent FEM](verification/independent-fem.md) demonstrates this distinction.
The [limitations](limitations.md) also apply to an empty flag list.

## Start from another design

`initial_guess` starts the optimizer near a density array instead of an
even layout. Use it to go on from an earlier result after the loads or the
volume limit change, or to pass a sketch or a design from another tool. A
problem you solve once needs no guess.

**Choose the array.** Pass a design from another method as it is, in
`[y, x, z]` order. For an earlier result pass `result.filtered_density`,
not `result.density`. With projection, every array is read as the density
before the projection, and `filtered_density` undoes the projection of
the returned state. Without projection the two are equal.

```python
from dataclasses import replace

guess = (result.density >= .5).astype(float)  # or np.load("design.npy")
guess[:, 5:7] = 0                             # this stand-in is broken in two
short = replace(settings, maxloop=10, beta_continuation=False, penal_continuation=False)
refined = topo.optimize(replay, short, initial_guess=guess)
print(refined.info["iterations"], refined.info["initial_guess"])

checked = np.where(replay.solid_mask, 1, guess)  # evaluation needs full reserved cells
reports = topo.compare(replay, {"guess": checked, "refined": refined, "full run": result})
for name, report in reports.items():
    print(name, report["physical"]["compliance"], report["binary"]["load_path"])
```

The guess is a layout to start near. State zero can differ from it,
because before the first update the solver

1. ignores the values in excluded and prescribed cells,
2. takes 20 fitting steps toward design variables whose filtered density
   is close to the array,
3. replaces 5% of each variable by the volume fraction available to the
   free cells, since updates multiply the variables and cannot refill an
   exact zero,
4. scales the variables down if the design exceeds the volume limit. It
   never adds material to reach the limit.

`info["initial_guess"]` records [what changed](python-api.md#interpret-the-result).
Warnings compare the material in free cells. One appears if it was more
than 2% over the remaining budget before scaling. Another appears if
state zero keeps less than half of the material given, or of the
remaining budget if that is smaller. You are also warned if prescribed
material leaves nothing to design or `maxloop` allows no update in the
final stage. [Example 16](../examples/16_initial_guess.py) evaluates the
guess, state zero, the refined design and a full run separately.

To repeat a start later, save the array you passed.

```python
np.save("start.npy", result.filtered_density)
lighter = topo.Problem.load("beam.json")
lighter.volume_fraction = .3
final = replace(settings, beta_continuation=False, penal_continuation=False)
following = topo.optimize(lighter, final, initial_guess=np.load("start.npy"))
```

**Choose the stages.** Turn both continuation switches off to refine a
finished design. Keep them on for a rough or blurred layout. At a fixed
beta of 16, thin members and values well below 0.5 fade or disappear. A
blurred copy of a 16 × 4 × 10 cantilever converged 20% above the original
at fixed beta and 1.6% above it with the stages. A run that stops during
`penal_continuation` has a different exponent, so `compare` rejects it
next to a finished one.

**What ten updates reach.** At fixed beta 16 we refined altered copies of
converged designs for three cantilevers and ten packaged problems. Ten
updates from `filtered_density` itself ended 0.2% to 1.3% above the
original compliance. Thresholded and noisy copies ended 0.2% to 3.2%
above it, blurred copies 1.0% to 19.6% and copies with a two-cell gap
0.8% to 31.0%. A short refinement alone does not show how good a design
can get, so compare it with a full run.

**The start changes the answer.** We lowered the volume limit of 18 small
cantilevers by an eighth to a third and started from the heavier result,
with projection to beta 16. The table compares the converged compliance
with a run from the even start. Some of these runs needed more updates.
See the [measurements](verification/initial-guess.md) for every case.

| Start | Stages | Compliance against the even start |
|---|---|---|
| `filtered_density` | Final only | −10.6% to +9.2% |
| `filtered_density` | All | −5.5% to +2.0% |
| `density` | Final only | −9.2% to +61.1% |

## Benchmarks and batch runs

```python
print(topo.benchmarks())
p, settings = topo.benchmark("mbb")
for name, run in topo.batch({"mbb": p}, settings):
    print(name, run.info["iterations"])
```

The twelve fixtures include a cantilever, a symmetric MBB model, nine
gallery inputs and a cross-pin mount. All use unit elements for the
historical analyses. The original STL voxelization pitch of the mount is
separate from its analysis length scale. The gallery cases can be large.
Use `python examples/13_benchmarks.py --cases mbb cantilever --out runs`
for two small CPU runs. Use `--gpu` with CUDA installed for large cases.
Each run records the problem pair, settings, per-state JSON lines,
density, STL when available and a report. A callback receives a copy of
each physical field, including the initial and returned states. Copying
a GPU field each step adds synchronization and transfer cost.
