# From density to a checked solid

These calls require PyTopo3D 0.9.0 or later. A continuous design, a set of
whole cells and a saved surface can give different answers under the same
loads. Keep all three. A solver stopping rule says when to end the search.
For a displacement limit the useful quantity is the remaining margin on the
actual shape, in the units of the problem.

## Start with the mounting surfaces

This small beam keeps the entire clamped face. Each `fix` normally restrains
translations only. Passing `preserve=True` also reserves its incident cells,
as `force` does by default. Reserved material counts against the budget.

```python
import pytopo3d as topo

def beam(pitch):
    box = topo.Box(6, 2, 2, pitch=pitch, unit="mm")
    p = topo.Problem(box, volume_fraction=1., material=topo.Material(2000., 0.3))
    p.fix(box.faces("xmin"), preserve=True)
    p.force(box.faces("xmax"), total=(0, 0, -1))
    p.limit_displacement(1.)
    return p

p = beam(1.)
screen = topo.preflight(p)
print(screen["issues"], screen["minimum_bridge_cells"])
```

The check follows permitted steps from the build plate through every layer.
It then looks for a face-connected region containing all reserved cells,
reaching every loaded node in any case, touching every support patch and
restraining rigid motion. The largest number of empty layers between required
cells on any one axis bounds the material needed for bridges from below.
This bound can underestimate a detour around obstacles. An empty issue list
leaves the stiffness, limits and existence of a usable design open.

On problems with obstacles, reserved cells or a build direction, `optimize` records this
screen in `result.info["preflight"]` and warns about issues. The original
calculation still runs. A design made of several distinct parts can be
intentional.

## Keep the candidate separate

```python
settings = topo.OptimizationSettings(use_gpu=False)
result = topo.optimize(p, settings)
part = topo.solid_design(p, result)
print(result.info["stop_reason"], part.report["status"])
if part.density is not None:
    topo.export_stl(p, part.density, "beam.stl", cell_faces=True)
    report = topo.evaluate(p, part.density, stl_path="beam.stl")
    print(report.failed_limits, report["flags"])
```

The example allows a full box to make the volume easy to check. For a lower
budget the search ranks cells by density, removes unneeded islands, restores
missing contacts and tries face paths through available material. It fills
local gaps where cell faces would pinch along an edge or at a vertex, then repeats
shape and build rules and searches for a set that fits the budget. The
reported changes are relative to cutting the original density at 0.5 unless
a different `threshold` was requested.

| Candidate status | Meaning |
| --- | --- |
| `blocked_by_geometry` | The necessary checks for one supported body failed. Read `preflight` in the report. |
| `no_candidate` | No trial passed. Read `attempts` for budget, thickness, geometry and limit failures. The ranking and bounded search can miss a feasible solution. |
| `grid_passed` | This field passed the single-body, contact and requested build checks. A fresh analysis checked the volume and all explicit limits on this grid. |

Only the last status returns a density. The search applies the existing
thickness screen where requested. Its result depends on resolution.
Each accepted limit value must be at or below the cap. For example
`displacement_margin=0.1` also asks the candidate to stay below 90% of each
built-in displacement cap. The original caps remain in the report. The
margin does not alter custom limits or the optimization problem. Extra
material can increase the weight or violate another limit. The search
cannot guarantee the lightest possible design.

Contour export remains the default. `cell_faces=True` keeps the steps of a
binary grid, which is useful for separating a change of geometry from a
change of discretization. It refuses nonmanifold contacts. Use
`export_part` to check a contour trimmed to the original part. Reanalyse
the actual file in both cases.

## Compare the same file on physical grids

```python
if part.density is not None:
    study = topo.mesh_study("beam.stl", [p, beam(.5)])
    print(study["status"])
    for grid in study["grids"]:
        print(grid["pitch"], grid["sampled_volume"], grid["mesh_volume"])
        for limit in grid["limits"]:
            print(limit["name"], limit["margin"])
```

Supply at least two problems in decreasing order of pitch. Rebuild the
same physical loads and restraints at each resolution. Checks cover the
frame, material, load resultants and moments, locations and limits. For
integer subdivisions of the first grid, the check also compares shared
restraints and restricts the forces and displacement weights back to the
first grid by virtual work. Review the boundary conditions yourself,
especially on nonmatching meshes. Equal resultants alone can hide a
different traction distribution.

Check `study["unverified"]` when the result is `inconclusive`. The following
differences allow you to inspect the individual grids but prevent a
conclusion across them, even with a large `rtol`.

- `support_components` means the number of separate sets of fixed nodes
  changed. A narrow gap between two pads can be invisible on a coarse grid.
  Changing a restraint at a shared node still raises an error on nested grids.
- `resultant_roundoff` means the forces or moments differ beyond the
  comparison tolerance but by an amount that could come from rounding
  large opposing terms. The check cannot distinguish that from a real
  change in loading. Larger discrepancies still raise an error.
- `torque_distribution` means the recorded torque has the same moment,
  centre and surface bounds but its nodal forces differ in total magnitude
  or in work on the coarse grid. The discrete inertia of the face changes
  with pitch. This can also change the force used to normalize deflection.
- `custom_functions` means the functions have matching names, roles,
  order and caps but different fingerprints. For example, the
  [tilt limit](../own-goals.md) uses a new array of weights on each grid.
  Check that the functions measure the same physical quantity.

For the optional independent check, run `python -m pip install "scikit-fem>=11"`.
From a checkout with pip 25.1 or later, `python -m pip install . --group validation`
also installs the other validation tools. Use `independent=True` to assemble the coarsest grid
with scikit-fem. Start small. Sparse
factorization can use substantially more memory than a matrix-free solve.
The independent element assembly uses the same cells, material contrast
and nodal data. Work, mean displacement along the load and maximum
displacement must agree within 1e-4 relative for each case. Each built-in
displacement constraint is also evaluated on the independent field.
These values use the same relative
bound with an absolute allowance of 1e-12 times the largest displacement
for near-zero components. Any change of sign across a cap fails this
comparison. The free residual and relative internal work error must be
below 1e-8. Custom functions are checked by PyTopo3D on each grid.
Shared voxelization errors can affect both models.

- `invalid_geometry` records a disconnected or geometrically invalid sample,
  including a violation of requested thickness, print direction, symmetry
  or extrusion.
  Invalid files, incompatible problems and solver errors raise exceptions.
- `disagreement` records a failed independent comparison.
- `inconclusive` includes a change of verdict, variation greater than the
  nearest margin, or a sampled volume differing from the mesh by over 2%.
  A negative margin within the optimizer's numerical allowance also
  remains open. Even a full box can have a small negative volume margin
  when the STL stores decimal coordinates in single precision.
  Across all grids the relative range of sampled volume, every response
  and every limit value must also stay within `rtol` (default 0.001).
- `failed` indicates a stable cap violation. `consistent` indicates stable
  responses within the supplied limits on the tested grids. Thin slots can
  be missed at several resolutions. Check small features against the source
  geometry before relying on a mesh study.

In `evaluate`, inspect `physical_limits`, `limits` (binary, or sampled cells
for an STL alone), `stl_limits` and `mesh_limits` (enclosed volume).
`report.failed_limits` collects failures by representation. The usual
optimization tolerance of 0.001 still applies to each `met` field.
The separate 2% volume and 10% compliance screens catch changes in either
the analysis or the exported geometry. A smaller limit violation can
appear even when the screen has no flags.

## Reproduce the study

```bash
python -m scripts.verify_solids all --acceleration auto --study
python -m scripts.verify_solids limits --acceleration cpu --independent
python -m scripts.verify_research_fem
```

The first two commands produce one JSON object per case. The independent
assembly in the arm study runs only on the original pitch for each surface.
The last command uses separate reference problems, including a tetrahedral
mesh. Keep the files for the two controls, `shape` and `infeasible`, even
when no candidate is returned.

## Observations on the 20 scenarios

The original settings, constraints and stopping rules were retained. On an
RTX 4090 with CuPy 14.3.0 both negative controls returned `no_candidate`.
In `shape` a connected trial still had thin regions. The `infeasible`
case retained its displacement caps. In the other 18 cases, cutting at 0.5
exceeded the volume bound in 11 cases and a displacement bound in one.

All 18 separate candidates passed the single-grid checks on reanalysis.
Saving the contour with `export_stl` (or `export_part` for the arm) left a
volume screening flag on 16. A sharp edge can lose volume on contouring.
An earlier construction also left edge or vertex contacts in eight binary
fields. Filling local gaps within the same material budget removed those
contacts. With `cell_faces=True` all 18 files reproduced the sampled cells
and their volume exactly. The worst-load and weighted-sum designs still
used over 2% less than their nominal budget. Both obeyed the upper bound.
No screening flag was suppressed.

### The light arm

The limits are 0.5 mm in flight and 0.7 mm during handling. Each row uses
one unchanged STL across the four columns. Values are the two maximum
displacements in mm, flight first. Bold values exceed the corresponding cap.

| Surface | 2.5 mm | 1.25 mm | 2.5/3 mm | 0.625 mm |
| --- | --- | --- | --- | --- |
| Original contour | 0.49383 / **0.70749** | 0.49371 / 0.67930 | **0.52143** / **0.71712** | **0.50828** / 0.69515 |
| Candidate contour | 0.48317 / 0.69981 | 0.47551 / 0.67325 | **0.52372** / **0.73385** | **0.50322** / **0.70570** |
| Candidate cell faces | 0.48317 / 0.69981 | **0.52514** / **0.73479** | **0.53925** / **0.74566** | **0.54588** / **0.75069** |
| 10% margin, contour | 0.43518 / 0.62911 | 0.42464 / 0.60678 | 0.46336 / 0.65039 | 0.44696 / 0.63053 |
| 10% margin, cell faces | 0.43518 / 0.62911 | 0.47199 / 0.65738 | 0.48410 / 0.66622 | 0.48977 / 0.67032 |

Without a margin the search added 16 cells to the thresholded arm. The 10%
margin added 208 cells in total. Both candidates passed the original grid.
Each of these five studies returned `inconclusive`. Even when sampling
preserves the exact volume, the computed displacement changes with the
element size. The independent assembly on the first grid passed for both
loads on each surface. Agreement on that grid leaves refinement error open.

We also tested 10% and 15% margins at 0.5, 2.5/6 and 0.3125 mm in addition
to the four pitches above. The table gives the largest observed value of
each response across all seven grids. The maxima can occur on different
grids. Both displacement caps remained fixed throughout.

| Margin and surface | Added cells | Flight (mm) | Handling (mm) |
| --- | ---: | ---: | ---: |
| 10%, contour | 208 | 0.46660 | 0.65263 |
| 10%, cell faces | 208 | 0.49745 | 0.67583 |
| 15%, contour | 388 | 0.41611 | 0.61538 |
| 15%, cell faces | 388 | 0.44079 | 0.64117 |

All four studies remained `inconclusive` by the original spread and volume
checks. A design margin consumes material and provides no general error
bound. To repeat the extension use the `limits` case in
`scripts.verify_solids`, set `displacement_margin` on the separate candidate
and supply `constrained_arm(2.5/n)` for `n` in `(1, 2, 3, 4, 5, 6, 8)`.
