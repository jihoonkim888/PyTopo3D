# From STEP faces to a checked design

For STEP input and output, install `python -m pip install "pytopo3d[cad]"`.
The base package can already solve boxes and STL grids. Keeping the CAD
kernel optional lets these installations run without Open CASCADE or VTK.

For a standalone STEP workflow without VTK, the checkout also works with
`python -m pip install . "cadquery-ocp-novtk>=7.9,<9"` in a fresh environment.
Choose one OCP distribution per environment. Both the regular and VTK-free
wheels provide the same Python module. Use the regular one with CadQuery.

The [bracket example](../examples/14_cad_bracket.py) creates a single
tapered solid in CadQuery, writes STEP and reloads it. It fixes the walls
of two 4 mm diameter bores and distributes a total of 100 N downwards over
a flat end face. Two runs test how much material to keep at the mounts.
From a source checkout, use a fresh output directory for each run.

```bash
python -m pip install -e '.[cad]' cadquery
python examples/14_cad_bracket.py --out adjacent
python examples/14_cad_bracket.py --out collars --collars
```

## Apply conditions on the solid

```python
import pytopo3d as topo

part = topo.load_step("adjacent/bracket.step", pitch=1., unit="mm")
mounts = part.faces(type="cylinder", radius=2., all=True)
tip = part.faces("xmax")

problem = topo.Problem(part, material=topo.Material(210000., .3), volume_fraction=.4)
problem.fix(mounts)
problem.preserve(mounts, depth=1.)
problem.force(tip, total=(0., 0., -100.))
print(mounts.mapping, tip.mapping)
print(problem.resultant())  # force (0, 0, -100) N, moment (0, 2000, 0) N mm
```

- The `cad` extra reads STEP. To draw a part in Python, add `cadquery` as
  above or `build123d`, which brings a kernel of its own.
  On macOS we observed a native crash when CadQuery and build123d loaded two
  different Open CASCADE kernels in one process. Use separate processes for
  the two modeling libraries and exchange STEP files.
- Supply one valid closed solid. For an in-memory CadQuery workplane or
  shape, build123d shape or Open CASCADE solid, use
  `topo.from_cad(shape, pitch=1.)`. These objects are interpreted in mm.
  STEP units are read from the file. The requested `unit` determines the
  coordinates, pitch, radii and distances exposed by the grid. Use mm,
  cm or m consistently and supply the modulus and pressures in N per
  squared unit. The example uses N/mm².
- A selector must identify one face unless `all=True` explicitly allows
  a group. `part.faces("xmax")` selects an outward plane at the maximum
  x coordinate. Use `normal=(1,0,0)` to also consider parallel planes
  facing the same way elsewhere. `position="max"` or `"min"` restricts an
  axis-aligned normal to the corresponding coordinate bound.
- `part.faces(type="cylinder", radius=2., point=(6,4,2))` picks one bore.
  Give a point on the bounded face, away from edges. A point on a hole
  axis misses the wall. Only planar and cylindrical faces support this
  transfer. Other surfaces may bound the design volume.
- `fix` constrains node translations. It does not simulate bolt contact
  or reserve material. Fix the bores if the bolts alone hold the part, and the
  whole back if it sits flat on something stiff. This choice matters more than
  the grid. One bracket deflected by 0.014 mm on its bores and 0.008 mm on its back.
- `force` splits one total among all selected faces
  by area. `problem.pressure(tip, 3.)` would apply 3 N/mm² inward, adding
  a force of −96 N along x. Force and pressure preserve their adjacent
  cells by default.
- `part.mask(other_solid)` intersects a second solid with the sampled
  domain for `preserve` or `exclude`. The second solid must use the same
  native mm frame. The design cannot grow into the sampled bore voids.

## Save the part

```python
result = topo.optimize(problem, topo.OptimizationSettings(projection=True))
result.export_part("bracket-light.stl")
print(result.summary("bracket-light.stl", g_per_cm3=7.85))
result.export_part("bracket-light.step")    # for a CAD program
```

The design is trimmed once with the solid. The bores and faces that it
reaches have their drawn size, whatever the pitch. `summary` prints the
volume, the weight and the deflection next to those of the original. See
[save a part](python-api.md#save-a-part) for the details.

## Why compare two mounting regions?

At 1 mm pitch the bracket has 1,008 available cells. The material budget
is 40% of these cells, including the 32 cells reserved at the tip. The
first run keeps just the cells sharing a mapped face with each bore.
The second uses CAD annuli between radii 2 and 3 mm. This changes the
prescribed material while keeping the geometry, supports, load and budget
fixed. Both runs use the same 1.5-cell filter radius and projection.

| Mounting region | Total reserved cells | Updates | Physical compliance (N mm) | Binary compliance (N mm) | Components at 0.5 / sampled STL | Grid checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Adjacent cells | 128 | 213 | 1.25226 | 1.24514 | 11 / 11 | Failed |
| CAD annuli | 192 | 232 | 1.42888 | 1.41982 | 1 / 1 | Passed |

Both runs converged and retained 404 cells at density 0.5. The closed
STLs enclosed 378.89 and 377.97 mm³ for a budget of 403.20 mm³. Both
trigger the additional volume screen. See the [two-resolution study](verification/research-results.md)
for the 0.5 mm control. In the
first, 64 cells around the fixed bores lie outside the largest
face-connected component. Some contacts occur only along edges. The
supports and load path survive, yet the geometry check fails. The annuli
connect these segments at a cost in compliance. This is one coarse-grid
comparison. Check finer grids before drawing design conclusions.

Each directory contains `bracket.step`, a resolved `problem.json` and
its companion NPZ, `density.npy`, `design.stl` and `report.json`. The
report records settings, mapping diagnostics, threshold checks and
reanalysis. `topo.Problem.load("adjacent/problem.json")` recovers the
grid and boundary arrays without CAD bindings. Keep the STEP and selector
code to regenerate them at a different pitch.

## Check the transfer

The grid starts at the solid's minimum xyz corner. It includes centres
inside or on the boundary. Its outer box rounds up to whole cubic cells.
Array storage is `[y, x, z]`. Small holes and thin walls can disappear.
Check `part.inside` and repeat at a smaller pitch.

For each exposed voxel face, the adapter intersects the segment joining
the adjacent cell centres with the selected CAD face. On axis i the
sample weight is the grid face area times the absolute i component of
the CAD normal. Crossing counts already scale with projected area, so
summing the three contributions integrates the squared normal components.
The adapter rescales each face's weights to its CAD area. It spreads each
sample over the eight nodes of its cell with the shape functions of the
element at the crossing. This keeps the force and its moment exact, also for
a crossing outside the cell. Some nodes behind a curved or slanted face then
get a small force the other way. A face on a grid plane loads its four nodes
alone. In one bracket on a 2.5 mm grid these opposing forces made up a tenth of
the load of a bore. `topo.draw` shows each share where the face is. `fix` holds
the four nodes in front of each crossing. The adapter uses the outward CAD normal
at the crossing for pressure. The cells that a load on a round face reserves form
one layer without gaps.

Inspect `surface.mapping` before solving. Each entry gives the CAD and
raw sampled areas, CAD and mapped centroids, and the largest offset from
a crossing to its voxel face centre. For each example bore the raw area
is 52.15 mm² versus 50.27 mm² in CAD and the maximum offset is 0.323 mm.
The tip area is 32 mm² with zero offset. Missing or ambiguous crossings,
a raw area error over 25% or centroid displacement over one pitch can
prevent transfer. These are coarse screens. Area normalization preserves
a specified total force, and its moment is that of the crossings. Curved
pressure resultants depend on the sampled normals. Compare
`problem.resultant(about=...)` with the intended force and moment.
Version 0.6.1 and earlier put each sample on the four nodes in front of it
alone, which moved the force by up to half a cell. See
[migration](verification/migration.md).

The solver still uses cubic elements. STL checks resample the output on
that grid. They do not verify a continuous contact surface, local stress
or machining tolerances. Assembly constraints, automatic CAD mates and
feature-based CAD reconstruction are outside this workflow.
