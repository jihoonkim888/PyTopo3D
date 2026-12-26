# Make a STEP or STL part lighter

Tell PyTopo3D where the part is held, where it is loaded and how much
material to keep. It takes material away where it does the least work. One
cut with the original then gives the faces and holes their drawn size.

This guide halves the weight of a machine bracket. The plate has four 6.6 mm
holes for M6 bolts, and 50 kg hangs from the pin at the far end.

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="../assets/guide-lighten-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/guide-lighten-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="../assets/guide-lighten-mobile.png">
  <img src="../assets/guide-lighten.png" width="100%" alt="Left, what is given, in lines: a plate with four bolt holes that is held at the back, the seat of the loaded pin and the outline of the space between them. Right, what the solver found, in shaded grey: an arm of two flanges and a thin web that joins the plate to the pin seat.">
</picture>
</p>

The picture comes from a 2 mm grid. The code below uses 4 mm to finish
sooner, so its arm comes out rougher and its pin seat thicker.

```sh
python -m pip install "pytopo3d[cad]>=0.7.0" cadquery
```

## Start with the part

Use your own STEP file, or make this one with CadQuery. All lengths are in mm.

```python
import cadquery as cq

plate = cq.Workplane("YZ").rect(80, 80).extrude(12)
eye = cq.Workplane("XZ", origin=(0, 22, 0)).center(120, 12).circle(10).extrude(44)
arm = (
    cq.Workplane("XZ", origin=(0, 22, 0))
    .polyline([(12, -35), (12, 25), (132, 25), (132, -1)]).close().extrude(44)
)
bolts = cq.Workplane("YZ").rect(60, 60, forConstruction=True).vertices().circle(3.3).extrude(12)
pin = cq.Workplane("XZ", origin=(0, 22, 0)).center(120, 12).circle(6).extrude(44)
cq.exporters.export(plate.union(arm).cut(bolts).cut(pin), "bracket.step")
```

## Say what is held, loaded and kept

```python
import pytopo3d as topo

part = topo.load_step("bracket.step", pitch=4)
problem = topo.Problem(part, volume_fraction=0.5, material=topo.Material(70000, 0.33, density=2.7, strength=276))
problem.fix(part.faces("xmin"))                                        # sits on the machine
problem.force(part.faces(type="cylinder", radius=6), total=(0, 0, -490))  # 50 kg in N
problem.preserve(part.faces("xmin"), depth=12)                         # the plate
problem.preserve(part.faces(type="cylinder", radius=6), depth=6)       # around the pin
```

- `pitch` is the size of one cell. Start coarse. A finer grid shows thinner
  members and takes much longer.
- `depth` says how far behind a face the material is kept, in mm. The plate here
  is 12 mm thick, so all of it stays. Keep at least two cells around a hole, or
  its wall can come out thinner than drawn.
- `volume_fraction` counts the kept regions too.
- `Material` takes the stiffness in N/mm² and the Poisson ratio, then the density
  in g/cm³ and the strength in N/mm². These are for aluminum 6061-T6. The shape
  hardly depends on the stiffness, the deflection does.

## Find the shape

```python
settings = topo.OptimizationSettings(
    rmin=1.5, projection=True, continuation_interval=20, gain_tolerance=0.001
)
result = topo.optimize(problem, settings)
print(result.info["stop_reason"], topo.evaluate(problem, result)["flags"])
```

Go on if it prints `converged []` or `settled []`. A run settles once 50 more
updates made the part less than 0.1% stiffer. That is what `gain_tolerance` asks
for, and it can [halve a long run](verification/stopping.md#stop-on-a-small-gain).
A flag names a check that failed, such as a lost load path. See
[output checks](verification/output-quality.md).

`result.draw()` shows the design in a notebook, and
`result.draw().save("bracket.png")` writes a picture.

## Save the part

The raw surface follows the grid, so a 6.6 mm hole on a 4 mm grid comes out
wrong. Save the design as a part instead. It is cut once with the original, so
every face and hole that the design reaches has its drawn size.

```python
result.export_part("bracket-light.stl")
print(result.summary("bracket-light.stl"))
```

```text
bracket-light.stl: one closed piece, 132 × 80 × 80 mm

                            original   this design
volume                       297 cm³       156 cm³
weight                         803 g         421 g
deflection under load     0.00812 mm     0.0201 mm
largest displacement      0.00996 mm     0.0236 mm
largest stress              2.93 MPa      6.20 MPa
safety factor                      -          44.5

No material lies outside the original part, so every hole is open to its drawn size.
Displacements and stresses come from the 4 mm grid. The stress leaves out what lies within 2 cells of a support or a load.
The largest stress is at (32, -16, -28) mm. At a sharp inner corner it grows with every finer grid.
```

The other surfaces show the cells of the grid. A finer `pitch` makes these
smaller. The deflection is how far the pin moves under the 50 kg. The stress is an
[estimate from the grid](strength.md). Check the final file in a separate analysis
before you load it.

For a CAD program save `bracket-light.step` as well. The bolt holes and the pin
hole are still cylinders there. The new surface consists of small flat faces. An
existing file is never overwritten, so save the next version under a new name.

## Start from an STL file

An STL file has no faces to pick, so select cells by their position. This
keeps the material around two screw holes and holds it there.

```python
import numpy as np

def around(grid, holes, radius):
    """Cells within radius of holes that run along y, given as (x, z) in mm."""
    iy, ix, iz = np.indices(grid.shape)
    x = grid.origin[0] + (ix + 0.5) * grid.pitch
    z = grid.origin[2] + (iz + 0.5) * grid.pitch
    near = [np.hypot(x - a, z - b) < radius for a, b in holes]
    return grid.inside & np.any(near, axis=0)
```

```text
part = topo.load_stl("mount.stl", pitch=2.4)
screws = around(part, [(-43, 15), (43, 15)], radius=8)
problem = topo.Problem(part, volume_fraction=0.3)
problem.preserve(screws)
problem.fix(part.faces("ymin", where=screws))
```

STL has no units, so check the size first. If `load_stl` stops with
`STL crosses cell centres`, use the pitch that the message names.
Save the result in the same way. It is cut with the STL file.

## Stiffer with the same material

Give the optimizer more room than the part fills now, and ask for the same
volume. Here a 12 mm thick lamp arm may grow to 40 mm.

```python
def arm_problem(height, fraction):
    box = topo.Box(220, 24, height, pitch=4)
    problem = topo.Problem(box, volume_fraction=fraction, material=topo.Material(2400, 0.35))
    problem.fix(box.faces("xmin"))
    problem.force(box.faces("xmax"), total=(0, 0, -5.9))  # a 600 g lamp
    return problem

flat, tall = arm_problem(12, 1.0), arm_problem(40, 12 / 40)
stiffer = topo.optimize(tall, settings)
now = topo.evaluate(flat, np.ones(flat.domain.shape))["physical"]["compliance"]
print("deflection", now / 5.9, stiffer.info["compliance"] / 5.9)  # mm
```

The deflection drops from 2.3 mm to 0.14 mm with the same amount of plastic. Most of
the gain comes from the extra height.

## What this does not tell you

This part is made for one load. If it meets several in turn, give each its own
case, see [loads and limits](loads-and-limits.md). [Strength](strength.md) shows how
to estimate the stress. Nothing here covers fatigue or buckling. Read the
[limits](limitations.md).
