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
python -m pip install "pytopo3d[cad]" cadquery manifold3d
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
problem = topo.Problem(part, volume_fraction=0.5, material=topo.Material(70000, 0.33))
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
- `Material` takes the stiffness in N/mm² and the Poisson ratio. These are
  for aluminum. The shape hardly depends on the stiffness, the sag does.

## Find the shape

```python
settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)
result = topo.optimize(problem, settings)
print(result.info["stop_reason"], topo.evaluate(problem, result)["flags"])
```

Go on if it prints `converged []`. A flag names a check that failed, such as
a lost load path. See [output checks](verification/output-quality.md).

## Cut it to the drawn shape

The raw surface follows the grid, so a 6.6 mm hole on a 4 mm grid comes out
wrong. Let the design run a little past the part, then cut it once with the
original.

```python
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt

def as_mesh(solid):
    cq.exporters.export(solid, "solid.stl", tolerance=0.02)
    return trimesh.load("solid.stl")

# Two more cells on every side. Cells outside the part copy the nearest one inside.
inside = np.pad(part.inside, 2)
nearest = distance_transform_edt(~inside, return_distances=False, return_indices=True)
rough = topo.voxel_to_stl(np.pad(result.density, 2)[tuple(nearest)], smooth_mesh=False)
rough.vertices = (rough.vertices - 2) * part.pitch + part.origin  # cells to mm

original = cq.importers.importStep("bracket.step")
light = trimesh.boolean.intersection([rough, as_mesh(original)], engine="manifold")
light.export("bracket-light.stl")
```

Every face and hole that the design reaches now has its drawn size. The other
surfaces show the cells of the grid, and a finer `pitch` makes them smaller.

## Compare before and after

```python
before = topo.evaluate(problem, part.inside.astype(float))["physical"]["compliance"]
print("volume", as_mesh(original).volume, light.volume)     # mm³
print("sag", before / 490, result.info["compliance"] / 490)  # mm under the load
```

| | Original | Lighter |
|---|---:|---:|
| Volume | 297 cm³ | 156 cm³ |
| Sag under 50 kg | 0.008 mm | 0.020 mm |

For one load, compliance divided by the force is the sag under that load. Both
values come from the 4 mm grid. They say nothing about strength. Check the
final file in a separate analysis before you load it.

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
`STL crosses cell centres`, change the pitch a little, say from 2.5 to 2.4.
To cut the result as above, use `trimesh.load("mount.stl")` in place of
`as_mesh(original)`, and leave out the line that reads the STEP file.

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
print("sag", now / 5.9, stiffer.info["compliance"] / 5.9)  # mm
```

The sag drops from 2.3 mm to 0.14 mm with the same amount of plastic. Most of
the gain comes from the extra height.

## What this does not tell you

PyTopo3D finds a stiff shape for one set of loads. It does not check
strength, fatigue or buckling, and a part that meets several loads in turn
needs a run for each. Read the [limits](limitations.md).
