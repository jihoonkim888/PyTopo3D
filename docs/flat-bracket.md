# Design a flat bracket that prints without supports

Many brackets and hooks have the same outline all the way through. Optimize
that outline alone and give it a width afterwards. The part lies flat on the
print bed, needs no supports, and the layers run along the load. One layer of
cells is also much faster to solve than a full block.

This guide designs a bracket for a 20 cm deep shelf. The example load is
10 kg, and two screws hold it.

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="../assets/guide-flat-bracket-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/guide-flat-bracket-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="../assets/guide-flat-bracket-mobile.png">
  <img src="../assets/guide-flat-bracket.png" width="100%" alt="Left, what is given, in lines: a strip loaded from above, two pads held by the wall, and a dashed passage from each screw to the front. Right, what the solver found, in shaded grey: one diagonal that carries the strip down to the lower pad, with short webs near the top. The passages run through it as round holes.">
</picture>
</p>

The picture comes from a 1.25 mm grid. The code below uses 2.5 mm to finish
sooner. It finds the same members with rougher edges.

```sh
python -m pip install pytopo3d manifold3d
```

## Describe the side view

```python
import numpy as np
import pytopo3d as topo

pitch, width = 2.5, 30                         # mm
side = topo.Box(175, pitch, 150, pitch=pitch)  # one cell thick, wall at x = 0
y, x, z = (np.indices(side.shape) + 0.5) * pitch  # cell centers in mm

wall = (z < 40) | (z > 110)                    # where the two screws hold it
problem = topo.Problem(side, volume_fraction=0.2, material=topo.Material(2100, 0.35))
problem.fix(side.faces("xmin", where=wall))
problem.preserve((x < 7.5) & wall)             # pads for the screws
problem.preserve(z > 142.5)                    # the shelf rests on this strip
problem.force(side.faces("zmax"), total=(0, 0, -98 * pitch / width))
```

The box holds one slice of the bracket, so it gets one slice of the 98 N.
`Material` describes PETG here.

## Find the outline

```python
settings = topo.OptimizationSettings(
    rmin=3, projection=True, continuation_interval=20, gain_tolerance=0.001
)
result = topo.optimize(problem, settings)
print(result.info["stop_reason"], topo.evaluate(problem, result)["flags"])
```

It prints `settled []` once more updates hardly help, as set by `gain_tolerance`.
`rmin` is in cells. Raise it for fewer and thicker members.

## Give it a width

```python
from scipy.ndimage import gaussian_filter, zoom

view = zoom(result.density[0], 4, order=1, grid_mode=True, mode="nearest")
view = gaussian_filter(view, 4, mode="nearest")  # round off the steps of the grid
skin = np.minimum(view, 1 - view)                # ends both sides in a flat face
mesh = topo.voxel_to_stl(np.stack([skin, view, skin]), level=0.5)
mesh.apply_translation([0, -1, 0])
mesh.apply_scale([pitch / 4, width, pitch / 4])
```

## Drill the holes and save

The members stand in front of both screws. Drill 12 mm wide from the front down
to each pad, so that the screw head and a driver fit through. In this bracket
that adds about 7% to the deflection.

```python
import trimesh

def rod(radius, start, height):
    """A rod along x, from start to the front of the bracket."""
    ends = [[start, width / 2, height], [180, width / 2, height]]
    return trimesh.creation.cylinder(radius, segment=ends)

cuts = []
for height in (20, 130):
    cuts.append(rod(2.6, -1, height))  # a 5 mm screw
    cuts.append(rod(6, 7.5, height))   # its head and the driver
bracket = trimesh.boolean.difference([mesh, *cuts], engine="manifold")
bracket.export("shelf-bracket.stl")
print(bracket.is_watertight, bracket.extents, bracket.volume / 1000)  # mm, cm³
```

Print it lying on its side, with walls as thick as you can afford.

## Before you hang it

PyTopo3D makes the bracket stiff. It does not check whether it breaks, and it
knows nothing about the wall, the screws or the print. Hang twice the load
first, close to the floor and with nobody below. Read the
[limits](limitations.md).

For parts that differ through their width, see
[make a STEP or STL part lighter](lighten-a-part.md).
