# Design a flat bracket that prints without supports

Many brackets and hooks have the same outline all the way through. Optimize
that outline alone and give it a width afterwards. The part lies flat on the
print bed, needs no supports, and the layers run along the load. One layer of
cells is also much faster to solve than a full block.

This guide designs a bracket for a 20 cm deep shelf. It carries 10 kg and
hangs on two screws.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/guide-flat-bracket-dark.png">
  <img src="../assets/guide-flat-bracket.png" width="838" alt="The shelf bracket at its full width. Arrows push down along the top strip. One diagonal carries them to the lower screw, and two short webs brace the strip.">
</picture>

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
settings = topo.OptimizationSettings(rmin=3, projection=True, continuation_interval=20)
result = topo.optimize(problem, settings)
print(result.info["stop_reason"], topo.evaluate(problem, result)["flags"])
```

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

```python
import trimesh

along_x = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])

def drill(height):
    hole = trimesh.creation.cylinder(radius=2.6, height=40, transform=along_x)
    hole.apply_translation([0, width / 2, height])
    return hole

bracket = trimesh.boolean.difference([mesh, drill(20), drill(130)], engine="manifold")
bracket.export("shelf-bracket.stl")
print(bracket.is_watertight, bracket.extents, bracket.volume / 1000)  # mm, cm³
```

Print it lying on its side, as thick walls as you can afford.

## Before you hang it

PyTopo3D makes the bracket stiff. It does not check whether it breaks, and it
knows nothing about the wall, the screws or the print. Hang a test weight
first. Read the [limits](limitations.md).

For parts that differ through their width, see
[make a STEP or STL part lighter](lighten-a-part.md).
