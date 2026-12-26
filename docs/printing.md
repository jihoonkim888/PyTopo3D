# Design a part that prints without supports

A stiff shape often has arms that start in mid-air. A printer has to build
supports under them, and somebody has to break those off. Tell the solver which
way is up, and it finds a shape that carries itself while it grows.

This guide designs a wall bracket for 50 N on its outer end. It needs a version
newer than 0.6.1. We counted the supports on the grid. No design made with these
rules has been printed or loaded in a machine yet.

## Describe the bracket

```python
import numpy as np
import pytopo3d as topo

space = topo.Box(80, 30, 60, pitch=2.5)               # mm, printed upright along z
wall = space.faces("xmin")
end = np.zeros(space.shape, bool)
end[:, -4:, :] = True                                 # the outer 10 mm
top = space.faces("zmax", where=end)

def bracket():
    problem = topo.Problem(space, volume_fraction=0.2, material=topo.materials["PLA"])
    problem.fix(wall)
    problem.preserve(wall)
    problem.force(top, total=(0, 0, -50))             # newtons
    return problem

settings = topo.OptimizationSettings(rmin=1.8, projection=True, continuation_interval=30)
plain = bracket()
first = topo.optimize(plain, settings)
print(topo.printability(plain, first))
```

The report counts the material that would hang in mid-air for each of the six
printing directions, and the supports below it:

```text
printed along   in mid-air   supports below
+x                 0.75 cm²       4.562 cm³
-x                   15 cm²       64.75 cm³
+y                9.188 cm²       8.969 cm³
-y                9.188 cm²       8.969 cm³
+z                 10.5 cm²       30.28 cm³
-z                 5.25 cm²       17.22 cm³

No closed hollows.
```

Upright, this bracket needs almost as much support as it has material. Lying on
its wall plate it would need far less, so the direction alone can settle the
matter.

## Let it carry itself

```python
upright = bracket()
upright.self_supporting("+z")
upright.mirror("y")
second = topo.optimize(upright, settings)
print(topo.printability(upright, second))
```

| Design | Supports, printed along +z | Deflection | Weight |
|---|---:|---:|---:|
| First | 30.3 cm³ | 0.047 mm | 35.4 g |
| Self-supporting and mirrored | 0 | 0.053 mm | 35.0 g |

`self_supporting` lets a cell stay only if the cell below it or one of that
cell's four neighbors is solid. That is a slope of 45 degrees. The first layer
rests on the plate. Other angles are not supported. Reserved cells that carry a
load, such as the pad here, count as well, so the design grows up to them, and to
the edges of a thick pad. `preserve(face, depth=...)` also keeps cells beside the
face, which carry nothing. Mark the pad itself with a mask if it has to be exact.
Reserved cells without a load can hang, and `optimize` then says how many. Cells
that even the full part could not carry stay as they are.

`mirror("y")` makes both sides alike. It needs a design space that is the same
on both sides, but the loads may differ. The solve is not faster. For that model
one half and fix its middle plane with `fix(face, axes="y")`. `summary` and
`printability` then take that side for the middle of the part. `extrude("y")` keeps
one section all the way along y, as in a sheet that is cut or a profile. The
[flat bracket](flat-bracket.md) does the same with a single layer of cells and
is faster to solve.

## Leave out thin branches

```python
solid = bracket()
solid.min_thickness(7.5)                              # mm, three cells
third = topo.optimize(solid, settings)
for design in (first, third):
    report = topo.printability(solid, design.density, thickness=7.5)
    print(report["thin_share"], report["thin_reserved_share"])
```

`rmin` alone does not set a thickness. Of the first bracket 45% is thinner than
7.5 mm and of the third 15%. All but 0.6% of that are reserved cells, the plate at
the wall and the loaded pad, each one cell thick. The solver does not change
them. Make them thicker yourself with `preserve(face, depth=7.5)`.

`min_thickness` turns on the projection and takes at least two cells, so choose a
pitch of half the thickness or less. The design becomes softer, because thin
branches are often the most efficient ones. This one deflects by 0.052 mm. Next to
`self_supporting` a few places can still come out thinner. `printability` measures
them. See [what we measured](verification/printing.md#thickness).

## Save the part

```python
second.export_part("bracket.stl")
print(second.summary("bracket.stl"))
```

A part from `load_step` or `from_cad`, or a box as here, can also be saved as
STEP, with the drawn faces and holes intact:

```python
second.export_part("bracket.step")                    # needs pytopo3d[cad]
```

Every triangle of the new surface becomes one flat face of the STEP file. This
bracket has about 4,100 of them. A CAD program reads that as a solid, but it
cannot edit the new surface like a drawn one.
