# Stress of a finished design

How [`topo.stress`](../strength.md) reads the von Mises stress and how far it is
from the textbook. Run `python -m scripts.verify_general stress` to repeat the
tables.

## Method

The design is bent as solid cells, a density of at least 0.5 counting as full.
Every cell then has a stress tensor at each of its eight corners from the shape
functions of the element. A node takes the mean tensor of the solid cells that
meet there, and the von Mises stress of that mean. `summary` reports the largest
value more than two cells away from any support or load.

The middle of a cell lies half a cell below the surface, where a bent branch
carries less. Read there, the stress of a beam of four cells came out 27% low.

## A round hole

A quarter of a plate, one cell thick, pulled on both sides. The plate is five
times as wide as the hole, so the largest stress is 3.14 times the pull
(Peterson).

| Cells per radius | 3 | 4 | 5 | 6 | 8 | 10 | 16 | 26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Largest stress | 2.59 | 2.87 | 2.99 | 3.18 | 3.30 | 3.51 | 3.75 | 4.02 |
| Against 3.14 | −18% | −9% | −5% | +1% | +5% | +12% | +19% | +28% |

The values do not settle at 3.14. The hole is a staircase, and the inner corner
of a step has no finite stress. Finer grids resolve that corner better.

## A bent beam

A cantilever six times as long as high, read two heights away from the clamp at
the surface.

| Cells over the height | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Against 6 F l / (b h²) | −11% | −3.0% | −0.7% | −0.2% |

## A slanted strut

A square bar five times as long as wide, pulled along its axis. The table gives
the largest stress in its middle over the mean stress.

| Cells over the width | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|
| Along the grid | 1.00 | 1.00 | 1.00 | 1.00 |
| 15° | 1.44 | 1.40 | 1.33 | 1.35 |
| 30° | 1.35 | 1.41 | 1.68 | 1.46 |
| 45° | 1.39 | 1.75 | 1.35 | 1.64 |

The steps on the surface raise the value, and a finer grid does not help. A
slanted branch of a design reads a third to three quarters too high.

## Inner corners and planes of symmetry

An inner corner of the part itself, such as an arm that meets a plate without a
fillet, has no finite stress in this model. The value there grows with every
refinement. For the original bracket of [the guide](../lighten-a-part.md) it was
2.93, 3.79, 4.54 and 5.28 MPa on grids of 4, 2, 1.5 and 1 mm. `summary` tells
where the largest value lies.

A support that holds a whole layer of nodes in its normal direction alone counts
as a plane of symmetry. It has no edge, so the stress there takes part.

## Other checks

The [tests](../../tests/test_strength.py) also cover a pulled bar, the shear in the
middle of a beam, both solvers and the independence of the modulus.
