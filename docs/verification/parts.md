# Parts with drawn holes and faces

`topo.export_part` trims a design with the part it came from. `topo.summary`
weighs the saved file and bends it. Both are new in 0.7.0. These checks ran under
Python 3.12, NumPy 2.5.5, trimesh 5.2.6 and manifold3d 4.0.0 on Linux.

## Bolt holes on four grids

The bracket of the [guide](../lighten-a-part.md) has four 6.6 mm bolt holes. We
solved it on four grids with the same filter radius of 6 mm. All runs converged
without a flag. The widest bolt is the largest straight pin that passes a hole,
measured at twelve depths.

| Pitch (mm) | Updates | Widest bolt, `export_stl` (mm) | Widest bolt, `export_part` (mm) | Volume of the part (cm³) |
|---:|---:|---:|---:|---:|
| 4 | 147 | 2.8 | 6.6 | 155.9 |
| 3 | 349 | 3.5 | 6.6 | 150.5 |
| 2.5 | 281 | 5.0 | 6.6 | 149.6 |
| 2 | 400 | 7.1 | 6.6 | 150.0 |

No part reaches outside the original, and no kept cell is empty in any of them.

## Displacement

`summary` counts a cell as full if its center lies in the file. We repeated the
analysis of the same files on a 1 mm grid and with quadratic tetrahedra that
fill the saved surface. The tetrahedra come from TetGen and scikit-fem.
The table gives the deflection under load in mm.

| Part | `summary` on the grid of the design | 1 mm grid | Tetrahedra |
|---|---:|---:|---:|
| Original, 4 mm | 0.00812 | 0.00831 | 0.00823 |
| Light, 4 mm | 0.0201 | 0.0189 | 0.0187 |
| Light, 3 mm | 0.0187 | 0.0197 | 0.0193 |
| Light, 2.5 mm | 0.0210 | 0.0211 | 0.0207 |
| Light, 2 mm | 0.0189 | 0.0198 | 0.0194 |

`summary` stays within 8% of the tetrahedra, and the 1 mm grid within 2.1%. All of
them clamp the whole back of the plate and spread the load over the pin seat.
They do not cover stress.

A bar with a known elongation and the work of the load are
[tested](../../tests/test_finish.py) to 1e-7 with both CPU solvers. With both
CUDA solvers on an RTX 4090, the displacements of a bracket on a 4 mm and a 2 mm
grid agreed with the CPU to 3e-8 and the largest stress to 3e-7.

## Random parts

We drew 4,200 random parts with one to four round holes. Half of them are blocks
in whole millimetres on a 1 mm grid, some with a notch. The others are often
joined with a turned block, on a grid with a random pitch. The densities are
smooth, projected or only full and empty cells.

| Result | Parts |
|---|---:|
| Closed when read back, and nothing outside the drawn part | 3,805 |
| Saved with a warning, since the file touches itself along a line | 20 |
| Refused by `load_stl`, since the drawn part does | 375 |

A hole that just reaches a face touches it along such a line. Four triangles can
share an edge there, and many programs call the file open. `load_stl` refuses a
part with such an edge. In 18 of the 20 saved files the drawn part touches itself
too, without such an edge. In the other two the design does.

## Reproduce

Use new folders and pip 25.1 or later. The 2 mm run takes about ten minutes, the
others less.

```bash
python -m pip install -e ".[cad,pardiso]" --group validation cadquery
for pitch in 4 3 2.5 2; do
  python scripts/verify_parts.py --pitch $pitch --out parts-$pitch --finer 1 --tets
done
python scripts/verify_parts.py --random 4200
```
