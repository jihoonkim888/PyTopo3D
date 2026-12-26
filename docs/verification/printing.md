# Rules for printing

How the [printing rules](../printing.md) work and what we measured on finished
designs. `python -m scripts.verify_general thickness supports` repeats the
tables.

## Supports

`self_supporting` applies the layer filter of
[Langelaar (2016)](https://doi.org/10.1016/j.addma.2016.06.010). From the plate
upwards a cell becomes the smaller of its own density and the largest density of
five cells in the layer below, the one under it and that cell's four neighbors.
Smooth versions of both keep the filter differentiable. We set the exponent of
the smooth maximum so that carriers of at most 0.5 let at most 0.5 stand on
them. A cell that counts as solid therefore always has a solid carrier. The
[tests](../../tests/test_shaping.py) check this for random densities, and the
derivatives by central differences in all six directions.

The table counts the cells of supports below three designs of 5,040 to 6,400
cells, printed along the given direction. Compliance is that of the solid cells.

| Design | Printed along | Supports before | Supports after | Compliance |
|---|---|---:|---:|---:|
| Beam | +z and −z | 1,252 | 0 | −7% |
| Beam | +x | 60 | 0 | −3% |
| Bridge | +z | 2,120 | 505 | +137% |
| Bridge | −z | 4 | 0 | +25% |
| Bridge | +x | 766 | 0 | +16% |
| Table | +z and −z | 0 | 0 | +8% and +11% |
| Table | +x | 344 | 0 | +3% |

The volume of the bridge is too small to carry its whole deck from below. 46 of
its 360 reserved cells hang, and `optimize` warns about them. Print it the other
way up. Part of the higher compliance along −z and +x comes from the
[thinned copy](general.md#webs-that-hold-together-only-along-edges) that the second loop
optimizes. We bent the saved bridge without this rule on a grid twice as fine.
There the copy cost 7%, not 22% as on its own grid.

Reserved cells take part. One with less than a density of 0.6 below it gives way
under its load, so the design grows up to it. That only steers the solver. Limits
count for the design with all of its reserved cells. A column of reserved cells stands on
its lowest one alone. If its upper cells could also rest on their neighbors, the
lower edge of a thick pad would stay in mid-air. On a 1 mm grid 64 cells along the
edges of a pad three layers thick hung like that. With this rule a loaded pad had
none. A reserved cell without a load gives the design no reason to carry it and
can hang. Under the upper screw pad of a speaker bracket that left 3.6 cm³ of
supports, where the older rule had left 19 cm³.
Where even the full part has nothing below a reserved cell, that cell stays as it is.

## Thickness

`min_thickness` optimizes a thinned copy of the design. The projection turns
filtered densities into solid above 0.5 for the design and above 0.75 for the
copy. A branch thinner than about the filter radius does not survive in the
copy, so it adds no stiffness there and disappears. This is the robust
formulation of [Wang, Lazarov and Sigmund (2011)](https://doi.org/10.1007/s00158-010-0602-y)
with the thinned design alone, which is the softest of their three. Limits hold
for the design itself, as in the [second loop](general.md#webs-that-hold-together-only-along-edges) without this rule.

A filter that only averages over the grid treats the faces of the space like
mirrors, and a wall along a face would come out half as thick. Here the filter
counts what lies outside as empty, except where a load or a support acts, as
[Clausen and Andreassen (2017)](https://doi.org/10.1007/s00158-017-1709-1) discuss.
Along an axis with less room than the thickness, and along an extruded one, the
outside does not count.

`printability` measures the surface at a density of 0.5, as it is saved. A place
counts as thinner than t if no ball of the diameter t fits into the part there.
Plain edges do not count, but a short neck between two thick places does. The balls are measured on cells split into 4 × 4 × 4
parts, or 2 × 2 × 2 beyond 200,000 cells. The table gives the share of the
material that is thinner than t outside reserved cells.

| Design | t (cells) | Without the rule | With it | Compliance of the solid cells |
|---|---:|---:|---:|---:|
| Beam | 2 | 7.3% | 0.0% | +8% |
| | 3 | 66% | 0.0% | +20% |
| | 4 | 92% | 0.0% | +30% |
| Bridge | 2 | 17% | 0.4% | +23% |
| | 3 | 64% | 1.4% | +51% |
| | 4 | 64% | 1.8% | +128% |
| Table | 2 | 0.0% | 0.0% | +6% |
| | 3 | 15% | 0.0% | +7% |
| | 4 | 24% | 0.0% | +12% |

The loaded deck of the bridge is one reserved layer of cells. It holds 36% of the
material and stays thin, since the solver cannot change reserved cells.

The filter radius is the thickness plus a quarter of a cell. In theory the
thickness alone is enough with a threshold of 0.75. The quarter makes up for the
steps of the grid. Without it 0.7% of one beam stayed thinner.

A thickness close to the size of the part leaves few layouts and costs most of
the stiffness. If the volume is too small for one connected layout of such
branches, the result falls apart, so check it with `topo.evaluate`.
Next to `self_supporting` the layers can cut into a branch after its thickness
was set, so measure the result with `topo.printability`.
