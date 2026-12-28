# Load cases, limits and own goals

A problem beyond one load and one volume goes to a second loop,
[`core/general.py`](../../pytopo3d/core/general.py). This page gives its equations and what
we checked. The guides are [loads and limits](../loads-and-limits.md) and
[own goals](../own-goals.md).

## Equations

The stiffness, the filter and the projection are those of the
[first loop](scope.md#mathematical-definition). For load case k with the forces
F_k and the displacement u_k,

    K(rho) u_k = F_k + g(rho)
    d_k = (F_k + g)^T u_k / S_k

g(rho) is the own weight, an eighth of each cell at each of its corners, and
zero without `gravity`. S_k is the sum of the applied forces by magnitude plus
the weight. For a single force the deflection is the mean displacement of the loaded
points along it.

| Problem | Minimized |
|---|---|
| A volume fraction, one or several cases | z with d_k <= z for every case |
| The same with `combine_cases("sum")` | sum of w_k (F_k + g)^T u_k |
| No volume fraction | volume |
| `minimize(function)` | the function |

The volume fraction, displacement limits and own limits are inequalities. A limit
counts as met up to 0.1% above its bound. The derivative of the compliance in
the density of a cell is

    dC_k/drho_e = 2 w^T u_e - p (E0 - Emin) rho_e^(p-1) u_e^T K0 u_e

where w^T u_e is the work of the weight of a full cell. The largest displacement,
the displacement of a surface and `state.derivative` need one more solve with the
same matrix. Its right-hand side is the derivative of the response in the
displacements. For the largest displacement a power sum with the exponent 12 stands
in for the maximum over the loaded points and the corners of all cells with a
density of at least 0.5. The limit is held on the maximum itself.

[`core/mma.py`](../../pytopo3d/core/mma.py) implements the method of moving
asymptotes from [Svanberg (1987)](https://doi.org/10.1002/nme.1620240207). Each
update solves a separable convex approximation through its dual, which has one
unknown per limit. The multipliers of the worst case add up to one. A variable
moves by at most 0.2 per update, or by 1/beta with a sharper projection.

A run ends as [settled](stopping.md#stop-on-a-small-gain) if the goal improved by
at most 0.1% over 50 updates and all limits are met, or by the usual rule on the
change of the design. It ends as `infeasible` if a limit stays broken while the
goal stands still and no design of the last stage had met all limits. That is a
local answer. Another start or more room can still meet the limits. If the last
design breaks a limit that an earlier one met, the best earlier one that was
[measured](#between-two-comparisons) comes back, and `info["returned_update"]` tells
which. Grids of three or four cells across can keep swinging around a limit until
`maxloop`.

## Webs that hold together only along edges

A projection can end in webs of cells that touch only along edges. On the grid
such a web is stiff. In the saved surface it falls apart. The first design of the
[arm](../loads-and-limits.md) for two load cases had them:

| Arm | Optimizer sees | Pieces by cell faces | Largest displacement on its grid (mm) | Saved part on a 1.25 mm grid (mm) | Weight of the saved part |
|---|---|---:|---:|---:|---:|
| Worst case | the design | 1 | 0.305 / 0.345 | 0.662 / 0.344 | 54.0 g |
| Worst case | a thinned copy | 1 | 0.315 / 0.394 | 0.313 / 0.380 | 52.9 g |
| Limits of 0.5 and 0.7 mm | the design | 71 | 0.458 / 0.654 | 2.66 / 6.40 | 29.1 g |
| Limits of 0.5 and 0.7 mm | a thinned copy | 1 | 0.494 / 0.707 | 0.494 / 0.679 | 36.3 g |

With a projection this loop therefore optimizes a slightly thinned copy, solid
where the filtered density exceeds 0.65 instead of 0.5. Such webs do not survive
in the copy, add no stiffness and disappear. A single load costs a few percent of
stiffness: the arm for flight alone deflected by 0.182 mm with the copy and 0.170 mm
without. The same idea with more thinning gives [`min_thickness`](printing.md#thickness).

For the worst of several cases the deflections of the copy end level. Those of the design
lie a little apart, 0.31 and 0.39 mm for the arm. We tried to level the design
instead. On 24 random problems that changed the largest deflection by a median of 0.3%, and
in two it was 18% and 50% worse.

The limits hold for the design itself. Every five updates the loop compares it
with its copy and shifts the bound of the copy by the ratio of the two. The step
of that shift shrinks whenever the ratio turns round, and the ratio stays below
four. A callback gets the density of the design with the values of its copy, as the
log does. The history and `info` have the values of the design.

`python -m scripts.verify_general cases firm` repeats the table.

## Between two comparisons

In the other four updates the loop estimates how far the design is from its limits,
from its copy and the ratio of the two at the last comparison. A run does not go back to an
estimate. Until one design of the last stage has been measured within all limits, the
loop measures each of them. After that it measures those that look more than 0.1%
better than the best so far and at most 0.3% beyond a limit. The path of the optimizer
and the update at which it stops stay the same.

Version 0.7.0 took the bound of the copy for the estimate, which can lag far behind the
ratio, and kept only the best design that seemed to meet its limits. One run of
[our tests](../../tests/test_general.py), cut off after 250 updates on Apple silicon with
SciPy 1.15.3, had 103 such designs in its last stage. 100 of them broke the limit, by up
to 75%. Three had met it. A lighter one that had not took their place, and the last
design came back, 17% beyond the limit.

`python -m scripts.verify_general cut` solves 160 small problems of 360 to 2,208 cells.
It works out what comes back if a run is cut off after any update of its last stage.

| Settings | Problems | Could lose a design within the limits, 0.7.0 | Now | More solves | At most |
|---|---:|---:|---:|---:|---:|
| Defaults | 20 | 0 | 0 | 0% | 0% |
| Defaults and a printing direction | 20 | 4 | 0 | 10.9% | 19% |
| Defaults and a minimum thickness | 20 | 0 | 0 | 1.5% | 3% |
| `projection=True` | 60 | 8 | 0 | 3.3% | 17% |
| `projection=True` and a printing direction | 20 | 0 | 0 | 8.7% | 33% |
| `projection=True`, limits on the deflection | 20 | 2 | 0 | 4.0% | 16% |

With the defaults and nothing but a limit every design is measured anyway. With 0.7.0 a
design up to 29% beyond its limit came back. No cut of these problems returns a design more
than 0.1% heavier than with 0.7.0. It can happen in others, since a design that meets its
limits but is estimated further beyond them is passed over. The arm with two limits
[below](#the-arm-of-the-guide) took 1,064 solves instead of 966 and ended at the same
density to the last bit.

A measurement takes one solve per load case, and a limit of your own can need another
for its derivative. A run that never meets its limits is measured in every update of its
last stage. With one limit on the largest displacement in every case that is 36% more
solves there. With limits on the deflection it is 67%, since an update takes fewer solves
to begin with. Short runs also pay more: 15 small beams with such a limit and a single
stage, which ended after 44 to 183 updates, took 15% to 60% more.

An estimate can still be wrong. Of the designs that callbacks and the log called met
between two comparisons, 14% were not, after 73% with 0.7.0. `info["limits"]` is
always measured.

Extra checks need equilibrium for each load and can require additional
adjoints for a user function. The checkout can [reuse a load basis](acceleration.md#what-reuse-saves)
for dependent forces.

## Checks

Run `pytest tests/test_general.py tests/test_mma.py tests/test_several_loads.py`.

| Check | Result |
|---|---|
| Five box beam of Svanberg (1987) | Weight 1.340 at the published sizes |
| Two limits, and six random worst-case problems, against SciPy SLSQP | Same answer to 1e-5 |
| Derivatives of every response, central differences, both solvers | Agree to 2e-6 of the largest entry, 1e-5 for the largest displacement |
| Matrix-free against a direct solver, several loads | Displacements agree to 1e-7 |
| Slender cantilever under its own weight, 8 cells high | Within 1% of q L⁴/(8 E I) plus shear |
| Torque on a round shaft, radius 8 cells | Exact moment, no net force, twist within 5% of theory |
| Worst case of two loads, without a projection | Both deflections end level to 1% |
| Lightest arm for the deflections of the stiffest one | Same volume within 6% |

## Light designs and their saved parts

`python -m scripts.verify_general light` designs 40 random cantilevers of 360 to
2,208 cells with one to three loads. No point may move further than 2.5 to 10
times as far as in the full part. All 40 runs converged, after 274 updates on
average, and met their limits up to 0.1%. In two of them the thinned copy held
the design back at 61% and 74% of its limit.

We saved every design, bent the file on a grid twice as fine and compared the
largest displacement with the limit.

| Cells across the thinner side | Designs | Largest displacement of the saved part over its limit |
|---|---:|---:|
| 4 | 14 | up to 1.14 |
| 5 and 6 | 13 | up to 1.10 |
| 7 and 8 | 13 | up to 1.01 |

A copy that starts at 0.6 instead of 0.65 gave designs 4% lighter on average, but
the saved part of one, 8 cells across, moved 34% beyond its limit.

## Against optimality criteria

A limit that never matters sends a classic problem through the second loop, here
without a projection. Both loops stop in a local minimum, not always the same one.

| Grid | Volume | Optimality criteria | Moving asymptotes | Difference |
|---|---:|---:|---:|---:|
| 16 × 6 × 6 | 40% | 1.1963 in 74 updates | 1.3145 in 48 | +9.9% |
| 24 × 8 × 12 | 30% | 0.5424 in 91 | 0.5757 in 171 | +6.1% |
| 30 × 4 × 15 | 40% | 0.7502 in 63 | 0.7468 in 53 | −0.4% |

## The arm of the guide

The [arm](../loads-and-limits.md) has 9,216 cells of 2.5 mm. We bent every design
as solid cells and every saved part on a grid of 1.25 mm, under each load alone.
The times are for one thread of an AMD Ryzen 7 7800X3D with other work running.

| Made for | Updates | Time | Weight | Deflection in flight, cells / saved | Deflection in handling, cells / saved |
|---|---:|---:|---:|---:|---:|
| The worst of both cases | 209 | 72 s | 52.9 g | 0.312 / 0.309 mm | 0.388 / 0.374 mm |
| Both forces as one case | 306 | 45 s | 53.8 g | 0.965 / 0.995 mm | 0.772 / 0.784 mm |
| Limits of 0.5 and 0.7 mm | 216 | 217 s | 36.3 g | 0.490 / 0.489 mm | 0.697 / 0.669 mm |
| Flight alone | 180 | 31 s | 53.0 g | 0.184 / 0.182 mm | 3.04 / 3.24 mm |
| Handling alone | 180 | 31 s | 53.0 g | 1.49 / 1.59 mm | 0.375 / 0.370 mm |

`python -m scripts.verify_general optimizers cases` repeats both tables. For these independent loads,
an update takes one solve per load case, and one more per limit on the largest displacement.
On 153,600 cells with two cases it took 6 seconds on one core. The solves of one
design run side by side on as many cores as `OMP_NUM_THREADS` allows, or on all
of them if it is not set. The first and the third arm then took 42 s and 113 s.
The result is the same to the last digit.
