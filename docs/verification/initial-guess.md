# Starting from another design

This record covers `initial_guess`, which is newer than 0.6.0. The
packaged problems ran on an RTX 4090 with the default matrix-free solver
and CuPy 14.2.0. Everything else ran on the CPU with PyPardiso unless
noted. See the [guide](../research.md#start-from-another-design) for usage.

## Contract

* Without a guess the solver behaves as before. In 14 problems covering
  projection, stages, masks, a fixed design and a full budget, all 1,023
  states had the same bits as at revision `e4bb06c`, with SciPy and with
  PyPardiso.
* State zero follows the documented steps. On a 7 × 5 × 3 grid with an
  obstacle and a pad it matched a dense calculation that shares no filter
  or projection code, to 1e-10 at beta 0, 1 and 16.
* Values in excluded and prescribed cells have no effect.
* Each fitting step has unit length. That is stable while the squared
  norm of the filter restricted to free cells stays below 2. A search for
  unfavorable masks on grids of up to 216 cells found at most 1.12.
* `Result.filtered_density` recovers the field before the projection of
  the returned state to 1e-9.

## CUDA

The complete [GPU suite](../../tests/gpu/README.md) passed on the RTX
4090, 53 tests with nine for this option.

* State zero matched the CPU to 1e-9 with both solvers.
* Without a guess the runs matched revision `e4bb06c` as closely as
  repeated runs of that revision match each other. Over 16 repeats of
  three problems, densities varied by up to 9.7e-6 with assembled CUDA
  and 3.0e-9 with the matrix-free solver. State zero never varied.
* Fourteen of the refinements below also ran on the CPU. After ten
  updates both gave the same percentages to two decimals.
* A broken guess can leave a part that only the void stiffness holds.
  With gaps of 4, 8 and 16 cells in Clearance, the matrix-free solver
  finished state zero in less than a second, and ten updates restored
  the load path. With assembled CUDA and a gap of 4 cells, state zero
  took 31 s and the next state 5 s. Keep the default solver for such
  designs.

## Ten updates from altered designs

We solved each problem from the even start until it converged, altered
the design and refined it for ten updates at a fixed beta of 16. The
table gives the updates of the full run, then the compliance of each
refined design against the unaltered one.

| Problem | Grid | Full run | `filtered_density` | `density` | Thresholded | Noisy | Blurred | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Edge load, −z | 36 × 12 × 18 | 164 | +0.8% | +1.9% | +1.9% | +2.1% | +2.1% | +3.0% |
| Center load, −z | 36 × 12 × 18 | 301 | +0.8% | +2.0% | +1.8% | +1.7% | +2.5% | +10.0% |
| Center load, −y | 36 × 12 × 18 | 463 | +1.0% | +2.6% | +2.8% | +3.2% | +3.6% | +5.0% |
| Arch | 108 × 24 × 42 | 569 | +0.4% | +0.6% | +0.7% | +0.5% | +1.0% | +0.8% |
| Canopy | 64 × 64 × 40 | 702 | +0.6% | +0.7% | +0.8% | +0.6% | +1.1% | +2.8% |
| Clearance | 64 × 28 × 36 | 1237 | +0.6% | +1.1% | +1.1% | +1.0% | +3.1% | +1.6% |
| Dome | 76 × 76 × 28 | 563 | +1.0% | +1.8% | +1.9% | +1.4% | +11.9% | +31.0% |
| Fork | 68 × 52 × 18 | 783 | +0.8% | +1.5% | +2.2% | +1.4% | +3.1% | +3.9% |
| Pedestal | 51 × 31 × 38 | 425 | +0.2% | +0.2% | +0.2% | +0.3% | +1.1% | +3.0% |
| Portal | 68 × 20 × 52 | 1157 | +0.9% | +1.9% | +2.0% | +1.9% | +6.5% | +2.7% |
| Rotor | 72 × 72 × 12 | 422 | +0.8% | +1.6% | +2.0% | +1.6% | +1.8% | +2.9% |
| Spire | 44 × 44 × 68 | 496 | +1.3% | +3.2% | +3.2% | +2.6% | +19.6% | +3.8% |
| Vault | 64 × 64 × 32 | 880 | +0.6% | +1.1% | +1.1% | +0.8% | +1.3% | +1.1% |

The first three rows are cantilevers with a volume limit of 0.2 and a
filter radius of 3.3. Their load acts on the bottom edge or on four cells
at the center of the free end, in the direction shown. The others are
packaged problems. All 60 refined designs of these connected the loads to
the supports at a density of 0.5.

Thresholded copies keep the densest cells up to the original volume.
Noisy copies blur these cells by 0.7 cells and add normal noise with a
deviation of 0.15. Blurred copies use 1.5 cells. The gap removes two
layers of cells across x at the middle of the grid. Spire recovered least
from the blur and Dome from the gap.

A coarse grid can behave differently. On a 16 × 4 × 10 cantilever with a
volume limit of 0.3 and a radius of 1.8, a copy blurred by one cell was
still 33.9% above the original after ten updates. It converged 20.3%
above it at fixed beta, and 1.6% above it with all beta stages.

## A lower volume limit

Each row starts from the converged design at the higher limit. The table
compares the converged compliance with a run from the even start at the
lower limit. Update counts are in parentheses. The problem is the
cantilever of [example 16](../../examples/16_initial_guess.py) on other
grids, with projection to beta 16 and `continuation_interval=20`.

| Grid | Radius | Volume limit | Even start | `filtered_density`, final stage | `filtered_density`, all stages | `density`, final stage |
|---|---:|---|---:|---:|---:|---:|
| 12 × 4 × 6 | 1.5 | 0.40 → 0.35 | 106 | +2.8% (87) | −0.8% (102) | +8.4% (71) |
| 12 × 4 × 6 | 1.5 | 0.40 → 0.30 | 95 | +6.6% (69) | −1.6% (112) | +10.5% (49) |
| 12 × 4 × 6 | 1.5 | 0.30 → 0.25 | 95 | −8.1% (106) | −4.0% (117) | −0.7% (19) |
| 12 × 4 × 6 | 1.5 | 0.30 → 0.20 | 110 | −1.9% (22) | −2.4% (93) | +7.3% (33) |
| 14 × 5 × 7 | 1.6 | 0.40 → 0.30 | 101 | +3.7% (122) | +0.8% (103) | +7.0% (94) |
| 14 × 5 × 7 | 1.6 | 0.30 → 0.20 | 129 | −10.6% (78) | −4.2% (133) | −9.0% (133) |
| 16 × 4 × 8 | 1.5 | 0.40 → 0.30 | 120 | +3.9% (49) | +1.6% (116) | +5.8% (77) |
| 16 × 4 × 8 | 1.5 | 0.30 → 0.25 | 98 | −0.7% (70) | −1.0% (123) | −0.6% (88) |
| 16 × 4 × 8 | 1.5 | 0.30 → 0.20 | 113 | +9.2% (32) | −2.2% (115) | +5.0% (166) |
| 16 × 4 × 10 | 1.8 | 0.30 → 0.25 | 120 | −1.7% (63) | −0.4% (123) | +61.1% (57) |
| 16 × 4 × 10 | 1.8 | 0.30 → 0.20 | 124 | −10.5% (64) | −5.5% (103) | +51.0% (100) |
| 18 × 4 × 9 | 1.5 | 0.30 → 0.25 | 188 | −0.3% (31) | +0.4% (136) | +1.9% (86) |
| 18 × 4 × 9 | 1.5 | 0.30 → 0.20 | 112 | +2.6% (80) | +2.0% (108) | +3.5% (105) |
| 16 × 6 × 8 | 1.8 | 0.40 → 0.30 | 122 | −1.3% (140) | −2.8% (107) | +1.7% (108) |
| 16 × 6 × 8 | 1.8 | 0.30 → 0.25 | 141 | −1.3% (46) | −1.4% (102) | +0.1% (87) |
| 16 × 6 × 8 | 1.8 | 0.30 → 0.20 | 132 | −9.1% (47) | −2.9% (98) | −9.2% (95) |
| 20 × 4 × 10 | 1.5 | 0.25 → 0.20 | 97 | −2.6% (67) | −3.2% (94) | −0.9% (45) |
| 18 × 6 × 9 | 1.8 | 0.25 → 0.20 | 188 | −2.6% (39) | −0.8% (165) | −2.6% (91) |

## Changed loads

On a 24 × 8 × 12 cantilever with a volume limit of 0.2, the load on four
cells at the center of the free end moved up by two cells. Starting from
the earlier `filtered_density` at fixed beta took 50 updates instead of
193 and ended 2.6% above the even start. Turning the load by about 16
degrees took 200 updates instead of 127 and ended 0.4% above it.
