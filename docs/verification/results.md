# Numerical review and measured results

For the development branch see [solid designs, limits and grid studies](solid-design.md)
and [solver checks after 0.8.0](solver-checks.md).

For 0.8.0 see [OC timings, multiple loads, CUDA and Apple GPU checks](acceleration.md).

For what is new in 0.7.0 see the [matrix-free CPU solver](cpu-matrix-free.md),
[saved parts](parts.md), [load cases and limits](general.md),
[printing](printing.md), [stress](strength.md) and
[starting from another design](initial-guess.md).
For 0.6.0 see the [Dome and cantilever timings](gpu-performance.md),
[GPU solver checks](../matrix-free.md) and [mount and gripper records](../industrial.md#recorded-results).
See the [current stopping checks](stopping.md) for the paired Top3d
comparisons, STEP bracket and all twelve packaged benchmarks.
See the [development study](research-results.md) for CAD load transfer, independent FEM and the difference between grid checks and closed STL volume.

## 0.7.0 on a GPU

All 57 GPU tests passed on an RTX 4090 with CuPy 14.3.0. Cantilever, MBB,
Clearance, Pedestal and Rotor stopped after the same number of updates as with
0.6.1 on the same machine. No density differed by more than 1e-5 and no cell
changed sides at 0.5. In three runs each, the times of the three larger problems
agreed within 10% and the memory was equal. For a problem with two load cases and
its own weight, `summary`, `evaluate` and `stress` agreed with the CPU to 1e-7.

## Local 0.6.0 checks

The current Top3d controls passed with the three-update rule. In both
grids zero cells exceeded the absolute density difference limit of 0.05.
At a binary cutoff of 0.5, the 30 × 10 × 2 and 12 × 6 × 8 cases differed
from the reference in zero and two cells respectively. Repeating the
historical one-update control reproduced the 72/600 discrepancy. The
reference OC control reproduced both binary fields. See [stopping](stopping.md)
for the individual margins and the limits of this test.

The [independent H8 study](independent-fem.md) reproduced the four
scikit-fem controls to a maximum relative compliance difference below
8e-14 with both SciPy and PyPardiso. In the slot example, changing the
surface reduced the volume from 480 to 432 mm³ despite identical cell
centre samples. Reanalysis of that surface on two tetrahedral meshes
gave 0.529992 and 0.687617 N mm. A grid check alone cannot certify a mesh.

The full CPU suites passed under Python 3.10, 3.11 and 3.12. The
historical wheel control requires a SciPy-only environment. Invoking it
with PyPardiso failed its solver assertion, as expected from the fixture.
The separate PyPardiso suite skipped those two controls. The 3.12
environment with CAD and external FEM dependencies passed 394 tests.
The CUDA suite passed 44 tests on one GPU. All seven notebooks ran with
local package imports in place of remote installation. The [two-device checks](../matrix-free.md#two-independent-designs)
are outside these counts.

### GPU default regression

All 15 numbered examples ran. Example 06 compares the same three updates
on both devices. Its `maxloop` stop is intentional. Example 15 gave the
same stop counts for Cantilever and MBB on one and two GPUs (66 and 42).
The largest absolute density difference between the two schedules was
below 6e-11. Each worker solved an independent problem.

The [bracket](../../examples/08_bracket.py), [load paths](../../examples/09_load_paths.py)
and [channel](../../examples/10_channel.py) used the same loads, supports
and masks as the earlier assembled CUDA runs. At a density cutoff of 0.5,
the bracket changed 13 of 29,341 cells and the bridge changed 22 of 13,440.
The bracket stopped at 738 updates instead of 772 and the bridge at 181
instead of 196. Canopy, Vault and Channel retained their binary fields.
The bridge still had a separate component. Rechecking all ten saved
densities with PyPardiso gave the same quality flags within each pair.
For a fixed density, the largest relative compliance difference between
a GPU solve and the CPU direct solve was below 2.2e-7.

The [benchmark and STEP repeats](stopping.md#matrix-free-repeat) compare
the same problem fingerprints. The [industrial checks](../industrial.md)
also test the exported triangles at the specified tool paths and seats.

Two roundoff cases have regression tests. In a full 4 × 4 × 4 block, a
sparse filter produced values one floating-point step above 1. Bounding
the filter output fixes the handoff from optimization to evaluation.
All 17 previously rejected archived fields passed reanalysis without
editing the files. Physical and binary compliance agreed with PyPardiso
to within 2.7e-8 relative error. On a 2 × 1 × 3 grid at full volume, the
linear volume estimate could exceed six cells by one floating-point step.
Using the physical sum avoids an unnecessary OC bisection in that case.

## Earlier versions

For PyTopo3D 0.5.0 see the [nine-case comparison and controls](output-quality.md#automatic-load-preservation)
and the [change to load preservation](migration.md). The study reports
convergence, load paths and compliance after STL export separately.

Reviewed 2026-12-15 against v0.3.1 (9c405bb). For the 2026-12-16 release checks, see the [external comparison and known 12% shape discrepancy](top3d.md). See the
[contract](scope.md), [predefined acceptance checks](plan.md) and
[migration guide](migration.md). This is a local verification record for
the reviewed changes. The measurements below describe the pre-release review.

## What the original tests missed

Both SciPy and PyPardiso passed the original 83 CPU tests. The existing
30 × 15 × 10 GPU check failed. After 12 OC updates, 29.0% of cells differed
from CPU by more than 0.05 density units (allowed 2%). The old GPU code
applied the forward density filter to gradients. A one-step check now
captures both derivatives at the OC boundary and checks the actual backend.

| Reproduction on the original code | Observation | Resolution and evidence |
|---|---|---|
| Mask at [1,2,0], 4 × 3 × 2 grid, derivative at [1,1,0] | Volume derivative 1.138126 vs finite difference 1.039543. For p=1 the compliance derivative was −44.75051 vs −38.25130. | Apply the masked adjoint to both fields. Check two step sizes, four locations and p=1,3 in test_independent_fem.py. |
| First saved state, same grid without mask | Recorded 0 vs independently solved 1932.080354. Later states were one update ahead of the objective. | Evaluate the exact saved state and include the last frame off cadence. |
| Force scaled by 1e-8 or 1e8 | A fixed multiplier bracket could violate volume or remove material despite unchanged relative gains. | Scale OC gains, check the reachable slack endpoint and return a feasible trial. |
| Zero or invalid inputs, invalid solver output | Empty clamps could fall back to another problem. A tiny positive radius could erase the field. | Validate effective boundary conditions, exact filter diagonal and true solver residual. Exercise failed snapshots and unavailable solvers in test_numerical_contract.py. |
| Repeated run name, saved CLI configuration, GIF labels | Overwritten results, missing parameters and frame indices used as iterations. | Reserve unique directories, record effective inputs, preserve update numbers and final solver status. |
| Centred obstacles, simple solid blocks and a one-layer TPMS input | Asymmetric geometry, half-cell offset, inward winding and trimmed TPMS boundaries. | Evaluate shapes at cell centres. Check mesh extent, orientation, finite coordinates and winding in test_interface_contract.py. |

An independent reviewer examined the numerical core and the interface files
in separate passes before and after changes. The second review led to
additional tests for zero-density OC moves, missing GPU solvers, empty
supports, failed snapshots, smoothing overshoot and single-layer TPMS.
Claims were checked against the implementation or small examples. For
example, the proposed TPMS NaN failure did not reproduce on the tested
block. A spacing error did reproduce. Finite boundary samples now avoid
infinite interpolation endpoints.

## Verification coverage

* Element stiffness agrees with an independently integrated 2 × 2 × 2
  Gauss rule at three Poisson ratios. Six rigid modes, existing uniaxial
  anchors, direct dense assembly, free residual, reactions and external
  work agree within the [protocol](plan.md). The first three OC updates
  match a dense solver using a separately constructed all-pairs filter.
* Existing golden arrays and comparison limits are unchanged. The
  all-pairs weight check was tightened from 1.01e-6 to 1e-12 after removing
  the artificial self-distance.
* CLI and API results match in the small subprocess case. Invalid requested
  exports fail explicitly. The wheel installed into a clean environment,
  passed dependency checks and completed a three-update solve outside the
  checkout with compliance 1625.643780 and volume fraction 0.44999993.

| Local environment | Passed | Skipped |
|---|---:|---|
| Python 3.10, SciPy | 150 | CUDA module, tomllib packaging assertion |
| Python 3.11, SciPy | 151 | CUDA module |
| Python 3.12, SciPy | 151 | CUDA module |
| Python 3.12, PyPardiso | 151 | CUDA module |
| Python 3.12, SciPy + CuPy | 155 | Two regressions specific to machines without CuPy |

No failures in these runs. The CUDA environment executed six GPU tests.
Warnings include release notices and dependency deprecations from
scikit-image with NumPy. Run pytest under each environment separately.
The CI workflow tests the SciPy source tree before installing the wheel
dependencies. GPU checks remain manual. See [GPU setup](../../tests/gpu/README.md).

## Fixed-budget measurements

Single runs in fresh Linux processes. Python 3.12.3, NumPy 2.5.5, SciPy
1.18.1, PyPardiso 0.4.7 or CuPy 14.2.0 with CUDA runtime 12.9, RTX 3050.
Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.
Each run uses the default clamp and edge load, volfrac 0.3, penal 3,
rmin 3, tolx 0.01 and maxloop 12. All reached the **iteration cap**.
Elapsed time includes setup and final evaluation. Standalone filter timing
uses an additional build before the solve. Peak RSS includes native libraries
and excludes device memory. These samples do not establish general speedups.

| Grid | Backend | Solve (s) | Filter (ms) | Peak RSS (MiB) | Compliance | Max density difference from SciPy |
|---|---|---:|---:|---:|---:|---:|
| 12 × 8 × 6 | SciPy | 0.588 | 3.92 | 92 | 7556.3313 | 0 |
| 12 × 8 × 6 | PyPardiso | 0.339 | 3.73 | 118 | 7556.3313 | 1.50e-13 |
| 12 × 8 × 6 | CuPy | 0.414 | 3.67 | 724 | 7556.3357 | 7.62e-7 |
| 30 × 15 × 10 | SciPy | 23.906 | 36.87 | 348 | 16578.8295 | 0 |
| 30 × 15 × 10 | PyPardiso | 9.907 | 62.22 | 349 | 16578.8295 | 9.21e-12 |
| 30 × 15 × 10 | CuPy | 1.963 | 51.15 | 777 | 16578.7965 | 5.87e-6 |

Zero cells exceeded 0.05 difference on either grid. The filters contained
35,392 and 338,464 entries. The CuPy memory pool retained 12,003,328 and
102,087,680 bytes after the respective solves. This is not peak VRAM.

Run from the repository root in each CPU environment. Use `--assembled` for the
historical CPU measurements and `--gpu --assembled` for CuPy.
Omit --large for the smaller grid. Use distinct output paths per run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. /usr/bin/time -v python scripts/verify_backends.py --large --assembled --save large-cpu.npy
PYTHONPATH=. /usr/bin/time -v python scripts/verify_backends.py --large --gpu --assembled --save large-gpu.npy
```

## Independent convergence run

For the 12 × 8 × 6 case, add examples/obstacles_config_cylinder.json and
allow 2000 updates at the same tolerance. All three backends stopped at
update 89 with maximum change about 0.008379, volume fraction 0.300000
and zero density in all 48 excluded cells. Final compliance was 5541.836896
for both direct solvers and 5541.836744 for CuPy. Maximum density differences
from SciPy were 1.38e-14 for PyPardiso and 2.52e-7 for CuPy. The GPU suite
includes this problem as a separate convergence check.

## Comparison limits and release checks

The [original paper, sections 2.4 and 3](https://arxiv.org/pdf/2504.05604)
describes sensitivity filtering and a 32 × 16 × 16 example with a point
load, a cylinder and 20% volume. This tree filters physical density and
differentiates that map. Its default load covers an edge. The public
element force input also spreads a load over eight nodes. The paper's
example lacks a complete numerical fixture. No exact replication of its
figures, timings or a MATLAB runtime is claimed. A subsequent [GNU Octave
run](top3d.md) compares against the authors’ MATLAB source. The independent dense
implementation above supplies the numerical comparison.

Before a release, repeat the solver matrix for the candidate wheel, inspect
changes in saved designs for affected users, and follow
[RELEASING.md](../../RELEASING.md). Test additional platforms and GPU
versions before extending compatibility claims. Geometry checks do not
establish physical equivalence of a thresholded or TPMS mesh.
