# When to stop a density optimization

The 0.6.0 default is three consecutive updates with `change <= tolx`.
A single small change can be temporary. In the 30 × 10 × 2 Top3d control,
the first such update was 67. The next update exceeded the tolerance.
With the new rule, the first qualifying sequence ended at 121. The
[archived comparison](top3d.md) still reproduces the original failure.

## Contract

* The measure is the maximum absolute change in the design variables.
  With projection, take the larger of this and the maximum absolute change
  in physical density. The default tolerance remains 0.01.
* Count only updates made at the final penalty and projection parameters.
  Initialization and the update that changes the parameters do not count.
  A change above the tolerance resets the count. Sampling frequency has
  no effect. The test uses the unrounded change. Near the threshold,
  floating-point differences between runs can alter the stopping update.
* The last allowed update can complete the sequence. Otherwise a free
  design that reaches the cap reports `maxloop`. A fully prescribed design
  is evaluated at step zero and reports `fixed_design=True`.
* For historical runs use `convergence_steps=1` or `--convergence-steps 1`.
  The [settings loader](../research.md) uses one when a saved record
  predates this field. Keep the original solver, loads, settings and masks.
* `converged` reports a stopping condition. Check feasibility, equilibrium,
  load paths, geometry and discretization error separately.

## Paired external checks

We ran [Top3d 1.0](https://github.com/kliu99/Top3d/releases/download/1.0/top3d.m)
under GNU Octave 8.4.0. Its original stopping condition, OC bisection and
200-update budget were unchanged. We used the [same mapping, tolerances
and common final-field evaluator](top3d.md) as before. Both Python runs
used the same OC update with automatic load preservation disabled to
match this reference problem. Only the stopping count changed.

| Top3d grid | Solver | Updates | Final compliance | Relative error | Cells with absolute density error > 0.05 | Binary differences at 0.5 |
|---|---|---:|---:|---:|---:|---:|
| 30 × 10 × 2 | Top3d | 119 | 964.087836 | — | — | — |
| | Python, 1 | 67 | 972.960024 | 0.92027% | 72/600 | 14 |
| | Python, 3 | 121 | 964.058501 | 0.00304% | 0/600 | 0 |
| 12 × 6 × 8 | Top3d | 98 | 4547.399297 | — | — | — |
| | Python, 1 | 98 | 4547.899227 | 0.01099% | 0/576 | 0 |
| | Python, 3 | 100 | 4546.846709 | 0.01215% | 0/576 | 2 |

Both new runs meet the existing 2% cell limit and all other comparison
limits. The largest absolute density differences were 0.02333 and 0.00156.
In the second case the compliance error increased slightly and two cells
changed sides of the binary cutoff. The acceptance test compares continuous
density. It cannot certify a thresholded part.

A separate [research API replay](independent-fem.md#reproduction) found
the same three detached two-cell components on the first grid in both
the reference and the new Python result. Both retained a path to the
clamp. On the second grid the new binary field had 136 occupied cells
out of 576 (23.61%) at a 30% target. This matters when comparing stiffness
after thresholding.

Relative errors at the same evaluated field were below 7 × 10⁻¹³ for
compliance and both filtered gradients. Different bisection policies
already produced a maximum density difference of 0.000326 after one
update on the first problem. The single-update Python run stopped when
the change fell to 0.009458, just before it rose to 0.010719. The three
final changes were 0.008223, 0.006360 and 0.004953. In a separate diagnostic,
substituting the reference OC update in the single-update run reproduced
both reference iteration counts and both binary fields.

## Stop on a small gain

The last percent of stiffness can take most of the updates. Set
`gain_tolerance=0.001` to stop once the compliance at the current state is at
most 0.1% below its value 50 updates earlier. Both states must belong to the
final stage. The current value must also lie within 0.1% of the lowest one of
that stage, so that a run does not end while the compliance climbs. The result
then reports `stop_reason="settled"`. Its layout can still move, so use the
default rule for a comparison between solvers.
[Huang and Xie](https://doi.org/10.1016/j.finel.2007.06.006) also stop on the
change of the compliance over several iterations.

The table applies the rule to the recorded compliance of ten packaged
benchmarks. The rule changes no update, so these are the states at which a run
would have ended.

| Case | Updates with the default rule | Updates until settled | Compliance above the converged design |
|---|---:|---:|---:|
| Arch | 569 | 355 | 0.29% |
| Canopy | 702 | 460 | 0.34% |
| Clearance | 1,238 | 633 | 0.67% |
| Dome | 563 | 463 | 0.16% |
| Fork | 783 | 738 | 0.07% |
| Pedestal | 425 | 260 | 0.11% |
| Portal | 1,157 | 611 | 0.96% |
| Rotor | 422 | 422 | 0% |
| Spire | 496 | 496 | 0% |
| Vault | 880 | 412 | 0.72% |

## Choice of count

[Top3d](https://www.top3d.app/) checks a maximum design change.
[Ferrari and Sigmund](https://arxiv.org/pdf/2005.05436) also illustrate
norm-based changes in physical density. [Tosca Structure](https://docs.software.vt.edu/abaqusv2025/English/TsoUserMap/tso-c-user-TopOpt-StopCond-ConvCrit.htm)
describes objective and density tests with a minimum iteration count.
The three-update setting is a PyTopo3D heuristic.

For each of eight unprojected, unmasked CPU cases, we continued the same
OC trajectory for 200 updates. Each entry is the first update at which
the specified test could have stopped that trajectory. The objective
test uses absolute relative compliance change ≤ 0.001. “Both” also
requires a maximum design change ≤ 0.01 on that update. The stationarity
column uses the diagnostic below at 0.01.

| Control | 1 update | 2 | 3 | 5 | Objective | Both | Stationarity |
|---|---:|---:|---:|---:|---:|---:|---:|
| top3d-30 | 67 | 120 | 121 | 123 | 41 | 67 | 55 |
| top3d-12 | 98 | 99 | 100 | 102 | 56 | 98 | 131 |
| mbb | 40 | 41 | 42 | 44 | 32 | 40 | 37 |
| cantilever | 50 | 51 | 52 | 54 | 34 | 50 | 74 |
| beam-0.25 | 59 | 179 | 180 | 182 | 47 | 59 | — |
| beam-0.35 | 91 | 92 | 93 | 95 | 48 | 91 | 64 |
| beam-0.45 | 100 | 101 | 102 | 104 | 33 | 100 | 46 |
| beam-0.55 | 85 | 86 | 87 | 89 | 29 | 85 | 60 |

In the next 20 updates the design change exceeded 0.01 again in three
of eight cases after a single crossing, one of eight after two and one
of eight after three. After five, one of seven with a full follow-up
window rebounded. Only 18 updates remained for beam-0.25. The cantilever rebounds at
55 even after a five-update sequence. The second Top3d case rebounds
later, at 130. These data cannot identify an optimal count. Three also
screens out the two-update dips observed on the projected bracket below.
The largest compliance decrease from one to three was 3.08% on beam-0.25.

The [diagnostic script](../../scripts/verify_stopping.py) uses the
gradients of compliance and volume with respect to the design variables
after applying the filter adjoint. For a nonnegative multiplier λ, let
`g = (dc + λ dv) / max(abs(dc))`. Minimize the maximum of `x g`,
`−(1−x) g` and `λ |volume−budget| / (n max(abs(dc)))` across cells and
the volume constraint. This bound-weighted KKT residual assumes a feasible
design and positive volume gradients. The threshold is diagnostic. The
default rule does not test stationarity or guarantee global optimality.

## STEP bracket

These CUDA runs used the same four problem fingerprints and settings
as the [archived study](research-results.md), apart from the stop count.
The physical filter radius remained 1.5 mm. Compliance is in N mm.

| Pitch (mm) | Mount | Updates, 1 → 3 | Physical / binary compliance at 3 | Face components | STL (mm³) | Flags |
|---:|---|---:|---:|---:|---:|---|
| 1 | Layer | 211 → 213 | 1.252264 / 1.245141 | 11 | 378.89 | Components, enclosed volume |
| 1 | Annuli | 230 → 232 | 1.428879 / 1.419821 | 1 | 377.97 | Enclosed volume |
| 0.5 | Layer | 295 → 473 | 1.400788 / 1.356627 | 1 | 389.56 | None |
| 0.5 | Annuli | 233 → 235 | 1.368712 / 1.327418 | 1 | 389.74 | None |

In the 0.5 mm layer case, updates 295–297 gave 0.009686, 0.009890
and 0.010085. A second two-update dip started at 359. The first qualifying
three were 471–473. The density at 295 agreed with the archived field
to within 10⁻⁶ per cell. At 473, compliance had fallen by 1.62% from
1.423886. The 0.5 cutoff changed the classification of 36 cells between
those two designs. Both coarse designs still need further assessment.

## Packaged benchmarks

The small cases ran on CPU. The remaining cases ran on CUDA. These are
the grids returned by `topo.benchmark`. The first count is the
first eligible crossing on the same trajectory. These runs use different
grids from the [high-resolution animation](../gallery.md). The last column
reports all screening and geometry flags. All twelve reached the new
stopping condition, all twelve were face-connected at 0.5 and six
passed every output check. Replaying the saved problems, densities and
STLs reproduced the reports.

| Case | First crossing | Stop | Compliance | Flags |
|---|---:|---:|---:|---|
| Cantilever | 64 | 66 | 990.423785 | Gray density, binary and STL volume, enclosed volume |
| MBB | 40 | 42 | 25.857449 | Gray density, binary and STL volume, enclosed volume |
| Arch | 567 | 569 | 0.345180 | None |
| Canopy | 700 | 702 | 0.400424 | None |
| Clearance | 1236 | 1238 | 4121.217295 | None |
| Dome | 561 | 563 | 0.148381 | Enclosed volume |
| Fork | 781 | 783 | 19.614142 | None |
| Pedestal | 423 | 425 | 0.120411 | None |
| Portal | 1155 | 1157 | 0.631590 | Enclosed volume |
| Rotor | 420 | 422 | 0.824667 | Enclosed volume |
| Spire | 494 | 496 | 3.151139 | Enclosed volume |
| Vault | 878 | 880 | 0.167702 | None |

## Matrix-free repeat

With `--gpu` in 0.6.0, all twelve packaged benchmarks and all four STEP
cases converged on a GeForce RTX 3050 using CuPy 14.2.0. The comparisons
used the same problem fingerprints, thresholds and stopping rule as the
tables above. The baseline used CPU for Cantilever and MBB and assembled
CUDA for the other fourteen cases.

- Every final binary field matched its baseline at a cutoff of 0.5.
  The largest relative change in physical compliance was 4.65e-6 or less.
  Clearance was the only change in stop count, from 1,238 to 1,237.
- Replaying all sixteen densities and exported STLs reproduced the
  solver, flags and solve statuses. Six packaged benchmarks and both
  0.5 mm STEP cases passed every output check. Both 1 mm STEP cases
  retained the enclosed-volume warning. The layer case also retained
  detached material.

Other designs can follow different optimization paths. See the
[bracket and bridge comparisons](results.md#gpu-default-regression).

## Reproduction

Use a development checkout with the test dependencies. The external
comparison and the fixed-horizon controls used Python 3.12, NumPy 2.5.5
and SciPy 1.18.1 without PyPardiso. The external comparison checks the
source digest. Run the legacy command separately. Its exit status is
expected to be 1 because the first shape exceeds the limit.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.verify_stopping > controls.jsonl
python scripts/compare_top3d.py /path/to/top3d.m
python -m scripts.verify_research_top3d /path/to/top3d.m --current
python scripts/compare_top3d.py /path/to/top3d.m --reference-oc
python scripts/compare_top3d.py /path/to/top3d.m --legacy-stop
```

Use the CAD and GPU extras and `cadquery` for the full repeat. Use new output
directories.
The large cases can run independently. Compare against the archived
bracket by adding `--convergence-steps 1` with a different output path.
Keep the same backend for replay.

```bash
python examples/13_benchmarks.py --cases cantilever mbb --out repeat/bench
python examples/13_benchmarks.py --gpu --assembled --out repeat/bench \
  --cases arch canopy clearance dome fork pedestal portal rotor spire vault
for pitch in 1 0.5; do
  python examples/14_cad_bracket.py --gpu --assembled --pitch "$pitch" --out "repeat/$pitch/adjacent"
  python examples/14_cad_bracket.py --gpu --assembled --pitch "$pitch" --collars --out "repeat/$pitch/collars"
done
python -m scripts.replay_study repeat
```

For the matrix-free repeat, run all twelve problems on CUDA and use
a separate directory for the four STEP cases.

```bash
python examples/13_benchmarks.py --gpu --out mf/bench \
  --cases cantilever mbb arch canopy clearance dome fork pedestal portal rotor spire vault
for pitch in 1 0.5; do
  python examples/14_cad_bracket.py --gpu --pitch "$pitch" --out "mf/step/$pitch/adjacent"
  python examples/14_cad_bracket.py --gpu --pitch "$pitch" --collars --out "mf/step/$pitch/collars"
done
python -m scripts.replay_study mf
```
