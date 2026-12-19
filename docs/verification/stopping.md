# When to stop a density optimization

The development default is three consecutive updates with `change <= tolx`.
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
  For a comparison, keep the original solver, loads, settings and masks.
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

On the first grid, both binary fields had the same three detached
two-cell components. Both retained a path to the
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
window rebounded. Only 18 updates remained for beam-0.25. The cantilever
rebounds at 55 even after a five-update sequence. The second Top3d case rebounds
later, at 130. These data cannot identify an optimal count. Three guards
against a temporary two-update dip with one extra update on a steady run.
The largest compliance decrease from one to three was 3.08% on beam-0.25.

The [diagnostic script](../../scripts/verify_stopping.py) uses the
gradients of compliance and volume with respect to the design variables
after applying the filter adjoint. For a nonnegative multiplier λ, let
`g = (dc + λ dv) / max(abs(dc))`. Minimize the maximum of `x g`,
`−(1−x) g` and `λ |volume−budget| / (n max(abs(dc)))` across cells and
the volume constraint. This bound-weighted KKT residual assumes a feasible
design and positive volume gradients. The threshold is diagnostic. The
default rule does not test stationarity or guarantee global optimality.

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
python scripts/compare_top3d.py /path/to/top3d.m --reference-oc
python scripts/compare_top3d.py /path/to/top3d.m --legacy-stop
```
