# External checks for 0.4.0

The [development stopping study](stopping.md) repeats both cases with the
same numerical thresholds. This page preserves the single-update controls.

## Known discrepancy with the published Top3d cantilever

**The 30 × 10 × 2 example failed our final shape comparison.** In 72 of
600 cells (12%), the absolute density difference was greater than 0.05.
Our limit was 2%. The largest difference was 0.6004. Compliance was
0.92% higher with PyTopo3D. Differences between final shapes can matter
even when global measures agree. Do not substitute one design for the
other in a replication study.

We ran the [authors' Top3d 1.0 MATLAB source](https://www.top3d.app/)
using GNU Octave 8.4.0 on Linux. We did not run the proprietary MATLAB
runtime. The comparison script checks the SHA-256 digest and instruments a
temporary copy to save arrays in place of the final plot. The equations,
loop limits, bisection and stopping conditions in that copy are unchanged.
We swap the vertical and transverse dimensions and reverse the stored
vertical index to match the default edge load and x=0 clamp exactly. Thus
30 × 10 × 2 in Top3d corresponds to 30 × 2 × 10 in PyTopo3D.

| Top3d grid | Volume limit | Radius | Iterations, Top3d / Python | Final compliance, Top3d / Python | Cells over 0.05 |
|---|---:|---:|---:|---:|---:|
| 30 × 10 × 2 | 0.5 | 1.2 | 119 / 67 | 964.087836 / 972.960024 | **12.0%** |
| 12 × 6 × 8 | 0.3 | 3.0 | 98 / 98 | 4547.399297 / 4547.899227 | 0% |

Both programs use p=3, tolx=0.01 and at most 200 updates. The final
compliances above are recomputed with the same evaluator on each program's
returned density. The reference prints the objective **before** the last
update. To check the evaluator independently, we also compared that
pre-update objective and both derivatives on the identical reference state.
Relative errors were below 7e-13 on both problems (limit 1e-7).
Maximum first-update differences were 0.000326 and 0.000068 (limit 0.002).
Final volume fraction differences were 0.00001134 and 0.00001415 (limit
0.005). The relative objective differences were both below 1%.

### Why retain the default update?

Top3d bisects the OC multiplier between 0 and 1e9 to a relative interval of
1e-3 and uses its last trial. PyTopo3D scales by the largest sensitivity
ratio, uses 1e-6 and returns the feasible endpoint. That guards against
changes in force units and respects the upper volume bound. Small differences
can accumulate over a nonconvex optimization. Tighter volume enforcement
does not guarantee lower final compliance.

In a **separate diagnostic**, we replaced only Python's OC step with the
reference rule. Both runs then matched Top3d's iteration counts. For the
first example the maximum density difference fell to 0.000159 and the
relative compliance difference to 3.12e-10. For the second, the maximum
density difference was below 2e-14. This isolates the update rule as the
source of the observed divergence. The default comparison still reports
failure. The diagnostic is confined to the script and does not modify the
installed optimizer.

### Where the code comes from

PyTopo3D started in March 2025 as a port of Top3d. The element stiffness
matrix is still a translation of its `lk_H8`, and the numbering of nodes and
degrees of freedom follows it. The filter, the design update and the main loop
have been rewritten since. Top3d in turn builds on the 88-line code by
[Andreassen et al. (2011)](https://doi.org/10.1007/s00158-010-0594-7). See the
[third-party notices](../../THIRD_PARTY_NOTICES.txt).

### Reproduce

Use the development checkout with NumPy, SciPy and Octave. On the original 0.4.0 checkout omit `--legacy-stop`. The recorded comparison used
SciPy 1.18.1 without PyPardiso, one BLAS thread and Python 3.12.3. Download the
[official source](https://github.com/kliu99/Top3d/releases/download/1.0/top3d.m)
outside the checkout. The first command below returns nonzero for the
documented shape difference. Run the second separately.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/compare_top3d.py /path/to/top3d.m --legacy-stop
python scripts/compare_top3d.py /path/to/top3d.m --reference-oc
```

## Additional test problems

Run `pytest -s tests/test_release_cases.py`. These checks use distinct inputs
and do not replace the external comparison.

* **MBB beam.** A 9 × 2 × 4 half-span model uses symmetry constraints,
  a roller and a centre load through the lower-level evaluator. The public
  support mask fixes all three translations and cannot specify rollers.
  Compliance fell from 75.00925 to 25.87085 in 40 updates at volume fraction
  0.45. The mirrored full span gave 51.74170, twice the half-span compliance
  to relative tolerance 1e-8.
* **Perforated STL cantilever.** The generated closed mesh has a through
  hole and an upper notch. At pitch 1 its 17 × 5 × 9 grid had 685
  designable cells. It converged in 91 updates with compliance 1075.7809
  and volume fraction 0.400000. Excluded cells remained empty and the
  unsmoothed output surface was watertight with positive volume.

## Larger grids

The following runs used the default clamp and load with volume limit 0.3,
p=3, rmin=3 and tolx=0.01. They stopped after **three** updates to test
capacity and early numerical agreement. They do not establish convergence.
These are single measurements including setup and a final objective solve.
Peak host RSS excludes device memory. Reserved CuPy pool bytes after the
solve do not measure peak GPU use.

| Grid | Solver | Elapsed (s) | Host peak (MiB) | Pool retained (MiB) | Compliance |
|---|---|---:|---:|---:|---:|
| 60 × 30 × 20 | PyPardiso | 45.13 | 2720 | n/a | 42435.73124 |
| 60 × 30 × 20 | CuPy | 4.28 | 2260 | 773 | 42435.73452 |
| 80 × 40 × 24 | CuPy | 10.03 | 4165 | 1647 | 66899.73292 |

The largest CPU/GPU difference on the default grid was 2.10e-6 in density
and 3.43e-9 in mean volume fraction. No cell exceeded 0.05. The largest
grid was a GPU capacity check only. Use the environment in
[the numerical review](results.md) and call
`top3d(nx, ny, nz, .3, 3., 3., .5, maxloop=3, return_info=True, use_gpu=gpu, matrix_free=False)`.

A repeat after the OC edge-case fixes used the same settings. On 60 × 30 × 20
the maximum CPU/GPU density difference was 2.32e-6, the volume fraction
difference was 6.61e-8 and no cell exceeded 0.05. The CPU field was
unchanged. The maximum changes between GPU runs were below 4.97e-7 on this
grid and 2.14e-7 on 80 × 40 × 24. Compare with tolerances when rerunning.

## Limits observed during review

* With the default TPMS settings, a uniform 4 × 4 × 4 array of density
  0.001 produced a shell and lattice occupying about 82% of the bounding
  volume. Use an independent analysis for any properties of that geometry.
* On the small SciPy load-scaling test, factors of 1e-150 and 1e150
  preserved the design within 0.002. At 1e153 the element energy overflowed
  and the solver raised `OptimizationError`. Checking the input load alone
  cannot ensure that every intermediate quantity fits in float64.
