# Matrix-free solver on the CPU

These measurements compare the [matrix-free CPU solver](../matrix-free.md#on-the-cpu)
with the direct solvers and with the recorded benchmark designs. The solver is
newer than the 0.6.1 package. Everything ran under Python 3.12, NumPy 2.5.5 and
SciPy 1.18.1. Apart from the timings on an [Apple M3](#apple-m3), all of it ran
on one Linux desktop with an AMD Ryzen 7 7800X3D, which has 96 MB of L3 cache.
PyPardiso was 0.4.7 and used four threads where noted. Every other run there
used one thread.

## Time per evaluation

An evaluation is one solve plus the filter and the gradient. The times are
medians while the densities change slightly, as during an optimization.
"Estimated work" is the [estimate that picks the solver](../matrix-free.md#on-the-cpu).
"Default" is the solver that `matrix_free=None` selects.

| Grid | Cells | Estimated work | SciPy (ms) | PyPardiso, 4 threads (ms) | Matrix-free (ms) | Default |
|---|---:|---:|---:|---:|---:|---|
| 8 × 6 × 6 | 288 | 2.9e7 | 14 | 6 | 5 | direct |
| 13 × 9 × 9 | 1,053 | 3.8e8 | 135 | 25 | 13 | PyPardiso, else matrix-free |
| 18 × 12 × 10 | 2,160 | 1.5e9 | 331 | 48 | 20 | matrix-free |
| 24 × 14 × 13 | 4,368 | 6.3e9 | 1,071 | 125 | 36 | matrix-free |
| 32 × 16 × 16 | 8,192 | 2.2e10 | 3,422 | 333 | 62 | matrix-free |
| 40 × 16 × 16 | 10,240 | 2.7e10 | 5,332 | 486 | 72 | matrix-free |
| 125 × 4 × 2 | 1,000 | 1.1e7 | 16 | 16 | 14 | direct |
| 250 × 3 × 3 | 2,250 | 2.8e7 | 40 | 29 | 34 | direct |
| 270 × 4 × 4 | 4,320 | 1.1e8 | 107 | 66 | 40 | PyPardiso, else matrix-free |
| 150 × 7 × 7 | 7,350 | 1.1e9 | 514 | 170 | 74 | matrix-free |
| 400 × 6 × 6 | 14,400 | 1.3e9 | not run | 305 | 137 | matrix-free |
| 40 × 25 × 1 | 1,000 | 1.6e8 | 72 | 16 | 20 | PyPardiso, else matrix-free |
| 60 × 36 × 1 | 2,160 | 6.7e8 | 213 | 36 | 40 | PyPardiso, else matrix-free |
| 90 × 48 × 1 | 4,320 | 2.3e9 | 578 | 74 | 85 | matrix-free |
| 120 × 80 × 1 | 9,600 | 1.4e10 | not run | 236 | 298 | matrix-free |
| 60 × 40 × 2 | 4,800 | 3.1e9 | 749 | 91 | 52 | matrix-free |

On wide plates of one cell the matrix-free solver takes up to 26% longer than
PyPardiso on four threads.

## A beam to convergence

The 40 × 16 × 16 mm [cantilever](gpu-performance.md#cantilever) at 1 mm pitch has
10,240 cells and converges in 415 updates with both solvers.

| Solver | Threads | Time (s) | Compliance |
|---|---:|---:|---:|
| PyPardiso | 4 | 203 | 10.66254670609 |
| Matrix-free | 1 | 47 and 49 | 10.66254670603 |

The final densities differ by less than 4e-10 in every cell. At 5.3 s per
evaluation SciPy would need about 37 minutes.

## Apple M3

A MacBook Air with an Apple M3 chip and 16 GB of memory timed evaluations in the
same way, on one thread. PyPardiso has no ARM build, so SciPy is the only direct
solver there.

| Grid | Cells | SciPy (ms) | Matrix-free (ms) |
|---|---:|---:|---:|
| 13 × 9 × 9 | 1,053 | 170 | 12 |
| 24 × 14 × 13 | 4,368 | 993 | 34 |
| 32 × 16 × 16 | 8,192 | 3,437 | 54 |
| 60 × 30 × 20 | 36,000 | not run | 233 |
| 100 × 50 × 34 | 170,000 | not run | 1,270 |

With the default number of threads the beam above took 35 s for the same 415
updates and reached a compliance of 10.66254670603. The
[tests of the solver](../../tests/test_matrix_free_cpu.py) passed on it as well.

## Packaged benchmarks

All twelve [benchmarks](stopping.md#packaged-benchmarks) converged with
`matrix_free=True`. The table compares them with the recorded designs, which
come from the direct solver for MBB and Cantilever and from assembled CUDA for
the others. No cell changed sides at the 0.5 cutoff.

| Case | Cells | Updates | Compliance | Largest density difference | CG per solve | Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| MBB | 72 | 42 | 25.857449 | 3e-12 | 28 | < 0.1 |
| Cantilever | 288 | 66 | 990.423785 | 5e-12 | 28 | < 0.1 |
| Arch | 108,864 | 569 | 0.345180 | 4e-5 | 26 | 15 |
| Canopy | 163,840 | 702 | 0.400424 | 8e-6 | 41 | 45 |
| Clearance | 64,512 | 1,237 | 4121.235864 | 4e-3 | 55 | 33 |
| Dome | 161,728 | 563 | 0.148381 | 6e-5 | 88 | 59 |
| Fork | 63,648 | 783 | 19.614141 | 1e-4 | 36 | 14 |
| Pedestal | 60,078 | 425 | 0.120411 | 2e-4 | 18 | 5 |
| Portal | 70,720 | 1,157 | 0.631590 | 2e-4 | 43 | 28 |
| Rotor | 62,208 | 422 | 0.824667 | 4e-6 | 38 | 9 |
| Spire | 131,648 | 496 | 3.151139 | 5e-5 | 91 | 45 |
| Vault | 131,072 | 880 | 0.167702 | 2e-5 | 34 | 36 |

Clearance took 1,237 updates instead of 1,238, as in the
[matrix-free CUDA run](stopping.md#matrix-free-repeat). The other counts match
the record. The compliances agree to 5e-6, relative to their size. The density
difference is the largest of any cell, and CG per solve is the median over all
updates. The time is processor time on one thread. Five cases and other work ran
side by side, so a case alone takes less.

## Random small problems

[`compare_cpu_solvers.py --random`](../../scripts/compare_cpu_solvers.py) draws
small problems with random grids, supports, loads, materials and densities and
solves each one with SciPy and with the matrix-free solver. The table gives the
largest relative differences. Differences in sensitivity are relative to the
largest sensitivity of the problem.

| Densities | Problems | Refused | Compliance | Sensitivities | Most CG iterations |
|---|---:|---:|---:|---:|---:|
| 0.05 to 1 | 1,000 | 0 | 9.3e-10 | 5.3e-11 | 93 |
| 0 or 1 | 1,000 | 0 | 2.6e-3 | not compared | 180 |

With densities of 0 or 1, a loaded piece can hang in void. It then moves about
a billion times farther than a solid would, and rounding limits both solvers.
The direct path also loses the sensitivities of such a piece, because it reads
small strains from large displacements. The matrix-free path first takes out
the rigid motion of every cell.

The [tests](../../tests/test_matrix_free_cpu.py) compare the product, the coarse
matrices, the preconditioner and the filter with assembled matrices. They check
the gradient by central differences. They also cover loose and hinged pieces,
very uneven loads and stiffness, and cases in which an earlier version returned
a wrong sensitivity without an error.

## Memory

Peak resident memory of a fresh process that evaluates one design. Python and
the packages take about 160 MiB of it.

| Cells | SciPy (MiB) | PyPardiso (MiB) | Matrix-free (MiB) |
|---:|---:|---:|---:|
| 10,240 | 917 | 766 | 179 |
| 36,000 | not run | 2,850 | 228 |
| 200,000 | not run | not run | 531 |

## Limits

- Other Apple chips, other ARM processors and Windows were not timed. CI runs
  the tests on Linux and compares both solvers on a hosted Mac.
- One solve runs on one core. More BLAS threads change little. To use more
  cores, run independent problems side by side.
- Poisson's ratios near 0.5 take more iterations. On the finished Pedestal a
  first solve needed 27 at 0.3, 51 at 0.45, 110 at 0.49 and 324 at 0.499.
- A solve that cannot reach its target stops with an error. It does not fall
  back to the direct solver on its own.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m pytest tests/test_matrix_free_cpu.py
python scripts/compare_cpu_solvers.py
python scripts/compare_cpu_solvers.py --random 1000
```

The comparison uses PyPardiso when it is installed. Uninstall it for the SciPy
column, or set `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` for the PyPardiso column.
On a Mac also set `VECLIB_MAXIMUM_THREADS=1`. `--shape 32 16 16` times one grid.
The beam input is listed with the [CUDA timings](gpu-performance.md#cantilever).
For a benchmark, pass `matrix_free=True` in the settings that
`topo.benchmark(name)` returns.
