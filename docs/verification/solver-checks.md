# Solver checks after 0.8.0

Use the [0.8.0 record](acceleration.md) for the released policy. The
development changes below keep the optimization defaults and existing
stopping rules. Save the problem, installed version, requested settings and
`result.execution.to_settings().to_dict()` for a repeat run.

## Stalled CPU corrections

On a nearly detached piece, large translations can obscure the much smaller
deformation. A componentwise allowance for floating-point roundoff can also
leave a correction force with a net load on that piece. A second correction
of the same clipped field may fail to make progress.

After such a stalled CPU correction, form the full imbalance from the
relative displacements in each element. The next inner solve aims for
5e-12 or tighter. Check the resulting displacement again in the original
physical units. The plain and diagonally scaled tests on the adjusted
residual both retain the 1e-10 bound. The upper bound on the raw residual
from roundoff stays at 1e-4. Where sensitivities are requested the estimated
relative change must still be below 1e-6. The five passes share the existing
2,000 CG iterations.

`test_full_strain_correction_on_an_almost_free_tip` in
`tests/test_matrix_free_cpu.py` uses 36 elements, a point force and a
stiffness contrast of a billion. Compare the work against an independently
assembled matrix and the sum of element energies. The suite also keeps the
expected failure of a problem outside the roundoff allowance.

## CUDA loads and adjoints

- Reconstructed dependent loads must use the current stiffness field. Check
  the original force residual, the diagonally scaled residual and the work
  error in double precision before reusing a response. Apply the operator
  to bounded groups of up to eight fields, keeping a separate verdict for
  each load. For fused CG the inner residual target for the independent
  loads is one fifth of the usual target. A small error in each of them
  can grow in a combination.
- In fused CG on small problems, the device records the first successful
  stopping test in each group of up to four graph launches. Updates of the
  solution and residual stop there. A graph launch count can exceed the CG
  iteration count. Eager execution and larger grids poll after every step.
- A small norm with an unsatisfactory work check can still need a correction.
  The retry checks still use the full double-precision operator and the same
  tolerance. A rejected solve follows the existing fallback setting.
- Automatic MMA selection counts all workers and adjoints in an update.
  All retries on the first batch select standard CUDA as in 0.8.0.
  Later it takes three consecutive batches in which every nonzero solve
  needed a retry. Any accepted solve or a batch with no trials resets the
  count. Optional history reports do not enter this decision.
- A late switch appears in `info["cuda_fused_cg"]["standard_after"]` and
  in the replay settings. A pinned fused method without a recorded switch
  keeps trying it. Pin `use_gpu=True` for standard CUDA throughout.

### Reusing a coarse preconditioner

For multiple loads with built-in objectives and limits, checked fused CG
can keep the coarse levels for up to three further preparations. The fine
operator and diagonal always use the new material field. Compare every
cell's stiffness with the last full build. A ratio outside [1/4, 4] triggers
a new hierarchy. A rejected solve rebuilds before the standard retry.
History measurements that need a different density have their own solver
workspace. The policy requires reuse and fallback to be enabled and at
most 65,536 nodes including the padding of the GPU grid.

The ratio bound limits the change of strain energy for any fixed
displacement. It cannot bound the change of an optimizer's search path.
An early experiment with an unconditional refresh every second
preparation changed the twist compliance in `mixed` by 0.0208%, above the
0.01% comparison threshold. User functions therefore keep the full setup
on every design. Standard CUDA also keeps the full setup. Use
`topo.SolverSettings(reuse=False)` to disable reuse, including load
combinations and cached adjoints. For eligible runs inspect
`result.info["reuse_counts"]["coarse"]` and `["coarse_retries"]`.

## Protocol

Run in separate checkouts on the same device, with the same packages.
Keep both the negative controls and the original update limits. Two
untimed warm-up updates precede each fresh solve. The timer excludes the
saved-file recheck. Replace `auto` with `cpu` to repeat the CPU comparison.

```bash
python -m scripts.benchmark_scenarios all --acceleration auto --warmup --verify --recheck > run.jsonl
python -m scripts.compare_scenarios reference.jsonl run.jsonl
PYTOPO3D_MMA_SAMPLES=300 python -m pytest -q tests/gpu
```

The comparison requires identical problem identifiers, stopping decisions,
constraint verdicts, connected components, thresholded mask hashes and
verification outcomes. It checks the objective, compliance, volume and
load responses with the existing relative 1e-4 and absolute 1e-8 tolerances.
The GPU suite separately checks displacements, gradients, retry paths,
replay and single-step polling. See [the solid study](solid-design.md) for
the shape and grid comparisons.

## CPU measurements and agreement between devices

On macOS arm64 with Python 3.12.13, NumPy 2.5.5 and SciPy 1.18.1, the CPU
comparison against 0.8.0 passed for all 20 scenarios. Both runs took 3,494
updates in total. All reported objectives, volumes and per-load responses
matched exactly, as did the binary masks, stopping decisions and selected
updates. Other work ran on the same host, so these runs establish no CPU
timing advantage.

Comparing the CPU runs with CUDA on the device below gave 19 of 20 passes
in **each** version. The `shape` disconnection control had 240 solid cells
after 253 updates on both devices. Their locations differed. The objective
difference was about 0.0022% and both devices detected the disconnection.
Each device reproduced its own 0.8.0 mask. The cross-device mask check
remains a mismatch.

## CUDA measurements

We compared 0.8.0 with the development code on one RTX 4090 under Linux
x86-64 with Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, CuPy 14.3.0 and
CUDA runtime 12.9. All 20 scenarios passed the comparison above, including
the expected failures. The iteration count and the selected update also
matched in every case. The largest relative difference in the objective was
4.29e-10. For the per-load maximum displacement it was 4.33e-9.

The random field test used 300 seeds twice, once with a fresh hierarchy
and once with a previously built coarse hierarchy. Each of the 600 trials
required all six solves to pass without a retry. It compared fields,
responses and gradients with an assembled reference. All 600 passed.

For timing, run each checkout in a fresh process, alternating which runs
first over six pairs. Compare the JSON files for every pair.

```bash
python -m scripts.benchmark_scenarios worst sum loads limits constraints mixed active --acceleration auto --warmup --verify > seven.jsonl
```

| MMA scenario | Loads | Updates | 0.8.0 median (s) | Development median (s) | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `worst` | 2 | 209 | 8.621 | 7.743 | 1.113× |
| `sum` | 2 | 193 | 6.123 | 5.467 | 1.120× |
| `loads` | 8 | 82 | 1.246 | 1.077 | 1.157× |
| `limits` | 2 | 216 | 13.190 | 12.469 | 1.058× |
| `constraints` | 1 | 86 | 2.744 | 2.676 | 1.025× |
| `mixed` | 3 | 97 | 2.477 | 2.393 | 1.035× |
| `active` | 3 | 150 | 3.978 | 3.854 | 1.032× |
| Seven solves together | | | 38.368 | 35.865 | 1.070× |

The last row takes the median of the six totals for each checkout. The
ratio divides the 0.8.0 median by the development median. All 42 comparisons
passed with the same iteration counts and selected updates. The paired
total ratios ranged from 0.957× to 1.095×. One pair ran more slowly with
the development code. The small differences on individual cases may be
within run-to-run variation. The timings cover these grids and this
device only.
