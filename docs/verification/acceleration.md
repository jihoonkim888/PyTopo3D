# Choosing a solver for one or many loads

For 0.9.0 see [solver checks for 0.9.0](solver-checks.md).

Use [automatic selection](../matrix-free.md) or pin the device and solver. A run can reach its stopping rule with no solid
path from load to support. Check `info["connectivity"]["load_path"]`,
each limit and the exported part before comparing times.

These measurements cover the checkout based on `4ef1d03`. The numerical
code at that revision matches `130ed15`. The new options shipped in 0.8.0.

## Automatic selection

These results describe the 0.8.0 policy. [Choose or pin a solver](../matrix-free.md).
The benchmark harness still uses its historical CPU control when no backend
flag is supplied. To exercise the new default on the same cases as an
existing CUDA implementation, run the following on an assigned device.

```bash
python -m scripts.benchmark_scenarios all --gpu --graph --warmup --verify --recheck > reference.jsonl
python -m scripts.benchmark_scenarios all --acceleration auto --warmup --verify --recheck > automatic.jsonl
python -m scripts.compare_scenarios reference.jsonl automatic.jsonl
```

### Full optimization and export

The following is one paired run on two RTX 4090 GPUs, one per process,
with CuPy 14.3.0 and CUDA 12.9. The reference used standard matrix-free CUDA
with graphs. Each process ran two untimed updates before starting each
optimization from scratch. The timings include the original stopping rule.
STL export and rechecks ran outside the timer. Shared host activity can
affect timings.

| Scenario | Reference | Auto | Reference / auto |
| --- | ---: | ---: | ---: |
| OC with projection | 27.278 s | 6.018 s | 4.53× |
| MMA minimax arm | 11.239 s | 8.061 s | 1.39× |
| Weighted sum | 8.829 s | 5.681 s | 1.55× |
| Eight load directions | 5.005 s | 1.144 s | 4.37× |
| Eight user constraints | 11.335 s | 2.607 s | 4.35× |
| Displacement limits | 22.596 s | 12.268 s | 1.84× |
| Three independent loads and mixed limits | 5.682 s | 2.317 s | 2.45× |
| Tighter mixed limits | 8.946 s | 3.715 s | 2.41× |
| Small OC beam, CPU selected | 0.571 s | 0.768 s | 0.74× |
| Prescribed regions, CPU selected | 0.615 s | 0.994 s | 0.62× |
| Small STL, CPU selected | 1.427 s | 2.333 s | 0.61× |

All 20 registered cases agreed on the solid cells at density 0.5,
load path, limit decisions and recorded recheck flags. The comparison
script checks objective, volume, compliance, load responses and limit
values at relative tolerance 1e-4 or absolute tolerance 1e-8. It reports
changes in iteration counts separately. Both processes used standard CUDA for the disconnected `shape` control.
Auto stopped at update 257 and the reference stopped at update 258.
Its objective differed by 5.57 × 10⁻⁵ or less. The other 19 finished at the
same update with relative objective differences below 2.2 × 10⁻⁶.
No accelerated linear solve needed a standard retry in this run.

These are consistency checks. The deliberately infeasible input remained
infeasible. On the arm with limits the sampled STL still reached 0.70749 mm
at a limit of 0.7 mm. Inspect the binary design and saved part separately.

For five of these cases we repeated the comparison twice on an RTX PRO 6000
with CuPy 14.1.1 and CUDA 12.9, without the optional STL recheck. All ten
comparisons agreed on the masks, decisions and selected updates. In the
last pair, the ratios were 4.24× for loads, 4.18× for constraints, 2.42×
for tighter mixed limits, 1.34× for minimax and 1.66× for the arm with limits.

### GeForce RTX 3060

We repeated the full comparison twice on one 12 GB RTX 3060 under Windows
with Python 3.13, CuPy 14.3.0 and CUDA 12.9, including the STL recheck. The
second pair ran auto first. Other programs used the host during both pairs.

| Scenario | Reference | Auto | First pair | Second pair |
| --- | ---: | ---: | ---: | ---: |
| OC with projection | 65.29 s | 15.40 s | 4.24× | 4.14× |
| MMA minimax arm | 18.10 s | 11.19 s | 1.62× | 1.59× |
| Weighted sum | 16.45 s | 8.71 s | 1.89× | 1.71× |
| Eight load directions | 8.08 s | 1.14 s | 7.08× | 6.04× |
| Eight user constraints | 17.11 s | 3.29 s | 5.20× | 3.81× |
| Displacement limits | 38.56 s | 22.57 s | 1.71× | 1.67× |
| Three independent loads and mixed limits | 8.05 s | 2.76 s | 2.91× | 2.14× |
| Tighter mixed limits | 12.94 s | 4.48 s | 2.89× | 2.37× |
| Combined shape rules, standard CUDA on both sides | 5.27 s | 4.32 s | 1.22× | 0.80× |

All 40 comparisons agreed on the masks, decisions, update counts and
selected updates. Relative objective differences stayed below 2.3e-06.
On the 15 cases that used fused CG the ratios were 1.10× to 7.08×.
Auto chose the CPU for `oc`, `passive` and `stl`, and standard CUDA for
`shape`. Only `projection` used the K-cycle. The device name also matches
the RTX 3060 Ti and laptop variants. They have not run this comparison.

### Repeating the disconnected control

The timing table above predates a repeatability fix. In a later comparison
on the same GPU family, 19 cases matched but the disconnected `shape`
control differed in 24 of 576 cells. Both runs used standard CUDA. We
repeated five pairs on one device with the original stopping rule, graphs,
two warm-up updates and the STL recheck. The masks matched in only two
pairs. Both settings produced both masks.

Several fine cells touching a support can contribute to one coarse
stiffness entry. Their atomic additions could round differently depending
on thread order. Fixing the order of those additions gave the same mask
at update 249 in all ten runs. But the `mixed` case then missed the
relative tolerance of 0.0001. Its downward load gave a maximum displacement
of 0.27013911 with standard CUDA and 0.27011048 with automatic selection.
A separate CPU run gave 0.27011051.

The old calculation added a correction to an unrestricted stiffness
block. To avoid cancellation near supports, one CUDA thread now sums
the actual contributions of up to eight children for each affected
coefficient, in local H8 order. With the same settings the two `mixed`
values were 0.27011050 and 0.27011048. All five `shape` pairs matched
at update 253. The result still had three components and failed the
load path check. This repeatability experiment covers one device and
software stack. It does not establish bitwise agreement between platforms.

### Initial MMA solves

One additional frame had seven independent static loads, a sum objective,
a minimum thickness and a printing direction. At `43bd751`, auto needed
167 standard retries across 2,016 solves. It took 493.84 s and stopped at
update 286. Its objective differed from standard CUDA by 0.0283%, above
the 0.01% comparison tolerance. The solid masks differed at 15 cells.

Disabling reuse while keeping fused CG reproduced the difference. Standard
CUDA with reuse reproduced the reference. No load could be reconstructed
in either run. Both methods gave the same results for the first two designs,
when all fused attempts needed retries. The first accepted fused solves on
the third design changed the objective gradient by 2.78 × 10⁻⁹ relative to
its largest absolute entry. The first mask difference appeared at update
90. Checking each solve does not bound the difference after many MMA updates.

Auto now continues with standard CUDA when **all** initial nonzero fused
solves needed a retry. The decision includes any preliminary full-part
check and adjoints before the first update. It cannot detect a slowdown
that starts later. Explicit solver choices still take precedence.

In a new pair on RTX 4090 GPUs with CuPy 14.3, auto retried the seven
initial solves and took 408.84 s. Standard CUDA took 400.75 s. Both
stopped at update 277 with exactly equal density arrays, load responses
and limit values. Both still had one detached cell and two lost support
patches. Each process used one GPU. These are individual optimization
times, excluding export, on a shared host.

The frame is outside the public suite. Run
`python -m pytest -q tests/gpu/test_general_cuda.py -k auto` to exercise
the policy with controlled rejections, replay and explicit overrides.

### What reuse saves

For the following comparisons both sides already used fused CG and graphs
on an RTX 4090 with standard retries disabled. The baseline predates the
reuse changes. Entries are medians of three complete optimizations with
two warmup updates each. The order reversed in the second round.

| Scenario | Before | With reuse | Ratio |
| --- | ---: | ---: | ---: |
| 8 loads | 2.072 s | 1.201 s | 1.73× |
| 16 loads | 3.639 s | 1.646 s | 2.21× |
| 8 user constraints | 4.260 s | 2.635 s | 1.62× |
| 16 user constraints | 9.110 s | 5.373 s | 1.70× |
| Mixed limits | 2.564 s | 2.374 s | 1.08× |
| Tighter mixed limits | 4.113 s | 3.839 s | 1.07× |

All 18 pairs agreed on the stopping and selected updates, thresholded
cells and limit decisions. Maximum absolute density difference was
6.48 × 10⁻⁶. Maximum relative differences were below 4.83 × 10⁻⁹ in the
objective and 9.48 × 10⁻⁸ in individual limits.

The load directions in these examples have rank two. Pivoted QR selects
two original forces after normalizing each column. For 16 directions,
168 load solves plus 1,176 independent checks replaced 1,344 load solves.
We test the original force balance and residual work in double precision
for every reconstruction and also test the diagonally weighted residual
on CPU. An ambiguous basis, changing body force or failed residual check
leaves the ordinary solve available. The mixed problems have three
independent forces. Savings there come from avoiding duplicate calls to
constraint functions when the search and reported design coincide.
Separate values and gradients remain necessary on distinct designs.

### Limits of the device policy

A separate first solve in a fresh process on the same host took 0.81 s on
CPU and 1.05 s on CUDA for the small OC beam. Disk caches may already be
warm. For eight loads it took 4.85 s on CPU and 1.55 s on CUDA. The cutoffs
are conservative heuristics. The three slower CPU selections above show
why repeated runs can benefit from pinning CUDA.

On Apple silicon we compared CPU auto with explicitly requested Metal
smoothing and disabled PyTorch CPU fallback. For loads, constraints,
mixed and tighter mixed cases the CPU took 2.95, 8.17, 8.51 and 12.64 s.
Metal took 4.83, 20.56, 15.07 and 22.01 s. The four thresholded designs,
stopping updates and recheck verdicts agreed. Other tests were running
on the host during part of this comparison. Metal remains opt-in.

### Other algorithms tested

On the RTX 4090 we tried checking the recursive residual every fourth step,
a looser first correction with unchanged final checks, a cache of displacement
fields on the device, and a projection onto the preceding CG direction.
Each variant ran three times for 12 updates on loads, constraints, tighter
mixed limits, minimax and the arm with limits. Ratios against fused CG
ranged from 0.96 to 1.04, 0.95 to 0.98, 0.98 to 1.03 and 0.94 to 0.96,
respectively. None showed a consistent gain. Removing the four-vector
K-cycle starting basis helped the first 12 updates by 5 to 11 percent.
That observation does not cover late iterations. The existing basis remains.

For eight independent unit point loads on a 16 × 6 × 6 grid we also
compared block PCG with independent CG using the same matrix-free operator
and graph preconditioner. On three modulus fields sampled uniformly from
0.2 to 1 times the solid modulus, median solve times were 27.3 ms for the
block prototype, 54.6 ms for independent CG and 11.4 ms for fused CG.
The block prototype applied the stiffness and preconditioner one column at
a time. It has no advantage over the current fused implementation on this
test. These fixed-field timings do not measure a full optimization.

## What runs where

| Operation | CPU | Matrix-free CUDA | Apple silicon experiment |
| --- | --- | --- | --- |
| One compliance and one volume (OC) | Full solve | Elasticity, filter and update | Fine-grid smoothing |
| Named loads, worst case and weighted sum (MMA) | Full solve | Elasticity and energy products | Fine-grid smoothing |
| Displacement limits, gravity, torque and custom derivatives | Full solve | Load and adjoint solves, energy products | Fine-grid smoothing |
| Shape rules, printing direction, callbacks and MMA updates | CPU | CPU | CPU |
| Recheck with `evaluate` | Default | Request `use_gpu=True` again | CPU |
| STEP, STL and drawing | CPU | CPU | CPU |

SIMP interpolates material properties in both optimizers. Naming even a
single load selects MMA. The default goal across cases minimizes the largest
mean displacement along a load. A limit on the largest displacement anywhere
in the part measures a different quantity. See [equations and units](general.md).

Assembled CPU supports both optimizers. An assembled MMA solve reuses a
SciPy SuperLU factorization. A direct OC solve can use PyPardiso. Assembled
CUDA supports OC only. Unsupported requests raise errors. See
[solver options](../matrix-free.md) for CUDA graphs, multiple devices,
the reason recorded when capture is unavailable and the Metal experiment.

## Time to the original stopping rule

Each entry gives the median and range of three fresh processes on an RTX
4090. We reversed the order in the middle round. Each process synchronized
CUDA before and after `optimize`. Imports and input construction are outside
the interval. Disk caches may be warm. A separate 50 ms sampler looked for
other compute processes on the measured devices. None appeared in these
samples. Other jobs can still affect host times.

| Input | Reference CUDA | Checkout CUDA | Checkout with graphs | Updates |
| --- | ---: | ---: | ---: | ---: |
| Small OC beam | 1.675 s (1.656–1.718) | 1.120 s (1.082–1.120) | 0.993 s (0.959–1.004) | 66 |
| 40 × 16 × 16 OC beam | 18.444 s (18.330–18.494) | 10.200 s (10.194–10.225) | 9.015 s (8.994–9.027) | 704 |
| Arm, worst case | Unsupported | 15.880 s (15.877–16.038) | 11.354 s (10.930–11.380) | 209 |
| Arm, two limits | Unsupported | 38.503 s (38.091–38.680) | 21.694 s (21.510–22.160) | 216 |

All three rounds on each input agreed on the final solid cells at
density 0.5. Across the two CUDA paths on the worst-case arm the largest
individual density difference was 0.00676. No cell crossed the threshold.

The reference offered CUDA only for OC. The 40 × 16 × 16 beam uses the
following input with 16 prescribed solid cells. For the two MMA cases, use
the original settings of the 64 × 12 × 12 arm in
[`verify_general.py`](../../scripts/verify_general.py).

```python
import pytopo3d as topo

problem = topo.Problem.from_cells(topo.Box(40, 16, 16), volume_fraction=0.3)
settings = topo.OptimizationSettings(rmin=3.0, use_gpu=True)
result = topo.optimize(problem, settings)
print(result.info["iterations"], result.info["residual"])
```

For the arm with two displacement limits, the maximum displacements were
**0.500291 and 0.700315 mm**. Both pass the existing 0.1% optimization
tolerance. They slightly exceed the nominal 0.5 and 0.7 mm bounds. At density
0.5 the same two displacements measured **0.493826 and 0.707487 mm**.
Reopening the unsmoothed STL and sampling at the original cell centers
gave the same values. The second exceeds even the optimization tolerance.
We also used `export_part` and [the guide's arm check](general.md#the-arm-of-the-guide).
For the CPU, CUDA and Metal results, the saved surface gave the same
0.493826 and 0.707487 mm at the original 2.5 mm pitch. At 1.25 mm the
values were 0.493711 and 0.679299 mm. The grid changes the verdict.
A strict ceiling needs its own margin and an independent check of the part.

#### Why the two verdicts differ

We reran the arm at `130ed15` and in this checkout on the same arm64
Mac. Both took 216 updates. The densities at every recorded state and
the exported STL files were identical. Both revisions reproduced the two
coarsest rows below. An assembled solve at 2.5 mm agreed with the
matrix-free result within 4 × 10⁻¹¹ mm.

We sampled the same surface at finer cell centers. As a control, we also
subdivided the original solid cells without changing their stepped shape.
The domain and the 9.8 N and 20 N resultant loads stayed fixed.

| Pitch (mm) | STL, first maximum (mm) | STL, second maximum (mm) | Both limits met | Fixed stepped shape, second maximum (mm) |
| ---: | ---: | ---: | :---: | ---: |
| 2.5 | 0.493826 | 0.707487 | No | 0.707487 |
| 1.25 | 0.493711 | 0.679299 | Yes | 0.742274 |
| 2.5 / 3 | 0.521427 | 0.717116 | No | 0.753095 |
| 0.625 | 0.508280 | 0.695152 | No | 0.758108 |

At 1.25 mm, sampling the STL changed 1,059 occupied or empty cells relative
to the subdivided control, increasing represented volume by 3.78%. Both
discretization and the sampled geometry affect the answer. These four
samples do not establish a mesh-independent pass. At 0.625 mm the second
limit passes and the first fails.

A separate reporting error affected both revisions. A full 5 × 3 × 3
box with a displacement 1% above its cap returned `met=False` and no
screening flags, yet could return `verified=True`. Verification now
requires every reported limit to pass. The 0.1% limit tolerance and the
2% screening threshold are unchanged.

The same rule applies to a volume bound on its own. A 5 × 3 × 3 box
exceeding that bound by 0.5% used to pass until a loose displacement
limit was added. The two cases now give the same verdict. When the
objective is minimum volume, the density's volume is a reference for
screening its solid copy. It does not impose an additional constraint.

### Guarded CUDA K-cycle

Use `cuda_kcycle=True` with `use_gpu=True` for single-device OC. The
standard CUDA solver remains available for every rejected linear solve.
Only the new path uses the K-cycle, recent displacement changes as a
starting basis, and fused filtering and OC operations. The multiplier
search uses the same feasible endpoint test as the ordinary OC update.
No settings or stopping rules change when a solve is retried.

**Failure analysis.** On seed 0, a prototype failed on 25 of 300 binary
fields. Eleven iterations broke down and fourteen exhausted the refinement
budget. Seventeen failures had a single cell along at least one axis.
The void stiffness is 10⁻⁹ of the solid stiffness. Almost free pieces can
undergo very large rigid motions, leaving tiny differences to determine
the internal forces.

Keeping the same K-cycle preconditioner, we used double precision for the
outer updates and changed the stiffness product in isolation. A single
precision product cleared the prototype's 10⁻⁵ residual target on 1 of
the 25. A double precision product formed from relative displacements
cleared it on 24, even with the direction rounded to single precision.
The remaining field reached 3.00 × 10⁻⁵. This points to loss of precision
in the force calculation. It does not isolate one source of rounding
error for every input.

**Acceptance.** The fast path independently recomputes the force residual
and the ratio of residual work to external work in double precision.
Both must be at most 10⁻⁵, with positive external work. A failed check
can trigger refinement or a fresh standard CUDA solve. The latter keeps
its original 10⁻⁴ bound. A second seed exposed a case where the standard
CUDA solve also failed (4.76 × 10⁻⁴). Solving for the imbalance separately
reduced it to 4.06 × 10⁻⁵. Failed driver calls and failed final checks
remain errors.

| Seed | Density | CPU-solvable fields | Standard CUDA retries | Failures | Maximum relative compliance difference vs CPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Binary | 300 | 28 | 0 | < 8 × 10⁻⁵ |
| 0 | 0.05 to 1 | 300 | 2 | 0 | < 1.2 × 10⁻⁵ |
| 17 | Binary | 300 | 31 | 0 | < 8 × 10⁻⁵ |
| 17 | 0.05 to 1 | 300 | 0 | 0 | < 1.8 × 10⁻⁵ |

The 28 retries in the first row include all 25 original failures. The
maximum scaled gradient difference on continuous fields was below
3.14 × 10⁻⁵. We did not score binary gradients. The random checks
exercise individual linear solves. The following checks time whole
optimizations through the original stop.

**End-to-end times.** Each optimization used one RTX 4090 with CuPy
14.3.0 and CUDA 12.9. We synchronized the device around `topo.optimize`
after a separate two-update warm-up. Each timed solve started from the
original initial design. Jobs on the two devices sometimes overlapped,
so host contention can affect timings. The reference uses matrix-free
CUDA at `130ed15`. Both checkout columns enable CUDA graph replay.

| Workload | Reference (s) | Checkout (s) | Checkout with K-cycle (s) |
| --- | ---: | ---: | ---: |
| 40 × 16 × 16 cantilever, median of three | 11.47 | 5.33 | 1.15 |
| Dome, median of three | 28.55 | 14.81 | 3.86 |
| Dome doubled along each axis, one run | 232.46 | 186.83 | 29.01 |
| 15 full problems, one run each | 580.46 | 392.70 | 74.70 |

The total covers the 12 entries in `topo.benchmarks()`, the
[cantilever](gpu-performance.md#cantilever) at pitches 1 and 0.5 mm,
and [Dome](gpu-performance.md#dome) with two subdivisions per axis.
The total time ratios were 7.77 and 5.26 respectively. Individual ratios
against the reference ranged from 4.00 to 9.84 in this pass. The two
medians above use separate repeats. With fresh CuPy and CUDA caches and
no warm-up, the small built-in cantilever took 12.00, 12.14 and 9.44 s
in the same column order. Dome took 41.68, 29.35 and 13.84 s. Startup
costs can dominate short jobs.

All 15 problems converged after the same update counts with the same
solid cells at density ≥ 0.5 across all three paths. The largest relative
compliance difference was below 6.28 × 10⁻⁷, the largest absolute density
difference below 9.03 × 10⁻⁴. All 10,494 K-cycle solves in the timed set
passed without a retry. These results cover OC. They give no speed
estimate for MMA or for a different GPU.

```bash
python -m scripts.compare_cpu_solvers --random 300 --seed 0 --cuda --graph --kcycle
python -m scripts.compare_cpu_solvers --random 300 --seed 17 --cuda --graph --kcycle
python -m scripts.benchmark_scenarios oc projection passive stl --gpu --graph --kcycle --verify --recheck
```

### Fused CG for MMA

With the legacy `use_gpu=True` flag, add `cuda_fused_cg=True` to test
fused CG for matrix-free CUDA MMA. The fused implementation keeps the same Galerkin
preconditioner and the double-precision outer CG iteration. It accumulates
the directional stiffness product and its dot product in one kernel.
Another kernel updates the displacement, residual and squared norm.
With graph replay the dense coarse solve and the rest of a CG step run
in a single launch. Every load and adjoint keeps its own starting field.

We also tried the OC K-cycle without displacement recycling, tightening
its target to the MMA value of 1e-9. In one pass the minimax arm took
16.65 s and the arm with two limits took 44.33 s. A double-precision
outer iteration and a smaller V-cycle reduced those times to 10.10 s
and 20.38 s. The standard hierarchy with fused operations was faster
on both. Only the last approach is exposed for MMA.

**Comparison.** The reference here is the checkout's standard CUDA MMA
solver. Revision `130ed15` had no CUDA MMA implementation. We enabled
CUDA graphs on both sides, disabled fallback to standard solves on the
fused side and kept each original stopping rule. We timed complete
optimizations from the prescribed initial design on one RTX 4090 with
CuPy 14.3.0 and CUDA 12.9. Each measurement followed a separate two-update
warm-up and included synchronization. Some trials on different GPUs
overlapped and could compete for CPU time. These are warm timings.
Speedup is the ratio of the medians or of the two individual times for
a single pair.

| Case | Pairs | Standard (s) | Fused (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| One named load, MMA | 3 | 0.610 | 0.366 | 1.67× |
| Minimax arm, two loads | 3 | 11.620 | 8.043 | 1.44× |
| Weighted sum, two loads | 3 | 9.077 | 5.804 | 1.56× |
| Eight loads | 3 | 5.320 | 1.995 | 2.67× |
| Sixteen loads | 1 | 9.545 | 3.619 | 2.64× |
| Minimum volume, two displacement limits | 3 | 23.253 | 12.492 | 1.86× |
| Two surface limits | 3 | 1.303 | 0.673 | 1.94× |
| Custom derivative and deflection limit | 3 | 2.012 | 1.011 | 1.99× |
| Volume and eight custom limits | 3 | 11.692 | 4.142 | 2.82× |
| Volume and sixteen custom limits | 1 | 25.537 | 8.967 | 2.85× |
| Three loads and four limits, minimax | 3 | 5.808 | 2.613 | 2.22× |
| Same loads, three active bounds | 3 | 9.274 | 4.279 | 2.17× |
| Gravity and torque | 1 | 0.695 | 0.433 | 1.61× |
| Custom objective | 1 | 0.608 | 0.365 | 1.67× |
| Minimum thickness | 1 | 4.612 | 3.683 | 1.25× |
| Printing direction | 1 | 1.019 | 0.616 | 1.65× |
| Infeasible control | 1 | 7.206 | 6.286 | 1.15× |

**Numerical checks.** The 37 paired runs above used 24,473 nonzero
fused solves. None required a standard retry. The largest recomputed
relative residual was 9.04 × 10⁻¹⁰ and the largest relative residual
work was 6.53 × 10⁻¹¹. Both must be at most 1e-9. When a user permits
a standard retry, it keeps the standard solver's final ceiling of 1e-4.
The retry count and the number of extra refinement passes are separate.

All 37 pairs agreed on the stopping reason, pass or fail for each limit,
connectivity report and cell mask at density 0.5. The impossible limit
remained infeasible. The largest relative objective difference was
3.92 × 10⁻⁶. Local density differences reached 0.00671 on the minimax
arm. A small equilibrium residual does not imply an identical design.

The mixed case adds a bending load, a side load and a torque. It limits
volume, maximum displacement, directional surface motion and the squared
displacement of one corner. The volume bound was active. Standard CUDA
stopped at updates 96, 97 and 97. Fused CG stopped at 97 in every trial,
as did the Mac CPU solver. In the pair ending one update apart, the largest
relative change in an individual load measure was 1.28 × 10⁻⁴. The corner
limit changed from 0.0010432602 to 0.0010435257 against a bound of 0.25
(about 0.0255% of the reference value). Across the other 34 pairs outside
this case, update counts and returned updates agreed. Relative differences
in load measures and limit values were below 2.69 × 10⁻⁶.

The `active` case tightens the three motion limits to 0.28, 0.26 and
0.001 respectively. Volume, side motion and squared corner motion were
all within 0.001% of their bounds. All six optimizations stopped after
150 updates. Each required 456 load solves and 605 adjoints. The largest
absolute density difference was 2.71 × 10⁻⁹ or less. These bounds apply
to the continuous design used by MMA.

**After thresholding and export.** We reran the 15 default-sized cases
in the table with `--verify --recheck`. Both solvers gave identical cell
masks and the same limit decisions after thresholding and after reading
the STL at the design pitch. In this separate check the 7,401 fused solves
needed neither refinement nor a standard retry. Matching decisions include
failures. The second arm displacement was 0.707487 mm against a 0.7 mm
limit. After thresholding, the `mixed` and `active` volume fractions
were 0.45139 and 0.42361 against 0.4. The `surfaces` and `derivative`
cases also exceeded the volume bound. The deliberately impossible
case still violated its limits.

The disconnected `shape` control is excluded from those totals. In a
prototype run the termination moved four updates, 24 cells crossed the
threshold and 109 solves retried. Both versions still had no load path.
Fused CG rejects the combination of symmetry, extrusion and minimum
thickness. The standard solver remains available.

**Independent checks.** For 300 reproducible continuous density fields
(seed 17), we compared 1,800 load and adjoint solves with assembled
CPU solves. Densities ranged from 0.05 to 1. We varied the grid, pitch,
SIMP power (1 to 4), gravity and torque. For each quantity we divided
the largest absolute error by the largest absolute reference value.
Maximum scaled differences were below 1.41 × 10⁻⁹ for displacement
fields and scalar responses and 5.24 × 10⁻⁹ for gradients. This check
covers fixed designs. The table measures complete optimization runs.

With two devices, distributing 16 loads equally took 4.15 s with fused CG
versus 3.62 s on one device. The eight custom limits issued one adjoint
at a time. All 1,488 solves ran on the first device. The two-device runs
on six inputs agreed with standard two-device CUDA on the masks, limit
decisions and stopping updates. Start with one device on these grids.

```bash
python -m scripts.benchmark_scenarios named worst sum loads limits constraints mixed active --warmup --gpu --graph --verify
python -m scripts.benchmark_scenarios named worst sum loads limits constraints mixed active --warmup --gpu --graph --fused-cg --no-solver-fallback --verify
python -m scripts.benchmark_scenarios loads constraints --warmup --gpu --graph --loads 16 --constraints 16 --fused-cg --no-solver-fallback
PYTOPO3D_MMA_SAMPLES=300 python -m pytest tests/gpu/test_general_cuda.py -k random_fused
```

Repeat the first two commands three times to compare medians.
`--warmup` runs two untimed updates before each fresh solve.
Add `--recheck` to audit the saved part outside the timed optimization.

### Fewer volume trials in OC

Without projection, the volume of prescribed material is constant. The
volume gradient gives the remaining volume, with a physical filter check
near the bound. A projected design still uses its physical map.

The next search can start near the previous multiplier. Secant steps in
log space propose intervals on the original bisection grid. For a step
width h, the first feasible right endpoint i × h that meets the tolerance
has 1,000,000 ≤ i ≤ 1,999,998. We verify both sides of that interval on the
**current** design. Without a certificate the solver repeats the original
bisection. The move bound, projection schedule and stopping rule stay fixed.

| CUDA with graphs | Full bisection | With multiplier hint | Updates |
| --- | ---: | ---: | ---: |
| Clearance | 40.603 s (40.269–40.827) | 25.784 s (25.590–25.925) | 1,237 |
| Dome | 20.948 s (20.756–21.224) | 15.106 s (15.023–15.425) | 563 |
| Mount, five updates | 8.417 s (8.101–8.629) | 7.630 s (7.610–8.977) | 5 |

We isolated the hint by making `MultiplierSearch.find` return `None` in the
reference process. All three pairs on each input matched cell by cell
at density 0.5. Mount has 5,790,720 cells. Its ranges overlap, so this
short test establishes no clear speedup on that grid.

### Separating setup from solving

For each stiffness field, loads and adjoints share the CPU hierarchy.
A thinned and an original design still have separate preparations. These
three pairs used five updates, four load threads and one BLAS thread.
The comparison rebuilt the hierarchy on each group of right-hand sides.
Both modes returned identical densities in all pairs.

| Input | Preparations | First run, rebuild and reuse | Warm run, rebuild and reuse |
| --- | ---: | --- | --- |
| Arm with two limits | 16 to 10 | 3.519 s (3.429–4.030) and 3.518 s (3.413–3.583) | 3.663 s (3.483–3.756) and 3.342 s (3.263–3.345) |
| 32 independent tip limits | 423 to 7 | 5.808 s (5.788–6.105) and 4.588 s (4.581–4.680) | 5.785 s (5.689–5.854) and 4.542 s (4.541–4.614) |

Peak process RSS stayed around 92 MiB for the 32-limit case. The arm used
up to 124 MiB when rebuilding and 127 MiB with reuse. The first arm
timings overlap. The calculation still needs every requested adjoint.

## When to keep one device

On an M2 Pro with PyTorch 2.9.1, the Apple GPU ran a Metal kernel for
fine-grid smoothing. CPU CG checked the original equations in double
precision. MPS fallback was disabled. We timed three pairs with two load
threads and one BLAS thread. The warm rows omit a separate first run.

| Mac input | CPU | CPU with Metal |
| --- | ---: | ---: |
| Small OC beam, five warm updates | 0.053 s (0.053–0.055) | 0.143 s (0.137–0.144) |
| Arm, worst case, five warm updates | 2.022 s (2.014–2.039) | 1.404 s (1.379–1.434) |
| Arm, two limits, five warm updates | 3.645 s (3.463–3.719) | 2.646 s (2.429–3.011) |
| Small OC beam, 66 updates | 0.711 s (0.709–0.723) | 2.103 s (1.960–2.162) |
| Arm, worst case, 209 updates | 76.334 s (70.740–84.076) | 49.822 s (47.236–77.437) |

Other CPU jobs were running. The ranges overlap on the full arm runs.
The measurements include data transfer and synchronization. For five updates with two limits about 262 MB went to
Metal and 260 MB came back. The small beam runs faster on CPU alone.
Keep the choice explicit and compare on the target Mac.

Splitting a single MMA run between two RTX 4090s gave each device half
the right-hand sides. Each still holds its own hierarchy. These pairs
used CUDA graphs on both paths. The warm run reused the same process.

| Five updates | One GPU, first | Two GPUs, first | One GPU, warm | Two GPUs, warm |
| --- | ---: | ---: | ---: | ---: |
| 32 loads | 1.566 s (1.529–1.568) | 2.216 s (2.011–2.349) | 1.326 s (1.301–1.407) | 2.021 s (1.943–2.087) |
| Arm with two limits | 0.754 s (0.741–0.820) | 1.176 s (1.100–1.182) | 0.486 s (0.480–0.539) | 0.876 s (0.856–0.923) |

Each device solved 112 right-hand sides with 32 loads or 16 with the two
limits. Peak sampled process memory on each device was 456 and 518 MiB
respectively. The maximum density difference from the single-device run
was below 2 × 10⁻¹². On these inputs a single GPU finished sooner.

In one additional full run per arm problem the two devices handled 211
right-hand sides each for the worst case and 532 each for the two limits.
The returned updates, per-limit decisions and solid masks matched the
one-device runs. The largest density differences were 0.00676 and
2.24 × 10⁻⁸. The relative differences in the three displacement and
compliance measures of each load stayed below 2.1 × 10⁻⁶.

## Checks beyond the first few updates

The [scenario runner](../../scripts/benchmark_scenarios.py) includes the
18 inputs below and the [two mixed minimax cases](#fused-cg-for-mma).
Each runs through the public Python API.

| Cases | Purpose |
| --- | --- |
| `oc`, `named`, `projection`, `passive`, `stl` | Optimizer selection, continuation, prescribed cells, obstacles and an odd STL grid |
| `worst`, `sum`, `loads` | Worst case, weighted compliance and independent loads |
| `limits`, `surfaces`, `constraints` | Maximum displacement, surface directions and separate limits at tip nodes |
| `gravity`, `shape`, `thickness`, `print` | Own weight and torque, symmetry, extrusion, thickness and build direction |
| `custom`, `derivative`, `infeasible` | User functions, extra adjoints and an impossible bound |

We checked five updates for these 18 inputs and varied loads and independent
tip limits separately through 1, 2, 4, 8 and 32. The four additional counts
for each bring the total to 26 comparisons per device. All thresholded masks
and per-limit decisions agreed across CPU, CUDA with graphs and hybrid Metal.
The largest relative objective differences from CPU were 5.44 × 10⁻⁷ for
CUDA and 2.86 × 10⁻¹² for Metal. Three cases still had unmet limits after
five updates (`limits`, `surfaces`, `infeasible`).

With the original stopping rules we also ran all 18 cases on CPU, CUDA 12
and 13 with graphs, and hybrid Metal. All agreed on the termination reason
and the outcome of each limit. Sixteen met their optimization limits and
had a load path at 0.5. The two other inputs guard different failures.

- `infeasible` stopped after 170 updates with an unmet displacement limit.
- `shape` combines symmetry, extrusion and minimum thickness. The optimization
  converged on all devices, but the thresholded design and the STL check
  had no load path. The CPU stopped at update 242, CUDA 12 at 256, CUDA 13
  at 249 and Metal at 252. All kept 240 solid cells. Compared with CPU,
  CUDA 12 and Metal each changed the classification of 24 of the 576 cells.
  This case is unstable and the returned part fails the connectivity check.

  On a separate Mac CPU replay, `130ed15` and this checkout had identical
  density arrays at states 0 through 199. No state had a load path at 0.5.
  At state 200 the old matrix-free solver failed its residual check and
  the current solver continued to update 256. The final part had three
  components. Both assembled replays failed at state 200. The broken
  path therefore predates the solver change. The earlier run has no
  converged part to compare with. A thickness rule does not guarantee
  global connectivity and the report must reject such a part.

For the other 17 cases the returned updates and masks agreed. Relative
objective differences from CPU stayed below 1.50 × 10⁻⁶ on CUDA and
1.12 × 10⁻⁸ on Metal. Absolute density differences stayed below 0.00413
and 0.000010 respectively. A matching mask says little
about gray cells or the strength of a saved part. Reanalysis can still
flag a volume change or a broken limit. See [part checks](parts.md).

On the two-limit arm, [checking earlier candidates](general.md#between-two-comparisons)
increased the load solves from 530 to 628 and left all 436 adjoint solves
in place. The CPU returned identical densities at update 216. The table of
full timings includes these checks.

### Residuals and difficult inputs

A nearly detached piece can move far enough for roundoff to dominate
the nodal forces. Rigid motions produce zero strain in a cubic H8 element.
The CPU can subtract those motions before checking forces. The CUDA solver
can form forces from displacement differences and evaluates energy after
removing rigid motion. If the remaining forces do appreciable work it
solves for a correction and checks both equilibrium and work again.

We used seed 0 for the same 300 variable-density and 300 binary problems
on CUDA 12.9 and 13.5, with ordinary launches and again with graphs.
The input generator rejected 18 and 13 invalid draws respectively. All
600 CPU solves and each set of 600 CUDA solves finished. The largest
relative compliance errors were below 4 × 10⁻⁸ and 7.34 × 10⁻⁵ respectively.
Across all four comparisons, the largest relative residual was below
1.29 × 10⁻⁵. On variable densities the largest gradient difference divided
by the maximum absolute CPU gradient was below 5.46 × 10⁻⁶. This test
checks compliance only for the binary problems.

## Reproduce the checks

```bash
python -m scripts.benchmark_scenarios all --updates 5
python -m scripts.benchmark_scenarios all --verify
python -m scripts.benchmark_scenarios worst limits --gpu --graph --repeat 3
python -m scripts.benchmark_scenarios loads constraints --loads 32 --constraints 32 --updates 5 --profile
python -m scripts.benchmark_scenarios limits --gpu --graph --devices 0 1 --updates 5 --profile
python -m scripts.benchmark_scenarios shape thickness --recheck
python -m scripts.benchmark_scenarios mount --gpu --graph --updates 5
python -m scripts.compare_cpu_solvers --random 300 --seed 0 --cuda --graph
```

Use `--metal` on a supported Mac. Set `PYTORCH_ENABLE_MPS_FALLBACK=0` before
starting Python. Use `--assembled` for a direct CPU or assembled CUDA
comparison. The large `mount` and `gripper` inputs require explicit selection.
With no update budget they retain their original stopping rules.

Each trial prints a JSON record. Check `status`, `stop_reason`,
`returned_update`, `limits_met` and `load_path` separately. Use the input
fingerprint, settings, solver name, shape and `mask_sha256` to check what
ran and which cells were solid. Process peak RSS includes earlier trials.
Use fresh processes to compare memory. `--observe` requests a copy at
every callback. `--recheck` exports a temporary STL and times evaluation
separately. For displacement and user limits, compare `limits` on the
continuous design, `recheck.binary_limits` on thresholded cells and
`recheck.stl_limits` on the file sampled back onto the grid.

`--verify` checks the original stopping rule, equilibrium residual, limits
and load path on the standard cases. It reports the two expected failures
explicitly. An unexpected outcome exits with an error. This check concerns
the optimization result and its load path. Always read the separate recheck
for the exported surface.

### Reading a profile

`--profile` synchronizes measured phases. Its timings include nested calls
and concurrent devices, so adding them double counts work. The extra barriers
change elapsed time. Use ordinary runs for speed comparisons. Transfer bytes
cover explicit arrays at the MMA elasticity and Metal boundaries and OC
density snapshots. They exclude scalar reads and internal library traffic.

On the 16 × 6 × 6 grid one displacement field takes 19,992 bytes. These
are maximum logical array sizes from five updates on CUDA 13. A load field
can also serve as a starting field, so the columns can overlap.

| Input | Load fields | Cached starts | Sensitivities | MMA coefficients |
| --- | ---: | ---: | ---: | ---: |
| 1 named load | 19,992 | 19,992 | 8,640 | 17,280 |
| 32 loads | 639,744 | 639,744 | 146,880 | 293,760 |
| 1 tip limit | 19,992 | 59,976 | 12,960 | 25,920 |
| 32 tip limits | 19,992 | 1,299,480 | 146,880 | 293,760 |

The last row took 7 load and 416 adjoint solves, with 32.5 MB sent to
CUDA and 10.4 MB returned. Sampled device use stayed at 432 MiB. For
Mount, five updates peaked at 5,968 MiB with ordinary launches and
6,248 MiB with graphs. On the small OC beam, requesting a callback
increased the recorded density copies from 2,304 to 16,128 bytes for
five updates. MMA already keeps its design on the host.

Install `nvidia-ml-py` in the benchmark environment for per-process CUDA
memory samples every 20 ms. Short peaks may fall between samples. The
post-run CuPy pool size includes its cache. Metal reports sampled driver
allocations in shared memory.

### Environments and future cases

The CPU suite ran with Python 3.10, 3.12 and 3.14 on Apple silicon,
including NumPy 1.26.4 and SciPy 1.11.4 on 3.10. The Linux x86-64 CUDA
runs used Python 3.12 and CuPy 14.3.0. We tested PyPardiso separately
from the SciPy reference. We installed the same wheel in Python 3.12 outside
the checkout on macOS arm64 and in a Linux arm64 container. Each ran OC
and MMA, compared solvers, drew a design and saved an STL. The [Apple silicon job](../../.github/workflows/apple-silicon.yml)
runs separately from the [Linux and Windows jobs](../../.github/workflows/ci.yml).
On Windows x86-64 we checked wheel availability for Python 3.10, 3.12
and 3.14. The Windows x64 job runs Python 3.12. It installs the package,
solves and replays a design outside the source tree, then runs the device
selection and compatibility tests. This job exercises the CPU path.

For [STEP](../cad.md), both installation orders with CadQuery and
build123d passed the file and geometry checks in separate processes.
We also checked the VTK-free OCP 8 distribution on its own. Keep CAD
optional. These results do not establish that two kernels can safely
share a process.

For each new goal or constraint, register a small case in the runner.
Check its value and derivative against a direct solve or central differences
and include a failure case. The registered cases feed both hardware parity
suites and the weekly CPU run. [CUDA tests](../../tests/gpu/README.md) and
`tests/test_metal.py` need real devices. These results cover static linear
elasticity. Other physics needs its own reference solutions and derivatives.
