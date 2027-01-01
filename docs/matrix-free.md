# Solve large 3D grids on a CPU or GPU

## Automatic selection and replay

Since 0.8.0, `topo.optimize`, `topo.top3d` and the checkout CLI default
to `acceleration="auto"`. Use `use_gpu=False` to keep the earlier CPU path.
Run `python -m pip install pytopo3d==0.9.0` or
`python -m pip install "pytopo3d[gpu]==0.9.0"` for CUDA 12. A CPU installation needs no
CUDA or PyTorch. The same grid, loads, material model and stopping criteria
apply across devices. Finite precision can change the optimization path.

| What you want | Optimization setting |
| --- | --- |
| Choose automatically | Omit the option |
| Require a device | `acceleration="cpu"`, `"cuda"` or `"metal"` |
| Repeat a run with the same solver choices | `result.execution.to_settings()` |
| Use a reference algorithm | `acceleration="cpu"` or `"cuda"` with `solver=topo.SolverSettings(method="standard")` |

```python
import json
from pathlib import Path
import pytopo3d as topo

problem, settings = topo.benchmark("cantilever")
result = topo.optimize(problem, settings)
run = result.execution
print(run.device, run.method, run.reason)
print(result.info["solver"], result.info["stop_reason"], result.info["residual"])
Path("settings.json").write_text(json.dumps(run.to_settings().to_dict(), indent=2))
again = topo.optimize(problem, topo.OptimizationSettings.load("settings.json"))
```

`result.settings` retains the request. Saving it with `auto` permits a
new decision on another machine. The replay above fixes the device type,
matrix mode, method, graph use, reuse and numerical retry policy. Select
the physical GPU separately, for example with `CUDA_VISIBLE_DEVICES`.
Retain the problem, initial density, source revision, package versions and
full `result.info` alongside the settings. CUDA runs include
`cuda_environment`. A replay can still differ numerically or fail if the
required device or graph support is missing.

### How auto chooses

- Auto uses CPU below 512 cells for MMA and 1,024 for OC. CPU also handles
  assembled requests, meshes beyond CUDA indexing, missing drivers or CuPy,
  and estimates above available memory. A forced device must work or the
  call fails. Runtime allocation and kernel failures remain visible.
- Auto uses one visible CUDA device. Set `CUDA_VISIBLE_DEVICES` before
  starting Python on shared systems. With several unassigned GPUs, or
  inside Slurm without a visible assignment, auto stays on CPU. Explicit
  distribution of MMA cases across devices remains available.
- On the tested RTX 4090 and RTX PRO 6000 families and the RTX 3060 the matrix-free policy
  uses fused CG for MMA and a K-cycle for OC with at least 4,096 cells and
  two cells along each axis. Combined symmetry, extrusion and minimum
  thickness stay on standard CUDA. Other GPU models use standard CUDA.
  Automatic graph capture can fall back to ordinary launches if unsupported.
  The [measurements](verification/acceleration.md#automatic-selection) explain
  the limits of the policy. Metal smoothing remains an explicit experiment.
- When auto selects fused CG, it checks the outcomes before the first MMA
  update. If every nonzero solve so far needed a standard CUDA retry, it
  keeps standard CUDA for the rest of that run. No extra solve is needed to
  make this decision. Even one accepted fused result keeps fused CG active.
  This includes all devices, loads, adjoints and any preliminary check of
  the fully solid part. Zero loads alone do not trigger a switch.
  See the [frame comparison](verification/acceleration.md#initial-mma-solves).
  The execution record and replay pin the method that supplied the fields.
  When all attempts failed, `result.info["cuda_fused_cg_trial"]` retains
  the initial counters. Explicit `method="fused_cg"` and legacy flags keep
  their per-solve retry policy.
- Matrix-free MMA can reuse identical limit values on one design and
  reconstruct dependent loads. Every reconstructed field gets an independent
  equilibrium and work check. A rejected field gets its own solve. Own weight
  disables the load reduction. Keep user functions deterministic and free of
  side effects. The number of calls can change. See `reuse_counts` and
  `analysis_counts` in the result.

For algorithm comparisons, pin `method="standard"`, `"kcycle"` (OC) or
`"fused_cg"` (MMA) inside `SolverSettings`. An explicit method defaults
to no graph and no reuse. Set `graph=True` for strict graph capture,
`reuse=True` for MMA reuse or `fallback=False` to stop on a rejected
accelerated solve. For example, `topo.SolverSettings(method="fused_cg",
graph=True, fallback=False)` requires that method throughout. With
`graph=True, graph_fallback=True`, workers that cannot capture a graph
can use ordinary CUDA launches. Replay preserves this permission when
only some workers used graphs. You can
also use the original switches below. Choose one set of controls per run.
`use_gpu=False` and `use_gpu=True` keep the earlier standard CPU and CUDA
paths. Evaluation and comparison are independent and still default to CPU.

## Solver reference

| Request | Fine stiffness | Linear solver |
| --- | --- | --- |
| `use_gpu=False` | H8 product on the full grid | NumPy conjugate gradients with multigrid |
| `matrix_free=False` | Assembled sparse | Direct. MMA shares SciPy SuperLU. OC uses PyPardiso when installed, otherwise SciPy |
| `use_gpu=True` | H8 stencil on the full grid | CuPy conjugate gradients with multigrid |
| `use_gpu=True, cuda_kcycle=True` | H8 stencil on the full grid | Experimental mixed-precision K-cycle for OC with CUDA retries |
| `use_gpu=True, cuda_fused_cg=True` | H8 stencil on the full grid | Experimental CG with fused operations for MMA loads and adjoints |
| `use_gpu=True, matrix_free=False` | Assembled sparse | CuPy conjugate gradients with Jacobi for OC |
| `metal_preconditioner=True` | H8 product on the CPU | CPU multigrid with experimental fine-grid smoothing on an Apple GPU |

`info["solver"]` names the one that ran. `topo.show_config()` lists installed
packages. Use `topo.show_config(probe_gpu=True)` to check CUDA availability.
In the CLI, `--assembled` stands for
`matrix_free=False`. Before 0.7.0 the CPU always used a direct solver.

## On the CPU

Nothing else needs to be installed. The solver uses NumPy and SciPy and runs
on Linux, macOS and Windows, with or without an Intel processor.

Ask for a direct solver with `matrix_free=False` to check a result with other
arithmetic or to repeat a run of an earlier release. Its time and memory grow
quickly with the grid. On x86-64, `python -m pip install "pytopo3d[pardiso]"`
adds PyPardiso, a much faster direct solver than SciPy.

The product gathers the 24 corner values of every cell, multiplies them by the
element matrix and adds the forces back. The preconditioner is a V-cycle with
trilinear transfer, Galerkin coarse matrices and two damped Jacobi steps on each
side. The step lengths come from bounds that hold for every density field, so
the cycle stays symmetric and positive definite. The coarsest matrix is
factorized. All arithmetic is in double precision. The filter is the same cone,
applied by FFT.

A displacement counts only when the residual, recomputed from the fine
operator, is at most 1e-10 of the load. This must hold in the plain norm and in
one that divides by the stiffness diagonal, which keeps weak regions accurate.
One more cycle then predicts how much each sensitivity would still change. The
iteration goes on until no change exceeds 1e-6 of the largest sensitivity.
Solid pieces without a firm support, loose or hinged on an edge, are taken out
of the iteration and solved exactly. If such a piece also carries load, it moves
about a billion times farther than a solid would and rounding alone exceeds the
target. The solver then accepts the rounding level. If it reaches neither, it
stops with an error that suggests `matrix_free=False`.

See [accuracy, timings and memory](verification/cpu-matrix-free.md) against the
direct solvers and the recorded CUDA designs, with timings on an Apple M3.

Both matrix-free solvers combine published methods.
[Dick et al. (2011)](https://doi.org/10.1016/j.simpat.2010.11.005) solve voxel
elasticity on a GPU with 27-point products and Galerkin multigrid.
[Amir et al. (2014)](https://doi.org/10.1007/s00158-013-1015-5) use multigrid
as a preconditioner in topology optimization.
[Wu et al. (2016)](https://doi.org/10.1109/TVCG.2015.2502588) and
[Träff et al. (2023)](https://doi.org/10.1016/j.cma.2023.116043) take this to
large designs on GPUs.

## On an NVIDIA GPU

A GPU request selects matrix-free CUDA. Install the GPU extra with `python -m pip install "pytopo3d[gpu]"` on a
CUDA 12 host. Both GPU paths require CuPy and a visible CUDA device.
A GPU solve raises an error if either is unavailable. Check the reported solver.

```python
from dataclasses import replace
import pytopo3d as topo

problem, settings = topo.benchmark("clearance")
gpu = dict(use_gpu=True)
result = topo.optimize(problem, replace(settings, **gpu))
print(result.info["solver"], result.info["stop_reason"], result.info["residual"])
report = topo.evaluate(problem, result, **gpu)
print(report["physical"], report["flags"])
```

The same two switches work in `topo.top3d`, `topo.assess_design`
and `topo.compare`. Each evaluation chooses its own backend.
For the checkout CLI use `python main.py --gpu`. Add `--assembled` to
reproduce the older GPU path. The explicit `--matrix-free` flag is
still accepted. See [migration](verification/migration.md) for saved inputs.
[Mount and gripper](industrial.md) include full-resolution inputs.

### Faster single-load OC

For an OC problem with one load and one volume, auto can select a K-cycle
on the devices listed above. To request it explicitly, use the following
settings. Use the standard CPU or CUDA solver to recheck the result.

```python
from dataclasses import replace
import pytopo3d as topo

problem, settings = topo.benchmark("dome")
fast = replace(settings, use_gpu=True, cuda_kcycle=True, cuda_graph=True)
result = topo.optimize(problem, fast)
print(result.info["cuda_kcycle"], result.info["connectivity"])
```

Each accepted K-cycle solution passes separate double-precision checks
of force balance and residual work. A numerical rejection repeats that
linear solve with the standard CUDA solver unless you disable
`cuda_solver_fallback`. The report counts accepted
solves and retries by reason. A retry needs additional GPU memory.
Allocation and kernel errors propagate. Graph replay is optional. An
unfiltered design or a grid with only one nontrivial dimension uses the
ordinary density update. The faster elasticity solve still runs.

This flag rejects MMA, multiple devices and assembled solvers. For timings
and error bounds see [single-load checks](verification/acceleration.md#guarded-cuda-k-cycle).

## Several loads on one design

In the checkout, install `python -m pip install ".[gpu]"` and pass
`use_gpu=True` to the settings for a [problem with load cases or limits](loads-and-limits.md).
The optimizer uses the same goal and constraints on both devices. Each
design has a stiffness field. Loads and the adjoints used to differentiate
limits share its multigrid hierarchy. A thinned design and the actual
design have different fields and need separate setups.

CUDA solves the loads and adjoints and computes element energy products.
The CPU keeps the design variables, applies shape rules, calls user functions
with NumPy copies and runs MMA. Each displacement comes back to the CPU.
Small problems can spend more time on transfers than they save on arithmetic.
Compare the full run, including the final check.

| Optional setting | Effect |
| --- | --- |
| `cuda_fused_cg=True` | Use fused CG for MMA loads and adjoints. Check `info["cuda_fused_cg"]` for acceptance and retry counts. |
| `cuda_solver_fallback=False` | Stop if an accelerated linear solve fails its checks. Applies to fused CG or the OC K-cycle. |
| `cuda_graph=True` | Replay both halves of the standard multigrid cycle or a complete fused CG iteration. Check the replay count in `info["cuda_graph"]`. |
| `cuda_graph_fallback=True` | With graphs enabled, allow ordinary CUDA if the device or CuPy lacks graph capture. Check `info.get("cuda_graph_fallback")` for the reason on each affected device. |
| `cuda_devices=(0, 1)` | Assign independent MMA loads and adjoints to two visible CUDA devices, in round-robin order. Check `info["rhs_by_device"]` in the same device order. |

These options require `use_gpu=True`. Explicit graph capture is strict by default.
Memory errors, failed kernels and failed residual checks still raise errors.
Start with one device. Each device needs
space for the whole problem. For OC, select the current CuPy device or run
[separate problems](../examples/15_gpu_batch.py). See [timings and checks](verification/acceleration.md).

### Reproducing an MMA solver comparison

Start with the standard CUDA solver. Use the same graph setting in both
runs to measure the benefit of fused CG alone. This example uses a
checkout and the three-load minimax case with four limits.

```python
from dataclasses import replace
import pytopo3d as topo
from scripts.benchmark_scenarios import scenario

problem, settings = scenario("mixed")
standard = replace(settings, use_gpu=True, cuda_graph=True)
strict = replace(standard, cuda_fused_cg=True, cuda_solver_fallback=False)
reference = topo.optimize(problem, standard)
trial = topo.optimize(problem, strict)
print(trial.info["solver"], trial.info["cuda_fused_cg"])
for result in (reference, trial):
    print(result.info["objective"], result.info["limits"], result.info["connectivity"])
```

Fused CG uses the standard Galerkin multigrid hierarchy. It combines
the matrix product with a dot product and updates the solution, residual
and residual norm together. The outer iteration stays in double precision.
Each accepted load or adjoint must pass both the recomputed relative
force residual and relative residual work checks at 1e-9. The OC K-cycle
uses a different preconditioner and checks at 1e-5. The automatic policy
keeps standard CUDA for designs combining symmetry,
extrusion and minimum thickness. A disconnected control changed its
thresholded geometry with fused CG, so the option rejects this combination.

With the default `cuda_solver_fallback=True`, numerical rejection allows a
fresh standard CUDA solve of that right-hand side. The standard solver
keeps its own acceptance rules, including a final residual ceiling of 1e-4.
Graph fallback controls capture support separately. Allocation and kernel
errors propagate in either mode. Save the settings and the full report.
The report separates extra refinement passes from standard retries,
counts iterations and lists retries by cause. For MMA it also separates
loads, adjoints and zero right-hand sides per device.

For research, report the measured residuals, solver and fallback policy
along with the objective, all constraints, stopping reason and geometry.
If comparing algorithms, disable standard retries for the experiment and
count failures. If measuring time to a usable design, include any retries
in the time. A residual bounds equilibrium error. It cannot establish
the accuracy of every displacement or the feasibility of the exported
part. See the [MMA measurements](verification/acceleration.md#fused-cg-for-mma).

## On Apple silicon

The default CPU installation needs no PyTorch. To try the experimental
path in a checkout, install PyTorch with MPS and `torch.mps.compile_shader`
(tested with 2.9.1) and set `metal_preconditioner=True` in `OptimizationSettings`.
Leave `use_gpu=False` and `matrix_free=None`. Metal smooths the fine-grid
correction in single precision. The CPU runs the outer iteration and checks
the residual in double precision. On the small beam we measured, CPU alone
finished sooner. An unavailable accelerator raises an error.

## What changes inside the CUDA solve

The operator gathers the 27 neighbouring displacement triplets on a
regular grid. A zero halo handles exterior nodes. Constrained components
stay at zero, including directional supports. The fine grid uses double
precision for the linear system, element energies and sensitivities.
A zero-padded FFT applies the distance-weighted cone and its transpose.
The filter normalization still excludes prescribed solids. It includes
voids at zero density.

The preconditioner uses trilinear transfer, its transpose and Galerkin
coarse operators. It stores symmetric element blocks in packed form.
The V-cycle uses single precision for smoothing and double precision
for the coarse inverse. Only the coarsest preconditioner receives a
diagonal shift. After each solve the code recomputes the relative
residual with the fine operator. Standard CG targets 1e-5 for OC and 1e-9
for MMA. A nonzero solver status or a measured residual
above 1e-4 triggers a retry,
with a bounded double-precision Jacobi fallback. Failure or a final
residual above 1e-4 rejects the solve. This residual measures linear
equilibrium. The [design stopping rule](verification/stopping.md) is
a separate test.

Memory demand still depends on the grid, restraints, FFT sizes,
temporary arrays and any other GPU users. Signed 32-bit kernel offsets
limit admissible grid sizes. A grid inside that limit can exhaust device
memory. Retaining density histories also consumes host memory.

For comparisons through convergence, see the [Dome and cantilever
timings](verification/gpu-performance.md), the [twelve benchmarks and four
STEP inputs](verification/stopping.md#matrix-free-repeat) and the
[example regressions](verification/results.md#gpu-default-regression).

## Measurements on one device

The following probes ran on a 6 GB GeForce RTX 3050 with CuPy 14.2.0
and Python 3.12. The CPU used single-threaded SciPy. Each process ran
six updates and evaluated seven states, with a copy of each density
to host memory. Total time includes optimizer setup and final checks.
It excludes imports, loading the problem and initialization of the CUDA
context. The update column is the median interval between state callbacks.

| Case | Solver | Total (s) | Update (s) | Host peak RSS (MiB) | CuPy pool (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 × 12 × 12 | SciPy | 5.279 | 0.727 | 508 | — |
| 24 × 12 × 12 | GPU assembled | 0.736 | 0.064 | 712 | 68 |
| 24 × 12 × 12 | GPU matrix-free | 0.319 | 0.025 | 665 | 18 |
| 64 × 28 × 36 Clearance | GPU assembled | 14.989 | 1.542 | 3,595 | 1,298 |
| 64 × 28 × 36 Clearance | GPU matrix-free | 0.854 | 0.097 | 677 | 135 |
| 288 × 157 × 78 Gripper | GPU matrix-free | 39.879 | 5.138 | 1,299 | 3,402 |
| 232 × 160 × 156 Mount | GPU matrix-free | 60.054 | 8.284 | 1,639 | 5,429 |

The first five rows report medians of three fresh processes per case.
The two industrial rows each report one run. The pool column counts
bytes reserved by the default CuPy allocator at return. CUDA context
memory, allocations outside that pool and its transient peak can differ.
These fixed-budget probes ended at `maxloop`. They do not establish
time to convergence or how much memory a complete trajectory needs.
The first mount attempts exhausted memory during multigrid setup.
Packing the symmetric matrices and reusing one contiguous allocation
allowed the original grid to run on this device.

For the small box, the largest density difference against SciPy was
below 0.000003. For Clearance the largest difference between the two GPU
methods was below 0.000006. At a cutoff of 0.5 no cell changed class
in either comparison. Different floating-point paths can change the
stopping update and topology on longer runs.

Run each command in a new process from the repository root on Linux
with the checkout installed. Set the thread counts to one for CPU
comparisons. Use `--save new-file.npy` to keep the density for comparison.

```sh
python scripts/benchmark_gpu.py box cpu
python scripts/benchmark_gpu.py box cpu-matrix-free
python scripts/benchmark_gpu.py box assembled
python scripts/benchmark_gpu.py box matrix-free
python scripts/benchmark_gpu.py clearance assembled
python scripts/benchmark_gpu.py clearance matrix-free
python scripts/benchmark_gpu.py gripper matrix-free
python scripts/benchmark_gpu.py mount matrix-free
```

A separate Clearance run used the packaged convergence settings. It
stopped after 1,237 updates, with reanalysed physical compliance 4,121.2364
and no flags. Replaying its saved density and STL reproduced the report.
The [earlier assembled study](verification/stopping.md#packaged-benchmarks)
stopped at 1,238 with compliance 4,121.2173. These are both 64 × 28 × 36
runs. The README animation shows a separate 192 × 84 × 108 grid.

## Independent checks

The [GPU tests](../tests/gpu/) compare masked gradients, densities,
convergence, directional restraints and displacements against CPU solves.
They also test the FFT at corners, single-layer grids, odd extents,
multilevel transfer, Poisson ratios through 0.45 and false solver success.

We reanalysed the archived final densities, thresholded cells and
reimported meshes using the new backend. The original study and the
new run both used the full grid. Relative differences in reanalysed
compliance stayed below 1e-11 across all six comparisons. The
[original flags](industrial.md#recorded-results) were unchanged.

| Archived field | Physical work (N mm) | Binary work (N mm) | Reimported work (N mm) |
| --- | ---: | ---: | ---: |
| Mount | 12.981868 | 11.914306 | 11.914268 |
| Gripper | 0.995074 | 0.889575 | 0.889575 |

These values use fresh equilibrium solves at the recorded final
densities. The README update counts come from the original trajectories.
The reanalysis does not establish bitwise repeatability, manufacturability
or safe service loads.

## Running more than one case

```sh
python examples/15_gpu_batch.py --cases cantilever mbb --devices 0 1 --out batch-results
```

Use a new directory and indices relative to the visible devices.
For one device use `--devices 0`. Each worker runs its assigned cases
in sequence. Check the solver, stopping reason and residual in each JSON
file. Run the [dataset example](../examples/13_benchmarks.py) with
`--gpu` for histories and independent STL reanalysis.

Each independent design in this example uses one device. Even when
`cuda_devices` divides the loads of one MMA design, each individual
linear system runs on one device. Splitting a grid would require data
exchange between adjacent subdomains, global reductions in conjugate
gradients, a distributed preconditioner and a distributed filter.
For a transport measurement on two visible devices run
`python scripts/benchmark_exchange.py`. This times a blocking copy in
each direction for a single x boundary of the mount and a host-mediated
scalar reduction. It cannot predict end-to-end speedup.

### Two independent designs

On two GeForce RTX 4090 devices, running the mount and gripper at the
same time reduced the median wall time for the pair by 41%. Both
designs used the full grids above and the matrix-free solver. Each
design stopped at the six-update limit. These measurements describe
throughput for two designs. They do not measure a single distributed solve.

| Schedule | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| Mount then gripper on device 0 | 21.619 | 21.469 | 21.443 | 21.469 |
| Mount on device 0 and gripper on device 1 | 12.695 | 12.749 | 12.946 | 12.749 |

To repeat the timing, warm up each industrial benchmark once, then run
the two commands above with `--save` and a fresh output path per case.
Assign each process a single visible device. Start the timer before
launching the first process and stop after both exit. Reverse the order
of the two schedules for trial 2. This includes process startup, imports,
input loading and writing the two fields. The 1.68× speedup compares
these wall times. The single-device table above times only the optimizer.
For each design, all six final density arrays matched the first serial
run exactly. The relative equilibrium residuals were below 8e-6.

As a separate check, the batch example ran the cantilever and MBB cases
to convergence with both `--devices 0` and `--devices 0 1`. Both schedules
stopped at 66 and 42 updates respectively. The maximum absolute density
differences were below 3e-11 for the cantilever and zero for MBB.

### How much time is in the linear iterations?

In separate six-update profiles on the RTX 3050, CUDA events around
the seven CG calls measured 36.1 s of 60.1 s elapsed for the mount and
26.0 s of 39.8 s for the gripper. This includes multigrid application
inside CG. Building the hierarchy, filtering, updating densities and
copying results also take time.

If two devices halved **only** CG time with zero communication cost,
the total speedups for those particular probes would be about 1.43×
and 1.49×. The calculation is `total / (total - CG / 2)`. This is a
scenario based on a single device. It does not measure two-device
performance or predict a complete optimization.

On one RTX 4090 the corresponding CG times were 4.94 s of 9.47 s
for the mount and 3.46 s of 6.07 s for the gripper. Halving CG alone
under the same assumptions gives 1.35× and 1.40× respectively.

The two RTX 4090 devices reported no direct peer access in this setup.
The transport probe took 125.2 microseconds to exchange 606,648 bytes
in each direction and 41.2 microseconds for a host-mediated scalar sum
and broadcast. Each value is the median of three runs, each with ten
warm-ups and 100 timed samples summarized by their median. A distributed
implementation could overlap work and transfers. These timings alone
cannot establish its cost. For parameter sweeps, start with one
independent optimization per GPU.
