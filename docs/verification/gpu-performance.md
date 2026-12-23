# GPU time to convergence

Each speedup divides the assembled CUDA time by the matrix-free CUDA
time for the same input and GPU model. Each solve used one device.
The [assembled path](../matrix-free.md) uses a sparse stiffness matrix
and Jacobi preconditioning. The matrix-free path combines an H8 stencil,
multigrid preconditioning and an FFT filter. The comparison covers all
three changes. CPU execution remains the default.

## Dome

The [README](../../README.md#gpu-performance) compares solvers on the
packaged `76 × 76 × 28` Dome. Of its 161,728 cells, 118,496 lie inside
the domain. The material budget is 10.5% of that domain. We timed one
complete run per configuration on revision `4e4366c`. Its solver code
matches 0.6.0.

| GPU | Assembled (s) | Matrix-free (s) | Speedup | Updates |
| --- | ---: | ---: | ---: | ---: |
| RTX 3050 6 GB | 3,595.91 | 107.72 | 33.38× | 563 |
| RTX 4090 24 GB | 620.49 | 30.85 | 20.11× | 563 |

All four final fields classified the same cells as solid at density
≥ 0.5. The relative compliance difference between solvers on each GPU
was below 1.1 × 10⁻⁷. Continuous densities differed slightly. We
discarded an interrupted RTX 3050 assembled timing at update 252
and measured a complete solve from the initial design.

**The refined Dome in the image comes from a separate run.** Refining
each axis by three gave 228 × 228 × 84 cells (4,366,656 total,
3,199,392 inside). Matrix-free CUDA on the RTX 4090 took 789.64 s for
1,584 updates. We measured neither assembled CUDA nor the RTX 3050 on
this refined grid.
The largest observed device memory use was 4.97 GiB. This includes
the CUDA context and cached allocations. Sampling at callbacks and
return can miss transient peaks. [Surface smoothing](../gallery.md#reading-the-animation)
applies only to the rendering.

Use the first two lines below to prepare the standard input. For the
refined input, run the rest of the block as well. Each loaded cell
splits its force evenly among 27 children. The filter radius in physical
units stays constant.

```python
import pytopo3d as topo
problem, settings = topo.benchmark("dome")

# Optional refinement for the refined input
from dataclasses import replace
from pathlib import Path
import numpy as np

def refine(array):
    for axis in range(3):
        array = array.repeat(3, axis=axis)
    return array

with np.load(Path(topo.__file__).parent / "data" / "dome.npz") as data:
    problem = topo.Problem.from_cells(
        topo.Grid(refine(problem.domain.inside), pitch=1 / 3),
        volume_fraction=problem.volume_fraction,
        support_mask=refine(data["support_mask"]),
        force_field=refine(data["force_field"]) / 27,
    )
settings = replace(settings, rmin=3 * settings.rmin)
```

## Cantilever

We varied the pitch of a 40 × 16 × 16 mm cantilever with a 40% material
budget, a 2 mm filter radius and projection off. The face at x = 0 is
clamped. A 1 N downward load acts on the lower 4 mm of the opposite
face, with trapezoidal weights at the nodes. The last 2 mm of material
under that load stays solid.

The [README table](../../README.md#gpu-scaling-across-problem-sizes)
uses development revision `2344f02`, with both solvers selected
explicitly. These measurements predate the 0.6.0 changes to density
roundoff handling and GPU defaults. The times are medians, with the
sample count given **per solver**. We computed each ratio before rounding.

| GPU | Elements | Runs | Updates | Assembled (s) | Matrix-free (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 10,240 | 3 | 415 | 38.98 | 11.57 | 3.37× |
| RTX 4090 | 34,560 | 3 | 583 | 115.94 | 16.51 | 7.02× |
| RTX 4090 | 81,920 | 3 | 1,117 | 475.87 | 33.65 | 14.14× |
| A100 80 GB PCIe | 10,240 | 3 | 415 | 54.17 | 16.18 | 3.35× |
| A100 80 GB PCIe | 34,560 | 1 | 583 | 149.60 | 23.90 | 6.26× |
| A100 80 GB PCIe | 81,920 | 1 | 1,117 | 405.99 | 43.24 | 9.39× |
| RTX PRO 6000 Max-Q | 10,240 | 1 | 415 | 40.95 | 13.89 | 2.95× |
| RTX PRO 6000 Max-Q | 34,560 | 1 | 583 | 103.88 | 17.14 | 6.06× |
| RTX PRO 6000 Max-Q | 81,920 | 1 | 1,117 | 381.88 | 35.98 | 10.61× |

All 17 pairs agreed on update count and occupancy at density ≥ 0.5.
For each RTX 4090 grid, the first pair ran on separate cards of the
same model. The two repeats each used a single card, reversing solver
order between repeats. The table covers the three grids with complete
comparisons on all three GPU models. Larger grids encountered time,
iteration or memory limits. Do not extrapolate these ratios to them.

Set `n` to 16, 24 or 32 for the three grids. This physical refinement
study uses different loads and supports from the small Quick start beam.

```python
import numpy as np
import pytopo3d as topo

n = 16
problem = topo.Problem(topo.Box(40, 16, 16, pitch=16 / n), volume_fraction=0.4)
problem.fixed_dofs[:, 0, :, :] = True
q = n // 4
wy, wz = np.ones(n + 1), np.ones(q + 1)
wy[[0, -1]] = 0.5
wz[[0, -1]] = 0.5
problem.nodal_forces[:, -1, :q + 1, 2] = -np.outer(wy, wz) / (n * q)
problem.solid_mask[:, -(n // 8):, :q] = True
settings = topo.OptimizationSettings(rmin=n / 8, projection=False)
```

## Timing a solve

Install the [CUDA extra](../matrix-free.md) and prepare one input above.
Run each path in a fresh process after a separate warm-up. Set
`matrix_free=False` for assembled CUDA. Use the same input for each
pair and check the reported solver, stop reason and iteration count.

```python
from dataclasses import replace
from time import perf_counter
import cupy as cp

config = replace(settings, use_gpu=True, matrix_free=True)
device = cp.cuda.Device()
device.synchronize()

def record(state):
    device.synchronize()
    print(state["iteration"], state["compliance"], flush=True)

start = perf_counter()
result = topo.optimize(problem, config, callback=record)
device.synchronize()
seconds = perf_counter() - start
print(result.info["solver"], result.info["stop_reason"], result.info["iterations"])
if result.info["stop_reason"] == "converged":
    print("Time to convergence (s)", seconds)
```

Each solve allowed 2,000 updates. At the final continuation stage,
the maximum change across design variables and physical densities had
to stay at or below 0.01 for [three consecutive updates](stopping.md).
The cantilever study also imposed a 1,200 s optimization budget.

The timed interval includes solver setup, the initial analysis,
density copies to the host and callback logging. The study logged
one trace row per update to disk. The example above prints a shorter
record. Imports, input construction, CUDA context startup, final file
writes and rendering are outside the timer. The [fixed-update probes](../matrix-free.md)
measure a different workload.

The GeForce runs used CuPy 14.2.0 and the A100 and RTX PRO runs used
CuPy 14.1.1, all with CUDA runtime 12.9. Host systems and device load
varied. Compare solvers within each row. These measurements do not
isolate the effect of GPU model or software version.
