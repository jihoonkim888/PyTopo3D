# Create 3D training data for machine learning

Solve the same block under many loads and store every input next to its
result. This guide makes 30 samples with a load at 30 different places.

## Make the samples

```python
from pathlib import Path

import numpy as np
import pytopo3d as topo

count = 30
settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)

def problem_for(x, y):
    """A block held at x = 0 and pushed down on 3 x 3 cells around (x, y)."""
    block = topo.Box(24, 12, 12)
    problem = topo.Problem(block, volume_fraction=0.2)
    problem.fix(block.faces("xmin"))
    iy, ix, iz = np.indices(block.shape)
    spot = (abs(ix - x) <= 1) & (abs(iy - y) <= 1)
    problem.force(block.faces("zmax", where=spot), total=(0, 0, -1))
    return problem

def solve(number, x, y):
    problem = problem_for(x, y)
    result = topo.optimize(problem, settings)
    np.savez_compressed(
        f"data/{number:03d}.npz",
        load_cell=(x, y),
        forces=problem.nodal_forces.astype("float32"),
        fixed=problem.fixed_dofs,
        density=result.density.astype("float32"),
        compliance=result.info["compliance"],
        converged=result.info["stop_reason"] == "converged",
    )

Path("data").mkdir()
places = [(x, y) for x in range(8, 23) for y in range(1, 11)]
chosen = np.random.default_rng(0).permutation(places)[:count]
for number, (x, y) in enumerate(chosen):
    solve(number, x, y)
```

Taking the places from a shuffled list keeps every load different.

| Array | Shape | Meaning |
|---|---|---|
| `forces` | (13, 25, 13, 3) | Input. Force at every grid node, order `[y, x, z, component]` |
| `fixed` | (13, 25, 13, 3) | Input. True where a node cannot move |
| `density` | (12, 24, 12) | Target. Material in every cell, order `[y, x, z]` |
| `compliance` | one number | Lower is stiffer |

`y` comes first in every array. Mixing up the order is the easiest mistake to
make here.

## Check a sample

```python
sample = np.load("data/000.npz")
again = topo.evaluate(problem_for(*sample["load_cell"]), sample["density"].astype(float))
print(sample["converged"], sample["compliance"], again["physical"]["compliance"])
```

The two numbers agree to about six digits if the inputs and the result belong
together. Leave out samples that did not converge, or mark them.

## Get more out of every run

- **Mirror it.** The block is symmetric, so `density[::-1]` is the answer for a
  load at `11 - y`. Keep a sample and its mirror image in the same split.
- **Use every core.** Each sample is independent. Set `OMP_NUM_THREADS=1` and
  run `solve` in a `ProcessPoolExecutor`. On several GPUs, use one process per
  device as in the [batch example](../examples/15_gpu_batch.py).
- **Keep the settings.** `settings.to_dict()` records them for the data card.

An optimized shape is a good answer and rarely the only one. Another start or
filter radius can end in a different shape that is almost as stiff. See
[starting from another design](research.md#start-from-another-design).

For ready-made problems with full reports, run the
[benchmark example](../examples/13_benchmarks.py).
