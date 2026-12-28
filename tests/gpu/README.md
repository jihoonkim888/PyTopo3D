# GPU tests (run on a CUDA machine)

The tests under `tests/gpu/` need an NVIDIA GPU with CuPy installed, so they are
**skipped automatically** on CPU-only machines (including the GitHub Actions CI
runners). They have to be run by hand on a GPU box.

For a full comparison of automatic device selection with the standard
CUDA implementation, follow the [two-run check](../../docs/verification/acceleration.md#automatic-selection).
It compares the thresholded cells, individual limit decisions, responses
and exported-part diagnostics. Inspect any changed stopping updates.

`test_cpu_gpu_parity.py` runs four fixed-budget comparisons, a one-step masked
gradient check, an obstacle problem through convergence and an OC update
with sensitivities that differ by 100 orders of magnitude. Run both assembled and matrix-free cases. The latter also checks the
FFT filter against direct distances, directional restraints, coarse
operators on odd grids, high Poisson ratios and rejection of a false
solver success. See [measurements](../../docs/matrix-free.md).

`test_nodal_parity.py` compares explicit nodal loads and the displacement that
`topo.summary` reports with the CPU.

`test_initial_guess.py` compares state zero from another design with the
CPU, reconnects a design cut in two on both solvers, and refines copies
of the converged 72 × 72 × 12 Rotor. The last test solves Rotor first.

## Running locally on a GPU machine

```bash
python -m venv .venv-gpu && source .venv-gpu/bin/activate
# The [ctk] extra installs the CUDA toolkit (libs + headers) as wheels, so CuPy
# works without a system CUDA install. Match the wheel to your CUDA major version.
pip install ".[gpu]" pytest
PYTHONPATH=. pytest tests/gpu -v
```

`test_general_cuda.py` checks case order, load scaling, zero right-hand sides,
adjoints, mutual energy, true residuals, user functions, the binary limit
recheck, buffer lifetimes and CUDA graph replay. Expose two devices to also
exercise load distribution for a single design. Run the [scenario checks](../../docs/verification/acceleration.md)
separately for fixed update budgets or full optimizations.

For a longer comparison against assembled CPU solves, run the following
from the checkout. The random test defaults to 12 designs. The second
command runs the original stopping rules with standard retries disabled.

```bash
PYTOPO3D_MMA_SAMPLES=300 python -m pytest tests/gpu/test_general_cuda.py -k random_fused
python -m scripts.benchmark_scenarios named worst loads limits constraints mixed active --warmup --gpu --graph --fused-cg --no-solver-fallback --verify
```

For difficult binary designs compare equilibrium and compliance with
the CPU, first with ordinary launches and then with CUDA graphs.

```bash
python -m scripts.compare_cpu_solvers --random 300 --seed 0 --cuda
python -m scripts.compare_cpu_solvers --random 300 --seed 0 --cuda --graph
python -m scripts.compare_cpu_solvers --random 300 --seed 0 --cuda --graph --kcycle
python -m scripts.compare_cpu_solvers --random 300 --seed 17 --cuda --graph --kcycle
```

The report separates invalid inputs, CPU failures, failed CUDA solves
and disagreements among the pairs that could be solved.

## Running on a Slurm cluster

A ready-to-edit batch script is provided at `slurm_gpu_test.sbatch`. From the repo
root on the cluster:

```bash
sbatch tests/gpu/slurm_gpu_test.sbatch
squeue --me
tail -f pytopo3d-gpu-<jobid>.log
```

The script creates a throwaway venv, installs `cupy-cuda12x`, and runs the GPU
tests. Edit the `#SBATCH` lines (partition, GPU type/count, time) and the
`cupy-cuda12x` wheel to match your cluster's scheduler and CUDA toolkit.

## Why this is not in CI

GitHub's hosted runners have no GPU, and wiring a self-hosted GPU runner into CI is
a larger piece of infrastructure. For now GPU parity is a **manual, periodic**
check — run it after changes that touch the GPU code paths (the `*_gpu` branches in
`optimizer.py`, `oc_update.py`, `filter.py`, `compliance.py`, `solver.py`).
