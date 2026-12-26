# GPU tests (run on a CUDA machine)

The tests under `tests/gpu/` need an NVIDIA GPU with CuPy installed, so they are
**skipped automatically** on CPU-only machines (including the GitHub Actions CI
runners). They have to be run by hand on a GPU box.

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
