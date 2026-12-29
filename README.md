<h1 id="pytopo3d">
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/cover-desktop-dark.svg">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/cover-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/cover-mobile.svg">
  <img src="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/cover-desktop.svg" width="100%" alt="PyTopo3D. Given the loads, find a shape.">
</picture>
</h1>

**3D topology optimization in Python** for research and teaching. Tell PyTopo3D where a part is held and where it is loaded, and it finds a light, stiff shape. Start with a box, an STL mesh or a STEP file. PyTopo3D uses SIMP to minimize compliance within a material budget. Solve on a CPU or an NVIDIA GPU and save an STL mesh for 3D printing, a STEP file for a CAD program or a NumPy array.

[Run in Colab](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) | [Python API](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/python-api.md) | [Examples](#examples-and-notebooks) | [GPU performance](#gpu-performance) | [Verification](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/results.md) | [Paper](https://arxiv.org/abs/2504.05604)

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-desktop-dark.gif">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-mobile-dark.gif">
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-desktop-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-mobile.gif">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-desktop.png">
  <img src="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gallery-desktop.gif" width="100%" alt="Nine structures evolve under different loads and supports. Each counter stops at convergence, then gives way to the number of loads and supports.">
</picture>
</p>

[Nine designs and their convergence checks](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/gallery.md#nine-designs-at-convergence) | [Reproduce the original 0.5.0 cases](https://github.com/jihoonkim888/PyTopo3D/blob/v0.5.0/docs/verification/output-quality.md#automatic-load-preservation)

## What you can do

| I want to | Guide |
| --- | --- |
| Make a STEP or STL part lighter and keep its bolt holes as drawn | [Lighten a part](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/lighten-a-part.md) |
| Make a part stiffer without adding material | [Stiffen a part](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/lighten-a-part.md#stiffer-with-the-same-material) |
| Design a flat bracket that prints without supports | [Flat brackets](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/flat-bracket.md) |
| Design a part that carries itself while it prints | [Printing](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/printing.md) |
| Design for several loads, or as light as a limit on the displacement allows | [Loads and limits](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/loads-and-limits.md) |
| Check weight, deflection, stress and the safety factor | [Strength](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/strength.md) |
| Use my own goal or limit | [Own goals](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/own-goals.md) |
| Keep room for screws, cables and tools | [Reserve space](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/industrial.md) |
| Show how a shape forms, as a GIF | [Draw a design](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/drawing.md) |
| Create 3D training data for a neural network | [Build a data set](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/training-data.md) |
| Check a saved part against displacement and volume limits on finer grids | [Solid designs and mesh studies](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/solid-design.md) |
| Check a design from another tool under the same loads | [Compare designs](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/research.md#compare-another-method) |
| Solve grids with millions of cells on an NVIDIA GPU | [Large grids](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/matrix-free.md) |

PyTopo3D finds stiff and light shapes under static loads. Its stress values are estimates from the grid, and it knows nothing of buckling or fatigue. Read the [limits](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/limitations.md) first.

## Quick start

Clamp the left face of a beam, load the opposite lower edge and use up to 40% of the volume. The loaded cells stay solid within this budget. Run the example in a fresh directory to save `beam.stl`.

Install the Python package from [PyPI](https://pypi.org/project/pytopo3d/).

```sh
python -m pip install pytopo3d==0.9.0
```

The CPU solver needs nothing else and runs on Linux, macOS and Windows. On a MacBook Air with an M3 chip, a beam of 10,240 cells [converges in 35 seconds](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/cpu-matrix-free.md#apple-m3).

For the CLI and example scripts, clone the repository and run `python -m pip install .` from its root.

```python
import pytopo3d as topo

rho, info = topo.top3d(
    nelx=12, nely=4, nelz=6,
    volfrac=0.4, penal=3, rmin=1.5,
    disp_thres=0.5, return_info=True,
)
print(info["solver"], info["stop_reason"], rho.shape)

if info["stop_reason"] == "converged":
    mesh = topo.voxel_to_stl(rho, level=0.5)
    mesh.export("beam.stl")
```

The density array uses `rho[y, x, z]` and has shape `(4, 12, 6)`. The mesh uses x, y, z coordinates in grid units. [Inspect the result](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/quickstart.md#inspect-the-geometry) or [compare CPU and CUDA](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/06_gpu.py).

## GPU performance

On a **24 GB RTX 4090**, matrix-free CUDA delivered a **20.1× speedup** over assembled CUDA on the standard Dome grid. Both solvers converged in 563 updates. The comparison includes the switch from Jacobi to multigrid preconditioning and from a sparse to an FFT filter.

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gpu-desktop-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gpu-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gpu-mobile.png">
  <img src="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gpu-desktop.png" width="100%" alt="RTX 4090 time to convergence. On the 76 × 76 × 28 Dome grid, assembled CUDA took 620.5 seconds and matrix-free CUDA took 30.8 seconds. On the 228 × 228 × 84 grid, matrix-free CUDA took 789.6 seconds. Contour lines mark every fourth layer of cells, so the finer grid shows finer lines.">
</picture>
</p>

The refined Dome shown here has **4,366,656 grid cells**. Matrix-free CUDA converged in **13 min 10 s** on the RTX 4090. The highest observed GPU memory use was 4.97 GiB.

On a **6 GB RTX 3050**, matrix-free CUDA cut the standard Dome solve from 59 min 56 s to **1 min 48 s** (**33.4×** speedup). We timed each configuration once. [Dome benchmark details](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/gpu-performance.md#dome)

## Leave room for moving parts

The actuator rod must pivot through ±18° and a socket must reach each bolt. We reserved the swept volume and tool passages, fixed four seats and loaded the pin.

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-desktop-dark.gif">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-mobile-dark.gif">
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-desktop-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-mobile.gif">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-desktop.png">
  <img src="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/mount-desktop.gif" width="100%" alt="An actuator mount with one pin load, four fixed seats and space reserved for sockets and a rod. The solver starts from evenly spread material in a design space measuring 116 × 80 × 78 mm and converges after 14,597 updates, while a side view shows the average density across the width. Six sockets then reach their seats and the rod turns through ±18°.">
</picture>
</p>

During optimization, the side view shows average density across the width. We smoothed the 3D surfaces for display. All clearance checks use the original exported meshes. See the [mount and gripper inputs and replay instructions](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/industrial.md).

## Define the design space

Fixing a support constrains its motion. To retain the mounting pads, mark them as solid with `problem.preserve(region)`. To keep passages open, mark those regions as voids with `problem.exclude(region)`.

<p>
<picture>
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-desktop-dark.gif">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-mobile-dark.gif">
  <source media="(min-width: 600.02px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-desktop-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-mobile.gif">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-desktop.png">
  <img src="https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/gripper-desktop.gif" width="100%" alt="A vacuum gripper with seven loaded pads, a fixed flange and 13 socket paths kept open. The part takes shape between them and converges after 8,295 updates.">
</picture>
</p>

On this vacuum gripper, sockets must reach seven suction pads from above and six flange bolts from below. The center stays clear for a cable bundle.

Try [custom loads](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/02_custom_loads.py), [supports](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/03_custom_supports.py) or [an excluded channel](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/10_channel.py).

## Check the exported mesh

The mount converged after 14,597 updates. All 13 paths cleared the exported mesh, including the six socket paths in the animation. Two cell centers lay on the STL surface and changed classification on reimport. The mount therefore failed strict STL verification, and its `--solve` command returned exit code 1. The [check report](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/industrial/study-checks.json) records both locations.

| Geometric check | Mount | Gripper |
| --- | ---: | ---: |
| Clearance paths | 13 / 13 | 35 / 35 |
| Sampled seating surfaces | 12 / 12 | 26 / 26 |
| Cells classified differently | 2 | 0 |

The checks cover the specified probes and contact regions. Manufacturing tolerances and the complete assembly sequence still need separate validation. [Check load paths and exported shapes](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/11_output_quality.py).

## Research workflows

Use [`topo.Problem`](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/research.md) to record units, forces, restraints and material properties. Save the problem once and use `topo.evaluate` or `topo.compare` to check designs on the same grid.

- Run `python -m pip install "pytopo3d[cad]"` to select [planar or cylindrical STEP faces](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/cad.md).
- Use `topo.preflight` to check the material budget and load paths. Keep the optimized density when you make a separate candidate with `topo.solid_design`. Check the saved STL with `topo.mesh_study` before relying on its displacement margins.
- [Generate a dataset](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/13_benchmarks.py) with settings, density fields, iteration histories and verification reports.
- Run `python -m pip install "pytopo3d[gpu]"` for CUDA 12. Set `use_gpu=True` for the [matrix-free GPU solver](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/matrix-free.md). PyTopo3D also supports [several loads and displacement limits on CUDA](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/acceleration.md). To run separate designs, see [independent problems across multiple GPUs](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/15_gpu_batch.py).

For scripts and LLM agents, the [plain-text index](https://github.com/jihoonkim888/PyTopo3D/blob/main/llms.txt) links to supported tasks and runnable examples. Record the solver and stop reason. A `maxloop` stop means the run used its update budget without meeting the convergence rule.

### Choosing a solver

Call `topo.optimize(problem)` to choose automatically. Small problems stay on
the CPU. Larger ones can use a visible CUDA device with enough free memory.
For a particular device, set `acceleration="cpu"` or `"cuda"` in
`topo.OptimizationSettings`. Apple GPU smoothing is available explicitly
with `"metal"`. Evaluation and comparison default to CPU.

Upgrading from 0.7.0? Use `use_gpu=False` to keep the earlier CPU
selection. The [migration guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/migration.md)
covers the new default, the removal of `pytopo3d.visualization` and the
checks on a design after thresholding.

```python
import pytopo3d as topo

problem, settings = topo.benchmark("cantilever")
result = topo.optimize(problem, settings)
print(result.execution.device, result.execution.method, result.execution.reason)
repeat_settings = result.execution.to_settings()
```

For research, [pin the solver and save its settings](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/matrix-free.md#automatic-selection-and-replay).
[Full-run comparisons](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/acceleration.md#automatic-selection)
cover OC, minimax MMA, several loads and displacement constraints.

### GPU scaling across problem sizes

We refined the grid on the same cantilever while keeping its dimensions, load and material budget fixed. The table shows the speedup of matrix-free CUDA over assembled CUDA on each GPU model.

| Elements | RTX 4090 | A100 80 GB | RTX PRO 6000 Max-Q |
| ---: | ---: | ---: | ---: |
| 10,240 | 3.37× | 3.35× | 2.95× |
| 34,560 | 7.02× | 6.26× | 6.06× |
| 81,920 | 14.14× | 9.39× | 10.61× |

We divided the median assembled time by the median matrix-free time, using one or three runs per solver. In all 17 pairs, both solvers took the same number of updates and identified the same solid cells at a density threshold of 0.5. [Cantilever timings and inputs](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/gpu-performance.md#cantilever)

## Examples and notebooks

| Task | Python | Colab |
| --- | --- | --- |
| Solve a beam | [Cantilever](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/01_cantilever.py) | [First solve](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) |
| Tune the material penalty | [Parameters](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/python-api.md) | [SIMP](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/02_understanding_simp.ipynb) |
| Set boundary conditions | [Loads](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/02_custom_loads.py) | [Loads](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/03_custom_loads.ipynb) |
| Keep a region empty | [Obstacles](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/04_obstacles.py) | [Voids](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/04_obstacles.ipynb) |
| Start from an STL | [Import](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/05_optimize_stl.py) | [Your STL](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/05_optimize_your_stl.ipynb) |
| Compare CPU and GPU | [CUDA](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/06_gpu.py) | [GPU](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/06_gpu_acceleration.ipynb) |
| Check an external design | [Replay and compare](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/12_research.py) | [STL checks](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/07_check_design.ipynb) |

[Example gallery](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/gallery.md) | [Command line](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/usage.md) | [Troubleshooting](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/troubleshooting.md)

## Scope and verification

[PyTopo3D](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/capabilities.md) solves static linear elasticity on a regular hexahedral grid. Contact, stress constraints, automatic toolpath planning and CAD output with editable new surfaces are [outside this scope](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/limitations.md).

In the [original 30 × 10 × 2 Top3d comparison](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/top3d.md), 12% of cells differed in density by more than 0.05, above the 2% limit. Since 0.6.0 the default requires three consecutive updates within tolerance at the final stage. [Both controls passed the same limits](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/stopping.md) with this rule. Review the [migration guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/migration.md), [independent finite element checks](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/independent-fem.md) and [mesh comparisons](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/research-results.md) before interpreting a result.

## Citation

If you use PyTopo3D, cite the [software archive](https://doi.org/10.5281/zenodo.20697949) and the [2025 preprint](https://arxiv.org/abs/2504.05604).

```bibtex
@article{kim2025pytopo3d,
      title={PyTopo3D: A Python Framework for 3D SIMP-based Topology Optimization},
      author={Jihoon Kim and Namwoo Kang},
      journal={arXiv preprint arXiv:2504.05604},
      year={2025}
}
```

PyTopo3D began as a Python port of [Top3d](https://github.com/kliu99/Top3d) by [Liu and Tovar](https://doi.org/10.1007/s00158-014-1107-x). See the [contribution guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/CONTRIBUTING.md), [changelog](https://github.com/jihoonkim888/PyTopo3D/blob/main/CHANGELOG.md), [MIT license](https://github.com/jihoonkim888/PyTopo3D/blob/main/LICENSE) and [third-party notices](https://github.com/jihoonkim888/PyTopo3D/blob/main/THIRD_PARTY_NOTICES.txt).
