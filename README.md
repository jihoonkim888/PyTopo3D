# PyTopo3D

**3D topology optimization in Python** for research and teaching. Start with a
box or an STL file, specify loads, supports and excluded regions, then export
the optimized density as a NumPy array or a mesh. Run headless on CPU or
use CUDA with CuPy.

[Run in Colab](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) |
[Python API](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/python-api.md) |
[Examples](https://github.com/jihoonkim888/PyTopo3D/tree/main/examples) |
[Verification](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/results.md) |
[Paper](https://arxiv.org/abs/2504.05604)

![Nine 3D structures take shape under different loads and supports, including a vault, a rotor and a beam around a clear passage](https://raw.githubusercontent.com/jihoonkim888/PyTopo3D/main/assets/topology_gallery.gif)

[Reproduce all nine designs](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/output-quality.md#automatic-load-preservation) with the v0.5.0 checkout.
[How the animation was made](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/gallery.md#nine-designs-in-four-seconds)

[![PyPI](https://img.shields.io/pypi/v/pytopo3d)](https://pypi.org/project/pytopo3d/)
[![Python](https://img.shields.io/pypi/pyversions/pytopo3d)](https://pypi.org/project/pytopo3d/)
[![CI](https://github.com/jihoonkim888/PyTopo3D/actions/workflows/ci.yml/badge.svg)](https://github.com/jihoonkim888/PyTopo3D/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2504.05604-b31b1b.svg)](https://arxiv.org/abs/2504.05604)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20697949.svg)](https://doi.org/10.5281/zenodo.20697949)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/jihoonkim888/PyTopo3D/blob/main/LICENSE)

## First solve

PyTopo3D minimizes compliance under a volume constraint using SIMP, a
density filter and optimality criteria. This small cantilever uses 40% of
the design volume. The left face is fixed and the opposite lower edge is
loaded downward. This example uses [PyTopo3D 0.5.0](https://pypi.org/project/pytopo3d/0.5.0/).
Loaded cells now stay solid within the volume budget. Set `preserve_loads=False`
to use the [0.4.0 design space](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/migration.md).

```sh
python -m pip install pytopo3d==0.5.0
```

```python
from pytopo3d.core.optimizer import top3d
from pytopo3d.utils.export import voxel_to_stl

rho, info = top3d(
    nelx=12, nely=4, nelz=6, volfrac=0.4,
    penal=3.0, rmin=1.5, disp_thres=0.5, return_info=True,
)
print(info["solver"], info["stop_reason"], info["compliance"])
mesh = voxel_to_stl(rho, level=0.5, smooth_mesh=False)
print(rho.shape, mesh.is_watertight)
```

The array shape is **(4, 12, 6)**. Index cells as `rho[y, x, z]` and
use `[Fx, Fy, Fz]` for force components. The exporter handles the axis swap.
For a short execution check use `maxloop=3, tolx=0.0`. A `maxloop` stop
means the solver used all available updates. Check for `converged` before claiming convergence.

## Examples

| Task | Python | Interactive lesson |
|---|---|---|
| Solve a 3D cantilever | [CPU solve](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/01_cantilever.py) | [First optimization](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) |
| Change the material penalty | [Parameters](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/python-api.md) | [Understanding SIMP](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/02_understanding_simp.ipynb) |
| Change boundary conditions | [Loads](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/02_custom_loads.py) and [supports](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/03_custom_supports.py) | [Custom loads](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/03_custom_loads.ipynb) |
| Keep a duct empty | [Passive void](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/04_obstacles.py) | [Obstacles](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/04_obstacles.ipynb) |
| Optimize an STL and save a new mesh | [STL input](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/05_optimize_stl.py) and [export](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/07_export_stl.py) | [Your STL](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/05_optimize_your_stl.ipynb) |
| Check NVIDIA GPU execution | [CPU vs GPU](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/06_gpu.py) | [CUDA](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/06_gpu_acceleration.ipynb) |

For larger examples try the [three-bore bracket](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/08_bracket.py), the [vault, canopy and bridge](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/09_load_paths.py) or the [cylindrical channel](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/10_channel.py). See [sample results](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/gallery.md) for the setup and mesh checks. Fixing a node
does not guarantee that material remains around a bolt hole.

## Choosing a workflow

- **Python** works directly from the wheel. The [quickstart](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/quickstart.md)
  includes expected results. Use [the API guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/python-api.md) for
  shapes, custom conditions and solver diagnostics.
- **STL** defines the available region. Derive the grid from the voxelized
  mask. Check the supports and loads for your part. Output coordinates are
  in grid units. Thresholding and smoothing can change the geometry.
- **CUDA** is optional. Install `python -m pip install "pytopo3d[gpu]==0.5.0"`
  with a CUDA 12 compatible NVIDIA driver, pass `use_gpu=True` and look for
  `CuPy` in `info["solver"]`.
- **CLI** requires a checkout. Run `python main.py --help` from the root.
  The [usage guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/usage.md) covers obstacle JSON, pitch, animation,
  CUDA and result directories. See [troubleshooting](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/troubleshooting.md)
  if a solve fails.

## Support and verification

The [supported problem](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/capabilities.md) uses one static load vector,
linear elasticity and unit hexahedra. Multiple independent load cases,
stress constraints and direct STEP import are
[outside the current scope](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/limitations.md). A mesh requires independent
validation before any engineering use.

**Replication note.** In the 0.4.0 comparison with the official 30 × 10 × 2 Top3d example, 12% of
cells differed by more than 0.05 at convergence, above the 2% gate.
Compliance was 0.92% higher. The development checkout requires three consecutive
small updates. Both reference cases passed the original limits in the
[paired comparison](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/stopping.md).
See the [original measurements](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/top3d.md).
The [equations](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/scope.md), [test protocol](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/plan.md)
and [numerical review](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/results.md) describe what was checked.

Before comparing designs from earlier versions, read the [migration guide](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/migration.md)
and [changelog](https://github.com/jihoonkim888/PyTopo3D/blob/main/CHANGELOG.md). In particular, recheck GPU runs, masks,
saved histories and designs computed with unequal y and z counts before 0.3.1.

## Contributing

See [how to contribute](https://github.com/jihoonkim888/PyTopo3D/blob/main/CONTRIBUTING.md) for setup, tests and bug reports.
The [plain-text index](https://github.com/jihoonkim888/PyTopo3D/blob/main/llms.txt) links directly to examples and interfaces.

## Acknowledgements

This code is adapted from [Liu & Tovar's MATLAB code](https://www.top3d.app/) for 3D topology optimization.

> K. Liu and A. Tovar, "An efficient 3D topology optimization code written in Matlab", Struct Multidisc Optim, 50(6): 1175-1196, 2014, doi:10.1007/s00158-014-1107-x

## Citation

Cite [the software archive](https://doi.org/10.5281/zenodo.20697949) and the accompanying preprint [PyTopo3D: A Python Framework for 3D SIMP-based Topology Optimization](https://arxiv.org/abs/2504.05604)

> Kim, J. & Kang, N. (2025). PyTopo3D: A Python Framework for 3D SIMP-based Topology Optimization. arXiv preprint arXiv:2504.05604.

```bibtex
@article{kim2025pytopo3d,
      title={PyTopo3D: A Python Framework for 3D SIMP-based Topology Optimization},
      author={Jihoon Kim and Namwoo Kang},
      journal={arXiv preprint arXiv:2504.05604},
      year={2025}
}
```

This paper provides a detailed explanation of the implementation, theoretical foundations, and optimizations used in PyTopo3D. Proper citation helps support the continued development of open-source scientific software.

## Roadmap

Below is the roadmap for future releases of PyTopo3D:

### Version 0.2.0 (Performance & Coordinate Fix) — released
- ✅ **GPU Acceleration**: CUDA acceleration via CuPy for faster optimization on NVIDIA GPUs
- ✅ **STL coordinate-convention fix**: consistent `x`/`y` axis handling on STL import/export (see [CHANGELOG](https://github.com/jihoonkim888/PyTopo3D/blob/main/CHANGELOG.md))

### Version 0.3.0 (Force-direction Fix) — released
- ✅ **`force_field` x/y transpose fix**: `Fx` and `Fy` now act along the correct axes (a regression where `Fx` acted along the `y` axis); see [CHANGELOG](https://github.com/jihoonkim888/PyTopo3D/blob/main/CHANGELOG.md). Breaking only for `force_field` loads carrying distinct `Fx`/`Fy`; default `-z` loads and the golden master are unchanged.

### Version 0.4.0 (Numerical verification) — released

- ✅ Shared CPU/GPU evaluator and masked derivatives.
- ✅ Independent FEM checks, solver diagnostics, reproducible CLI records and corrected mesh coordinates.
- ✅ [Verification results and limitations](https://github.com/jihoonkim888/PyTopo3D/blob/main/docs/verification/top3d.md).

### Version 0.5.0 (Load preservation and output verification) — released

- ✅ Reserve loaded cells, user-defined pads and optional support regions within the material budget.
- ✅ Use optional density projection, continuation and boundary-preserving STL export.
- ✅ [Check load paths and reanalyze binary and STL outputs](https://github.com/jihoonkim888/PyTopo3D/blob/main/examples/11_output_quality.py).

The following milestones are proposals. No release dates are committed.

### Version 0.6.0 (Optimization and problem definition)

- Evaluate MMA and mass minimization under a compliance constraint.
- Investigate multiple load cases and more flexible boundary conditions.

### Version 0.7.0 (Interfaces)

- Consider a GUI, progress callbacks and visualization improvements.

### Version 1.0.0 (Stable Release)
- **Production-ready SIMP Implementation**: Stable, well-tested implementation of all core topology optimization features
- **Complete Documentation**: Full documentation with tutorials and examples
- **Verified Results**: Benchmark validation against established solutions

*Note: Manufacturability and advanced physics features such as thermal analysis, fluid-structure interaction, and multi-physics optimization are being considered for future releases beyond the current roadmap.*
