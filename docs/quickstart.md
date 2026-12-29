# 3D topology optimization in Python

Use a small CPU problem first. PyTopo3D minimizes compliance under an upper
volume bound. It returns a density field. Set the supports and loads to
match your problem before treating the result as a design.

See the [problem-based API](research.md) to save loads and compare designs.

## Install

Use Python 3.10 to 3.14 for the tested CPU path. Install the package from
PyPI. Confirm the version in your active interpreter.

```sh
python -m pip install pytopo3d==0.9.0
python -c "from importlib.metadata import version; print(version('pytopo3d'))"
```

Optimization now [chooses CPU or CUDA automatically](matrix-free.md).
This small example stays on the CPU.

The wheel provides the Python package. Clone the repository for
`main.py`, example files and tests. Install a checkout with
`python -m pip install .` from its root. Running Python from
the repository root can select the source tree over an installed wheel.

## Solve without a GUI

```python
import numpy as np
import pytopo3d as topo

rho, info = topo.top3d(
    nelx=12, nely=4, nelz=6,
    volfrac=0.40, penal=3.0, rmin=1.5, disp_thres=0.5,
    return_info=True,
)
print(info)
assert rho.shape == (4, 12, 6)
assert np.isfinite(rho).all() and info["compliance"] > 0
assert rho.mean() <= 0.405
```

The clamp is at x = 0. Unit forces point down at every node on the
opposite lower edge. The four cells along that edge stay solid and count
toward the volume limit. Use `preserve_loads=False` for the previous design
space. A reference run took 66 updates and
returned a compliance near 990.42. Solver versions and tolerances can
change the path. Inspect `stop_reason` before comparing runs.

## Draw the design

Continue in the same Python session. `Problem.from_cells` describes the
default supports and loads of `top3d`.

```python
beam = topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=0.40)
topo.draw(beam, rho, info=info).save("design.png")
```

Leave out `save` in a notebook and turn the drawing with the pointer.
See [how to read it](drawing.md).

## Inspect the geometry

Continue in the same Python session. The mesh uses x, y, z coordinates.
The array uses y, x, z. The exporter performs the conversion.

```python
mesh = topo.voxel_to_stl(rho, level=0.5, smooth_mesh=False)
print(mesh.bounds, mesh.is_watertight)
```

To save the array and a new STL, see [the export example](../examples/07_export_stl.py).
To turn a design in a notebook, open [the first lesson](../notebooks/01_hello_topology.ipynb).
Extracting a surface changes the representation. Check the mesh separately.

## Run from a checkout

```sh
python main.py --nelx 12 --nely 4 --nelz 6 --volfrac 0.4 --penal 3 --rmin 1.5 --export-stl --no-smooth-stl
```

Read the output directory printed by the CLI. Each run has its own
configuration and metrics. The command uses default supports and loads.
For application-specific conditions use the [Python API](python-api.md).
