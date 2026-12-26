# Interactive Python lessons

Run each lesson in a fresh kernel. The installation cells pin the 0.7.0
release on PyPI. To use the local source tree, run
`python -m pip install . --group notebooks` from the repository root in the
kernel environment and skip each notebook's installation cell. This needs
pip 25.1 or later.

All lessons except 06 run on CPU. Lesson 06 compares the CPU result with
both CUDA backends and fails if GPU execution is unavailable. It needs a
CUDA 12 compatible NVIDIA GPU and
`python -m pip install ".[gpu]" --group notebooks` for local use.

| Lesson | Source | Run in Colab |
|---|---|---|
| Your first 3D topology optimization | [Notebook](01_hello_topology.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) |
| Understanding SIMP | [Notebook](02_understanding_simp.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/02_understanding_simp.ipynb) |
| Custom loads and supports | [Notebook](03_custom_loads.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/03_custom_loads.ipynb) |
| Reserve a clear passage | [Notebook](04_obstacles.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/04_obstacles.ipynb) |
| Optimize an STL cantilever | [Notebook](05_optimize_your_stl.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/05_optimize_your_stl.ipynb) |
| Compare CPU and CUDA | [Notebook](06_gpu_acceleration.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/06_gpu_acceleration.ipynb) |
| Check a delivered design | [Notebook](07_check_design.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/07_check_design.ipynb) |

Use the files pane to download the STL and NumPy output before closing a
hosted runtime. For private geometry use a local notebook environment.
The STL lesson generates a test part when no filename is provided.
