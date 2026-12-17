# Interactive Python lessons

Each notebook installs PyTopo3D 0.5.0 and runs independently. Start a fresh
kernel for each lesson. The first five support CPU execution. The last
requires a compatible NVIDIA GPU and CUDA 12. The GPU lesson raises an
error if the requested backend is unavailable.

| Lesson | Source | Run in Colab |
|---|---|---|
| Your first 3D topology optimization | [Notebook](01_hello_topology.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/01_hello_topology.ipynb) |
| Understanding SIMP | [Notebook](02_understanding_simp.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/02_understanding_simp.ipynb) |
| Custom loads and supports | [Notebook](03_custom_loads.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/03_custom_loads.ipynb) |
| Reserve a clear passage | [Notebook](04_obstacles.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/04_obstacles.ipynb) |
| Optimize an STL cantilever | [Notebook](05_optimize_your_stl.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/05_optimize_your_stl.ipynb) |
| Compare CPU and CUDA | [Notebook](06_gpu_acceleration.ipynb) | [Open](https://colab.research.google.com/github/jihoonkim888/PyTopo3D/blob/main/notebooks/06_gpu_acceleration.ipynb) |

Use the files pane to download the STL and NumPy output before closing a
hosted runtime. For private geometry use a local notebook environment.
The STL lesson generates a test part when no filename is provided.
