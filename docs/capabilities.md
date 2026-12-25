# Choosing a problem

PyTopo3D solves **minimum compliance subject to a volume constraint**.
A single load vector may include many simultaneous forces. All share
one displacement solve per state. Read the [equations](verification/scope.md)
and [limitations](limitations.md) before designing a comparison.

Step-by-step guides: [make a STEP or STL part lighter](lighten-a-part.md),
[design a flat bracket](flat-bracket.md) and
[create training data](training-data.md).

| Goal | Supported approach | Working example |
|---|---|---|
| Optimize a 3D cantilever | SIMP, density filter and optimality criteria | [Small CPU solve](../examples/01_cantilever.py) |
| Apply specified forces | One force vector per cell, assembled at its corners | [Tip patch](../examples/02_custom_loads.py) |
| Define fixed mounts | Clamp all translations of corner nodes | [Two fixed strips](../examples/03_custom_supports.py) |
| Keep a channel empty | Passive void mask on a rectangular grid | [Duct](../examples/04_obstacles.py) |
| Start from STL | Voxelize the design region and exclude its complement | [Perforated beam](../examples/05_optimize_stl.py) |
| Use an NVIDIA GPU | CUDA with CuPy, checked against CPU | [Three updates](../examples/06_gpu.py) |
| Extract geometry | Marching cubes in grid coordinates | [STL export](../examples/07_export_stl.py) |
| Save a part with its drawn holes and faces, its weight and its sag | Trim the design with the STEP or STL part, compare it with the original | [Save a part](python-api.md#save-a-part) |
| Check conditions before a solve and show a design | Loads, supports, passages and the design in one picture | [Drawing](drawing.md) |
| Combine a custom STL, forces and supports | Voxelize first, then locate fixed and loaded cells | [Bracket study](../examples/08_bracket.py) |
| Explore several load paths | Distribute one vertical load over several patches | [Vault, canopy and bridge](../examples/09_load_paths.py) |
| Reserve a cylindrical clearance | Exclude cells along the length of the beam | [Channel](../examples/10_channel.py) |
| Preserve mounting pads and check exports | Automatic load pads, optional support pads and projection, binary and STL reanalysis | [Output quality](../examples/11_output_quality.py) |
| Save and replay a problem, assess an external design | Nodal forces, pressure, axis restraints, prescribed and excluded regions | [Research API](research.md) |
| Go on from an earlier design | Start near a density array on the same grid | [Initial guess](../examples/16_initial_guess.py) |
| Run benchmark studies | Resolved inputs, histories, density and assessment | [Dataset](../examples/13_benchmarks.py) |
| Apply conditions on STEP or in-memory CAD | Planar and cylindrical faces on one solid | [Bracket](cad.md) |
| Reserve space for tools and moving parts | Excluded cells and explicit post-export probes | [Mount and gripper](industrial.md) |
| Solve large grids or run a batch | Matrix-free on the CPU, or one matrix-free solve per CUDA device | [Solver options](matrix-free.md) |

See [sample results and geometry checks](gallery.md) for worked examples.
