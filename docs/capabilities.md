# Choosing a problem

PyTopo3D finds stiff designs under a limit on the volume, or light designs
under limits on the displacement, for one or several static loads. Read the
[equations](verification/scope.md) and [limitations](limitations.md) before
designing a comparison.

Step-by-step guides: [make a STEP or STL part lighter](lighten-a-part.md),
[design a flat bracket](flat-bracket.md),
[design for several loads or as light as possible](loads-and-limits.md),
[design a part that prints without supports](printing.md),
[check stress](strength.md), [use your own goal](own-goals.md) and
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
| Save a part with its drawn holes and faces, its weight and its deflection | Trim the design with the STEP or STL part, compare it with the original | [Save a part](python-api.md#save-a-part) |
| Give loads that act at different times their own cases | Smallest deflection in the worst case, or a weighted sum | [Drone arm](../examples/17_load_cases.py) |
| Find the lightest part in which no point moves further than a limit | Leave out the volume fraction and add limits | [Loads and limits](loads-and-limits.md#as-light-as-possible) |
| Count the weight of the design itself, or turn a surface | `gravity` and `torque` | [Loads and limits](loads-and-limits.md#own-weight-and-turning-loads) |
| Print without supports, leave out thin branches | Layer filter, thinned design, mirror and extrude | [Bracket](../examples/18_printable_part.py) |
| Estimate the stress and the safety factor | Von Mises stress at the nodes of the solid cells | [Strength](strength.md) |
| Use another goal or limit | A function that returns a value and its gradient | [Tilt of a face](../examples/19_own_limit.py) |
| Save a design as STEP | One cut of the drawn part, flat faces elsewhere | [Save a part](python-api.md#save-a-part) |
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
