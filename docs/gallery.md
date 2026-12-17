# PyTopo3D example results

See the [nine designs in the README](#nine-designs-in-four-seconds) for the development checkout.

## PyTopo3D 0.4.0 results

Each row is a separate compliance minimization with one static load case.
The volume limit applies only to available cells. Counts run in x, y, z
order. Each run used a SIMP exponent of 3 and stopped at a maximum design
change of 0.01 or less. Different linear solvers can take different paths.
Compliance depends on the loading and geometry. Compare states within a run.

| Example | Grid | Volume limit | Solver | Updates | Final compliance |
|---|---|---|---|---|---|
| [Perforated STL](../examples/05_optimize_stl.py) | 17 × 5 × 9 | 40% | SciPy | 91 | 1075.78 |
| [Bracket](../examples/08_bracket.py) | 61 × 13 × 37 | 35% | CuPy | 336 | 2.5163 |
| [Vault](../examples/09_load_paths.py) | 32 × 32 × 16 | 14% | CuPy | 152 | 0.5827 |
| [Canopy](../examples/09_load_paths.py) | 32 × 32 × 20 | 13% | CuPy | 205 | 1.4619 |
| [Bridge](../examples/09_load_paths.py) | 56 × 12 × 20 | 16% | CuPy | 129 | 0.9698 |
| [Channel](../examples/10_channel.py) | 32 × 14 × 18 | 22% | CuPy | 431 | 3468.87 |

## Reproduce a case

Use the v0.4.0 checkout and package for this table. The development
checkout [reserves load cells](verification/migration.md) by default.
For the new nine-case study see [load preservation](verification/output-quality.md#automatic-load-preservation).
Choose one command below. The larger
runs can be expensive. Add `--gpu` to examples 08 to 10 for the CUDA path
used above. These scripts check that the solver actually used CuPy.
For the SciPy result use the [CPU test environment](../CONTRIBUTING.md)
without PyPardiso and set `PYTHONPATH=.` when running example 05.

```sh
python examples/05_optimize_stl.py --out beam-result.stl
python examples/08_bracket.py
python examples/09_load_paths.py vault
python examples/09_load_paths.py canopy
python examples/09_load_paths.py bridge
python examples/10_channel.py
```

Examples 08 to 10 create a new directory containing an STL, `summary.json`
and `states.npz`. Use `--out` to choose a fresh directory for another run.
The saved arrays include physical densities, update numbers and compliance.
The final state is always present. To inspect the channel run, use

```python
import numpy as np

with np.load("channel/states.npz") as run:
    final = run["density_history"][-1]
    inside = run["inside"]
    assert not final[~inside].any()
    print(final[inside].mean(), run["compliance_history"][-1])
```

## Read the geometry

- The perforated beam starts from [a small closed STL](../examples/beam.stl).
  The pitch is 1. Voxelization includes surface samples, so grid counts
  can exceed the spans of the input mesh divided by the pitch.
- The bracket places loads and supports inside a voxelized blank. Mounting
  holes can open up or disappear because the design has no solid mask.
- The vault sits on four corner supports. The canopy has a central support.
  Both receive vertical loads across the top. Each patch distributes its
  force to the corner nodes of its cells.
- The bridge produced **two separate arches** at density level 0.5. Check
  component counts as well as watertightness before using a mesh.
- The channel reserves a radius of 3.5 grid units along x by testing cell
  centers. Its excluded cells stay empty. Check actual clearance on the
  extracted surface separately.

For the roller-supported MBB benchmark see the [verification record](verification/top3d.md)
and [test implementation](../tests/test_release_cases.py). It applies
component-level constraints through the lower-level evaluator. The public
support mask fixes all three translations.

## Nine designs in four seconds

The [README animation](../assets/topology_gallery.gif) shows nine independent
optimizations from the development checkout. Read each row from left to right.

| Left | Center | Right |
|---|---|---|
| Vault | Rotor | Arch |
| Spire | Clearance | Portal |
| Canopy | Fork | Dome |

Arrows indicate the applied loads. The yellow cylinder in Clearance marks
the passage that must stay open. Each run reserves the loaded cells within
its volume budget. Spire and Portal also retain their support pads.
See the [inputs, reproduction commands and checks](verification/output-quality.md#automatic-load-preservation)
for these runs.

The loop opens with the boundary conditions for 0.6 seconds. Over the next
2.4 seconds, each view shows 18 saved states, sampling early updates more
often. The final second holds the actual STL used for each design's
connectivity and compliance checks. The cameras stay fixed. Blender smooths
the shading normals and leaves the mesh vertices in place. Playback time
does not represent solver runtime.

## Channel animation

The [original channel animation](../assets/channel_optimization.gif) shows
[example 10](../examples/10_channel.py), with a fixed face
at x = 0 and a downward load along the opposite lower edge. Five arrows
illustrate the load direction. The solver applies a force at each of the
15 edge nodes. The volume limit is 22% of the available cells.

To save the full history with the GPU backend, run
`python examples/10_channel.py --gpu` from a checkout. The recorded solve
converged at update 431. The animation samples 28 states including the
initial and final states. Frame timing is illustrative. Each compliance
value comes from the corresponding saved state.

For each state with density above 0.5, the renderer uses
`voxel_to_stl(rho, level=0.5, smooth_mesh=False)`. The early frames show
only the constraints while the density remains below the threshold.
The Blender render smooths the shading normals while preserving the
surface vertices. The camera and the constraint markers stay fixed.

The yellow cylinder marks a clear passage with radius 3 grid units.
The solver excludes cells whose **centers** lie within 3.5 grid units
of the axis at y = 7, z = 9. All excluded cells have zero density.
The extracted surface interpolates between centers. To check its clearance,
project each mesh triangle into the yz plane and take the minimum distance
from (7, 9) to the projected triangles. The closest surface in the 26
displayed meshes was about 3.19 grid units from the axis. The marker
fits inside that opening. Recheck clearance when changing the resolution,
density threshold or mesh processing.
