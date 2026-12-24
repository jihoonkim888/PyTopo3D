# Keep room for screws, tools and moving parts

The [README](../README.md) shows two single-load design studies. The
[example files](../examples/industrial/) contain the resolved grids, masks,
material, loads, restraints and optimization settings. They let you solve
the original numerical problems without a CAD kernel. To change the stock
or pitch, start with the [STEP workflow](cad.md) and resolve the conditions
on a new grid.

## Inspect the inputs on a CPU

Run these commands from the repository root after installing the checkout.
The default mode checks the problem fingerprint, sums the loads and
reconstructs the excluded cells from tool positions and motion limits.

```sh
python examples/industrial/replay.py mount
python examples/industrial/replay.py gripper
```

| Input | Actuator mount | Vacuum gripper |
| --- | ---: | ---: |
| Grid (x, y, z) | 232 × 160 × 156 | 288 × 157 × 78 |
| Pitch | 0.5 mm | 4 mm |
| Total load (x, y, z) in N | (−960, 0, 240) | (105, 168, −665) |
| Fixed nodes | 4,864 | 3,164 |
| Additional void cells inside stock | 1,909,652 | 214,440 |
| Prescribed solid cells | 241,152 | 112,080 |
| Material budget including prescribed solids | 89,562.7 mm³ | 19,274,486.4 mm³ |
| Filter radius | 5.2 mm | 27 mm |

Both problems use E = 70,000 N/mm² and Poisson ratio 0.33. The volume
fraction applies to the stock remaining after exclusions.

- **Mount.** Four annular seats are clamped. Forces on the bore transfer
  the pin load. The design reserves room for the eye to drop in, the rod
  to pivot through ±18° and sockets to approach four bolts and both ends
  of the pin.
- **Gripper.** The top flange is fixed. Each of seven pads carries
  (15, 24, −95) N at its bottom surface. Tool access comes from above the
  pads and below the six flange bolts. The original stock already has a
  central opening for the cable bundle.

To inspect a slice, load the JSON next to its fingerprinted NPZ file.
The arrays use `[y, x, z]` order. The following plots preserved material
and reserved voids near the front row of mount bolts.

```python
import matplotlib.pyplot as plt
import pytopo3d as topo

p = topo.Problem.load("examples/industrial/mount/problem.json")
j = int((-26 - p.domain.origin[1]) / p.domain.pitch)
plt.imshow((p.solid_mask[j].astype(int) - p.excluded[j]).T,
           origin="lower", interpolation="nearest", cmap="coolwarm")
plt.colorbar(ticks=[-1, 0, 1], label="−1 excluded, 0 other, 1 preserved")
plt.show()
```

## Run the full optimization on one GPU

These cases have millions of elements and can take thousands of updates.
Install the GPU extra on a compatible CUDA machine and use a new output
directory for each run.

```sh
python -m pip install ".[gpu]"
python examples/industrial/replay.py mount --solve mount-run
python examples/industrial/replay.py gripper --solve gripper-run
```

Both settings files request the [matrix-free solver](matrix-free.md) on the full grid,
SIMP power 3, projection continuation to β = 16 and three consecutive
final-stage updates with maximum change at most 0.01. The limit is
1,000,000 updates. Each run writes `density.npy`, an unsmoothed
`design.stl` at density 0.5 and `report.json`. Read the stop reason,
verification flags and probe results separately. The command exits with
status 1 if any probe fails or the full verification fails.

## Check the exported surface

Run only the geometric checks on an existing raw export in the same world
coordinates and units. This mode skips optimization and structural reanalysis.

```sh
python examples/industrial/replay.py mount --probe mount-run/design.stl
python examples/industrial/replay.py gripper --probe gripper-run/design.stl
```

The [probe code](../examples/industrial/probes.py) clips the exported
triangles to each cylindrical tool's axial interval and measures their
minimum radius. It allows contact at seating planes by trimming 0.001 mm
from the ends of the interval. Radial clearance must exceed 0.001 mm.
An empty interval has no measured radius. For the mount, the eye test
covers vertical insertion and the rod test bounds the sweep with two
support planes. Each bearing band is sampled at 17 radii and 720 angles.
Every sample must lie on a planar facet within 0.001 mm of the seat plane.
These checks cover the named probes and sampled seats only. They do not
establish assembly sequence, manufacturing tolerances or structural safety.

### Recorded results

The [reference measurements](../examples/industrial/study-checks.json)
come from the development GPU solver used for the README animations.
The gripper continued from a saved state at update 8,156. Replay starts
from the initial design. GPU arithmetic can affect the optimization path,
so compare the checks as well as the update counts. The recorded STL
hashes identify the original exports. The meshes and checkpoints are
not bundled.

| Reference run | Mount | Gripper |
| --- | ---: | ---: |
| Updates to convergence | 14,597 | 8,295 |
| Clearance paths passing | 13 / 13 | 35 / 35 |
| Seating bands passing | 12 / 12 | 26 / 26 |
| Cells changed on reimport | 2 | 0 |

The original density fields respected every prescribed void and solid.
At cutoffs of 0.4, 0.5 and 0.6, each field gave a single connected
component. Re-exporting the archived fields with mesh repair
enabled and smoothing disabled reproduced every original STL triangle
after float32 conversion.

Both exports retained a load path. **The mount failed strict STL
verification.** Two cell centres at (19.75, ±31.25, 37.25) mm lay on
the surface and changed classification upon reimport. The reference
flags are `stl.ambiguous_centres` and `stl.changed_cells`. The gripper
record has no flags. Display smoothing in the animations has no role
in these measurements.

### Full solves with the 0.6.0 GPU backend

Both inputs ran from their initial designs on an RTX PRO 6000 Blackwell
Max-Q with CuPy 14.1.1. The original settings and masks were unchanged.
The mount stopped at 14,597 updates and the gripper at 8,295. Both met
the three-update rule. Every clearance path and seating band in the
table above passed again.

At a density cutoff of 0.5, both optimized grids matched their archived
classifications cell for cell. The STL files differed in bytes. Sampling
the new mount STL changed the same two cell centres listed above. The
mount kept one connected component and passed reanalysis, but its
`--solve` command returned 1 for the two STL flags. The gripper passed
all checks and returned 0. A separate replay of the saved densities,
binary grids and STLs on another GPU reproduced both sets of flags.
