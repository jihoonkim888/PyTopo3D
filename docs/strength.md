# Check stress and the safety factor

A stiff design can still break. This page shows how to read the largest stress
of a finished design, how far to trust it, and what it leaves out. It needs a
version newer than 0.6.1.

## Read the stress of a design

```python
import pytopo3d as topo

space = topo.Box(80, 20, 40, pitch=2.5)                    # mm
problem = topo.Problem(space, volume_fraction=0.3, material=topo.materials["aluminum 6061-T6"])
problem.fix(space.faces("xmin"))
problem.force(space.faces("xmax"), total=(0, 0, -800))     # newtons
settings = topo.OptimizationSettings(rmin=1.8, projection=True, continuation_interval=30)
result = topo.optimize(problem, settings)
print(result.summary())
```

The summary bends the design as solid cells and adds two rows, the largest von
Mises stress in MPa and the safety factor. A note says where that stress is. The
factor is the strength of the material divided by that stress, so at a factor of
2 the largest stress is half the strength. `summary` also reads a saved STL,
which is closer to the part you make. With several load cases every case has its
own rows.

`topo.stress(problem, design)` returns the stress at every node `[y, x, z]`, for
example to find where it is high:

```python
stress = result.stress()
y, x, z = (stress > 0.8 * stress.max()).nonzero()
print("above 80% of the largest between x =", x.min() * space.pitch, "and", x.max() * space.pitch, "mm")
```

## Give the material its strength

```python
steel = topo.Material(210000, 0.3, density=7.85, strength=355)   # MPa and g/cm³
print(topo.materials["PLA"])
```

`topo.materials` holds typical values for a first estimate.

| Name | Young's modulus (MPa) | Poisson's ratio | Density (g/cm³) | Strength (MPa) | Source |
|---|---:|---:|---:|---:|---|
| `PLA` | 2,346.5 | 0.35 | 1.24 | 49.5 | [UltiMaker](https://www.farnell.com/datasheets/2310522.pdf) |
| `ABS` | 1,681.5 | 0.35 | 1.10 | 39.0 | [UltiMaker](https://www.utwente.nl/en/rpl/Data%20sheets/Ultimaker%203/ABS.pdf) |
| `aluminum 6061-T6` | 68,900 | 0.33 | 2.70 | 276 | [ASM](https://www.aerospacemetals.com/wp-content/uploads/2023/06/Aluminum-6061-T6-6061-T651.pdf) |
| `titanium Ti-6Al-4V` | 113,800 | 0.342 | 4.43 | 880 | [ASM](https://www.aerospacemetals.com/wp-content/uploads/2023/07/Titanium-Ti-6Al-4V-Grade-5-Annealed.pdf) |
| `steel S235` | 210,000 | 0.3 | 7.85 | 235 | EN 1993-1-1 |

The strength is the yield stress. It depends on the temper of a metal, so 6061
without T6 holds much less. The plastics come from printed bars that were
pulled along their layers. A print holds less across them, and Poisson's ratio
is an assumption. Take the data sheet of your own material before you build.

## Compare a few volumes

The optimizer cannot limit stress. Solve for a few volumes instead and compare
the largest stress of the designs under your load.

```python
for share in (0.4, 0.3, 0.2):
    problem.volume_fraction = share
    design = topo.optimize(problem, settings).summary()["design"]
    print(f"{share:.0%}: {design['weight_g']:.0f} g, {design['largest_stress']:.0f} MPa")
```

Every run starts from an even layout. The stress does not have to rise steadily
as the volume falls, because each volume can bring another layout.

## How far to trust the number

A node takes the mean stress of the solid cells that meet there. We compared it
with two textbook cases.

| Plate with a round hole, cells per radius | 3 | 4 | 5 | 6 | 8 | 10 | 16 | 26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Error of the largest stress | −18% | −9% | −5% | +1% | +5% | +12% | +19% | +28% |

| Bent beam, cells over its height | 4 | 8 | 16 |
|---|---:|---:|---:|
| Error of the stress at the surface | −3% | −0.7% | −0.2% |

A thin branch or a small hole reads low, so give the parts that matter at least
six cells. On a fine grid the steps of the cells read high next to a round
surface, and refining does not remove that. A slanted branch reads a third to
three quarters too high for the same reason. The [verification page](verification/strength.md)
has the details.

A sharp inner corner of the part, such as an arm that meets a plate, has no
finite stress in this model. The value there says more about the grid than about
the part. In the [bracket guide](lighten-a-part.md) it grows from 2.9 MPa on a
4 mm grid to 5.3 MPa on a 1 mm grid. The note below the table says where the
largest stress is. If that is such a corner, read the rest of the part with
`topo.stress`.

The summary leaves out what lies within two cells of a support or a load. There
the stress of an ideal sharp edge grows without end on finer grids and says
nothing about the real part. Judge those places separately.

A safety factor from here is a first estimate. It knows nothing of fatigue,
buckling, impact, creep, heat, screw threads or the layers of a print. No design
has been loaded in a machine yet to check it. Test a part that people rely on.
