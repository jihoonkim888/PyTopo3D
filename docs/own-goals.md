# Use your own goal or limit

The built-in goals are stiffness and volume. For anything else write a function
of a design state that returns its value and its derivative in the density. It
can be a goal, a limit, or one of several limits next to the built-in ones. This
is new in 0.7.0, and the interface can still change before version 1.0.

## A limit on the tilt of a face

A bracket carries a mirror on its end. The end may move down, but it must not tilt.

```python
import numpy as np
import pytopo3d as topo

space = topo.Box(60, 10, 30, pitch=2.5)
end = space.faces("xmax")
problem = topo.Problem(space, volume_fraction=0.35, material=topo.materials["aluminum 6061-T6"])
problem.fix(space.faces("xmin"))
problem.force(end, total=(0, 0, -200))

height = np.arange(problem.fixed_dofs.shape[2]) * space.pitch
lever = np.zeros(problem.fixed_dofs.shape)             # [y, x, z, component]
lever[:, -1, :, 0] = height - height.mean()            # x displacement of the end, by its height
lever /= (lever[..., 0] * (height - height.mean())).sum()

def tilt(state):
    """Square of the mean slope of the end, in (mm per m)²."""
    slope = 1000 * (lever * state.displacement()).sum()
    return slope**2, state.derivative(2 * slope * 1000 * lever)

settings = topo.OptimizationSettings(rmin=1.8)
free = topo.optimize(problem, settings)
```

`state.displacement()` holds the displacement of every node. The function is linear
in it, so its derivative is `lever` times a number. `state.derivative` turns a
derivative in the displacements into one in the density. It solves the same
structure once more, with the derivative as the load.

```python
problem.limit(tilt, 0.01, name="tilt")                 # 0.1 mm per m, squared
held = topo.optimize(problem, settings)
for name, result in (("free", free), ("held", held)):
    print(name, round(result.info["compliance"], 2), result.info.get("limits", ""))
```

The held design is a little softer and its end stays upright.

## What a state offers

| Call | Meaning |
|---|---|
| `state.density` | Physical density `[y, x, z]`, between 0 and 1 |
| `state.cases` | Names of the load cases |
| `state.displacement(case)` | Displacement of the nodes `[y, x, z, component]` in domain units |
| `state.forces(case)` | Forces on the nodes that can move, with own weight |
| `state.compliance(case)` | Work of the load and its derivative |
| `state.deflection(case)` | Mean displacement along the load and its derivative |
| `state.largest_displacement(case)` | Power sum close to the largest displacement of any point, and its derivative |
| `state.derivative(slope, case)` | Derivative in the density of a function of the displacements, given its derivative in the displacements |

Leave out `case` if there is only one load. A function that depends on the
density directly adds that part itself: `value, state.derivative(slope) + direct`.

```python
def compact(state):
    """Material far from the wall counts more."""
    ny, nx, nz = state.density.shape
    weight = np.broadcast_to(np.linspace(0, 1, nx)[None, :, None], state.density.shape) / state.density.size
    return (weight * state.density).sum(), weight

light = topo.Problem(space, material=topo.materials["aluminum 6061-T6"])
light.fix(space.faces("xmin"))
light.force(end, total=(0, 0, -200))
light.minimize(compact)
light.limit_displacement(0.02)
result = topo.optimize(light, settings)
print(result.info["goal"], result.info["objective"])
```

## Check the derivative first

A wrong derivative gives a wrong design without an error. Compare it with small
changes of the density before a long run.

```python
from pytopo3d.core.general import Model, State

model = Model(problem, topo.OptimizationSettings(rmin=1))
rho = np.random.default_rng(0).uniform(0.4, 1, space.shape)
value, slope = tilt(State(model, rho, 3.0, {}))
for cell in ((1, 3, 2), (2, 10, 8)):
    up, down = rho.copy(), rho.copy()
    up[cell] += 1e-4
    down[cell] -= 1e-4
    change = tilt(State(model, up, 3.0, {}))[0] - tilt(State(model, down, 3.0, {}))[0]
    print(slope[cell], change / 2e-4)
```

## Good to know

- Keep values of order one. Limits are positive numbers and mean "at most". For
  "at least" limit the inverse.
- With a projection the function sees a slightly thinned copy of the design while
  the solver searches, for the reason given [here](verification/general.md#webs-that-hold-together-only-along-edges).
  Limits hold for the design itself, and `info` has the values of the design.
- The first steps change the layout a lot. Do not switch branches inside the
  function when a value passes some threshold.
- The optimizer can call a function more than once in an update to check
  the original design. Its return value should depend only on the state.
- A problem with your own functions cannot be saved to a file. Save it before
  you add them. Its fingerprint covers their code and what they use, as it was when
  you added them.
- Your function receives NumPy arrays. It and the [method of moving asymptotes](verification/general.md)
  run on the CPU even when [CUDA](matrix-free.md) solves the loads and adjoints.
