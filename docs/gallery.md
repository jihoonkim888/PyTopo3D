# Example results with PyTopo3D 0.4.0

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

From a checkout with the package installed, choose one command. The larger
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
