# Contributing to PyTopo3D

Try the [small cantilever](docs/quickstart.md) first. New examples, independent
numerical tests, minimal bug reports and documentation corrections are welcome.

## Report a problem

Open an [issue](https://github.com/jihoonkim888/PyTopo3D/issues) with the
package and Python versions, operating system, solver reported by
`return_info=True`, grid, volume fraction, filter radius, SIMP exponent,
tolerance and update budget. Include the exact command or a self-contained
script with a small synthetic geometry. Describe expected and measured
behaviour. Remove private geometry, credentials and machine paths.

## Develop and test

From a clean checkout on Python 3.10 to 3.12, create a virtual environment,
then run these commands.

```sh
python -m pip install -e . pytest setuptools
python -m pytest -q
python examples/01_cantilever.py
```

An editable install normally uses PyPardiso. To reproduce the SciPy run
in a fresh environment, follow the dependency step of [CPU CI](.github/workflows/ci.yml)
and run the suite from the checkout before installing the package. For
CUDA changes follow the [GPU test instructions](tests/gpu/README.md).
Document any skipped checks and verify the reported backend.

Keep each pull request focused. Add a test that fails before a fix, report
the commands and results, and update examples affected by API changes.
Use [the numerical protocol](docs/verification/plan.md) for solver work.
Keep reference data and thresholds unchanged when diagnosing a mismatch.
Include the mesh orientation and array layout for geometry changes.
