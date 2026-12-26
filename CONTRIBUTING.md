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

The tests of the direct solver run on SciPy. To repeat the suite with
PyPardiso on x86-64, install `-e ".[pardiso]"` in a second environment. The
comparison with scikit-fem is skipped unless it is installed. Run
`python -m pip install --group validation` with pip 25.1 or later. For
CUDA changes follow the [GPU test instructions](tests/gpu/README.md). For
changes to drawings follow the [browser test instructions](tests/browser/README.md).
Document any skipped checks and verify the reported backend.

For the same-host 0.4.0 comparison, run these commands from a SciPy-only
checkout environment. The reference script checks the wheel digest before
importing it in a separate process. It does not install the previous release.

```sh
ref_dir=$(mktemp -d)
python -m pip download --only-binary=:all: --no-deps -d "$ref_dir" pytopo3d==0.4.0
PYTOPO3D_V040_WHEEL="$ref_dir/pytopo3d-0.4.0-py3-none-any.whl" OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/test_projection.py -k load_opt_out_against_v040
```

The [control study](docs/verification/output-quality.md#control-checks)
explains when different BLAS kernels affect an archived density trace.

## Licence of contributions

Contributions are released under the [MIT License](LICENSE). By opening a pull
request you confirm that you may license your work this way. If you adapt code
from elsewhere, name its source and licence and add them to
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## Pull requests

Keep each pull request focused. Add a test that fails before a fix, report
the commands and results, and update examples affected by API changes.
Use [the numerical protocol](docs/verification/plan.md) for solver work.
Keep reference data and thresholds unchanged when diagnosing a mismatch.
Include the mesh orientation and array layout for geometry changes.
