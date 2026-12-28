# AGENTS.md

Guidance for AI coding agents (and human contributors) working in this repository. This is the single source of truth; `CLAUDE.md` just imports it.

Before changing the numerics, read the [problem definition](docs/verification/scope.md)
and the [verification gates](docs/verification/plan.md). The [review record](docs/verification/results.md)
lists the measurements and their limits. The [migration guide](docs/verification/migration.md)
covers changes that affect existing designs.

Use `import pytopo3d as topo` for examples. For the problem API, read [research workflows](docs/research.md) and [STEP conditions](docs/cad.md).
For a user problem, start with [capabilities](docs/capabilities.md),
[limits](docs/limitations.md) and the [Python API](docs/python-api.md).
The [plain-text index](llms.txt) links to runnable examples. Check the
installed version and solver before recording results. The tested CLI
requires a checkout. The pip package supports headless Python use.

## What this is

PyTopo3D is a 3D structural **topology optimization** framework implementing the **SIMP** (Solid Isotropic Material with Penalization) method in pure Python. It is a port and extension of the MATLAB `top3d` reference, adding obstacle regions, STL import/export, and optional CUDA (CuPy) GPU acceleration.

It is a **public** open-source package (published to PyPI, backed by an arXiv paper). Treat everything committed here as world-readable.

## Repository layout

Flat layout — the package and its packaging files both live at the repo root:

- `pytopo3d/` — the importable package
  - `core/` — `top3d` (`optimizer.py`) minimizes one compliance under one volume with optimality criteria. `general.py` solves every other `Problem` (load cases, limits, own weight, rules for the shape, own goals) with `mma.py`. `shaping.py` and `printing.py` map design variables to densities and back, `stress.py` reads a finished design
  - `cli/` — argument parsing (`parser.py`)
  - `preprocessing/` — geometry / design-space loading
  - `runners/` — experiment setup / orchestration (`experiment.py`, the path `main.py` actually uses)
  - `finish.py` — `topo.export_part` and `topo.summary`. The surface is contoured once from the density and trimmed once with the drawn part. Nothing moves it before or afterwards, and only the density decides, not the list of kept cells.
  - `drawing/` — `topo.draw`: conditions as marks (`conditions.py`), outlines and surfaces (`outline.py`, `surface.py`), files (`picture.py`), the notebook and HTML (`page.py`, `view.js`). `picture.py` and `view.js` draw the same picture, so a change of a width or a rule belongs in both.
  - `utils/` — assembly, solver, filter, stiffness, OC update, obstacles, export, boundary, metrics, `release_notice`, results manager, logger
  - `visualization/` — replaced by `drawing/`, to be removed in the release after 0.7.0
- `main.py` — the **only working, maintained entry point** (`python main.py ...`)
- `tests/` — pytest suite (CPU); `tests/gpu/` holds the manual GPU parity tests and `tests/browser/` the manual tests of the notebook viewer
- `examples/`, `scripts/`, `assets/` — sample configs, run scripts, images
- `pyproject.toml` — **all** package metadata (PEP 621); `setup.py` is a shim only; `MANIFEST.in`, `environment.yml` for conda

> **Entry points.** `main.py` is the only working, maintained driver (`python main.py ...`). Mirror it for any new entry point, batch runner, or scripting helper — build against its current call shape. (Two earlier alternate drivers, `runners/pipeline.py` and `cli/command.py`, were removed as dead code: they had drifted to stale call signatures and nothing imported them.)

## Running

```bash
# CLI
python main.py --nelx 32 --nely 16 --nelz 16 --volfrac 0.3 --penal 3.0 --rmin 3.0

# Python API
python -c "import pytopo3d as topo"
```

Key parameters: `nelx/nely/nelz` (element counts), `volfrac` (volume fraction), `penal` (SIMP penalization), `rmin` (filter radius). See [the usage guide](docs/usage.md) for CLI options.

> **STL design spaces override the grid.** If you load the design space from an STL (`--design-space-stl`), the resolution comes from the STL's voxelization (mesh size / pitch) and your `--nelx/--nely/--nelz` are **ignored** (a warning is logged). The adopted shape follows the internal `(nely, nelx, nelz)` order — see **Axis / array layout** below.

For large grids, read [choosing a solver](docs/matrix-free.md) and the
[industrial inputs](docs/industrial.md). Keep the single-solve GPU option
separate from running different problems on independent devices.

## Tests

```bash
pytest          # from the repo root
```

`pytest.ini` sets `pythonpath = .`, so the suite runs **against the source tree** — no install step. What each test guards:

- `test_examples.py` checks CPU examples, input masks and notebook sources
- `test_guides.py` runs the code of the step-by-step guides in `docs/` as printed
- `test_imports.py` — package imports cleanly
- `test_cpu_smoke.py` — a small CPU `top3d` run (regression for issue #7)
- `test_regression.py` — tolerant golden-master comparison against `tests/data/golden_small_case.npz` (structural: fails if >2% of voxels move materially, not strict elementwise)
- `test_matrix_free_cpu.py` — the matrix-free CPU solver against assembled matrices and hand-computed cases
- `test_general.py`, `test_mma.py`, `test_shaping.py`, `test_several_loads.py` — wider problems: gradients by central differences, textbook cases, rules that a design has to keep
- `test_strength.py`, `test_printability.py`, `test_step_export.py` — what is read from or saved of a finished design
- `test_packaging.py` — package discovery finds `pytopo3d` (regression for issue #6)
- `test_stl_orientation.py` — STL axis-convention round-trip
- `test_finish.py` — parts from `export_part` against the drawn shape, and `summary` against a bar with a known answer. `test_stl_fill.py` covers STL design spaces.
- `test_drawing_conditions.py`, `test_drawing.py` — marks that `topo.draw` reads from a problem, and its shapes and files. No test compares pixels with a stored picture.
- `tests/browser/` — the viewer in Chromium and JupyterLab. **Not part of CI** — run it after a change to `drawing/` (see `tests/browser/README.md`).
- `tests/gpu/` — CPU/GPU parity. **Not part of CI** — it needs a CUDA GPU and is run manually (see `tests/gpu/README.md`).

CI is `.github/workflows/ci.yml`: CPU only. The suite runs on Python 3.10 and 3.14, the oldest and the newest supported version, plus a real `pip install .` + solve to guard the packaging, also on Windows and ARM Linux. It runs on pull requests, on `main` and every Monday with the newest dependencies, and skips changes to text and pictures alone, except the documents that the package installs.

Apple silicon has its own workflow, `apple-silicon.yml`, because GitHub often has no free Mac. It runs the test suite, with the tests for STEP files, every Sunday and before every upload to PyPI, which waits until it passed. The test for build123d is missing there, because its CAD kernel and the one of CadQuery crash in one process on a Mac. A run that was cancelled without any steps got no machine and says nothing about the code.

## Conventions and invariants you must respect

### 1. Axis / array layout — the most common source of bugs
- The **public surface** is `(x, y, z)`, z-up: `nelx/nely/nelz`, JSON obstacle `center`/`size`, and `force_field` components `[Fx, Fy, Fz]` are all in `(x, y, z)` order.
- **But internal density/mask arrays are stored `(nely, nelx, nelz)` — y first**, inherited from the MATLAB `top3d` reference. Index a hand-built mask as `mask[y, x, z]`.
- STL import/export transpose the first two axes for you (fixed in 0.2.0).
- Before touching anything geometry-related, read the [usage guide](docs/usage.md) section **"Coordinate System and Axis Conventions."**

### 2. GPU guard idiom
Optimization defaults to `acceleration="auto"`. Resolve the device once per run in `pytopo3d/acceleration.py`. Explicit `use_gpu=False` and `use_gpu=True` retain the legacy CPU and CUDA paths. Evaluation still defaults to CPU. Keep a CPU install independent of CuPy and PyTorch. Preserve the selected solver in the execution record. Every reference to `cp`/`cusp` must be guarded so short-circuit evaluation never touches them on a CPU-only machine. The idiom is:

```python
if HAS_CUPY and (... cp / cusp references ...):
```

Breaking it (a stray `or`, a missing guard in a CPU branch) crashes CPU-only runs with `NameError` — this was issue #7. Keep the idiom in any new GPU code.

### 3. Determinism / golden master
`top3d` is deterministic (uniform initialization, no RNG), which is what makes `test_regression.py` possible. The default CPU **solver** is the matrix-free one for every grid. With `matrix_free=False` the solve goes to `utils/solver.py`, which uses `pypardiso.spsolve` whenever `pypardiso` is importable (the `[pardiso]` extra) and scipy `spsolve` otherwise. A test that compares closely with an archived solve must pass `matrix_free=False`. The golden test allows 2% of the cells to move and runs with both solvers. CI deliberately installs deps **without** `pypardiso`, so the golden test with `matrix_free=False` runs on scipy `spsolve` like the saved reference — do **not** add `pypardiso` to the CI test job, or the solver changes and the golden-master output drifts.

Several loads on one design run in Python threads, one solve each (`H8System.respond`). Work arrays that a solve writes to belong to its thread. The matrix-free CPU code avoids threaded BLAS in its loops (`BATCH`, `einsum`). Keep it that way: a pool of threads woken for thousands of small products made it ten times slower on a busy machine.

### 4. Packaging
All metadata lives in `pyproject.toml`; `setup.py` is a no-metadata shim (do not duplicate fields into it — setuptools errors on duplicates). Package discovery is explicit (`[tool.setuptools.packages.find] include = ["pytopo3d*"]`) because of the flat layout; without it the build ships an **empty** package (issue #6).

## Public-repo hygiene

Everything committed here is public. Keep machine- and environment-specific details out of committed files: no personal usernames, no absolute home paths, no internal cluster/host names, no SSH key names, no hardware inventories. The `tests/gpu/` scaffolding and any CI config must stay **generic** — use env-var placeholders like `$REPO` and `$HOME/.cache/...`. GPU *type* names alone (e.g. `gpu:a100:1`) are fine.

Do not commit working notes or agent memory files. Measurements belong in `docs/verification/` and user-visible changes in `CHANGELOG.md`.

## Releases

Release cadence, versioning (SemVer), the per-release checklist, and the publish steps live in **`RELEASING.md`** — follow it when cutting a release. The one rule worth repeating here: **publishing is irreversible** (a PyPI version can never be re-uploaded or fully deleted), so the version bump + GitHub Release is a confirm-once step.

## Citation

PyTopo3D is research software. If you use it — or build a downstream project on it — please cite the paper: Kim & Kang, *PyTopo3D: A Python Framework for 3D SIMP-based Topology Optimization*, arXiv:2504.05604 (2025). See `CITATION.cff` (GitHub's "Cite this repository") or the README *Citation* section for BibTeX.
