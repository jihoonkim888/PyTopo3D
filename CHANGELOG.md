# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Auto and `acceleration="cuda"` now use fused CG, the K-cycle and graphs on
  the RTX 3060, as they do on the RTX 4090 and RTX PRO 6000. The device
  name also matches the RTX 3060 Ti and laptop variants, which are not
  measured. See the [measurements](docs/verification/acceleration.md#geforce-rtx-3060).

## [0.9.0] - 2026-12-29

### Migration

- Check `report.failed_limits` after `evaluate`. The supplied density,
  sampled STL or enclosed volume can fail a limit even if the thresholded
  cells pass. Version 0.9.0 warns once when it finds such a new failure.
  The 0.8.0 automatic device notice has expired.
- Keep the package version with saved execution settings. Earlier versions
  cannot replay a switch recorded as `standard_after`. See the
  [migration guide](docs/verification/migration.md).

### Added

- `topo.preflight(problem)` checks whether the build direction, available
  material, required cells and mounting patches allow one supported body.
  Use `problem.fix(surface, preserve=True)` to keep a mounting layer.
- `topo.solid_design` proposes a separate binary candidate, accounts for
  bridges and supporting material, and checks every load and limit again.
  `topo.export_stl(..., cell_faces=True)` saves the exposed faces of binary
  cells when they form a closed surface.
- `topo.mesh_study` compares one saved STL on several grids. The optional
  independent check assembles the coarsest problem with scikit-fem.

### Changed

- `topo.draw` shows a torque as the outline of its cells and one curved arrow, also
  on a part of a face, in a hole and around a shaft. An arrow that stands on a face
  like an arch tilts it. A force on the same flat face has one arrow at the middle. See
  [the marks](docs/drawing.md#read-the-marks).
- Loads that touch on flat faces have one line between them in `topo.draw`, and each
  shows its own direction alone. Before, there were two lines a cell or two apart, and
  arrows near them leaned. Pictures of forces and pressures that do not touch stay the
  same.
- Problem files keep the surface and the axis of every torque for the picture.
  Versions 0.7.0 and 0.8.0 can read them. Files that these versions saved know no
  torques. Their forces are spread arrows, as below.
- On small MMA grids, CUDA graph execution checks for convergence on the
  device each step and polls from the host in groups. Automatic selection
  can stop repeated failed trials later in the run. Save
  `result.execution.to_settings()` to replay the switch.
- Checked fused CG can reuse a coarse preconditioner across similar
  material fields in built-in multi-load problems. It refreshes the fine
  operator on every design. See the [solver checks](docs/verification/solver-checks.md).

### Fixed

- Thick lines crossed like a pinwheel in a face under a torque. Next to another load
  on the same face both were hard to make out, and beside a much larger force the
  torque did not show at all.
- Forces in an array that turn from node to node on a flat face, such as a torque
  written by hand, had the same lines. They are now evenly spread arrows.
- Loads that nobody gave, on the border between two others and along the edges of a
  part with a load on several faces. A round patch in a loaded face had a dozen of
  them. A strong force along such a border did not show.
- Thick lines across whole faces if six or more loads touch, such as pressure on all
  sides of a box. A face with room for them now keeps four arrows and its outline.
- Retry stalled matrix-free CPU corrections with the full force imbalance
  computed from element strains. The residual and sensitivity tests still apply.
- Check explicit limits on an external density, the binary field, sampled
  STL and enclosed mesh volume separately. `report.failed_limits` lists
  violations even when the change is too small to raise a screening flag.
- A gravity-only design must resist rigid motion. Verification now checks
  geometry and reanalysis for every load case.
- Check dependent CUDA load responses against the current material field
  and include a diagonally scaled equilibrium test. Give a small residual
  with a large work error a chance to refine before retrying on standard CUDA.

## [0.8.0] - 2026-12-28

### Breaking changes

- Optimization now defaults to `acceleration="auto"` in Python and the checkout CLI.
  Explicit devices and existing settings files retain their meaning. Evaluation
  and comparison still default to CPU.
  For the earlier CPU path use `use_gpu=False`. When you upgrade, read
  [how to repeat a run](docs/verification/migration.md).
- Use `topo.draw` in place of `pytopo3d.visualization`. The old module was
  deprecated in 0.7.0 and has been removed.
- The extras `dev` and `validation` are gone. The installed package never used
  what they brought. pip only warns about a missing extra and goes on without
  it. In a checkout, these tools are now the dependency groups `notebooks` and
  `validation`. See [migration](docs/verification/migration.md).

### Added

- `SolverSettings`, `result.execution` and [replay settings](docs/matrix-free.md#automatic-selection-and-replay).
- Matrix-free MMA can skip duplicate adjoint work and reconstruct dependent loads
  with independent equilibrium and work checks. Results record saved and rejected solves.
- Experimental `cuda_fused_cg=True` for matrix-free CUDA MMA, including
  minimax, weighted loads and adjoint solves. The legacy `use_gpu=True` flag
  keeps standard CUDA. Set `cuda_solver_fallback=False` with either
  experimental solver to stop on rejection. See the
  [MMA measurements and limits](docs/verification/acceleration.md#fused-cg-for-mma).
- Experimental `cuda_kcycle=True` for single-load, matrix-free CUDA OC.
  It checks equilibrium and residual work in double precision and reports
  retries with the standard solver. See [measurements](docs/verification/acceleration.md#guarded-cuda-k-cycle).
- Matrix-free CUDA for problems using the method of moving asymptotes (MMA),
  including multiple loads, displacement limits, own weight and user functions.
  The result records residuals by case and the number of right-hand sides solved.
- Optional CUDA graphs, load distribution across CUDA devices and experimental
  Apple GPU smoothing. See [solver choices and measurements](docs/verification/acceleration.md).
- `topo.show_config()` reports installed solver libraries without starting CUDA.
- Scenario checks include original stopping rules, per-load and adjoint
  residuals, optional timing and device memory samples, and STL rechecks.

### Changed

- Reuse a factorization or multigrid hierarchy for loads and adjoints on the
  same stiffness field. Reduce filter calls in the OC volume search with
  prescribed material and no projection.
- Start the next OC volume search near the last multiplier and verify the
  feasible endpoint on the original bisection grid. Fall back to bisection
  when the bracket cannot be verified.
- The default conda environment leaves out CuPy. Install the GPU extra for
  CUDA. A default CPU run loads neither CuPy nor PyPardiso.
- The error for a GPU request without CuPy says how to install CuPy and how to
  solve on the CPU instead.
- Python 3.13 and 3.14 are supported. The tests run on 3.10 and 3.14, the
  oldest and the newest supported version.

### Fixed

- `export_part("part.step")` stopped with an `AttributeError` with `cadquery-ocp` 8,
  which the `cad` extra alone brings on Python 3.11 and later. With 0.7.0,
  `python -m pip install "cadquery-ocp>=7.9,<8"` avoids it.
- A run with a limit that `maxloop` cut off could return a design beyond the limit
  although an earlier one had met it. This happened with a projection or a printing
  direction. A run now goes back only to a design that was measured within its
  limits, and it no longer loses one. This took 5% more solves on average in
  [160 small problems](docs/verification/general.md#between-two-comparisons), and can
  take up to two thirds more if a run never meets its limits. Runs that end on their
  own within their limits return the same design as before.
- Between two measurements `violation` in callbacks and "limits met" in the log are
  estimates. They could be wrong by a wide margin, in one run for 130 updates. They
  now follow the last comparison and are wrong less often.
- Matrix-free CUDA can now correct the remaining imbalance on a nearly
  detached part after a successful CG iteration fails the true residual check.
- A design could pass verification with an unmet limit if the excess was
  below the 2% screening threshold. Verification now checks each reported
  limit on the result and its solid cells, including a volume bound
  on its own. Thresholding can put a design above this bound.
- Nearly detached material can move far enough for roundoff to dominate
  the computed forces. Matrix-free solves can recheck them after removing
  rigid motion. CUDA also checks residual work on these designs.
- An explicit SciPy comparison still selects SciPy when PyPardiso is present.
- STEP reads and box construction reuse a loaded CAD kernel to avoid
  loading a second kernel in the same process.
- Reversing the density projection now preserves the 0.5 cutoff exactly
  for drawings and recovered starting fields on all platforms.
- CUDA multigrid now sums cell stiffnesses at supports in a fixed order. Repeated
  runs on the same device could otherwise give different solid cells on
  a nearly disconnected design.
- Automatic CUDA selection for MMA now keeps standard CUDA when every
  initial nonzero fused solve needed a retry. It records the attempted
  solves separately and pins standard CUDA for replay. Explicit fused CG
  requests keep their previous behaviour.

## [0.7.0] - 2026-12-26

### Breaking changes

- The CPU now uses the matrix-free solver by default. In the
  [recorded comparisons](docs/verification/cpu-matrix-free.md) no thresholded
  design changed, and one of twelve benchmarks took one update less. Pass
  `matrix_free=False` or `--assembled` for the direct solver.
- The `cad` extra installs the Open CASCADE kernel alone, which reads STEP.
  It brings 3 packages instead of more than 30. Install `cadquery` yourself
  to draw a part in Python.
- PyPardiso is optional. Install `pytopo3d[pardiso]` for a faster direct
  solver on x86-64. Without it the download is about a quarter of its size.
- `stl_to_design_space` and `--design-space-stl` count every cell that the part
  reaches into. A round or slanted part gains a few cells. A face on the border
  of two cells no longer adds a layer beyond it, so a grid can be a cell smaller
  than before. See [migration](docs/verification/migration.md).
- `OptimizationSettings.load` selects the direct solver for saved CPU runs of
  earlier versions, which used it. `settings.to_dict()` writes
  `matrix_free=true` for the new default. See
  [migration](docs/verification/migration.md).
- Loads on slanted and round CAD faces, and on those between two planes of the
  grid, are spread over all eight nodes of each cell. They acted up to half a
  cell in front of the face before. Designs with such loads can change. See
  [migration](docs/verification/migration.md).

### Added

- Start `optimize` or `top3d` near another density array with
  `initial_guess`, to go on from a result after the problem changes or
  from a design made elsewhere. `info["initial_guess"]` records how state zero
  differs from the array. The start can change the final design. Runs
  without it are unchanged. See
  [starting from another design](docs/research.md#start-from-another-design).
- Read the density before the projection of a result from
  `Result.filtered_density`.
- Solve large grids on the CPU without assembling the stiffness matrix. The
  [matrix-free solver](docs/matrix-free.md#on-the-cpu) needs only NumPy and
  SciPy and runs on every platform, including Apple silicon.
- Save a design as a part with `result.export_part("part.stl")` or
  `topo.export_part`. It is trimmed with the STEP or STL part it came from, so
  the holes and faces that it reaches have their drawn size on every grid.
  `trim_to` takes another shape, for example to give a design of one layer of
  cells its width. See [save a part](docs/python-api.md#save-a-part).
- Print volume, weight and deflection of a design next to those of the original with
  `result.summary("part.stl", g_per_cm3=2.7)` or `topo.summary`.
- Stop a run once more updates hardly help. With `gain_tolerance=0.001` in
  `OptimizationSettings`, `top3d` or `--gain-tolerance`, a run ends when 50
  updates lowered the compliance by at most 0.1%. See
  [stopping on a small gain](docs/verification/stopping.md#stop-on-a-small-gain).
- Give loads that act at different times their own case with
  `force(..., case="handling")`. The design is made for the worst case, or for a
  weighted sum. `topo.draw(problem, case="handling")` shows one case alone. See
  [loads and limits](docs/loads-and-limits.md).
- Find the lightest design in which no point moves further than a limit. Leave
  out `volume_fraction` and call `problem.limit_displacement(0.5)`.
- Count the weight of the design itself with `problem.gravity()` and turn a
  surface with `problem.torque`.
- Design parts that print without supports with
  `problem.self_supporting("+z")`, leave out thin branches with
  `min_thickness`, and use `mirror` and `extrude`. `topo.printability` counts
  supports in six directions. See [printing](docs/printing.md).
- Estimate the von Mises stress and the safety factor in `summary`, or read the
  stress at every node from `topo.stress`. `topo.materials` holds typical
  values of five materials. See [strength](docs/strength.md).
- Save a design as STEP with `export_part("part.step")`. The drawn faces and
  holes stay exact.
- Minimize or limit [your own function](docs/own-goals.md) of a design.
- Draw loads, supports, passages and the design in one picture with
  `topo.draw(problem, result)` or `result.draw()`. In a notebook the
  drawing turns under the pointer and replays a saved history. `save`
  writes PNG, HTML or GIF. Use `topo.draw(problem)` to check the
  conditions before a solve. See [drawing](docs/drawing.md).
- The CLI also saves `optimized_design.html`, a page that turns the
  design without a network.
- Follow a guide to [make a part lighter](docs/lighten-a-part.md),
  [design a flat bracket](docs/flat-bracket.md) or
  [create training data](docs/training-data.md). The package installs
  these guides under `share/doc/pytopo3d`.

### Changed

- `manifold3d` is a new required package of about 1 MB. It trims parts and has
  builds for x86-64 and ARM on Linux, macOS and Windows. trimesh must be 4.5 or
  later.
- Take every conda package from conda-forge in `environment.yml`.
- `Problem(volume_fraction=...)` is now optional.
- The CLI draws its PNG files and the GIF in the new way. File names and
  options stay the same. Each GIF frame shows one saved state.
- `plotly` is no longer a dependency.
- `import pytopo3d` takes less than half as long. trimesh and matplotlib
  load when a function needs them.
- The package now carries `THIRD_PARTY_NOTICES.txt` with the licence of
  Top3d, the MATLAB program that PyTopo3D was ported from.
- The package now carries two small cuts of the Old Standard font under
  the SIL Open Font License, so its licence reads `MIT AND OFL-1.1`. The
  code stays under MIT and your pictures under neither.

### Deprecated

- `pytopo3d.visualization` warns on import and will be removed in the
  release after 0.7.0. Use `topo.draw`.

### Removed

- The notices of 0.6.0 about the stopping rule and STL smoothing. Both
  defaults stay.

### Fixed

- Show every line of a solve once in Google Colab, and in other notebooks
  after `logging.basicConfig()`.
- Read STL files of filleted and spherical parts with `load_stl`. CAD programs
  write triangles with two corners in one place there, and these counted as
  gaps in the surface.
- Read STL files whose bodies overlap with `load_stl`. They count as one.
- Name a pitch that works when `load_stl` stops because the surface passes
  through cell centres.
- Leave closed cavities of an STL design space empty. They were filled with
  material.
- Keep three layers of 1.4 mm with `preserve(face, depth=4.2)`. Rounding could
  add a fourth.
- Read parts of build123d 0.13 and later. It moved to OCP 8 in 0.13 and to
  nanocct in 0.15, and `from_cad` and `load_step` failed with both.
- Create the conda environment on Macs and ARM Linux. `environment.yml`
  asked for PyPardiso on ARM and CuPy on macOS, which have no builds there.

## [0.6.1] - 2026-12-24

### Fixed

- Install on Apple silicon Macs and ARM Linux. PyPardiso depends on Intel
  MKL, which has no ARM wheels, so `pip install` failed there. It is now
  required on x86-64 only. On ARM the CPU solver uses SciPy, which is much
  slower on larger grids.

### Changed

- Leave the README images out of the source distribution, which shrinks
  from about 23 MB to 0.3 MB. The wheel never contained them.

## [0.6.0] - 2026-12-21

### Breaking changes

- GPU requests now select matrix-free H8 with multigrid. Add
  `matrix_free=False` or use `--gpu --assembled` for assembled CUDA.
  Both paths require CuPy and a visible device. CPU remains the default.
- Require three consecutive final-stage updates within `tolx` before
  reporting convergence. Use `convergence_steps=1` or `--convergence-steps 1`
  for the old rule. This can change the returned design and update count.
  See [stopping checks](docs/verification/stopping.md).
- Standard STL export now defaults to no smoothing in Python and the CLI.
  Pass `smooth_mesh=True` or `--smooth-stl` to reproduce the previous
  default. Grid checks flag changes in sampled occupancy. The problem
  API also checks enclosed volume. See [migration](docs/verification/migration.md).

### Added

- Define, save and reload a physical problem with `import pytopo3d as topo`.
  Apply area-weighted face forces, inward pressure, directional restraints
  and material regions on cubic grids. STEP and in-memory CAD are optional.
- Optimize, compare external fields, check world-frame STL and run the
  twelve packaged problems. See the [examples](docs/research.md).
- Reproducible [load, geometry and external FEM studies](docs/verification/research-results.md).
- Use the [matrix-free H8 solver](docs/matrix-free.md) with
  `use_gpu=True` or `--gpu`. Save the solver choice with `settings.to_dict()`.
- Run [independent problems](examples/15_gpu_batch.py) on visible CUDA devices.
  Inspect the [mount and gripper](docs/industrial.md) with their saved
  loads, masks, tool access probes and contact samples.

### Fixed

- Prevent filter roundoff from making valid designs fail evaluation or
  STL export. Saved densities within 1e-12 of the valid interval are accepted.
- Use the physical volume at a 100% material budget so a rounded filter
  sum cannot trigger an unnecessary reduction in density.

## [0.5.0] - 2026-12-17

### Breaking changes

- Reserve loaded cells by default within the existing volume budget.
  Use `preserve_loads=False` or `--no-preserve-loads` to reproduce the
  old design space. Support preservation is optional. See the
  [migration guide](docs/verification/migration.md).
  The combined load, support and user pads must fit the material budget.
  A one-time warning identifies the new default.

### Changed

- Check final connectivity and inspect CLI exports by default.
  Use `--verify` for independent reanalysis. Failed checks and iteration
  caps exit with code 3, distinct from runtime errors (1) and usage errors (2).

### Added

- Optional tanh projection, beta and SIMP power continuation, and
  budgeted passive solid masks in the Python API and CLI.
- Independent checks of load paths, threshold sensitivity, binary work
  and revoxelized STL output. See the [comparison and controls](docs/verification/output-quality.md).
- Optional boundary-preserving interpolation for projected STL output
  at level 0.5 via `preserve_boundaries=True` or `--preserve-boundaries`.

### Fixed

- Preserve the orientation of interior cavities when removing
  duplicate or degenerate faces during STL export repair.

## [0.4.0] - 2026-12-16

### Breaking changes

- Recheck GPU and masked designs, obstacle positions, STL coordinates and
  saved histories. Invalid inputs can now raise errors. See the
  [migration guide](docs/verification/migration.md) before comparing designs.
- `voxel_to_stl_tpms(data)` returns a mesh by default. Pass an explicit
  STL path and `plot_mapping=True` to request the previous file outputs.

### Known difference from Top3d

- On the official 30 × 10 × 2 cantilever, 72 of 600 final cell densities
  (12%) differed by more than 0.05, exceeding our 2% limit. Compliance
  was 0.92% higher. We ran the MATLAB source in GNU Octave and aligned
  the loads and axes. A separate diagnostic using the reference OC update
  reduced the fraction to 0%. The default retains the scale-normalized
  update and feasible endpoint. See the [method, results and reproduction
  commands](docs/verification/top3d.md).

### Fixed

- Use the same masked filter adjoint for CPU and GPU sensitivity calculations
  (#31, #32), including compliance for unit SIMP exponent.
- Correct filter self-distance, scale the OC search to the load and report
  failed solves. Record density, objective and GIF iteration at the same state.
- Preserve existing experiment outputs and record effective configuration.
  Correct JSON obstacle positions, STL grid offsets, winding, TPMS spacing and
  single-layer support. Smoothing no longer globally rescales the result.

### Changed

- Reject invalid problems, excluded loads and unresolved obstacles. Optional
  return_info provides solver and stop diagnostics without retaining snapshots.
- CLI honours --output and --no-smooth-stl and reports failed exports.
  Repeated run names receive distinct directories.

## [0.3.1] - 2026-12-15

### Fixed

- **Density filter dropped neighbors when `nely != nelz`.** `build_filter` listed the element
  centers z-fastest but used the KD-tree results as y-fastest element indices, so on grids with
  different y and z element counts it looked up the neighbors of the wrong elements and kept
  only the few that also passed the distance check. The filter was then too weak to suppress
  checkerboarding. Verified in PyPI wheels from 0.1.0 through 0.3.0 (#35, #36).

  **Impact:** results can change when `nely != nelz` and `rmin > 1`, including the default
  60x30x20 CLI grid. Grids with `nely == nelz`, including the golden-master case, build the
  same filter matrix as before. Rerun affected designs and allow for higher memory use.
  At radius 3 the default grid stores 3,018,784 filter entries, up from 297,600.
  A one-time notice flags potentially affected runs for this release.

### Added

- `tests/test_filter.py` checks `build_filter` against a direct all-pairs distance computation
  on grids with unequal element counts. CPU golden and manual GPU tests now cover unequal axes.

### Removed

- The transitional one-time notice for the 0.2.0 STL x/y axis-convention change. It outlived
  its intended one-release window (it shipped all the way through 0.3.0), so it is retired.
  STL import/export behavior is unchanged — only the upgrade notice is gone. (The 0.3.0
  `force_field` transpose notice remains through one more release, to be removed in 0.4.0.)

## [0.3.0] - 2026-06-16

### Fixed

- **Force-direction x/y transpose.** `force_field` components `[Fx, Fy, Fz]` now act along
  the correct axes. The `build_edof` rewrite in the commit that added custom `force_field`
  support (the same change that moved the default load from `-y` to `-z`) silently swapped
  the H8 element's first two local axes, so a user-supplied `Fx` acted along the **y**
  (`nely`) axis and `Fy` along **x**. This was invisible to the default `-z` load, every
  shipped cantilever example, and the golden master (all `-z` / `x`<->`y`-symmetric), so only
  `force_field` loads with distinct `Fx` vs `Fy` were affected.

  **Impact:** non-symmetric `force_field` loads carrying both x and y components change. The
  default load, `-z`-only loads, supports, obstacle/geometry positions, and the golden-master
  result are byte-identical (verified: max abs difference ~4e-13). The README's `force_field`
  cantilever recipe now behaves as documented (a `-y` tip load bending in the x-y plane). To
  reproduce the old (transposed) behavior, pin the previous release.

### Added

- `tests/test_force_direction.py` — locks the public `(x, y, z)` force-direction convention
  (on an x-long beam, `Fx` is axial while `Fy`/`Fz` bend), so the transpose cannot regress.

## [0.2.2] - 2026-06-15

A maintenance release with no functional code changes. Cut as a one-off — outside the
normal "milestone or urgent fix" cadence — to bootstrap Zenodo archival (the project's
first software DOI) and to ship the documentation and project-metadata work that has
accumulated since 0.2.1.

### Added

- `CITATION.cff` (GitHub's "Cite this repository") and status badges in the README.
- `AGENTS.md` / `CLAUDE.md` contributor & agent guide, and a `RELEASING.md` release guide.
- `.zenodo.json` so that published GitHub Releases are archived to Zenodo with a citable DOI.

### Fixed

- README citation: a malformed BibTeX entry (missing comma after the cite key) and the
  prose publication year (2024 → 2025).

### Removed

- **Removed the two dormant, broken alternate entry points** `pytopo3d/runners/pipeline.py`
  (`run_optimization_pipeline` / `run_batch_optimization`) and `pytopo3d/cli/command.py`. Both
  carried call signatures that no longer matched their helpers, by different routes: `pipeline.py`
  still passed a single `args` object positionally to functions that now take explicit keyword
  scalars, and `command.py` omitted the now-required `loads_array` / `constraints_array` arguments
  to `visualize_initial_setup` — so each raised a `TypeError` when invoked. Nothing imported them,
  they were not wired to a console script (`pyproject.toml` has no `[project.scripts]`), and
  `main.py` is the only maintained entry point, so no working code path is affected and the
  numerical core (golden-master result) is unchanged. This resolves the 0.2.1 "Known limitations"
  note about these files (issue #20). A programmatic batch / parameter-sweep API, if wanted later,
  should be written fresh against `main.py`'s current flow rather than revived from these.

## [0.2.1]

### Fixed

- **An STL design space now sets the working resolution (#16).** When a design space is
  loaded from an STL, its voxelized grid (`mesh size ÷ pitch`) defines `nelx`/`nely`/`nelz`;
  the CLI used to keep the `--nelx/--nely/--nelz` arguments instead, so unless they happened
  to equal the voxelized shape the run crashed with a shape mismatch (e.g. combining the STL
  with default dims or a JSON obstacle). `main.py` now adopts the STL-derived resolution and
  **warns** that `--nelx/--nely/--nelz` are ignored when `--design-space-stl` is set, and
  obstacles are built against the design-space grid. Pure-array and non-STL CLI runs are
  unaffected.

### Known limitations

- The auto-generated experiment-directory name reflects the requested CLI dims, not the
  STL-derived ones (the run itself and the saved `config.json` use the correct dims).
- The dormant `pytopo3d.cli.command` and `pytopo3d.runners.pipeline` entry points have
  pre-existing, unrelated breakage (stale call signatures) and are not wired to a console
  script; they are tracked separately, not addressed here.

## [0.2.0] - 2026-06-13

### Fixed (breaking)

- **STL import and export now use a consistent `x`/`y` axis convention.** `trimesh`
  voxel grids come in CAD axis order `(x, y, z)`, but they were stored directly as the
  solver's `(nely, nelx, nelz)` array, so an STL's x-axis became the domain's y-axis.
  For any non-cube STL this placed the default supports/loads and JSON obstacles on the
  wrong faces, and made the matplotlib view disagree with the exported STL. STL import
  (`stl_to_design_space`) and STL export (`voxel_to_stl`, `voxel_to_stl_tpms`) now swap
  the first two axes so an STL's x-axis maps to the domain's x-axis (`nelx`), matching
  the `nelx`/`nely` arguments, JSON obstacle `center = [x, y, z]`, and `force_field`
  everywhere else in the library.

  **Impact:** any workflow that imports or exports STL is affected. The orientation now
  follows the `x = nelx` convention, so a result is identical to 0.1.x only for parts
  that are symmetric under an `x` <-> `y` swap (a cube *bounding box* is not enough — an
  asymmetric part inside it still transposes). Non-STL (pure-array) usage — passing
  `nelx`/`nely`/`nelz` and NumPy masks directly, with no STL — is unchanged: the
  numerical core and the golden-master result are byte-identical.

  **Migration:** to reproduce pre-0.2.0 results, pin `pytopo3d==0.1.2`. As a transitional
  aid, 0.2.0 emits a one-time notice the first time an STL is imported or exported; it is
  removed in 0.3.0.

### Changed

- Corrected the misleading default-load comment in `build_force_vector`: the default
  load is a downward (`-z`) force along the line `x = nelx, z = 0` spanning all `y`, not
  "`y = 0`".

### Removed

- Removed the unused `calculate_boundary_positions` helper — dead code that still carried
  the old MATLAB `y`-flip visualization convention.

### Added

- A "Coordinate system and axis conventions" section in the README.
- Documentation of the default load direction (`-z`, z-up), how it differs from MATLAB
  `top3d`'s `-y`, and a `force_field` recipe for reproducing the canonical `top3d` cantilever.
- A one-time runtime notice on first STL import/export about the axis-convention change
  (transitional; removed in 0.3.0).
- `tests/test_stl_orientation.py`, which locks the STL import/export axis convention.

## [0.1.2]

- Last release before the coordinate-convention fix. STL design spaces are loaded with
  their `x` and `y` axes transposed relative to the rest of the API.
