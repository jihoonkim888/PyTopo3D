# Output quality study (0.5.0)

## Protocol fixed before implementation

Keep v0.4.0 densities, input arrays, original iterations, default OC and
all [numerical gates](plan.md). Compare A (legacy), B (fixed tanh beta 16),
C (beta 1, 2, 4, 8, 16), D (C with SIMP exponent 1, 1.5, 2, 2.5, 3).
Advance every 50 updates. Keep the 2000-update cap, tolerance 0.01,
masks, loads, supports, volume and filter radius fixed across variants.
Do not add passive material to rescue any comparison. Check passive
regions separately. Retain failed and capped runs.

Use the nine high-resolution gallery cases and the STL pedestal.
Include cantilever and MBB controls. Compare the returned physical field,
its binary cells at 0.5 and unsmoothed exported STL sampled back on the
original grid. Also inspect face connectivity at 0.4 and 0.6. Report
iterations, cost, physical volume, intermediate fraction (0.1 < rho < 0.9),
mean 4 rho (1 - rho), components and sizes, lost interfaces and compliance.

Screening goals for this study: convergence at the final stage, under
5% intermediate cells in the allowed domain, one face-connected body,
load paths to supports, no lost interface patches, absolute relative
volume error at most 2% of target and compliance increase at most 10%
over the continuous field for both outputs. Compare absolute compliance
across methods too. Report threshold sensitivity separately. These are
study criteria, not design guarantees. Keep evidence if targets are missed.

## Using the 0.5.0 checkout

Version 0.4.0 does not include these options. Use the 0.5.0 checkout for
the [small CPU example](../../examples/11_output_quality.py). From the
checkout root run the following commands in an environment with the package
dependencies. Choose a new output directory for each run.

```sh
PYTHONPATH=. python examples/11_output_quality.py
PYTHONPATH=. python scripts/verify_output.py cantilever C check-c
PYTHONPATH=. python scripts/verify_output.py spire C spire-c --gpu
PYTHONPATH=. python scripts/verify_output.py spire E spire-e --gpu
```

The last two runs are large. See the [case list](../../examples/quality/cases.json)
for grid sizes and the [runner](../../scripts/verify_output.py) for the exact
arguments. Each case uses a compressed NumPy archive with the original
boolean masks and, for custom loading, the full element force field in
[y,x,z,component] order. Arch uses the key `bow` and Clearance uses
`channel`. Pedestal uses the saved voxelization of
[the cross-pin mount](../../examples/quality/pedestal.stl) at pitch 2.
The stored arrays avoid changes in voxelization between library versions.

Mode E is a **different design problem**. It uses C and reserves every
supported and directly loaded element as material. Its volume allowance
is unchanged. Include it only for cases with explicit input patches.
For the separate MBB control, run
`python -m pytest -s tests/test_output_controls.py`. This uses component-level
symmetry and roller constraints in the test fixture and checks full-beam
work against the mirrored half model.

## Physical field

An obstacle is always empty. A passive solid is always full. Version
0.5.0 reserves loaded cells by default. Support constraints
reserve material only with `preserve_supports=True`. See the
[automatic preservation study](#automatic-load-preservation) for the
separate comparison. Supply a boolean `solid_mask` when a
mounting pad, for example, must survive optimization. Solids cannot overlap
obstacles. The volume budget is `volfrac * count(~obstacle_mask)`. Each
solid consumes one unit. If the solids use the entire budget the solver
evaluates that one field with zero updates when information is requested.

Let S denote the solid cells, M the free-cell diagonal mask and H the
[original filter](scope.md). Set all masked design entries to zero.
For free rows, use the row sum of H excluding columns in S as D.
Obstacle columns still contribute to D. This keeps the original treatment
of empty space without smearing a prescribed solid into adjacent cells.

    t = D^-1 H M x
    P(t) = (tanh(beta/2) + tanh(beta (t - 1/2))) / (2 tanh(beta/2))
    rho = M P(t) + indicator(S)
    dJ/dx = M H^T D^-1 M (P'(t) * dJ/drho)

With projection off, P is the identity. This map applies to both compliance
and volume. In each OC bisection trial the solver evaluates the actual
physical volume for projected or passive designs. The homogeneous linear
case retains its original dot product. OC uses move bound 0.2 and the
legacy gain exponent 0.5, damped to min(0.5, 1.5/beta) for projection.
This damping and the stage lengths are implementation choices.
A high fixed beta can make the problem poorly conditioned.

The smooth projection follows the normalized hyperbolic tangent approach
in [Wang, Lazarov and Sigmund (2011)](https://doi.org/10.1007/s00158-010-0602-y).
Only a single midpoint is supported. The method does not impose minimum
feature sizes or use erosion and dilation for robust optimization.

At state zero the free variables use the inverse projection of the
remaining volume fraction. When beta increases, the solver rescales the
free design down by uniform bisection if the new field would exceed the
budget. This stage reset is separate from the OC move. A slack upper bound
is allowed. Each state uses the power and beta recorded for that state.
Only the last stage can converge. The archived runs required one small
update after the transition. The development checkout requires three
in succession. Use `--convergence-steps 1` with `scripts/verify_output.py`
to repeat the archived stopping rule. A cap can return an intermediate power. Compare work
only at the same power. Reaching the change tolerance establishes neither
stationarity nor reliable binary geometry.

## Reading a report

`pytopo3d.core.quality.assess_design` takes **physical** densities and
the original problem arguments. It solves the field directly and assesses
cells with density at least the selected threshold. Give it the actual
export path to check the delivered file, including any smoothing. This
adds more solves. Use the same free DOFs, unit H8 cells, stiffness floor
and original loading for each. Report missing paths explicitly before
a solve can draw stiffness from the floor.

* `physical` contains the measured volume, work, true relative residual,
  gray fraction and gray index, averaged over non-obstacle cells.
* `binary` and optional `stl` report status, component sizes in cells,
  counts outside the largest component and counts without a support,
  missing load and fixed nodes, lost support patches, material in obstacles
  and missing solids. A patch is a connected group of fixed nodes. A
  component needs a square face with four fixed nodes. Every effective
  loaded node must touch such a component. Edge or corner contacts between
  components do not propagate reachability. Missing fixed nodes alone are
  informational because full-face supports can intentionally be sparse.
* `disconnected` means some effective load has no path. Work is null.
  `solve_failed` records a numerical failure. `invalid_mesh` records an
  unreadable or invalid STL. A solved field may still have islands.
* `relative_volume_error` is (cell volume / target) minus one.
  `relative_compliance_change` is (output work / physical work) minus one.
  Negative values indicate less material or less work respectively.
  Binary work can decrease because full cells avoid SIMP penalization.
* `thresholds` and `threshold_sensitive` compare connectivity, missing
  loads and lost patches at 0.4, 0.5, 0.6 and the chosen cutoff. Unchanged
  counts may hide a locally broken strut in a multiply connected body.
* The STL check uses signed ray crossings at original cell centres,
  preserving grid origin, axes and margins. It records ambiguous samples,
  changed cells, signed shell volumes and continuous mesh volume separately.
  For a level below 0.5, interpolation into the exterior zero padding
  can extend the surface by up to `0.5 - level` grid units. The check
  records the maximum `exterior_extension` and rejects larger offsets.
  The resampled volume excludes that subcell extension. Inspect the mesh
  bounds separately if the entire surface must fit inside the domain.
  A negative shell volume denotes a cavity. Centre sampling can miss
  subcell features. This is a voxel reanalysis, not an FE solve on triangles.
  Only use STL exports in the solver grid frame. No automatic repair,
  recentering or component removal occurs during assessment.
* `flags` gives machine-readable screening findings. Check optimizer
  `stop_reason`, final stage and all requested output statuses separately.
  An empty list alone cannot certify a design or prove that unrequested
  outputs are valid.

## Interface limits at a filter boundary

For runs using projection or passive material with obstacles, the solver
also checks the maximum attainable field at cutoff 0.5. It sets all free
variables to one and ignores the budget. A monotone midpoint projection
cannot move a filtered value from below 0.5 to above 0.5. A missing load
path or support patch even in this field produces a warning. The
`filter_capacity` record in optimizer info includes counts and the number
of unreachable cells. Passing this necessary check does not predict the
optimized geometry. Empty cells still contribute to the denominator,
as in the default filter. Changing that treatment would change the
boundary model and comparisons.

The CLI assesses the actual saved mesh. Its default is five smoothing
iterations. Use `--no-smooth-stl` for the unsmoothed comparison here.

## Control checks

Two published cantilevers use the Python axes from the
[Top3d comparison](top3d.md). The pinned SciPy arrays in
`tests/data/v040_cantilevers.npz` come from the v0.4.0 tag. For each
case run the original Python solver with the inputs in
`test_load_opt_out_against_v040` and record states 1, 10 and final plus
the update count. With load reservation disabled, the solver matched
the arrays exactly in the original SciPy environment, including stops at
67 and 98 updates.

On the first release CI run, the 30 × 2 × 10 case differed from the
archived final densities by up to 5.19e-7 on some runners, exceeding 1e-7.
Changing only the OpenBLAS kernel in a separate diagnostic changed the
v0.4.0 final densities by up to 4.15e-6 across seven configurations. The
two solver versions agreed exactly at all three snapshots for both grids
within each configuration.

CI now runs the SHA-256 pinned 0.4.0 wheel in a separate process on the
same runner. It requires exact agreement between releases on the density
snapshots, iteration counts and convergence. The archived snapshots stay
unchanged. A final density difference above 1e-7 is reported as platform
drift only if the historical wheel also produces that difference. In that
case the archive still gates the two earlier states at 1e-7, the stopping
iteration and the final binary design at 0.5. Without the wheel all
three archived states must agree at 1e-7. See the
[reproduction steps](../../CONTRIBUTING.md#develop-and-test).

This is distinct from agreement with MATLAB Top3d.
The reference comparison in Octave still has a 12% shape mismatch in
the first case and zero in the second. Substituting the reference OC
only in the diagnostic gives zero for both.

The following values are from the CPU MBB fixture, mirrored to full
length. All four runs reached tolerance. Work is in consistent solver
units. The STL samples matched the binary field in every case.

| Mode | Updates | Physical work | Binary work | Binary fraction | Gray fraction |
|---|---:|---:|---:|---:|---:|
| A | 40 | 51.7417 | 24.9272 | 0.4722 | 0.9028 |
| B | 73 | 27.3082 | 27.3470 | 0.4444 | 0.0139 |
| C | 207 | 26.3957 | 25.5664 | 0.4583 | 0.0278 |
| D | 217 | 26.0907 | 25.0308 | 0.4583 | 0.0278 |

The [small pad example](../../examples/11_output_quality.py) on SciPy
converged in 143 updates, retaining 28 prescribed cells. At cutoff 0.5
the gray fraction was 2.08%, the relative binary volume error was +0.69%
and work changed by -2.37%. This example uses a 20-update stage length
and different masks from the 50-update comparison.

## Gallery and pedestal results

See the [complete CSV](output-comparison.csv) for 40 matched comparisons,
three separate passive-pad runs and four small cantilever controls. Each
row represents the returned state, including capped cases. The counts
below exclude the small controls.

| Method | Reached tolerance | Median gray fraction | Missing loaded nodes in at least one location | Met all study goals |
|---|---:|---:|---:|---:|
| A, v0.4.0 density filter | 10/10 | 23.43% | 7/10 | 0/10 |
| B, fixed beta 16 | 5/10 | 3.89% | 6/10 | 3/10 |
| C, staged beta | 9/10 | 3.54% | 6/10 | 4/10 |
| D, staged beta and power | 8/10 | 4.32% | 6/10 | 4/10 |
| E, staged beta with prescribed pads on three selected cases | 3/3 | 3.18% | 0/3 | 3/3 |

The zero for A reflects the strict gray-fraction goal. Seven of these
fields also lost load contact. Arch, Canopy, Clearance and Vault met
all goals in C and D. With C the MBB control passed, while the small
cantilever missed the binary volume goal. Even a successful comparison
can be threshold-sensitive. At 0.6, C's Vault loses four loaded nodes.
No automatic cutoff selection was used.

B reached the cap on Canopy, Dome, Fork, Portal and Rotor. C reached the cap on Pedestal and D on Fork and Rotor.
The prescribed settings were retained. Some fixed-beta runs had large
objective oscillations and extreme work. Beta continuation is the
recommended starting point **when opting into projection**. The
default optimization path uses the density filter with reserved load cells.

### Three separate attachment studies

A load interface can disappear even in a single connected body. In
Spire, C reduced the gray fraction from 20.20% to 3.16% and the output
volume error from -20.72% to -0.02%. The middle struts joined, but four
loaded nodes remained outside the binary body. The small detached
shell in A's Portal disappeared with C, yet 150 loaded nodes still
lacked material. Pedestal had four unreachable loaded nodes at a 0.5
cutoff even with every free design variable set to one.

E reserved every loaded and supported element. This changes the feasible
set. It is a separate demonstration on selected cases, with no
assumption that the same choice works elsewhere.

| Case | Updates | Gray fraction | Relative output volume error | Physical work | STL cell work | Work change |
|---|---:|---:|---:|---:|---:|---:|
| Pedestal | 423 | 1.84% | +0.51% | 0.12041 | 0.11803 | -1.98% |
| Portal | 1155 | 3.71% | +0.35% | 0.6316 | 0.58862 | -6.81% |
| Spire | 494 | 3.18% | +0.58% | 3.1513 | 2.8247 | -10.36% |

In each E case the output was a single face-connected body with no
missing loaded or fixed nodes at 0.5. There was still one body and
full effective load contact at 0.4 and 0.6. None of these checks
assess stress, fatigue, fitting tolerances or manufacturability.

### Reproducibility and limitations

The comparison uses float64 CuPy CG with Jacobi preconditioning. A uses
the original, archived high-resolution results. B through D ran on
shared RTX 4090 devices. The independent reanalysis and the three E
runs used an RTX 3050. Times in the CSV are observed seconds per case.
Sharing, saved frames and export timing differ. Do not use these times
as a hardware benchmark. No independent peak memory measurement was
recorded for each shared-device run.

All 43 archived and new high-resolution fields were solved again.
Work agreed with the logged value to within 1e-4 relative error.
The unsmoothed STL samples matched binary occupancy at every original
cell centre. This does not imply equality of continuous mesh volumes.
Disconnected outputs have blank work and explicit status. The CSV
uses fractions, solver units, cell counts and grid volumes. Physical
residual is reported as a relative norm. The flags column records
geometry screening and the stop column records optimization termination.

### Boundary-preserving STL comparison

For a new run, the following command writes both `raw.stl` and
`preserved.stl`. The report assesses the latter and names the file
in `assessed_stl`. Omit the flag to assess the original export.

```sh
PYTHONPATH=. python scripts/verify_output.py cantilever C check-edges --preserve-boundaries --convergence-steps 1
```

The small cantilever converges but still exceeds its cell volume target
by 2.43% at the cutoff. Both binary and STL volume flags are expected.

The exporter runs marching cubes on the physical field at 0.5. For a
crossing between two free cells it inverts the normalized tanh at both
ends and linearly interpolates the crossing on that edge. This changes
vertex positions without choosing a new triangulation. Intersections
touching a prescribed solid, obstacle or exterior padding stay in place.
Exact sample hits and interior vertices in ambiguous cubes keep their
original coordinates. Both comparison files omit Laplacian smoothing.

We re-exported the stored final states at beta 16 with the masks from
the original runs. The reference is the unsmoothed physical-density STL
for the **same** state. A sharp edge here means that the outward normals
of adjacent triangles differ by more than 20 degrees. The percentage
counts shared triangle edges across the whole mesh. It includes
intentional corners. The volume change uses enclosed STL volume relative
to that reference, independently of the cell volume and the target.

| Case | Run | Sharp edges, reference | Sharp edges, preserved | STL volume change | Missing loaded nodes |
|---|---|---:|---:|---:|---:|
| Vault | C | 17.61% | 8.31% | -0.379% | 0 |
| Rotor | C | 19.67% | 13.86% | +0.530% | 1420 |
| Arch | C | 16.05% | 4.44% | -0.130% | 0 |
| Spire | E | 18.14% | 14.88% | -1.055% | 0 |
| Clearance | C | 16.97% | 10.74% | -0.037% | 0 |
| Portal | E | 21.74% | 16.26% | -0.455% | 0 |
| Canopy | C | 15.19% | 4.52% | -0.898% | 0 |
| Fork | C | 18.49% | 9.79% | -0.617% | 118 |
| Dome | C | 24.36% | 17.08% | -0.811% | 12 |
| Pedestal (separate STL case) | E | 23.23% | 13.31% | -0.346% | 0 |

All ten STL files had one closed shell. Sampling both ways around
the original centres gave zero ambiguous cells and the same occupancy
as thresholding at 0.5. The original face connectivity and missing
load counts therefore still apply. Rotor, Fork and Dome remain
unsuitable as examples of complete load contact. On Portal, restricting
edge midpoints to x > 34 and 13 < z < 39 gives 17.56% and 8.87%.

These are observations on the listed states. Interpolation cannot
restore a missing attachment. It does not guarantee a particular
volume, geometric clearance, surface quality or strength. Validate
the actual exported file. The [regression tests](../../tests/test_boundary_export.py)
check an analytic plane, an ambiguous saddle, fixed crossings, a cavity, STL
resampling and a capped CLI solve.

### Local verification of the earlier study

The CPU suite passed on Python 3.10 (226 tests), 3.11 and 3.12
(227 each) with SciPy. The PyPardiso environment passed 225 and
the CuPy environment passed 234, including masked projected gradient
and density parity at beta 4 and 16. Skips depend on backend and Python
version. The pinned SciPy check runs only on SciPy. The wheel was built
and tested outside the checkout with a projected solve and reanalysis.

An independent Claude Code review before implementation highlighted
nonlinear volume accounting, masking and termination at stage boundaries.
The follow-up led to pinned 0.4.0 traces, the full-design contact warning
and additional projection and geometry tests. The final review identified
no further demonstrated errors in the opt-in paths. Review conclusions
were checked against source and experiments. The original OC multiplicative
update still cannot restore an exactly zero design variable. A surface
passing through a sample can yield ambiguous or inconsistent crossings.
Treat such output as needing inspection.

## Automatic load preservation

A separate study (F) used the same nine high-resolution grids, forces,
supports, exclusions, volume limits and filter radii as the gallery.
It kept the OC update, SIMP power 3, beta schedule of C, tolerance 0.01
and cap of 2000. Mode F reserves the load footprint in every case. It also
retains the support pads of E in Spire and Portal. Their design spaces
therefore match E. The other seven have less freely allocatable material
than C. This is a new design problem for those cases. A through E disable
automatic reservations to retain their original definitions.

To reproduce the CuPy runs from the checkout, use a new output root
and the [original inputs](../../examples/quality/cases.json).

```sh
for case in vault rotor bow spire channel portal canopy fork dome
do
  PYTHONPATH=. python scripts/verify_output.py "$case" F "study-f/$case" --gpu --preserve-boundaries
done
```

The baseline column identifies the corresponding earlier run. Missing
nodes count free loaded nodes without incident material in that baseline
at 0.5. The remaining columns report F. Volume error compares the
resampled STL cell count with the allowed volume. Work change compares
its compliance with the unthresholded physical field at the same loads.

| Case | Baseline | Missing nodes before | Reserved cells | Updates | Gray cells | Volume error | Work change |
|---|---|---:|---:|---:|---:|---:|---:|
| Vault | C | 0 | 512 | 878 | 3.26% | -0.16% | -4.78% |
| Rotor | C | 1420 | 2880 | 420 | 3.94% | -0.55% | -5.43% |
| Arch | C | 0 | 224 | 567 | 2.30% | -0.03% | -4.05% |
| Spire | E | 0 | 416 | 494 | 3.18% | +0.58% | -10.36% |
| Clearance | C | 0 | 28 | 1236 | 3.90% | +0.02% | -4.50% |
| Portal | E | 0 | 1440 | 1155 | 3.71% | +0.35% | -6.81% |
| Canopy | C | 0 | 256 | 700 | 2.43% | +0.19% | -5.49% |
| Fork | C | 118 | 288 | 781 | 4.96% | +0.86% | -6.81% |
| Dome | C | 12 | 736 | 561 | 3.51% | +0.14% | -8.58% |

All nine reached the final stage and converged. At 0.5 every binary
output and every resampled STL had one face-connected body, zero missing
loaded nodes, no lost support patches, no obstacle intrusion and all
reserved cells. Each mesh had one positive-volume shell. No cell centre
changed classification between the binary grid and STL. All three
compliance evaluations succeeded in every case. At 0.4 and 0.6 the
density fields retained a single body and contact with the same loads
and patches. This sensitivity check does not bound feature thickness.

The seven cases with optional support pads off still have some fixed
nodes without incident material. A surviving patch means that at least
one full face remains in contact. For a required full mounting interface,
specify the pad shape or preserve all support cells.

A separate small CPU control (`cantilever F --preserve-boundaries`,
12 × 4 × 6, SciPy) converged at 220 updates with a connected output.
It missed the gray-cell and volume screens at 5.56% and +4.17%.
The study criteria can fail on a connected, converged design.

### How to interpret verification

`top3d` checks the final grid at 0.5. The CLI also inspects an exported
file, including the effects of smoothing. These checks require no extra
equilibrium solution. `--assess-quality` and `--verify` additionally
evaluate the physical, binary and requested STL fields under the original
boundary conditions. A disconnected output skips the stiffness solve
and records a null compliance. The reanalysis uses the original unit grid
and stiffness floor. It cannot certify the surface or manufacturing process.

`verification_summary` reports optimization termination, geometry,
successful reanalysis and screening flags separately. The `verified`
field requires convergence and all study checks for the requested outputs.
Sensitivity at neighboring thresholds remains descriptive. The strict
CLI saves the report before returning 3 for failed checks. Ordinary
assessment leaves those results available without enforcing the screens.

For this change the CPU suites passed 262 tests on Python 3.10 and
263 each on 3.11 and 3.12 with SciPy. The PyPardiso environment passed
261 tests and the CuPy environment passed 270. Backend and interpreter
skips differed. The original golden arrays and numerical tolerances were
unchanged. An unpacked wheel was checked outside the checkout with both a
capped disconnected output and a connected full-volume control.
