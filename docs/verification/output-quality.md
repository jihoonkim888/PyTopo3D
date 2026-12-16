# Output quality study (development)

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

## Using the development checkout

Version 0.4.0 does not include these options. Use the current checkout for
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

An obstacle is always empty. A passive solid is always full. A support
constrains translations and a force applies a load. Neither operation
implicitly reserves any cells. Supply a boolean `solid_mask` when a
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
Only the last stage can converge and it needs at least one update after
the transition. A cap can return an intermediate power. Compare work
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
`test_default_against_v040` and record states 1, 10 and final plus
the update count. The unprojected development solver matched these
arrays bit for bit on the same SciPy environment, including stops at
67 and 98 updates. This is distinct from agreement with MATLAB Top3d.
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
