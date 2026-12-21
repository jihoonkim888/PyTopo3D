# PyTopo3D project memory

Start with AGENTS.md. Use the [problem definition](../docs/verification/scope.md)
and [verification gates](../docs/verification/plan.md) for numerical changes.
The [review record](../docs/verification/results.md) indexes the measurements
and limitations. The [migration guide](../docs/verification/migration.md)
lists changes affecting existing designs.

## Notes

### 2026-12-21 | 0.6.0 local release candidate

Use the [problem API](../docs/research.md) and [STEP adapter](../docs/cad.md)
for new work. The [migration guide](../docs/verification/migration.md)
covers three consecutive small updates and unsmoothed STL export.
[Matrix-free CUDA](../docs/matrix-free.md) is now the default for GPU
requests. CPU remains the default device. For previous GPU runs use
`matrix_free=False` or `--gpu --assembled`. Load saved settings through
`OptimizationSettings.load`. The [batch example](../examples/15_gpu_batch.py)
distributes independent problems.

The [README GPU benchmarks](../docs/verification/gpu-performance.md)
compare time to convergence on the same GPU model. Keep the standard
Dome comparison separate from the refined rendering and the
fixed-update probes in the solver guide.

The [regression results](../docs/verification/results.md#gpu-default-regression)
cover the examples and density bounds. Both [industrial cases](../docs/industrial.md)
ran from their initial states to convergence. The mount again passed its
probes but failed strict STL verification at two cell centres. The gripper
passed every check.

The [README gallery](../docs/gallery.md#nine-designs-at-convergence) shows
the refined grids with the three-update rule. Keep the 0.5.0 animation
and reproduction instructions separate. Record the Rotor repeat that
reached its limit alongside the two runs that stopped at 1,837.

### 2026-12-19 | Development stopping rule

Require three consecutive qualifying final-stage updates by default.
Use `convergence_steps=1` for the [archived comparison](../docs/verification/top3d.md).
See the [new study](../docs/verification/stopping.md) for both controls and
the [migration notes](../docs/verification/migration.md) for CLI usage.

### 2026-12-17 | 0.5.0 release candidate

The versioned [quickstart](../docs/quickstart.md), [notebooks](../notebooks/README.md)
and [migration notes](../docs/verification/migration.md) reflect the new load
footprint. The 0.5.0 transition warning applies on the first solve with
automatic load preservation. See [output checks](../docs/verification/output-quality.md)
for the study limits. The previous golden data remain unchanged.

### 2026-12-17 | README gallery

The [four-second loop](../assets/topology_gallery.gif) shows the nine F
runs from the development checkout. The [rendering notes](../docs/gallery.md#nine-designs-in-four-seconds)
link to the reproduction commands and the earlier channel animation.

### 2026-12-17 | Load preservation and output checks

The development solver reserves load cells by default. Support pads
and projection remain optional. See the [migration guide](../docs/verification/migration.md)
for 0.4.0 comparisons and the [API](../docs/python-api.md#load-and-support-material)
for the resolved mask. The [nine-case study](../docs/verification/output-quality.md#automatic-load-preservation)
records the separate F protocol, original controls and remaining limits.
All nine cases passed at 0.5. The small cantilever missed the gray and
volume screens. Use `--verify` to require convergence and output checks.

### 2026-12-17 | Projected STL interpolation

The [optional exporter](../docs/python-api.md#boundary-preserving-stl-export)
uses the actual beta and original masks. See the
[paired measurements](../docs/verification/output-quality.md#boundary-preserving-stl-comparison)
for nine gallery cases and the separate STL pedestal. Rotor, Fork and
Dome lost load contact in those baseline runs. See the later F study above.

### 2026-12-16 | Output quality development

The [study protocol and controls](../docs/verification/output-quality.md)
cover the optional projection, passive solids and geometry reanalysis.
Preserve the default OC path and v0.4.0 control traces. Report optimizer
termination separately from connectivity and export quality. See the
[small pad example](../examples/11_output_quality.py) and [migration
notes](../docs/verification/migration.md). This work is local and unreleased.

### 2026-12-16 09:50 KST | README animation

[Example 10](../examples/10_channel.py) supplies the densities and compliance
for the [channel animation](../docs/gallery.md#channel-animation). The marker
radius is 3, the cell exclusion radius is 3.5 and the observed minimum
surface radius is about 3.19 grid units.

### 2026-12-16 09:32 KST | Using the 0.4.0 API

Start with the [quickstart](../docs/quickstart.md), [supported tasks](../docs/capabilities.md)
and [limits](../docs/limitations.md). The [example results](../docs/gallery.md)
include mesh connectivity caveats. The [index](../llms.txt) points to
runnable scripts. CLI instructions are in the [usage guide](../docs/usage.md).

### 2026-12-16 08:44 KST · 0.4.0 release checks

Keep the scale-normalized OC update and the original shape threshold.
The [external comparison](../docs/verification/top3d.md) records the 12%
discrepancy, the separate reference-OC diagnostic, the MBB and perforated
STL checks, larger grids and limitations. The migration guide covers
explicit TPMS output and changes to solver and geometry behaviour.

### 2026-12-15 23:44 KST · Numerical verification

The reviewed source shares the masked filter adjoint and OC update across
backends. Preserve the independent FEM tests and the original golden data.
The baseline is v0.3.1. A local review does not publish a new release.
