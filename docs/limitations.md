# Limits of the solver

- **One load case.** Adding forces combines them in one right-hand side.
  Independent load cases, worst-case objectives and stress constraints
  are outside the solver. Choose a different formulation for those tasks.
- **One objective.** The design minimizes compliance under a bound on
  material volume. It cannot minimize mass under a stiffness constraint,
  impose buckling limits or certify strength.
- **Discretization.** The analysis uses small-strain isotropic elasticity
  on unit hexahedra. The material uses a fixed Poisson ratio of 0.3,
  unit solid modulus and a stiffness floor of 1e-9. The library accepts STL as a voxelized domain.
  Direct STEP import and unstructured analysis are unsupported.
- **Supports and attachment points.** The public mask cannot express a
  roller or directional constraint. Fixing nodes does not preserve bolt
  bosses by default. The development checkout reserves load cells.
  Use `preserve_supports=True` or specify a `solid_mask` for mounting pads.
  Reserving a pad alone cannot guarantee a load path to a support.
  Projection can reduce gray material while leaving a broken load path.
  Use [output checks](verification/output-quality.md) before trusting a thresholded model.
- **Reproduction.** The [published Top3d comparison](verification/top3d.md)
  found that 12% of cells in one final design differed in density by more
  than 0.05. The limit was 2% of cells. The
  objective and both derivatives agreed at identical states. Do not assume
  the same final topology across solvers, versions or update rules.
- **Geometry.** Density thresholds and smoothing can change topology.
  An exported STL does not recover the original CAD origin or units. TPMS
  infill and shells do not preserve optimized volume or stiffness.
  A closed mesh alone gives no guarantee of printability or performance.

For precise assumptions see the [mathematical formulation](verification/scope.md).
