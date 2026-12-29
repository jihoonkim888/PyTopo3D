# Limits of the solver

- **Solid designs.** On the development branch, `preflight` checks necessary
  geometric conditions and `solid_design` searches a subset of possible
  shapes. It can miss a feasible shape. A saved part can change the volume,
  load path or displacement. Check the [saved surface on several grids](verification/solid-design.md)
  and review the physical assumptions before using it.
- **Static loads.** Several [load cases](loads-and-limits.md), own weight and
  turning loads are static. Forces without a case, or with the same one, act
  together. There is no buckling, fatigue, vibration, impact, contact or
  large deflection.
- **Several loads and limits.** Each load needs an equilibrium check. The solver can reconstruct dependent loads from independent solves. The
  [method of moving asymptotes](verification/general.md), shape rules and
  [user functions](own-goals.md) run on the CPU. Matrix-free
  CUDA can solve the equilibrium and adjoint equations. Assembled CUDA is
  limited to the single-load OC optimizer. See the [support table](verification/acceleration.md).
- **Local minima.** Each optimizer ends in some local minimum. On three small
  problems the two differed by up to 10% in compliance, in both directions.
  `infeasible` is a local answer as well.
- **One GPU per linear solve.** Multiple GPUs can take different MMA loads
  of one design or [independent designs](../examples/15_gpu_batch.py).
  The entire grid and its solver must fit on each device. Host memory grows
  with the number of displacement fields and gradients retained.
- **Limits.** The built-in limits are volume and displacement. `optimize` warns if
  a limit does not hold in the end. It cannot limit stress. The
  [stress of a finished design](strength.md) is an estimate that reads low
  in thin branches and small holes and high at round and slanted surfaces. It has
  no finite value at a sharp inner corner.
- **Materials.** One linear elastic material. Plastics creep, so a printed part
  that carries a load for months keeps bending. Prints are weaker across their
  layers. Neither is part of the analysis.
- **Printing.** The [layer rule](printing.md) knows one slope, 45 degrees, and
  the six directions of the grid. It ignores bridges, warping, print time and
  the strength between layers. Reserved cells without a load are not carried,
  since nothing gets stiffer by it. The thickness rule was checked on small grids.
  No design made with these rules has been printed or loaded in a machine yet.
- **Discretization.** The analysis uses small-strain isotropic elasticity
  on cubic hexahedra. The defaults are unit pitch, Poisson ratio 0.3,
  unit solid modulus and a relative stiffness floor of 1e-9. A bent beam
  comes out too stiff on a coarse grid. With eight cells over its height that
  is 1% at a Poisson ratio of 0.3 and 6% at 0.48, with four cells 4% and 15%. The
  [CAD adapter](cad.md) maps selected planar and cylindrical faces of
  one solid to a grid. It cannot resolve assemblies, contact, arbitrary
  surface tractions or features smaller than the pitch. Unstructured
  analysis is limited to a separate validation script.
- **Supports and attachment points.** The cell mask fixes all translations.
  Use `problem.fix(face, axes="z")` for a directional restraint. Fixing nodes does not preserve bolt
  bosses by default. Version 0.5.0 reserves load cells.
  Use `preserve_supports=True` or specify a `solid_mask` for mounting pads.
  Reserving a pad alone cannot guarantee a load path to a support.
  Projection can reduce gray material while leaving a broken load path.
  Use [output checks](verification/output-quality.md) before trusting a thresholded model.
- **Reproduction.** The [published Top3d comparison](verification/top3d.md)
  found that 12% of cells in one final design differed in density by more
  than 0.05. The limit was 2% of cells. The
  objective and both derivatives agreed at identical states. Both controls
  passed under the [three-update rule](verification/stopping.md). Do not assume
  the same final topology across solvers, versions or update rules.
- **Starting design.** `initial_guess` sets a layout to start near. It
  cannot resume a stopped run, because the design variables, stages and
  stopping count begin again. A different start can end at a different
  design. After a load moved by two cells, starting from the earlier
  result ended 2.6% above the even start. Reusing a result at a lower
  volume limit ended [10.6% below to 9.2% above](verification/initial-guess.md#a-lower-volume-limit)
  it. Compare with an even start before drawing conclusions.
- **Geometry.** Density thresholds and smoothing can change topology.
  STL has no unit metadata. The research API retains the origin and pitch
  in its problem file. Earlier array exports use grid coordinates. TPMS
  infill and shells do not preserve optimized volume or stiffness.
  A closed mesh alone gives no guarantee of printability or performance.
- **Saved parts.** `export_part` gives the drawn size to the faces and holes
  that the design reaches. The outer borders of kept regions, excluded
  passages and all new surfaces follow the grid. A curved face is saved as
  flat triangles, within 1/200 of the pitch for a CAD part. A STEP file keeps
  what is left of the drawn faces and has one flat face for every triangle of the
  new surface. It has no smooth new surfaces, features or history. `summary` bends
  whole cells. Cells that touch only along an edge look stiffer there than in the
  file, so repeat it with half the pitch if its notes mention them.
- **Pictures.** `topo.draw` ends the surface at the faces of the design
  space, where the exported STL can end half a cell further in. On a
  12 × 4 × 6 grid the drawn cantilever encloses 113 cells and its STL 77.
  Steps in outlines are evened out by less than a cell. Judge a shape by
  the picture and check a part by its [STL](drawing.md#the-picture-is-not-the-stl).

For precise assumptions see the [mathematical formulation](verification/scope.md).
