# Research API study design

This is a development protocol for the branch based on 0.5.0. Keep the
original [numerical checks](plan.md), including the reference discrepancy
and the original gallery runs. Do not tune those controls to new defaults.

1. Can the same stated load, point of application and supports be applied on
   successively finer grids? First use a 40 by 10 by 10 cantilever, end force
   -100 along z at x=40, centered in y and z. Grid spacings 2, 1 and 0.5.
   Compare total force and moment about the fixed face centre with the
   analytic -100 and +4000 (relative error below 1e-10 on fitted planes).
   Keep the earlier eight-node cell force as a separate control. Test a
   translated asymmetric part. Report CAD surface discretization separately.
2. Can other researchers reuse the same problem? Require exact array recovery
   after saving and loading. Compare equilibrium with independent FEM, a
   physical unit change and a non-optimizer density. Check energy and volume
   under identical material, forces and supports. Explicitly identify transfers
   onto a different surface mesh as changes in discretization.
3. Which constraints survive extraction? Compare physical density, cells
   at 0.5, adjacent cutoffs and sampled STL. Keep invalid outcomes and report
   convergence separately. Use no smoothing by default in the research API.
   Check a full block and an asymmetric fixture. The earlier comparison of
   smoothing on the nine gallery fields was exploratory, not preregistered.

The independent FEM experiment records its own test fields and tolerances.
Case-specific limits are research checks, not universal certification.
A release, publication and independent CAD editor are outside this protocol.

## Follow-up controls

The first STEP study used 1 mm cells. Both runs converged but the closed
STLs lost about 6% of the target volume. Keep those SciPy results. Repeat
both conditions on a single GPU at 1 mm and 0.5 mm. Hold E, force, volume
fraction, 1.5 mm filter radius, 1 mm depth of the end pad and the two
mount definitions fixed. The adjacent version uses 1 mm of digitized
material by the depth rule. The collar version samples the same CAD
annuli at both pitches. Report mapping, stop reason, work, face connectivity
and closed volume even if they get worse. The 2% screen for actual STL
volume relative to budget is exploratory. Record the original grid checks
separately. Do not infer mesh convergence from two resolutions.

## How the evidence fits a software paper

Open with the precise load arm and the ambiguity of a visually connected
attachment. Introduce a resolved problem as the shared input to both
optimization and evaluation. Put the matched H8 comparison beside the
equations so readers can separate an implementation error from a change
in geometry. The [bracket figure](research-results.md#2-a-single-step-solid-at-two-resolutions)
belongs beside the CAD transfer rule and its limitations. Follow with
the paired gallery measurements and the independent slotted-beam
reanalysis. Use the external Top3d cases to show how the same evaluator
can report different failure modes in another method.

Keep version history, installation steps, complete JSON records and
per-case controls in the repository. Avoid novelty claims for SIMP or
the CAD kernel, performance rankings of competing packages, generic AI
motivation and manufacturing claims. The measured tetrahedral sensitivity
precludes a statement of continuum accuracy.
