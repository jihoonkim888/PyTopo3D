# Verification protocol

Reference release **v0.3.1** (9c405bb). Fix the gates before changing the
implementation. Preserve the existing golden data, iteration limits, CPU
CI solver and GPU parity cases. Keep failed runs in the audit record.
Use float64 on small well-conditioned fixtures. These thresholds do not
promise accuracy on arbitrary ill-conditioned meshes.

The [solid design checks](solid-design.md) apply separately to retained
cells, the exported surface and its responses under refinement. Preserve the
original optimization and all failed controls when testing a new candidate.

| Check | Independent evidence and acceptance |
|---|---|
| Element | 2x2x2 Gauss integration vs H8 stiffness, absolute error < 1e-12. Six rigid modes, positive remaining eigenvalues. Existing uniaxial patch and bar anchors. |
| Assembly | Direct dense scatter in physical coordinates on an unequal grid. Matrix absolute error < 1e-12. Relative residual, reaction imbalance and energy disagreement < 1e-8. |
| Filtering | Direct Euclidean distance reference including unequal axes. Masked central differences with h=1e-5 and 1e-6. Relative error < 1e-4 for compliance and absolute error < 1e-7 for volume. |
| Optimization | Independent dense solve and OC bisection on a tiny cantilever. Density absolute difference < 0.002 per cell over three updates, allowing OC bisection error. Check move limits, bounds, slack and volume upper bound (fraction tolerance 0.005). |
| History | Recompute every stored objective from its density (relative tolerance 1e-8 on CPU). Include the final frame even off cadence. Distinguish convergence and exhaustion. |
| Invalid problems | Reject invalid shapes/ranges, empty design or supports, no effective load, nonfinite results, failed solves. Exercise malformed geometry. |
| CPU backends | Run independent checks under SciPy, PyPardiso and the matrix-free solver separately. Do not regenerate golden data. |
| GPU | Compare one-step masked objective and gradients (relative 1e-4, absolute 1e-6), updated density (absolute 0.002), then existing four end-to-end parity checks. A CPU fallback does not count. |
| Interfaces | Compare CLI and API densities for identical inputs, verify status/metrics, STL orientation and geometry. Build and import a wheel outside the source tree. |
| Cost | Report elapsed time and memory for fixed cases with environment and iteration count. No universal performance threshold. |

Triage by impact. P0 means an incorrect supported solve or corrupted result,
P1 means missing diagnostics or an unreliable supported interface. Resolve
these before recommending release. Independent review findings are leads
until confirmed by code, counterexamples or numerical checks.
