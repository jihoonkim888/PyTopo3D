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
