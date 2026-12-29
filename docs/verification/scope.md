# PyTopo3D scope and numerical contract

## Goal

Give students, researchers and early-stage designers a reproducible 3D
minimum-compliance problem with inspectable inputs, solver behaviour and
outputs. Correct equations, diagnosed failures and repeatable small examples
take priority over speed or new features.

The [solid design workflow](solid-design.md) tracks three distinct objects.
The optimizer returns a density, a candidate contains whole cells, and an
STL encloses a volume. A passed test on one applies only to that object and
the boundary value problem used to test it.

## Development API

The [research API](../research.md) adds physical pitch, material data, fixed
translations per node, face traction and pressure, callback snapshots and
[optional CAD transfer](../cad.md). Its element stiffness uses the unit
H8 matrix for the specified Poisson ratio multiplied by E times pitch.
The relative void stiffness remains 1e-9. The older array defaults below
describe the historical controls.

## Required behaviour

* One static load vector, homogeneous isotropic small-strain elasticity,
  trilinear cubes on a rectangular grid, SIMP and an optimality criteria
  (OC) update. The defaults are unit pitch, E0 = 1, Emin = 1e-9 and
  Poisson ratio = 0.3. Void cells keep
  the numerical stiffness floor. A solved system does not prove that the
  solid material connects the load to its supports.
* Public coordinates and force components are (x,y,z). Arrays are indexed
  [y,x,z], flattened y first, then x, then z. The default clamp covers x=0.
  Each far-edge node at x=nelx, z=0 receives a unit force in negative z.
  The Python API splits a custom element force equally among eight nodes
  and fixes all three translations of every corner of a supported element.
  The CLI uses the defaults. The common paths must agree on identical inputs.
* In the historical CLI and array examples, active cells are the voxelized
  interior (or full grid) minus obstacles. Pitch sets the CLI voxelization
  resolution. Array exports use grid coordinates. The research workflow
  also records the physical origin, pitch and units.
* For a free design the development solver requires three consecutive
  final-stage updates within tolerance. [Stopping checks](stopping.md) cover
  a temporary crossing and backward compatibility.
* Report convergence separately from an iteration cap. Record density and
  compliance for the same iterate, including initial and returned states
  when history is enabled. Fail clearly on invalid inputs or failed solves.

## Mathematical definition

The equations below describe the 0.4.0 path, available with
`preserve_loads=False` and no passive solids. The 0.5.0 default
reserves the load footprint using the [extended physical map](output-quality.md).
Support preservation, projection and continuation remain optional.
Connectivity is checked separately from convergence. Kept and excluded
cells are the passive elements of [Sigmund (2001)](https://doi.org/10.1007/s001580050176)
and [Liu and Tovar (2014)](https://doi.org/10.1007/s00158-014-1107-x).

Let M be the diagonal mask of designable cells, H_ij = max(0, rmin -
distance(i,j)), D = diag(H 1). With 0 <= x <= 1, define

    rho = A x,   A = M D^-1 H M
    E_e = Emin + (E0 - Emin) rho_e^p
    K = sum_e E_e P_e^T K0 P_e
    K_ff u_f = F_f,    u_fixed = 0
    minimize C = F^T u = sum_e E_e (P_e u)^T K0 (P_e u)
    subject to V = 1^T rho <= volfrac * trace(M)

P_e gathers the 24 local displacement components. H includes masked cells in
its denominator. Masking after filtering can make the upper volume bound
slack even when every free design variable is one. Do not force equality.

    dC/drho_e = -p (E0 - Emin) rho_e^(p-1) (P_e u)^T K0 (P_e u)
    dC/dx = A^T dC/drho,    dV/dx = A^T 1

The reverse operation divides by row sums **before** applying H^T, masking
at both ends. Forward filtering and this adjoint generally differ at edges.

## Conditional support

SciPy is the CPU reference. Check PyPardiso, the matrix-free CPU solver and
CUDA/CuPy separately with the same cases. Verify optional GIF, STL and TPMS outputs as representations
of data. TPMS uses a threshold and shell with illustrative infill.
It does not reproduce the optimized volume or stiffness. Use load units
that keep all element energies and compliance representable in float64.
Hardware limits bound feasible problem sizes. No guarantee of
bitwise identity across backends, a global optimum, printable geometry or
engineering certification.

## Outside the current contract

No unstructured meshes, nonlinear or dynamic analysis, stress or buckling
constraints, multiphysics or multi-material designs. See the
[paired Top3d checks](stopping.md) and the [original discrepancy](top3d.md).
GUI and web integration are future decisions. A prototype
or roadmap entry does not imply support.

Load cases, limits, own weight, rules for the shape and own goals are new in
0.7.0 and use another optimizer. Their equations and checks are in
[wider problems](general.md), [printing](printing.md) and [strength](strength.md).
