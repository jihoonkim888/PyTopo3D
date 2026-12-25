# Independent elasticity checks

## Protocol

Use a rectangular cantilever in the coordinate range [0,12] × [0,6] × [0,8] mm.
Clamp the whole face at x = 0. Apply a uniform traction on x = 12 with
resultant (13, −17, −100) N. The moment about the world origin must be
(−232, 1252, −243) N mm. Use E = 73,000 N/mm² and Poisson ratio 0.27.
Compare external designs in [y, x, z] order without running optimization.

1. Assemble a 3D trilinear hexahedral model in scikit-fem, independently of
   PyTopo3D's element matrix, displacement indexing and load assembly.
   Integrate the traction over boundary facets. Compare the solid at pitch
   2 and 1 mm and an asymmetric graded density at 2 mm. For the graded
   design use a cubic SIMP law with minimum relative modulus 1e-9.
   Check all nodal loads and constraints and the continuous compliance.
2. At pitch 2 mm, cut a rectangular through-slot at 4 < x < 8 and
   2 < z < 6 mm, through the whole y extent. Compare the physical and
   binary results against the same independent H8 analysis. Export the
   design without smoothing at 0.5 and assess the saved STL on the original
   grid. The sampled centres should reproduce the binary field.
3. Read the actual file with Trimesh and tetrahedralize the surface with
   TetGen. Use first-order displacement elements in scikit-fem and repeat
   on one uniform subdivision. Select only planar exterior facets at x = 0
   and x = 12. Record their areas and normalize the traction to the same
   resultant. Check both the resultant and moment independently. Compare
   enclosed STL volume with tetrahedral volume and report its difference
   from the original cell volume.

Require relative agreement within 1e-8 for matched H8 work, linear
equilibrium, work versus twice the strain energy, reactions, and enclosed
STL versus tetrahedral volume. Require absolute component errors below
1e-8 in resultant and moment. For nested displacement spaces, refinement
must not lower compliance beyond relative rounding tolerance 1e-8.
No agreement threshold applies between H8 and tetrahedral work. The
rounding of edges by surface extraction changes the physical domain and
attachment areas. One subdivision measures discretization sensitivity and
does not establish mesh convergence.

## External optimization results

The historical replay pins `convergence_steps=1`. Use `--current` to
replay the [development results](stopping.md) through the same research API.

Run the [unchanged Top3d 1.0 cases](top3d.md) in GNU Octave using the
existing source digest, instrumentation and coordinate conversion.
Evaluate the last pre-update density against the objective printed by
Top3d (relative tolerance 1e-7). Evaluate its actual final density as a
separate candidate in `topo.compare` alongside a new PyTopo3D run. Preserve
the original edge load, clamp, SIMP power, filters, initial density,
OC implementations, iteration and stopping limits. As in the original
study, disable automatic preservation of the load region.

Check both final continuous compliances against the 0.4.0 results within
relative tolerance 1e-7. Check the iteration counts and numbers of cells
with absolute density difference above 0.05. The recorded counts are 72
of 600 and 0 of 576. Reproducing the first count **still fails** the
original limit of 2%. Also report binary checks at 0.5 for both programs'
final fields. Neither the binary work nor connectivity has a target here.

## Reproduction

From a source checkout using Python 3.12.3 and the CPU test dependencies,
install the optional FEM packages. The measured runs used SciPy's
`spsolve` with no PyPardiso installed, NumPy 2.5.5, SciPy 1.18.1 and
Trimesh 5.2.5. The script now uses the default matrix-free solver and
stays within the same limits.

```bash
python -m pip install scikit-fem==12.0.2 tetgen==0.8.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.verify_research_fem
python -m pytest -q tests/test_research_fem.py tests/test_force_transfer.py
```

For the external study, use GNU Octave 8.4.0 and a local copy of the
[official Top3d release asset](https://github.com/kliu99/Top3d/releases/download/1.0/top3d.m).
The script verifies its SHA-256 before executing it in a temporary directory.
Use `--octave` to specify an absolute path to the executable if needed.

```bash
python -m scripts.verify_research_top3d /path/to/top3d.m
python -m scripts.verify_research_top3d /path/to/top3d.m --current
```

Both verification scripts print JSON. The Top3d command exits successfully if it
reproduces the selected record. The historical record includes a failed shape check.
The original [acceptance test](top3d.md#reproduce) retains its separate
exit status.

## Results on the research API

### Analytical load transfer

The [force-transfer tests](../../tests/test_force_transfer.py) use the
[planned cantilever](research-plan.md) of size 40 × 10 × 10 mm. Fix the
face at x = 0 and apply −100 N along z. The face method integrates the
load on x = 40. The legacy `force_field` distributes the same load over
the last layer of cells and divides each cell's share across its eight
corners. Both preserve −100 N. The bending moment about (0, 5, 5) mm
identifies where the load acts.

| Pitch h (mm) | Grid (x × y × z) | Face My (N mm) | Cell My (N mm) | Cell moment shortfall |
|---|---|---:|---:|---:|
| 2 | 20 × 5 × 5 | 4000 | 3900 | 2.5% |
| 1 | 40 × 10 × 10 | 4000 | 3950 | 1.25% |
| 0.5 | 80 × 20 × 20 | 4000 | 3975 | 0.625% |

The face loads match product trapezoidal weights on every grid. The
cell load has a lever arm of 40 − h/2 mm, as expected for a load applied
through cell centres. The difference matters when modelling end traction.

A second box of size 18 × 6 × 8 mm starts at (−2.5, 11.25, −7.75) mm.
An inward pressure of 2.5 N/mm² on an offset 8 × 2 mm patch of the
positive y face produces (0, −40, 0) N. All three pitches give moments
(−190, 0, −220) N mm about the world origin and (−40, 0, −320) N mm about
the fixed face centre. These tests check load transfer on aligned planes
before any elasticity solve. Curved or oblique CAD surfaces require
separate discretization checks.

### Matched hexahedra

For the graded case use zero-based cell indices and set the two end
layers to 1. Interior cells have density
`0.35 + 0.03*x + 0.02*y + 0.04*z`. This asymmetric field tests the
mapping between coordinates and storage indices.

| Field | Pitch (mm) | Elements | scikit-fem (N mm) | PyTopo3D (N mm) | Relative difference |
|---|---:|---:|---:|---:|---:|
| Solid | 2 | 72 | 0.398185543 | 0.398185543 | 2.22e-14 |
| Solid | 1 | 576 | 0.414423652 | 0.414423652 | 3.49e-14 |
| Graded | 2 | 72 | 2.222733320 | 2.222733320 | 5.23e-14 |
| Slot | 2 | 72 | 0.621412096 | 0.621412096 | 2.93e-14 |

The two solvers agree on each grid. Halving the pitch of the solid
still increases compliance by about 4.1%. Solver agreement alone cannot
establish accuracy relative to the continuum solution.

### Slotted beam after surface extraction

The STL reproduces every sampled cell and the same grid compliance
(0.621412096 N mm). Its enclosed volume is **432 mm³**, down from
480 mm³ in the cell model. Each planar end face shrinks from 48 to
24 mm². Retaining the resultant on the flat part doubles the traction
magnitude. The measured moment about the origin is unchanged.

| Mesh of saved STL | Tetrahedra | Volume (mm³) | Compliance (N mm) |
|---|---:|---:|---:|
| TetGen | 303 | 432 | 0.530 |
| One subdivision | 2,424 | 432 | 0.688 |

These conforming linear elements give lower bounds on compliance for the
fixed, faceted domain and the stated clamp and traction. Neither value
establishes mesh convergence. The second solution has 29.7% higher compliance on the **same surface**.
Further refinement would be needed for a converged estimate. A comparison
with the original cell value would mix geometric changes, load and clamp
transfer and discretization error. A grid check can miss substantial
changes between cell centres.

### Top3d 1.0 in Octave

The two programs used the edge load and material in [the original study](top3d.md).
The same-state relative compliance errors were 3.99e-13 and 1.51e-14.
Final continuous compliances, iteration counts and density discrepancies
reproduced the earlier results. The first grid again failed the 2% shape
limit with 12% of its cells above the difference cutoff.

| Top3d grid | Candidate | Continuous compliance | Binary compliance | Occupied at 0.5 | Components |
|---|---|---:|---:|---:|---:|
| 30 × 10 × 2 | Top3d | 964.087836 | 801.501968 | 304 / 600 | 4 |
| 30 × 10 × 2 | PyTopo3D | 972.960024 | 819.265122 | 298 / 600 | 4 |
| 12 × 6 × 8 | Top3d | 4547.399297 | 2289.734727 | 134 / 576 | 1 |
| 12 × 6 × 8 | PyTopo3D | 4547.899227 | 2289.734727 | 134 / 576 | 1 |

All four binary designs retain a face-connected path from each loaded
node to the clamp. Each first-grid design also has three detached
two-cell components. Each second-grid design occupies 23.26% of the box,
22.45% below its target of 30% in relative terms. Thresholding changes
both material amounts and stiffnesses. Lower work after thresholding
does not establish superiority at a fixed volume. The binary columns
come from PyTopo3D's grid evaluator for both candidates.
