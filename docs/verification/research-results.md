# What survives extraction?

These archived runs used the single-update stopping rule. The
[stopping study](stopping.md) records the repeat with the new default.

The [study plan](research-plan.md) follows one question from the input to
the delivered geometry. Does a candidate still solve the problem that was
specified? Four different checks matter here. The applied forces can be
correct, the discrete solver can agree with an independent implementation,
the optimizer can converge and the delivered shape can still lose contact
area or material.

## 1. Load transfer and independent work

A total end load of −100 N on a 40 mm beam gave 4000 N mm about the
support face centre at all three tested pitches. The eight-node cell
load gave 3900, 3950 and 3975 N mm at 2, 1 and 0.5 mm respectively.
That load acts at the cell centre. Both conventions are useful if the
point of application is stated. The translated, off-centre pressure
test and asymmetric three-component force control check the axes.

On four prescribed fields the maximum relative difference in compliance
between PyTopo3D and a separate scikit-fem H8 assembly was below 6e-14.
These are comparisons on identical grids. See the [protocol, numbers and
reproduction commands](independent-fem.md).

## 2. A single STEP solid at two resolutions

![Four thresholded designs. Orange cells at the coarse mounting holes lack a face-connected path to the largest component.](figures/brackets.png)

The [two-bore bracket](../cad.md) has the same 100 N resultant and
2000 N mm moment about the origin in all four runs. All converged with
projection enabled. The physical filter radius is 1.5 mm. The end pad
is 1 mm deep. The mount either reserves a 1 mm layer by the grid distance
rule or uses CAD annuli of radii 2 to 3 mm. These represent different
material constraints. The grid approximation to the volume of the stock
changes with pitch. The 40% budgets are 403.2 and 396.8 mm³.

| Pitch (mm) | Mount | Reserved (mm³) | Updates | Physical / binary compliance (N mm) | Face components | Closed STL (mm³) | Error vs budget |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Layer | 128 | 211 | 1.252 / 1.245 | 11 | 378.89 | −6.03% |
| 1 | Annuli | 192 | 230 | 1.429 / 1.420 | 1 | 377.98 | −6.26% |
| 0.5 | Layer | 170 | 295 | 1.424 / 1.359 | 1 | 389.47 | −1.85% |
| 0.5 | Annuli | 154 | 233 | 1.369 / 1.327 | 1 | 389.74 | −1.78% |

On the coarse grid, the layer case has 64 cells outside the main
face-connected body. The STL itself has one positive-volume shell.
An edge contact between voxels can look connected on an isosurface.
The component count above uses **shared cell faces**. In every case
sampling the STL reproduces all thresholded cells, even when its enclosed
volume differs substantially from the cell budget.

The ranking by compliance reverses at 0.5 mm. The two definitions of
reserved material also reverse their ordering by volume. Choosing the
annuli because they connect on the coarse grid would overlook both
effects. The two finer runs pass the study screens. These data do not
establish grid convergence or resolve the physics of bolted contact.

## 3. Nine archived gallery fields

![Load nodes lost by the former smoothing default, and enclosed-volume deficits even without smoothing.](figures/gallery.png)

The input fields are the final stored physical states of [mode F](output-quality.md#automatic-load-preservation).
No optimizer was rerun in this comparison. Reanalysis on a local CUDA
device gave physical work within 2e-10 relative to the recorded values.
For Clearance, resolving the implicit clamp to available material omits
129 constrained nodes incident only on the void stiffness floor. The
original array solve and its recorded results remain the historical control.

| Field | Missing load nodes after smoothing | Missing prescribed cells after smoothing | Raw STL vs budget | Boundary interpolation vs budget |
|---|---:|---:|---:|---:|
| Vault | 96 | 80 | −1.42% | −1.54% |
| Rotor | 258 | 226 | −2.73% | −2.50% |
| Arch | 64 | 48 | −0.87% | −1.01% |
| Spire | 58 | 151 | −4.10% | −5.11% |
| Clearance | 29 | 28 | −1.68% | −1.77% |
| Portal | 300 | 386 | −2.35% | −2.79% |
| Canopy | 70 | 54 | −1.06% | −1.86% |
| Fork | 83 | 69 | −0.89% | −1.58% |
| Dome | 304 | 175 | −3.22% | −3.99% |

Five Laplacian iterations removed material incident on loaded nodes
in every case. Raw and boundary-interpolated surfaces lost zero loaded
nodes and zero prescribed cells by the same sampling test. In each
unsmoothed variant, four of nine closed volumes differ from the budget
by more than 2%. This exploratory screen measures distance from a common
target. A smaller volume can still satisfy the optimization inequality.

The nine examples are a selected gallery. These counts cannot estimate
how often the problem occurs across arbitrary engineering designs.

## 4. External candidates and a different mesh

Two GNU Octave runs supplied external Top3d fields. The first 30 × 10 × 2
case still differs in 72 of 600 cells at a density tolerance of 0.05.
This **fails** the original 2% shape gate. The second run reproduces the
same binary occupancy in both codes, with only 134 of 576 cells retained
at a 30% target. Agreement between implementations does not enforce the
volume budget after thresholding.

In a separate slotted beam, centre occupancy was unchanged while the
closed volume fell from 480 to 432 mm³ and the planar ends from 48 to
24 mm² each. With the same resultant, a uniform subdivision of the STL
tetrahedra changed compliance by 29.7%. The [independent analysis](independent-fem.md)
separates the matched H8 comparison from the unresolved tetrahedral error.

## Reproduce the figures

Use a checkout with `.[cad,gpu]`, `cadquery` and a compatible CUDA device.
Keep the `study` and `fields` directories separate. The commands below reproduce the single-update stopping rule.
Remove `--convergence-steps 1` for new runs. The nine large optimization runs may be expensive. If the
original mode F directories are already available, use them in place of
the second loop. Each must contain `report.json`, `preserved.stl` and
either `density.npy` or the original `frames.npz` with the last state.

```bash
for pitch in 1 0.5; do
  python examples/14_cad_bracket.py --pitch "$pitch" --gpu --assembled --convergence-steps 1 --out "study/refinement/$pitch/adjacent"
  python examples/14_cad_bracket.py --pitch "$pitch" --gpu --assembled --convergence-steps 1 --collars --out "study/refinement/$pitch/collars"
done
for name in vault rotor bow spire channel portal canopy fork dome; do
  python scripts/verify_output.py "$name" F "fields/$name" --preserve-boundaries --gpu --assembled --convergence-steps 1
done
python scripts/check_gallery.py fields study/gallery --gpu --assembled
python scripts/plot_research.py study figures
```

Use `python -m scripts.replay_study study` from the repository root
to check saved reports recursively. The replay checks the problem ID,
recorded backend, flags, connectivity, work and STL volume. It requires
the original solver family for each case, including CUDA for GPU data.
Use a single case directory to limit the check. For a separate
comparison on a different backend, load `problem.json` and
`density.npy` from the same directory and pass the saved STL path to
`topo.evaluate`. A saved external field carries no solver stop reason.
