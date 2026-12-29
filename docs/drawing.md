# Draw a problem and its design as PNG, HTML or GIF

`topo.draw` shows what you asked for and what the optimizer found in one
picture. Lines are given. Shade is found.

## Check the problem before you solve it

```python
import numpy as np
import pytopo3d as topo

problem = topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=0.4)
duct = np.zeros(problem.domain.shape, bool)
duct[:, 5:7, 2:4] = True
problem.exclude(duct)
topo.draw(problem)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/drawing-problem-dark.png">
  <img src="../assets/drawing-problem.png" width="838" alt="A long box in light grey lines. Its left face is held, a row of arrows pulls down along the lower right edge, and a dashed box in the middle marks the duct to keep empty.">
</picture>

A Drawing shows itself as the last line of a notebook cell. Drag it to
turn it and double-click to return. The marks come from the resolved
arrays, so you see the problem the solver will get. A problem with no load
or support yet can be drawn too.

## Draw a design

```python
settings = topo.OptimizationSettings(save_history=True, history_frequency=1)
result = topo.optimize(problem, settings)
result.draw()
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/drawing-design-dark.png">
  <img src="../assets/drawing-design.png" width="838" alt="The optimized cantilever in shaded grey with thin contour lines, on the same supports and loads. The dashed duct stays empty.">
</picture>

A saved history adds **replay** to the caption. It shows the conditions,
fills the space, runs through the updates as lines and lets the shade rise
once the run has ended. In between the picture blends neighbouring states,
while the caption names saved updates only.

For arrays from `top3d` or from another method, pass the problem as well.

```python
rho, info = topo.top3d(12, 4, 6, 0.4, 3.0, 1.5, 0.5, return_info=True)
beam = topo.Problem.from_cells(topo.Box(12, 4, 6), volume_fraction=0.4)
topo.draw(beam, rho, info=info)
topo.draw(beam, np.full(rho.shape, 0.6))  # an external density has no update count
```

`info` adds the stop reason, the projection and the history to the
drawing. Give `Problem.from_cells` the same `force_field`, `support_mask`
and `solid_mask` as the solve, and `topo.Grid(~obstacle_mask)` as its
domain if cells were excluded.

## Read the marks

| Mark | Meaning |
|---|---|
| Thick line with hatching beyond it | A held face, edge or point. A thin outline shows the whole face. |
| Hatched block | Cells held all over, or the wall of a held hole or slope |
| Small axes beside a support | It holds only the translations they name. Small circles mean that it slides. |
| Arrow | A load. The head touches the part where the load pushes. The tail touches it where the load pulls or acts along a face. |
| Curved arrow | A torque. It turns the outlined cells the way it points. One that stands on a face like an arch tilts that face. |
| Thick line through a row of arrows | A load along an edge or a strip |
| Thin outline around an arrow or several | The loaded cells of a face. Loads that touch have one line between them. |
| Dashed line | A region to keep empty |
| White block | Cells kept solid, as long as there is no design. Those right under an arrow are left out. |
| Light grey line | The design space. Before there is a design its hidden edges show as well, lighter still. |
| Any other mark in grey | It lies behind the design space, or behind the design |

Arrows show directions. Their length does not show the size of a force,
and one arrow can stand for many nodes. Where a force acts on the same flat
face as a torque, one arrow at the middle stands for it, unless there is a
hole. An arrow that leans can point two ways in a single view. Turn the
drawing, or pass another `view`.

Several loads on the same cells crowd the picture. If they belong to different
cases, `case` shows one at a time. Loads that touch and point the same way look
like one. A load only one or two cells wide may not show among others. Between
sloped or round faces with loads of their own, an edge can still look loaded.

A torque is a curved arrow as long as it comes from `problem.torque` and nobody
changes the array of forces by hand afterwards. Forces that you write into an array
yourself are told apart by their directions. Where they turn from node to node on a
flat face, evenly spread arrows show them.

The caption counts connected groups of loaded or held nodes. The nodes of
one torque are one group. Round and slanted outlines are evened out by less
than one cell. The solver keeps the cells.

Contour lines on the design join points of equal height, as on a map.
They are a round number of cells apart, chosen to suit the picture. The
shade comes from a lamp at the upper left of the first view. Neither
shows density or stress.

## Save a file

```python
drawing = result.draw(theme="dark")
drawing.save("design.png")           # 1676 x 880 pixels
drawing.save("poster.png", scale=6)  # 5028 x 2640 pixels
drawing.save("design.html")          # turns in any browser, needs no network
drawing.save("run.gif", fps=10)      # one saved state per frame
```

| Option of `topo.draw` | Default | Meaning |
|---|---|---|
| `info` | None | Dictionary from `top3d` for an array design |
| `view` | (-55, 28) | Azimuth and elevation of the viewer in degrees. Azimuth 0 looks from positive x, 90 from positive y. |
| `theme` | "auto" | "light", "dark", or automatic. The notebook and the page then follow their surroundings, and pictures are light. |
| `case` | None | Name of a [load case](loads-and-limits.md) to show alone. By default the loads of all cases are drawn. |

`Result.draw` takes the same options. A GIF needs `save_history=True` and
shows at most 50 states unless you raise `frames`. A PNG needs about 2.5 GB
of memory at `scale=6` and 4.5 GB at 8, the largest.

## The picture is not the STL

The drawing interpolates the density between cell centres, cuts it at 0.5
and ends it at the faces of the design space. The exported STL is
interpolated towards empty cells around that space. Its surface ends up to
half a cell inside those faces, further in where the outer cells are less
dense, and its edges are cut off. On coarse grids the difference is large.

| Design | Material (cells) | Inside the drawing | Inside the STL |
|---|---:|---:|---:|
| Cantilever, 12 × 4 × 6 | 115.2 | 113.2 | 77.2 |
| Vault, 64 × 64 × 32 | 18,350 | 18,230 | 18,028 |

A projected result is drawn from the density before the projection. Both
pass 0.5 between the same cells, and the earlier one has no steps. Cells
in a held block do no work and are often empty in the density. The block
covers them.

Use the picture to judge a shape and the STL to check it. `topo.evaluate`
and [the output checks](verification/output-quality.md) work on the
density and the file.

## Large grids

Files use the full grid up to 256 cells along a side and block averages
beyond. The notebook and the page use up to 96 cells, and the moving part
of a replay no more than 24,000 cells in all. For the packaged problems a
page takes up to 1.2 MB, and up to 3.5 MB with a replay. A history keeps
every saved state in memory. Raise `history_frequency` for large runs.

Of loads, supports, passages and kept regions at most 200 each are drawn,
the largest ones. The caption counts them all.

We tested the notebook view in JupyterLab 4.7 with Chromium, also after
reopening a saved notebook and with twenty drawings on one page. A
notebook that is not trusted runs no scripts and shows the still picture
with its caption.
