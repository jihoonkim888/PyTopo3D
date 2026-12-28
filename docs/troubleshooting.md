# Troubleshooting a solve

| Symptom | First check | Action |
|---|---|---|
| Unexpected keyword or return type | Print `importlib.metadata.version("pytopo3d")` and `pytopo3d.__file__` after importing both modules | Use the [0.8.0 instructions](quickstart.md) in the active interpreter. A checkout can shadow an installed release. |
| Cannot find main.py | Was only the wheel installed? | Use the Python package directly or run the CLI from a checkout. |
| Mask shape error | Compare `inside.shape` to the requested grid | Derive `ny, nx, nz = inside.shape`. Arrays use y first, vectors x first. |
| Excluded load or empty support | Draw the problem with [`topo.draw(problem)`](drawing.md) or plot mask slices | Ensure the supports and loads match the actual design domain. Do not silently fall back to another problem. |
| GPU solver unavailable | Check CuPy and device visibility in the same interpreter | Run [the GPU check](../examples/06_gpu.py). Use `--acceleration cpu` or set `use_gpu=False` for CPU execution. |
| Failed solve | Inspect the chained exception, effective loads, force scale and disconnected components | Keep the original configuration and snapshots. Label any changed run separately. |
| Solids exceed the budget | Compare the union of load, support and manual pads with the allowed material | Check the force footprint and the intended mounting areas. Use the [migration guide](verification/migration.md) for historical runs. |
| Converged with a disconnected output | Inspect final `connectivity` and the actual STL | Recheck force locations, exclusions and filter capacity. Record changed pads or a new grid as a separate experiment. |
| A drawing in a notebook does not turn | Is the notebook trusted, and does the browser offer WebGL 2? | Trust the notebook or run the cell again. `topo.draw(...).save("design.html")` writes a page of its own. |
| No surface at the requested level | Inspect the density range, stop reason and padding | Check that the field crosses the threshold. Keep the original array. |
| Memory pressure | Inspect voxel counts, filter radius, history frequency and `info["solver"]` | A direct solver needs far more memory than the default [matrix-free one](matrix-free.md). Drop `matrix_free=False` or `--assembled`. Record any lower resolution as a new experiment. |
| Matrix-free CG stalled | Look for loaded parts that hang in void and for extreme load or stiffness scales | Repeat the run with `matrix_free=False` or `--assembled` to use the direct solver, and [report the case](https://github.com/jihoonkim888/PyTopo3D/issues). |

For changes in masks, exported coordinates or saved histories, see
[the migration guide](verification/migration.md).
