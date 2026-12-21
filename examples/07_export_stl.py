"""Extract an unsmoothed isosurface in grid units and write a new STL."""

from pathlib import Path
import pytopo3d as topo

rho, info = topo.top3d(12, 4, 6, 0.4, 3.0, 1.5, 0.5, return_info=True)
mesh = topo.voxel_to_stl(rho, level=0.5, smooth_mesh=False)
print(info)
print("Watertight:", mesh.is_watertight, "Bounds:", mesh.bounds)
with Path("cantilever.stl").open("xb") as stream:
    stream.write(mesh.export(file_type="stl"))
