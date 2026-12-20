"""A small 3D cantilever. Run after installing pytopo3d with pip."""

import pytopo3d as topo

rho, info = topo.top3d(
    nelx=12,
    nely=4,
    nelz=6,
    volfrac=0.4,
    penal=3.0,
    rmin=1.5,
    disp_thres=0.5,
    return_info=True,
)
# The solver returns physical densities indexed by [y, x, z].
assert rho.shape == (4, 12, 6)
assert info["volume_fraction"] <= 0.405
print(info)
