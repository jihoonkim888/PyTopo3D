"""Keep a rectangular through-hole empty during optimization."""

import numpy as np
import pytopo3d as topo

nx, ny, nz = 12, 4, 6
void = np.zeros((ny, nx, nz), dtype=bool)
void[:, 5:7, 2:4] = True  # full width along y
rho, info = topo.top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5, obstacle_mask=void, return_info=True)
assert not rho[void].any()
np.testing.assert_allclose(rho[~void].mean(), info["volume_fraction"])
print(info)
