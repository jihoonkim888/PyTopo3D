"""Replace the default nodal load with a total unit load on a tip patch."""

import numpy as np
import pytopo3d as topo

nx, ny, nz = 12, 4, 6
force = np.zeros((ny, nx, nz, 3))
force[:, -1, 0, 2] = -1.0 / ny  # [y, x, z, component], 2 denotes Fz
# Each loaded cell distributes its force equally to its eight corner nodes.
rho, info = topo.top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5, force_field=force, return_info=True)
np.testing.assert_allclose(force.sum(axis=(0, 1, 2)), [0, 0, -1])
print(info)
