"""Mount the beam on two fully fixed strips at the left end."""

import numpy as np
from pytopo3d.core.optimizer import top3d

nx, ny, nz = 12, 4, 6
fixed = np.zeros((ny, nx, nz), dtype=bool)
fixed[:, 0, 0] = True
fixed[:, 0, -1] = True
# All corner nodes of each selected cell are fixed in x, y and z.
rho, info = top3d(nx, ny, nz, 0.4, 3.0, 1.5, 0.5, support_mask=fixed, return_info=True)
print(info)
