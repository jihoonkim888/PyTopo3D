"""Compare CPU and actual CUDA paths after three updates."""

import numpy as np
import pytopo3d as topo

case = dict(
    nelx=12,
    nely=4,
    nelz=6,
    volfrac=0.4,
    penal=3.0,
    rmin=1.5,
    disp_thres=0.5,
    maxloop=3,
    tolx=0.0,
    return_info=True,
)
cpu, a = topo.top3d(**case, use_gpu=False)
gpu, b = topo.top3d(**case, use_gpu=True)
if "matrix-free" not in b["solver"]:
    raise RuntimeError("Expected the default matrix-free CUDA solver")
print(a, b)
print("Maximum absolute density difference:", np.max(np.abs(cpu - gpu)))
np.testing.assert_allclose(cpu, gpu, atol=0.002, rtol=0)
