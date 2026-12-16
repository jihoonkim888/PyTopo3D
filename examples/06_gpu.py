"""Compare CPU and actual CUDA paths after three updates."""

import numpy as np
from pytopo3d.core.optimizer import top3d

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
cpu, a = top3d(**case)
gpu, b = top3d(**case, use_gpu=True)
if "CuPy" not in b["solver"]:
    raise RuntimeError("A CUDA device and compatible CuPy installation are required")
print(a, b)
print("Maximum absolute density difference:", np.max(np.abs(cpu - gpu)))
np.testing.assert_allclose(cpu, gpu, atol=0.002, rtol=0)
