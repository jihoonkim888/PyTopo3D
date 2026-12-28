"""Optional fine-grid Jacobi smoothing on Apple GPUs.

Only approximate multigrid corrections travel through Metal. The coarse solve,
outer CG iteration, equilibrium residual and element energies stay in float64.
"""

from functools import lru_cache
from threading import Lock

import numpy as np

from ._timing import current


# The same local node order as lk_H8. One thread per node gathers the
# neighbouring cell contributions without atomics. Damping is zero on
# restrained components, including individual rollers on interior nodes.
_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
kernel void h8(device float *res, device const float *u, device const float *e,
               device const float *k, device const int *dims,
               device const float *rhs, device const float *d,
               constant float &step, uint idx [[thread_position_in_grid]]) {
    const int X=dims[0], Y=dims[1], Z=dims[2], N=(X+1)*(Y+1)*(Z+1);
    int i=int(idx);
    if(i>=N) return;
    int3 pos=int3(i%(X+1), (i/(X+1))%(Y+1), i/((X+1)*(Y+1)));
    float3 total(0.0f);
    const int3 v[8]={int3(0,0,0),int3(1,0,0),int3(1,1,0),int3(0,1,0),int3(0,0,1),int3(1,0,1),int3(1,1,1),int3(0,1,1)};
    for(int a=0;a<8;++a){
        const int3 c=pos-v[a];
        if(any(c<0) || any(c>=int3(X,Y,Z))) continue;
        float3 f(0.0f);
        for(int b=0;b<8;++b){
            const int3 p=c+v[b];
            int n=p.x+(X+1)*(p.y+(Y+1)*p.z);
            for(int t=0;t<3;++t){
                int off=72*a+3*b+t;
                f+=float3(k[off],k[off+24],k[off+48])*u[n+N*t];
            }
        }
        total+=f*e[c.x+X*(c.y+Y*c.z)];
    }
    for (int a=0; a<3; ++a) {
        const int j=i+N*a;
        float r=rhs[j]-total[a];
        res[j]=step==0.0f ? r : u[j]+step*d[j]*r;
    }
}
"""


@lru_cache(maxsize=1)
def _shader():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("Metal smoothing requires PyTorch with MPS support") from exc
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("Metal smoothing needs an available Apple GPU and torch.mps.compile_shader")
    return torch, torch.mps.compile_shader(_SOURCE)


def smoother(system):
    """Return a factory for one hierarchy. Multiple CPU load threads share an MPS stream."""
    torch, shader = _shader()
    if system.F.size >= 2**31:
        raise ValueError("Grid exceeds Metal index limits")
    nodes = system.F.size // 3
    lock = Lock()
    profile = current.get()  # CPU load threads share this profiler and the stream lock.

    def gpu(array):
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        return tensor.to("mps") if profile is None else profile.call("to_device", tensor.to, "mps")

    def host(tensor):
        value = tensor.cpu() if profile is None else profile.call("to_host", tensor.cpu)
        return value.numpy().astype(float)

    K = gpu(system.K)
    dims = torch.tensor(system.shape[::-1], dtype=torch.int32, device="mps")

    def prepare(E, d, P, R, below):
        weights, diagonal = gpu(E), gpu(d)

        def apply(r):
            # Normalization also protects very small adjoint loads.
            peak = float(np.abs(r).max())
            if peak == 0:
                return np.zeros_like(r)
            if not np.isfinite(peak):
                raise FloatingPointError("Nonfinite residual in Metal smoother")

            def step(u, factor):
                out = torch.empty_like(u)
                shader.h8(out, u, weights, K, dims, rhs, diagonal, factor, threads=nodes)
                return out

            with lock:
                rhs = gpu(r / peak)
                x = step(diagonal * rhs, 4.0)
                residual = host(step(x, 0.0))
            correction = P @ below(R @ residual)
            with lock:
                x = step(x + gpu(correction), 4.0)
                result = host(step(x, 1.0))
            if not np.isfinite(result).all():
                raise FloatingPointError("Nonfinite Metal correction")
            return peak * result

        return apply

    return prepare
