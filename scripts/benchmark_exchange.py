"""Two-device transport probe. No distributed elasticity solve is performed."""

import json
from time import perf_counter_ns

import numpy as np


def time_us(operation, repeats=100):
    for _ in range(10):
        operation()
    samples = []
    for _ in range(repeats):
        t = perf_counter_ns()
        operation()
        samples.append((perf_counter_ns() - t) / 1000)
    return float(np.median(samples))


def run():
    import cupy as cp

    rt = cp.cuda.runtime
    if rt.getDeviceCount() < 2:
        raise RuntimeError("Expose two CUDA devices on the same host")
    devices = (cp.cuda.Device(0), cp.cuda.Device(1))
    peer = all(rt.deviceCanAccessPeer(i, 1 - i) for i in range(2))
    tx, rx = [], []
    # One x boundary of the 232 x 160 x 156 mount, three displacement components.
    shape = (157, 161, 3)
    for i, device in enumerate(devices):
        with device:
            if peer:
                rt.deviceEnablePeerAccess(1 - i)
            tx.append(cp.full(shape, 1.0 + i, dtype=cp.float64))
            rx.append(cp.zeros_like(tx[-1]))
            device.synchronize()

    def exchange():
        # A blocking copy each way. CUDA may stage through host memory.
        for i in range(2):
            rt.memcpyPeer(rx[1 - i].data.ptr, 1 - i, tx[i].data.ptr, i, tx[i].nbytes)
        for device in devices:
            device.synchronize()

    def scalar():
        # Deliberately simple host-mediated reduction and broadcast.
        total = sum(float(v[0, 0, 0]) for v in tx)
        for i, device in enumerate(devices):
            with device:
                rx[i][0, 0, 0] = total
                device.synchronize()

    halo = time_us(exchange)
    for i in range(2):
        with devices[i]:
            np.testing.assert_array_equal(cp.asnumpy(rx[i]), 2 - i)
    reduction = time_us(scalar)
    for i in range(2):
        with devices[i]:
            assert float(rx[i][0, 0, 0]) == 3
    print(
        json.dumps(
            {
                "peer_access": peer,
                "bytes_each_way": tx[0].nbytes,
                "exchange_us": halo,
                "host_scalar_sum_and_broadcast_us": reduction,
            }
        )
    )


if __name__ == "__main__":
    run()
