"""Optional process-level memory sampling for the scenario benchmarks."""

import os
import threading
from contextlib import contextmanager


@contextmanager
def sample_memory(indices, metal, interval=0.02):
    """Report observed peaks, not allocator reservations or a guaranteed upper bound."""
    stats = dict(interval_s=interval, samples=0, peak_bytes={}, other_compute=False)
    if metal:
        import torch

        stats["source"] = "torch.mps.driver_allocated_memory"

        def sample():
            return {"mps": torch.mps.driver_allocated_memory()}
    else:
        import cupy as cp

        try:
            import pynvml as nv
        except ImportError:
            yield {"unavailable": "Install nvidia-ml-py for process VRAM sampling"}
            return
        try:
            nv.nvmlInit()
        except nv.NVMLError as exc:
            yield {"unavailable": str(exc)}
            return
        stats["source"] = "NVML compute process"
        try:
            handles = {i: nv.nvmlDeviceGetHandleByPciBusId(cp.cuda.Device(i).pci_bus_id)
                       for i in indices}
        except nv.NVMLError as exc:
            nv.nvmlShutdown()
            yield {"unavailable": str(exc)}
            return

        def sample():
            usage = {}
            for i, handle in handles.items():
                for proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                    if proc.pid == os.getpid():
                        if proc.usedGpuMemory is None:
                            raise RuntimeError("Per-process memory unavailable")
                        usage[i] = proc.usedGpuMemory
                    else:
                        stats["other_compute"] = True
            return usage

    done = threading.Event()

    def take():
        try:
            for device, size in sample().items():
                peaks = stats["peak_bytes"]
                peaks[device] = max(peaks.get(device, 0), size)
            stats["samples"] += 1
        except Exception as exc:
            # A missing counter must be visible, without losing the solve itself.
            stats["unavailable"] = str(exc)
            done.set()

    def collect():
        while not done.wait(interval):
            take()

    worker = threading.Thread(target=collect, daemon=True)
    try:
        take()
        worker.start()
        yield stats
    finally:
        done.set()
        worker.join()
        take()
        if not metal:
            nv.nvmlShutdown()
        if not stats["peak_bytes"]:
            stats.setdefault("unavailable", "No memory sample for this process")
