"""Optional instrumentation for the scenario runner. No barriers in ordinary solves."""

from collections import Counter
from contextvars import ContextVar
from threading import Lock
from time import perf_counter


current = ContextVar("pytopo3d_profile", default=None)


def measure(phase, operation, /, *args, **kwargs):
    profile = current.get()
    if profile is None:
        return operation(*args, **kwargs)
    return profile.call(phase, operation, *args, **kwargs)


class Profile:
    """Inclusive wall times. Nested calls and workers on different devices overlap."""

    def __init__(self, synchronize=None):
        self.sync = synchronize
        self.lock = Lock()
        self.seconds, self.calls, self.bytes = Counter(), Counter(), Counter()
        self.array_bytes = Counter()
        self.rhs = {}

    def __enter__(self):
        self.token = current.set(self)
        return self

    def __exit__(self, *exc):
        current.reset(self.token)

    def barrier(self):
        if self.sync is not None:
            start = perf_counter()
            self.sync()
            with self.lock:
                self.seconds["synchronize"] += perf_counter() - start
                self.calls["synchronize"] += 1

    def call(self, phase, operation, /, *args, **kwargs):
        self.barrier()
        start = perf_counter()
        result = operation(*args, **kwargs)
        self.barrier()
        elapsed = perf_counter() - start
        with self.lock:
            self.seconds[phase] += elapsed
            self.calls[phase] += 1
            if phase in ("to_device", "to_host"):
                self.bytes[phase] += result.nbytes
        return result

    def right_hand_sides(self, keys, names, loads, starts, residuals):
        for (kind, key), name, load, start, residual in zip(keys, names, loads, starts, residuals, strict=True):
            row = self.rhs.setdefault((kind, key, name), dict(
                kind=kind, key=key, case=name, solves=0, warm_starts=0, zero=0, max_residual=0.0, peak_load=0.0
            ))
            peak = float(abs(load).max())
            row["solves"] += 1
            row["warm_starts"] += int(start is not None)
            row["zero"] += int(peak == 0)
            row["peak_load"] = max(peak, row["peak_load"])
            row["max_residual"] = max(float(residual), row["max_residual"])

    def arrays(self, name, arrays):
        # Logical sizes can overlap (a displacement also seeds the next solve).
        size = sum(a.nbytes for a in arrays if a is not None)
        self.array_bytes[name] = max(self.array_bytes[name], size)

    def result(self):
        return dict(inclusive_s=dict(self.seconds), calls=dict(self.calls),
                    transfer_bytes=dict(self.bytes), rhs=list(self.rhs.values()),
                    max_array_bytes=dict(self.array_bytes))
