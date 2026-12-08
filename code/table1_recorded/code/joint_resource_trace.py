"""Resource records written into the same Archive as accuracy and calibration."""
from collections import Counter
from contextlib import contextmanager
import time

import torch
from torch.utils.flop_counter import flop_registry
from torch.utils._python_dispatch import TorchDispatchMode


ACTIVE = None


class GlobalOperatorCounter(TorchDispatchMode):
    """Use PyTorch's registered counting formulas without module hooks.

    Only global phase totals are required. ModuleTracker registers autograd
    hooks to attribute totals by module, which is unnecessary for this trace.
    """
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        packet = func.overloadpacket
        formula = flop_registry.get(packet)
        if formula is not None:
            self.counts[packet] += formula(*args, **kwargs, out_val=output)
        return output


class ResourceTrace:
    def __init__(self, archive, device):
        self.archive = archive
        self.device = device
        self.counter = GlobalOperatorCounter()
        self.rows = []

    def mark(self, name=None):
        torch.cuda.synchronize(self.device)
        ended = time.perf_counter()
        counts = self.counter.counts
        current = Counter({str(op): int(count) for op, count in counts.items()})
        if self.rows and self.rows[-1]["phase"] == name:
            raise ValueError(f"Duplicate resource phase {name}")
        if hasattr(self, "phase"):
            delta = current - self.counts
            row = {
                "phase": self.phase,
                "start_unix_ns": self.started_wall,
                "end_unix_ns": time.time_ns(),
                "synchronized_wall_seconds": ended - self.started,
                "peak_allocated_MiB": torch.cuda.max_memory_allocated(self.device) / 1024**2,
                "peak_reserved_MiB": torch.cuda.max_memory_reserved(self.device) / 1024**2,
                "operator_FLOPs": dict(sorted(delta.items())),
                "covered_FLOPs": sum(delta.values()),
            }
            self.rows.append(row)
            self.archive.emit("resource_phases", row)
        if name is not None:
            torch.cuda.reset_peak_memory_stats(self.device)
            self.phase = name
            self.counts = current
            self.started_wall = time.time_ns()
            self.started = time.perf_counter()

    def summary(self, phases):
        selected = [row for row in self.rows if row["phase"] in phases]
        if len(selected) != len(phases):
            raise ValueError(f"Missing or repeated resource phase: {phases}")
        return {
            "phases": phases,
            "synchronized_segment_seconds": sum(row["synchronized_wall_seconds"] for row in selected),
            "elapsed_between_boundary_timestamps_seconds": (
                selected[-1]["end_unix_ns"] - selected[0]["start_unix_ns"]
            ) / 1e9,
            "peak_allocated_MiB": max(row["peak_allocated_MiB"] for row in selected),
            "peak_reserved_MiB": max(row["peak_reserved_MiB"] for row in selected),
            "covered_FLOPs": sum(row["covered_FLOPs"] for row in selected),
            "counter": "PyTorch flop_registry formulas, global TorchDispatchMode instrumentation",
            "complete_operator_coverage_claimed": False,
            "timing_includes_in_run_logging_and_counter_overhead": True,
        }


@contextmanager
def recording(archive, device, enabled):
    global ACTIVE
    if not enabled:
        yield None
        return
    if ACTIVE is not None:
        raise RuntimeError("Resource trace is already active")
    trace = ResourceTrace(archive, torch.device(device))
    ACTIVE = trace
    try:
        torch.cuda.set_device(trace.device)
        with trace.counter:
            trace.mark("setup_and_fp_validation")
            try:
                yield trace
            finally:
                trace.mark()
    finally:
        ACTIVE = None


def mark(name):
    if ACTIVE is not None:
        ACTIVE.mark(name)
