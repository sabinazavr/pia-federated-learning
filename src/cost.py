"""Communication estimates, phase timings, and hardware context for cost comparisons
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

INDEX_BYTES = 4


# communication estimates

@dataclass
class CommunicationCost:
    """estimated update payload for one client in one round"""

    params_total: int          # full parameter count used as the dense baseline
    params_shared: int         # coordinates counted in the modeled payload
    bytes_shared: int          # estimated value bytes plus indices in sparse mode
    sparse: bool = False

    @property
    def shared_fraction(self) -> float:
        """fraction of dense-model coordinates counted as shared, or zero for an empty baseline"""
        return self.params_shared / self.params_total if self.params_total else 0.0

    @property
    def bytes_total(self) -> int:
        return self.params_total * 4

    @property
    def byte_fraction(self) -> float:
        """Return payload bytes relative to the four-byte dense-model baseline

        Sparse payloads include indices, so the byte fraction can exceed the
        coordinate fraction and may exceed one
        Return zero when the baseline parameter count is zero
        """
        return self.bytes_shared / self.bytes_total if self.params_total else 0.0

    def to_dict(self) -> dict:
        return {
            "params_total": self.params_total,
            "params_shared": self.params_shared,
            "bytes_shared": self.bytes_shared,
            "bytes_total": self.bytes_total,
            "shared_fraction": round(self.shared_fraction, 6),
            "byte_fraction": round(self.byte_fraction, 6),
            "sparse": self.sparse,
        }


def measure_communication(
    shared: Sequence[np.ndarray],
    params_total: int,
    sparse: bool = False,
    itemsize: int = 4,
) -> CommunicationCost:
    """Estimate a shared update's payload relative to the full parameter count
    """
    if params_total <= 0:
        raise ValueError("params_total must be positive")

    if sparse:
        n = int(sum(int(np.count_nonzero(a)) for a in shared))
        nbytes = n * (itemsize + INDEX_BYTES)
    else:
        n = int(sum(int(np.asarray(a).size) for a in shared))
        nbytes = n * itemsize

    return CommunicationCost(
        params_total=int(params_total),
        params_shared=n,
        bytes_shared=nbytes,
        sparse=sparse,
    )


# elapsed time

PHASES = (
    "local_train",       # accumulated local-training durations across recorded calls
    "federation",        # complete federation execution
    "shadow_harvest",    # labelled shadow-update collection
    "attack_train",      # attack-classifier fitting
    "leakage_probe",     # layer ranking for the selective-sharing mitigation
)


@dataclass
class Timings:
    """Accumulate elapsed seconds and measurement counts by phase

    Use time() around a block or add() for a duration measured elsewhere
    The context manager records elapsed time even if the block raises
    """

    seconds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @contextmanager
    def time(self, phase: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.seconds[phase] = self.seconds.get(phase, 0.0) + elapsed
            self.counts[phase] = self.counts.get(phase, 0) + 1

    def add(self, phase: str, elapsed: float) -> None:
        self.seconds[phase] = self.seconds.get(phase, 0.0) + elapsed
        self.counts[phase] = self.counts.get(phase, 0) + 1

    def to_dict(self) -> dict:
        return {
            "seconds": {k: round(v, 6) for k, v in self.seconds.items()},
            "counts": dict(self.counts),
        }


def relative_overhead(run: dict, baseline: dict) -> dict:
    """Return per-phase timing ratios relative to a baseline, rounded to four decimals

    Pass phase-to-seconds mappings, such as Timings.seconds
    A ratio of 1.0 means equal duration and 1.2 means 20% longer
    Return None for a missing phase value or a zero baseline duration
    """
    out: dict[str, float | None] = {}
    for phase in set(run) | set(baseline):
        base = baseline.get(phase)
        this = run.get(phase)
        out[phase] = round(this / base, 4) if base and this is not None else None
    return out



@dataclass
class RunContext:
    """Host, configured GPU identity, and a snapshot of listed compute processes
    """

    hostname: str = ""
    booked_gpu: int | None = None
    cuda_visible_devices: str | None = None
    device_name: str | None = None
    contending_processes: int = 0
    contended: bool = False

    @classmethod
    def capture(cls) -> "RunContext":
        booked = os.environ.get("PIAFL_BOOKED_GPU")
        booked_i = int(booked) if booked and booked.isdigit() else None
        ctx = cls(
            hostname=socket.gethostname(),
            booked_gpu=booked_i,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        if booked_i is not None:
            ctx.device_name = _nvidia_query("name", booked_i)
            others = _compute_apps(booked_i)
            ctx.contending_processes = others
            ctx.contended = others > 0
        return ctx

    def to_dict(self) -> dict:
        return {
            "hostname": self.hostname,
            "booked_gpu": self.booked_gpu,
            "cuda_visible_devices": self.cuda_visible_devices,
            "device_name": self.device_name,
            "contending_processes": self.contending_processes,
            "contended": self.contended,
        }


def _nvidia_query(field_name: str, gpu_index: int) -> str | None:
    """query a GPU field with nvidia-smi, returning None for empty output or failure"""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field_name}", "--format=csv,noheader",
             f"--id={gpu_index}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _compute_apps(gpu_index: int) -> int:
    """Count nonempty PID lines returned by nvidia-smi for the requested GPU

    Return zero if the query fails, so zero does not establish that the GPU is idle
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader",
             f"--id={gpu_index}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return len([ln for ln in out.stdout.splitlines() if ln.strip()])
    except Exception:
        return 0


# cost record

@dataclass
class RunCost:
    """communication estimate, timings, and context serialized into a run's cost block"""

    communication: CommunicationCost | None = None
    timings: Timings = field(default_factory=Timings)
    context: RunContext = field(default_factory=RunContext)

    def to_dict(self) -> dict:
        return {
            "communication": self.communication.to_dict() if self.communication else None,
            "timings": self.timings.to_dict(),
            "context": self.context.to_dict(),
        }
