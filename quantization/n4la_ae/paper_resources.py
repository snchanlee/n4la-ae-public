"""Capacity estimates and batch probe ceilings for the paper runner."""

import math
import shutil
from pathlib import Path

GIB = 1 << 30


def memory_snapshot(root=Path("/sys/fs/cgroup")):
    """Retain all potentially live file pages; discount clean unmapped cache only."""
    if not all(
        (root / name).is_file()
        for name in ("memory.max", "memory.stat", "memory.current", "memory.events")
    ):
        return None
    raw = (root / "memory.max").read_text().strip()
    stat = {
        line.split()[0]: int(line.split()[1])
        for line in (root / "memory.stat").read_text().splitlines()
    }
    current = int((root / "memory.current").read_text())
    protected = sum(
        stat.get(k, 0)
        for k in ("file_mapped", "file_dirty", "file_writeback", "shmem", "unevictable")
    )
    retained = max(
        current - max(0, stat.get("file", 0) - protected),
        stat.get("anon", 0) + stat.get("kernel", 0) + protected,
    )
    events = {
        line.split()[0]: int(line.split()[1])
        for line in (root / "memory.events").read_text().splitlines()
    }
    return dict(
        current=current,
        retained=retained,
        limit=None if raw == "max" else int(raw),
        stat=stat,
        events=events,
        ancestor_visibility="namespace-visible cgroup only",
    )


class ResourceBusy(ValueError):
    """The declared phase fits this host after active resource use subsides."""


def check_memory_budget(requested_gib, snapshot):
    """Check an explicitly requested RAM reservation against available bytes."""
    gib = float(requested_gib)
    if not math.isfinite(gib) or gib <= 0:
        raise ValueError("Host-memory budget must be finite and positive")
    budget = int(gib * GIB)
    if snapshot and snapshot["limit"] is not None:
        limit = snapshot["limit"]
        if budget > limit:
            raise ValueError("Host-memory budget exceeds cgroup capacity")
        if budget > limit - snapshot["retained"]:
            raise ResourceBusy(
                "Insufficient available cgroup RAM for the requested budget"
            )
    host = {
        key: int(value.split()[0]) * 1024
        for key, value in (
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        if key in ("MemTotal", "MemAvailable")
    }
    if budget > host["MemTotal"]:
        raise ValueError("Host-memory budget exceeds host capacity")
    if budget > host["MemAvailable"]:
        raise ResourceBusy("Insufficient available host RAM for the requested budget")
    return budget


def disk_budget(path, additional):
    """Compare projected writes with space available to this user on the destination."""
    parent = Path(path).resolve()
    while not parent.exists():
        parent = parent.parent
    usage = shutil.disk_usage(parent)
    if additional > usage.free or usage.free == 0:
        raise ValueError(
            f"Insufficient disk space on {parent}: need {additional:,} bytes, "
            f"{usage.free:,} bytes available"
        )
    return usage


def batch_limit(value):
    """Accept an integer ceiling or the adaptive default."""
    if value == "auto":
        return value
    if isinstance(value, bool) or not str(value).isdigit() or int(value) < 1:
        raise ValueError("batch_size must be auto or a positive integer")
    return int(value)


def quality_batch_caps(limit, free_bytes, family):
    """Leave room for weights. The backend probes again with the model loaded."""
    if limit != "auto":
        return limit, limit
    free_gib = min(free_bytes) / GIB
    tiers = ((140, 32), (75, 16), (40, 8), (24, 4), (0, 1))
    ceiling = next(cap for gib, cap in tiers if free_gib >= gib)
    # The existing Nemotron hybrid PPL backend caps its probe at eight.
    return min(8, ceiling) if family == "nemotron" else ceiling, ceiling


def spr_work_gib(weights, *, reasoning=False):
    """Estimate work volume for temporary files and native/fused exports."""
    return math.ceil(weights * (3 if reasoning else 2) / GIB) + 8


def stage_disk_gib(checkpoint, phase, *, reasoning=False):
    """Estimate additional work volume from original checkpoint bytes."""
    if phase != "generate":
        return 0
    path = Path(checkpoint)
    files = [path] if path.is_file() else path.rglob("*.safetensors")
    weights = sum(file.stat().st_size for file in files if file.is_file())
    return spr_work_gib(weights, reasoning=reasoning)
