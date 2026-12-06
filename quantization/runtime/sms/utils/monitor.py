"""Lightweight runtime resource monitoring for long SMS jobs."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time
from typing import Dict, Iterable, Optional


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path) as f:
            raw = f.read().strip()
        if raw == "max":
            return None
        return int(raw)
    except OSError:
        return None
    except ValueError:
        return None


def _read_proc_status() -> Dict[str, int]:
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
                    key, val, *_ = line.split()
                    out[key.rstrip(":").lower() + "_kb"] = int(val)
    except OSError:
        pass
    return out


def _read_cgroup() -> Dict[str, object]:
    out = {}
    base = "/sys/fs/cgroup"
    cur = _read_int(os.path.join(base, "memory.current"))
    max_mem = _read_int(os.path.join(base, "memory.max"))
    if cur is not None:
        out["memory_current_bytes"] = cur
    if max_mem is not None:
        out["memory_max_bytes"] = max_mem
    try:
        events = {}
        with open(os.path.join(base, "memory.events")) as f:
            for line in f:
                k, v = line.split()
                events[k] = int(v)
        out["memory_events"] = events
    except OSError:
        pass
    return out


def _run_nvidia_smi(args: Iterable[str]) -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", *args],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return ""


def _read_gpu_state() -> Dict[str, object]:
    gpu_csv = _run_nvidia_smi([
        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7:
            continue
        idx, uuid, mem_used, mem_total, util, power, temp = parts
        gpus.append({
            "index": int(idx),
            "uuid": uuid,
            "memory_used_mib": float(mem_used),
            "memory_total_mib": float(mem_total),
            "utilization_gpu_pct": float(util),
            "power_w": float(power),
            "temperature_c": float(temp),
        })

    proc_csv = _run_nvidia_smi([
        "--query-compute-apps=pid,gpu_uuid,used_memory,process_name",
        "--format=csv,noheader,nounits",
    ])
    procs = []
    for line in proc_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        pid, uuid, used, name = parts
        try:
            pid_i = int(pid)
            used_f = float(used)
        except ValueError:
            continue
        procs.append({
            "pid": pid_i,
            "gpu_uuid": uuid,
            "used_memory_mib": used_f,
            "process_name": name,
        })
    return {"gpus": gpus, "gpu_processes": procs}


class ResourceMonitor:
    """Background JSONL monitor.

    The monitor is deliberately dependency-free. It samples process RSS,
    cgroup memory, GPU memory/utilization, and GPU compute processes.
    """

    def __init__(self, path: Optional[str], label: str = "sms",
                 interval_s: float = 30.0):
        self.path = path or os.environ.get("SMS_MONITOR_JSONL")
        self.label = label
        self.interval_s = max(float(interval_s), 1.0)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def _write(self, payload: Dict[str, object]) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(payload, sort_keys=True) + "\n")

    def sample(self, event: str = "sample", **extra: object) -> None:
        payload: Dict[str, object] = {
            "time": time.time(),
            "event": event,
            "label": self.label,
            "pid": os.getpid(),
        }
        payload.update(_read_proc_status())
        payload["cgroup"] = _read_cgroup()
        payload["gpu"] = _read_gpu_state()
        payload.update(extra)
        self._write(payload)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample("sample")

    def start(self) -> "ResourceMonitor":
        if not self.enabled or self._thread is not None:
            return self
        self.sample("start")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s))
        self.sample("stop")

    @contextlib.contextmanager
    def stage(self, name: str):
        t0 = time.time()
        self.sample("stage_start", stage=name)
        try:
            yield
        finally:
            self.sample("stage_end", stage=name, elapsed_s=time.time() - t0)


@contextlib.contextmanager
def resource_monitor(path: Optional[str] = None, label: str = "sms",
                     interval_s: Optional[float] = None):
    raw_interval = interval_s
    if raw_interval is None:
        raw_interval = float(os.environ.get("SMS_MONITOR_INTERVAL", "30"))
    mon = ResourceMonitor(path, label=label, interval_s=raw_interval).start()
    try:
        yield mon
    finally:
        mon.stop()
