"""Shared stage execution: real UUID leases, resource checks and durable receipts."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from .common import ROOT, private_json, require
from .paper_resources import (
    ResourceBusy,
    check_memory_budget,
    disk_budget,
    memory_snapshot,
)


def fingerprint():
    digest = hashlib.sha256()
    for folder in ("n4la_ae", "runtime", "runtime_legacy", "runtime_paper", "recipes"):
        for path in sorted((ROOT / folder).rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and not path.name.endswith(".pyc")
            ):
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def admit(config, stage):
    requested = stage.get("host_memory_gib", config.get("host_memory_gib"))
    budget = None
    snapshot = memory_snapshot() if requested is not None else None
    if requested is not None:
        budget = check_memory_budget(requested, snapshot)
    additional = float(stage.get("disk_gib", config.get("disk_gib", 0)))
    require(
        math.isfinite(additional) and additional >= 0, "Invalid working-disk budget"
    )
    additional = int(additional * (1 << 30))
    disk = disk_budget(config["work_dir"], additional)
    estimate = int(stage.get("estimated_disk_gib", 0) * (1 << 30))
    if estimate > disk.free:
        print(
            f"Estimated stage writes: {estimate:,} bytes; available on "
            f"{config['work_dir']}: {disk.free:,} bytes.",
            flush=True,
        )
    return dict(
        memory=snapshot,
        budget_bytes=budget,
        disk=dict(
            required_bytes=additional,
            estimated_bytes=estimate,
            free_bytes=disk.free,
            total_bytes=disk.total,
        ),
        checked_at=time.time(),
    )


def wait_for_admission(config, stage, directory):
    """Wait before launching a phase while retaining a bounded admission receipt."""
    timeout = float(config.get("resource_wait_seconds", 86400))
    interval = float(config.get("resource_poll_seconds", 15))
    require(math.isfinite(timeout) and timeout >= 0, "Invalid resource wait timeout")
    require(math.isfinite(interval) and interval > 0, "Invalid resource poll interval")
    deadline = time.monotonic() + timeout
    started = time.time()
    while True:
        try:
            return admit(config, stage)
        except ResourceBusy as error:
            remaining = deadline - time.monotonic()
            status = (
                "waiting_for_resources" if remaining > 0 else "resource_wait_timeout"
            )
            private_json(
                Path(directory) / "state.json",
                dict(
                    status=status,
                    stage=stage,
                    started=started,
                    checked_at=time.time(),
                    reason=str(error),
                ),
            )
            require(remaining > 0, "Resource admission wait timed out: " + str(error))
            print(f"Waiting for resources for {stage['name']}: {error}", flush=True)
            time.sleep(min(interval, remaining))


def gpu_inventory():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        parts[1].strip(): dict(index=parts[0].strip())
        for line in raw.splitlines()
        if (parts := line.split(","))
    }


@contextlib.contextmanager
def leases(config, count):
    if count == 0:
        yield [], []
        return
    inventory = gpu_inventory()
    selected = []
    for value in config["gpus"]:
        value = str(value)
        uuid = (
            value
            if value in inventory
            else next(
                (u for u, row in inventory.items() if row["index"] == value), None
            )
        )
        require(uuid is not None, "Requested GPU absent: " + value)
        selected.append(uuid)
    require(
        len(set(selected)) == len(selected) and len(selected) >= count,
        "Insufficient distinct configured GPUs",
    )
    selected = selected[:count]
    directory = Path(config["lease_dir"]).expanduser().resolve() if config.get("lease_dir") else None
    handles = []
    try:
        for uuid in (sorted(selected) if directory else ()):
            handle = (directory / (uuid + ".lock")).open("a")
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            text=True,
        )
        require(
            not any(
                line.split(",")[0].strip() in selected for line in apps.splitlines()
            ),
            "Configured GPU has compute processes",
        )
        yield selected, handles
    finally:
        for handle in reversed(handles):
            handle.close()


def process_identity(pid):
    path = Path("/proc") / str(pid)
    try:
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        return dict(pid=pid, start=fields[19], uid=path.stat().st_uid)
    except OSError:
        return None


def session_memory_bytes(session_id, root=Path("/proc")):
    """Sum proportional resident memory for the stage's isolated process session."""
    total = 0
    found = False
    try:
        for process in root.iterdir():
            if not process.name.isdecimal():
                continue
            try:
                fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[3]) != session_id or fields[0] in {"Z", "X"}:
                    continue
                with (process / "smaps_rollup").open() as rollup:
                    for line in rollup:
                        if line.startswith("Pss:"):
                            total += int(line.split()[1]) * 1024
                            found = True
                            break
                    else:
                        return None
            except (FileNotFoundError, ProcessLookupError):
                continue
    except (OSError, ValueError, IndexError):
        return None
    return total if found else None


def wait_for_stage(child, admission, directory, timeout, started):
    """Wait directly unless the caller requested a measured host-memory budget."""
    budget = admission["budget_bytes"]
    if budget is None:
        return child.wait(timeout=timeout)
    with (directory / "memory.jsonl").open("w") as memory_log:
        next_session_sample = 0.0
        session_memory = None
        while child.poll() is None:
            current = memory_snapshot()
            baseline = admission["memory"]
            cgroup_delta = (
                current["retained"] - baseline["retained"]
                if current and baseline
                else None
            )
            clock = time.monotonic()
            if clock >= next_session_sample or (
                cgroup_delta is not None and cgroup_delta > budget
            ):
                session_memory = session_memory_bytes(child.pid)
                next_session_sample = clock + 10
            usage = session_memory if session_memory is not None else cgroup_delta
            if current:
                memory_log.write(
                    json.dumps(
                        dict(
                            time=time.time(),
                            session_pss_bytes=session_memory,
                            cgroup_delta_bytes=cgroup_delta,
                            **current,
                        )
                    )
                    + "\n"
                )
                memory_log.flush()
            require(
                usage is None or usage <= budget,
                "Stage working-memory budget exceeded",
            )
            if timeout is not None:
                require(
                    time.monotonic() - started < timeout, "Stage time limit reached"
                )
            time.sleep(1)
    return child.wait()


def execute_stage(config, stage, directory):
    """Execute exactly one scientific phase. A failed phase is never auto-retried."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    argv = [str(x) for x in stage["argv"]]
    require(argv and all("\x00" not in x for x in argv), "Invalid stage argv")
    timeout = config.get("stage_timeout_seconds")
    if timeout is not None:
        timeout = float(timeout)
        require(math.isfinite(timeout) and timeout > 0, "Invalid stage timeout")
    admission = wait_for_admission(config, stage, directory)
    identity = None
    child = None
    state = dict(
        status="admitted", stage=stage, admission=admission, started=time.time()
    )
    private_json(directory / "state.json", state)

    def terminate():
        if (
            child is not None
            and child.poll() is None
            and process_identity(child.pid) == identity
        ):
            require(
                identity["uid"] == os.getuid() and os.getpgid(child.pid) == child.pid,
                "Child identity changed",
            )
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if process_identity(child.pid) == identity:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()

    def interrupted(signum, frame):
        raise RuntimeError("Execution interrupted by signal " + str(signum))

    previous = {
        s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        with leases(config, int(stage.get("gpu_count", 1))) as (uuids, handles):
            env = dict(os.environ)
            for key in list(env):
                if key.startswith(("SMS_", "NVFP4_", "QEAMS_")):
                    env.pop(key)
            env.update({str(k): str(v) for k, v in stage.get("env", {}).items()})
            env.update(
                CUDA_VISIBLE_DEVICES=",".join(uuids),
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                PYTHONUNBUFFERED="1",
                PYTHONNOUSERSITE="1",
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=str(ROOT)
                + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
                HF_HOME=str(config["hf_home"]),
                OMP_NUM_THREADS=str(config.get("workers", 4)),
                MKL_NUM_THREADS=str(config.get("workers", 4)),
            )
            env["N4LA_PAPER_LEASED_UUIDS"] = json.dumps(uuids)
            env["N4LA_PAPER_LEASE_RECEIPT"] = str(directory / "state.json")
            from .paper_host import hf_cache_environment

            env.update(hf_cache_environment(config["hf_home"]))
            state["gpu_uuids"] = uuids
            with (directory / "stdout.log").open("xb") as log:
                started = time.monotonic()
                child = subprocess.Popen(
                    argv,
                    cwd=stage.get("cwd", str(ROOT)),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=tuple(h.fileno() for h in handles),
                )
                identity = process_identity(child.pid)
                require(identity, "Cannot bind child identity")
                state.update(status="running", process=identity)
                private_json(directory / "state.json", state)
                state["exit_code"] = wait_for_stage(
                    child, admission, directory, timeout, started
                )
                require(
                    state["exit_code"] == 0,
                    "Stage failed; inspect " + str(directory / "stdout.log"),
                )
        state.update(status="complete", finished=time.time())
        return state
    except BaseException as error:
        terminate()
        state.update(status="failed_preserved", error=repr(error), finished=time.time())
        raise
    finally:
        private_json(directory / "state.json", state)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
