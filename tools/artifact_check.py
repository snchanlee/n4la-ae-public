"""Read-only, offline experiment recommendations for the guided launcher."""

import csv
import os
import platform
import shutil
import sys
from pathlib import Path

from artifact_catalog import MODELS, ROOT
from artifact_report import read_json
from artifact_setup import (
    GPU_PYTHON_CHECK,
    LATEST,
    bootstrap_candidates,
    default_cache,
    probe,
    visible_devices,
)

sys.path.insert(0, str(ROOT / "quantization"))

GIB = 1 << 30


def volume(path):
    target = Path(path).expanduser().resolve()
    parent = next(p for p in (target, *target.parents) if p.exists())
    return {
        "path": str(target),
        "free": shutil.disk_usage(parent).free,
        "writable": parent.is_dir()
        and os.access(parent, os.W_OK | os.X_OK)
        and not (os.statvfs(parent).f_flag & os.ST_RDONLY),
        "device": parent.stat().st_dev,
    }


def inventory():
    fields = "index,uuid,name,driver_version,memory.free,mig.mode.current"
    ok, output = probe(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        timeout=2,
    )
    if not ok:
        return [], "NVIDIA inventory unavailable"
    ok, apps = probe(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        timeout=2,
    )
    busy = {line.split(",")[0].strip() for line in apps.splitlines()} if ok else set()
    devices = []
    rows = [
        r for r in csv.reader(output.splitlines(), skipinitialspace=True) if len(r) == 6
    ]
    masks = ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "N4LA_PAPER_GPUS")
    for index, uuid, name, driver, free, mig in visible_devices(rows, masks):
        devices.append(
            dict(
                index=index,
                uuid=uuid,
                name=name,
                driver=driver,
                free=int(free) * 2**20 if free.isdigit() else None,
                mig=mig.lower() == "enabled",
                busy=uuid in busy if ok else None,
            )
        )
    return devices, "Filtered by container, CUDA and artifact device selectors"


def model_storage(cache, identity):
    # Read directory entries and sizes only. Payload identity is verified at launch.
    repo = cache / ("models--" + identity["repo"].replace("/", "--"))
    snapshot = repo / "snapshots" / identity["revision"]
    shards = identity["hf_weights"]
    weights = sum(shard["bytes"] for shard in shards.values())
    if platform.system() != "Linux":
        return weights, None
    from n4la_ae.bootstrap_assets import remaining_download_bytes

    missing = 0
    try:
        for name, shard in shards.items():
            try:
                if (snapshot / name).stat().st_size == shard["bytes"]:
                    continue
            except FileNotFoundError:
                pass
            missing += remaining_download_bytes(
                repo / "blobs", shard["sha256"], shard["bytes"]
            )
    except OSError:
        return weights, None
    return weights, missing


def host(work_dir):
    try:
        previous = read_json(LATEST)
    except OSError:
        previous = {}
    cache = Path(os.getenv("HF_HOME") or previous.get("hf_home") or default_cache())
    work = volume(work_dir or ROOT / "results")
    if (
        work_dir
        and work["writable"]
        and Path(work["path"]).is_dir()
        and next(Path(work["path"]).iterdir(), None)
    ):
        work["writable"] = False
    candidates = bootstrap_candidates(previous.get("python"))
    python = next(
        (
            p
            for p in candidates
            if probe([p, "-B", "-c", GPU_PYTHON_CHECK], timeout=2)[0]
        ),
        None,
    )
    devices, note = inventory()
    mem = (
        dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        if Path("/proc/meminfo").is_file()
        else {}
    )
    toolkit = Path(os.getenv("CUDA_HOME") or "/usr/local/cuda") / "bin/nvcc"
    # A prepared hybrid interpreter can provide the compiled modules without nvcc.
    hybrid_python = (
        os.getenv("N4LA_PAPER_QUALITY_PYTHON")
        or previous.get("quality_python")
        or python
    )
    hybrid_probe = (
        "import importlib.util as u,sys; "
        "sys.exit(sys.version_info[:2] != (3,11) or not all(u.find_spec(n) for n in "
        "('mamba_ssm','causal_conv1d','fla')))"
    )
    has_hybrid = bool(
        devices
        and hybrid_python
        and probe([hybrid_python, "-B", "-c", hybrid_probe], timeout=2)[0]
    )
    cgroup_limit = cgroup_available = None
    if platform.system() == "Linux":
        from n4la_ae.paper_resources import memory_snapshot

        try:
            cgroup = memory_snapshot()
            cgroup_limit = cgroup["limit"] if cgroup else None
            if cgroup_limit is not None:
                cgroup_available = max(0, cgroup_limit - cgroup["retained"])
        except (OSError, ValueError, IndexError):
            pass
    return dict(
        system=platform.system(),
        python=platform.python_version(),
        gpu_python=python,
        cpus=(
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        ),
        host_ram=(
            int(mem["MemAvailable"].split()[0]) * 1024
            if "MemAvailable" in mem
            else None
        ),
        compiler=shutil.which(os.getenv("CC") or "cc")
        or shutil.which("gcc")
        or shutil.which("clang"),
        toolkit=shutil.which("nvcc")
        or (str(toolkit) if os.access(toolkit, os.X_OK) else None),
        cpp=shutil.which(os.getenv("CXX") or "c++")
        or shutil.which("g++")
        or shutil.which("clang++"),
        quality_env=has_hybrid,
        cgroup_limit=cgroup_limit,
        cgroup_available=cgroup_available,
        devices=devices,
        gpu_note=note,
        cache=volume(cache / "hub"),
        work=work,
        offline=os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "on", "true", "yes"},
    )


def assess(
    h,
    count,
    weights,
    missing,
    *,
    hybrid=False,
    spr=False,
    reasoning=False,
    largest_shard=0,
):
    work, cache = h["work"], h["cache"]
    if h["system"] != "Linux":
        return "use Linux", "reference launcher requires Linux"
    if not work["writable"] or not work["free"]:
        return (
            "change path",
            "select a writable output volume and a new/empty run directory",
        )
    if not count:
        return "ready", "offline CPU, bundled inputs"
    devices = h["devices"]
    if len(devices) < count:
        return "need GPU", f"requires {count} visible full GPU(s); found {len(devices)}"
    idle = [d for d in devices if d["busy"] is not True and not d["mig"]]
    if len(idle) < count:
        return "need GPU", f"requires {count} idle full GPU(s)"
    if missing is None:
        return (
            "check cache",
            "cannot read shard inventory; select an accessible Hugging Face cache",
        )
    if missing and (missing > cache["free"] or not cache["writable"] or h["offline"]):
        return (
            "stage weights",
            f"{missing/GIB:.1f} GiB of shards missing; check cache space, writes and offline mode",
        )
    if h["offline"]:
        return (
            "verify inputs",
            "offline mode; qualify environments and prepared datasets before launch",
        )
    prep = []
    if not h["gpu_python"]:
        prep.append("Python 3.11 with venv, ensurepip and sqlite3")
    if not h["compiler"]:
        prep.append("C compiler")
    if hybrid and not (h["toolkit"] and h["cpp"]) and not h["quality_env"]:
        prep.append("matching CUDA toolkit/C++ or prepared hybrid runtime")
    if prep:
        return "prepare", ", ".join(prep)
    available_ram = [
        h[k] for k in ("host_ram", "cgroup_available") if h.get(k) is not None
    ]
    if available_ram and min(available_ram) < largest_shard:
        return (
            "verify RAM",
            f"available RAM below a {largest_shard/GIB:.1f} GiB source shard; check host staging",
        )
    from n4la_ae.paper_resources import spr_work_gib

    estimate = spr_work_gib(weights, reasoning=reasoning) * GIB if spr else 0
    if estimate and work["free"] < estimate + (
        missing if cache["device"] == work["device"] else 0
    ):
        return (
            "check space",
            f"SPR work estimate {estimate/GIB:.0f} GiB plus missing shards on a shared volume",
        )

    def reference(d):
        major = d["driver"].split(".")[0]
        return (
            "B200" in d["name"].split()
            and major.isdigit()
            and int(major) >= 580
            and d["busy"] is False
            and d["free"] is not None
        )

    # Table III has single-device BF16 stages even with two devices allocated.
    floor = 32_000_000_000 * 2 if reasoning else weights / count
    if sum(reference(d) and d["free"] >= floor for d in idle) >= count:
        return (
            "candidate",
            "B200 reference class; confirm allocation, runtimes and inputs",
        )
    if (
        all(d["free"] is not None for d in idle)
        and sum(d["free"] >= floor for d in idle) < count
    ):
        return (
            "verify VRAM",
            "free VRAM below weight-size estimate; activations and scratch also need space",
        )
    return (
        "probe first",
        "verify driver, runtime and available VRAM on the allocated device(s)",
    )


def check(work_dir=None):
    h = host(work_dir)
    identities = read_json(ROOT / "quantization/recipes/paper_identity.json")["models"]
    reasoning = read_json(ROOT / "configs/reasoning-shards.json")
    rows = []

    def add(label, count, storage=(0, 0), **options):
        weights, missing = storage
        state, reason = assess(h, count, weights, missing, **options)
        rows.append(
            dict(
                experiment=label,
                status=state,
                reason=reason,
                gpus=count,
                weight_bytes=weights,
                missing_shard_bytes=missing,
            )
        )

    add("Figures 8 and 10", 0)
    add("Figure 10(c) bandwidth sweep", 0)
    for key, label, count, _, _ in MODELS:
        storage = model_storage(Path(h["cache"]["path"]), identities[key])
        largest = max(
            shard["bytes"] for shard in identities[key]["hf_weights"].values()
        )
        if key == "qwen3-8b":
            add("Quick Qwen3-8B PPL", 1, storage, largest_shard=largest)
        for method in ("NVFP4", "SPR-1:4"):
            add(
                f"Table I {label} {method}",
                count,
                storage,
                largest_shard=largest,
                hybrid=key != "qwen3-8b",
                spr=method == "SPR-1:4",
            )
    storage = model_storage(Path(h["cache"]["path"]), reasoning)
    for label in ("two questions per task", "full accuracy"):
        add(
            "Table III " + label,
            2,
            storage,
            spr=True,
            reasoning=True,
            largest_shard=max(v["bytes"] for v in reasoning["hf_weights"].values()),
        )
    recommended = (
        "quick"
        if rows[2]["status"] == "candidate"
        else "review" if rows[0]["status"] == "ready" else None
    )
    return dict(host=h, experiments=rows, recommended=recommended)


def display(report, emit):
    h = report["host"]
    emit(
        f"{h['system']} | Python {h['python']} | {h['cpus']} CPUs | "
        + (
            f"{h['host_ram']/GIB:.1f} GiB available host RAM"
            if h["host_ram"] is not None
            else "host RAM unknown"
        )
    )
    if h["cgroup_limit"] is not None:
        emit(f"Container memory limit: {h['cgroup_limit']/GIB:.2f} GiB")
    for key in ("work", "cache"):
        v = h[key]
        emit(f"{key.title()}: {v['path']} ({v['free']/GIB:.1f} GiB free)")
    emit(f"NVIDIA: {len(h['devices'])} visible. {h['gpu_note']}.")
    for d in h["devices"]:
        free = (
            f"{d['free']/GIB:.1f} GiB free" if d["free"] is not None else "VRAM unknown"
        )
        emit(
            f"  {d['index']}  {d['name']}  driver {d['driver']}  {free}"
            + ("  busy" if d["busy"] else "")
        )
    driver_branches = {d["driver"].partition(".")[0] for d in h["devices"]}
    if any(
        branch.isdecimal() and 525 <= int(branch) < 580 for branch in driver_branches
    ):
        emit(
            "For Qwen3-8B quality on this CUDA 12 driver, use "
            "N4LA_PAPER_QUALITY_CUDA=cu126 ./run.sh on the host."
        )
    for r in report["experiments"]:
        suffix = ""
        if h["devices"] and r["gpus"] and r["missing_shard_bytes"] is not None:
            suffix = f" | shards to fetch {r['missing_shard_bytes']/GIB:.1f} GiB"
        emit(f"{r['status']:>13}  {r['experiment']} — {r['reason']}{suffix}")
    if h["devices"]:
        emit(
            "GPU candidates need allocation and runtime qualification. Setup verifies inputs; Table III needs GPQA access."
        )
    if report["recommended"] == "review":
        emit("Start with ./run.sh --review (Figures 8 and 10).")
        if any(
            r["experiment"].startswith("Quick ") and r["status"] == "probe first"
            for r in report["experiments"]
        ):
            emit(
                "For GPU qualification, start with Quick before selecting a full table."
            )
    elif report["recommended"] == "quick":
        emit(
            "Start with ./run.sh and select Quick (two PPL windows on one assigned GPU)."
        )
