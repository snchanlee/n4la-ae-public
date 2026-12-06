"""Interactive GPU host and runtime selection for the root launcher."""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from artifact_catalog import ROOT
from artifact_report import read_json

LATEST = ROOT / "results" / "latest-setup.json"


class SetupUnavailable(ValueError):
    """The selected experiments need a capability absent from this host."""


def probe(command, timeout=30):
    try:
        result = subprocess.run(
            command, text=True, capture_output=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    return (
        result.returncode == 0,
        (result.stdout if result.returncode == 0 else result.stderr).strip(),
    )


GPU_PYTHON_CHECK = (
    "import sys,venv,ensurepip,sqlite3; print(sys.version.split()[0]); "
    "sys.exit(sys.version_info[:2] != (3,11))"
)


def bootstrap_candidates(preferred=None, *, prefer_first=False):
    """Small shared candidate list for the fast check and the interactive runner."""
    front = (preferred, sys.executable) if prefer_first else (sys.executable, preferred)
    conda = Path(os.getenv("CONDA_PREFIX") or "/opt/conda") / "bin/python3.11"
    return dict.fromkeys(
        filter(
            None,
            (
                *front,
                shutil.which("python3.11"),
                str(conda) if conda.is_file() else None,
            ),
        )
    )


def visible_devices(rows, keys):
    # An NVIDIA container mask is applied before CUDA ordinal numbering.
    container_masked = False
    for key in keys:
        value = os.getenv(key)
        if (
            value is None
            or (key == "NVIDIA_VISIBLE_DEVICES" and value == "all")
            or (key == "N4LA_PAPER_GPUS" and not value.strip())
        ):
            continue
        chosen = []
        for item in (s.strip() for s in value.split(",")):
            if key == "CUDA_VISIBLE_DEVICES" and container_masked and item.isdigit():
                matches = rows[int(item) : int(item) + 1]
            elif item.startswith("GPU-"):
                matches = [r for r in rows if r[1].startswith(item)]
            else:
                matches = [r for r in rows if r[0] == item]
            if len(matches) == 1 and matches[0] not in chosen:
                chosen.append(matches[0])
        rows = chosen
        container_masked |= key == "NVIDIA_VISIBLE_DEVICES"
    return rows


def selected_python(ui, preferred=None, *, prefer_first=False):
    alternatives = iter(bootstrap_candidates(preferred, prefer_first=prefer_first))
    candidate = next(alternatives)
    while True:
        path = Path(shutil.which(candidate) or candidate).expanduser().absolute()
        ok, diagnostic = probe(
            [
                str(path),
                "-c",
                GPU_PYTHON_CHECK,
            ]
        )
        if ok:
            ui.say(f"GPU Python: {path}")
            return str(path)
        fallback = next(alternatives, None)
        if fallback is not None:
            candidate = fallback
            continue
        ui.say("The selected GPU workflow needs Python 3.11.")
        if diagnostic:
            ui.say(diagnostic.splitlines()[-1])
        candidate = ui.ask("Path to a prepared Python executable (q to cancel)")
        if candidate.lower() == "q":
            raise KeyboardInterrupt


def gpu_devices(ui, count):
    ok, inventory = probe(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free",
            "--format=csv,noheader",
        ]
    )
    rows = list(csv.reader(inventory.splitlines(), skipinitialspace=True)) if ok else []
    rows = visible_devices(
        [r for r in rows if len(r) == 4],
        ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
    )
    if len(rows) < count:
        raise SetupUnavailable(
            f"These experiments need {count} visible NVIDIA GPU(s). "
            "Use a GPU host with a working NVIDIA driver, or select a CPU experiment."
        )
    identifiers = {}
    ui.say("\nVisible NVIDIA GPUs")
    for index, uuid, name, free in rows:
        identifiers[index] = identifiers[uuid] = uuid
        ui.say(f"  {index}  {name}  {free} free  {uuid}")
    default = os.getenv("N4LA_PAPER_GPUS") or ""
    while True:
        value = ui.ask(
            f"Enter {count} or more authorized GPU indices or UUIDs (q to cancel)",
            default,
        )
        if value.lower() == "q":
            raise KeyboardInterrupt
        devices = [identifiers.get(item.strip()) for item in value.split(",")]
        if len(devices) >= count and all(devices) and len(devices) == len(set(devices)):
            return devices
        ui.say(
            "Select distinct devices from the inventory. Include only GPUs assigned to you."
        )
        default = ""


def default_cache():
    if os.getenv("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser()
    return Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"


def credentials(ui):
    if sys.stdin.isatty() and not os.getenv("HF_TOKEN"):
        token = ui.secret(
            "Hugging Face token for gated inputs (Enter to use saved credentials): "
        )
        if token:
            os.environ["HF_TOKEN"] = token.strip()


def gpu_settings(ui, count, matched_gsm8k):
    try:
        previous = read_json(LATEST)
    except OSError:
        previous = {}
    ui.say("Checking visible GPUs…")
    ui.refresh()
    devices = gpu_devices(ui, count)
    python = selected_python(ui, previous.get("python"))
    cache = ui.ask(
        "Hugging Face originals/data cache",
        os.getenv("HF_HOME") or previous.get("hf_home") or str(default_cache()),
    )
    if matched_gsm8k:
        credentials(ui)
    settings = {
        "python": python,
        "gpus": devices,
        "hf_home": str(Path(cache).expanduser().resolve()),
    }
    quality = os.getenv("N4LA_PAPER_QUALITY_PYTHON") or previous.get("quality_python")
    if quality and Path(quality).expanduser().is_file():
        settings["quality_python"] = str(Path(quality).expanduser().absolute())
    if matched_gsm8k:
        from artifact_discovery import choose_existing, discover

        configured = os.getenv("N4LA_PAPER_GSM8K_PYTHON") or previous.get("gsm_python")
        if configured and not Path(configured).expanduser().is_file():
            configured = None
        selected = configured or choose_existing(
            ui, discover(previous), "gsm8k", "GSM8K replay"
        )
        if selected:
            settings["gsm_python"] = str(Path(selected).expanduser().absolute())
    reasoning = {
        group: str(Path(path).expanduser().absolute())
        for group, path in previous.get("reasoning_python", {}).items()
        if group in ("math", "lighteval") and Path(path).expanduser().is_file()
    }
    if reasoning:
        settings["reasoning_python"] = reasoning
    return settings
