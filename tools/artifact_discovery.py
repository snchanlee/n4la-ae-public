"""Read-only discovery of common Python environments for artifact setup."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

from artifact_catalog import ROOT

PIN = re.compile(r"^([\w.-]+)==([^\s#]+)")
MAX_CANDIDATES = 32
INSPECT = """
import importlib.metadata as metadata
import json, sys
packages = {}
for name in sys.argv[1:]:
    try:
        packages[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps({'python': list(sys.version_info[:2]), 'packages': packages}))
"""


def pins(filename):
    path = ROOT / "quantization" / filename
    return {
        m[1]: m[2] for line in path.read_text().splitlines() if (m := PIN.match(line))
    }


def profiles():
    base = {
        "torch": None,
        "transformers": None,
        "huggingface-hub": None,
        "datasets": None,
        "safetensors": None,
    }
    quality = base | pins("requirements.txt") | {"math-verify": "0.9.0"}
    return {
        "quality": quality,
        "hybrid": quality | pins("requirements-paper.txt"),
        "math": base | pins("configs/reasoning-math.requirements.txt"),
        "lighteval": base | pins("configs/reasoning-lighteval.requirements.txt"),
        "gsm8k": runpy.run_path(str(ROOT / "quantization/gsm8k-replay/run.py"))["VERSIONS"],
    }


def python_candidates(previous):
    seen = set()
    home = Path.home()
    configured = (
        "N4LA_PAPER_QUALITY_PYTHON",
        "N4LA_PAPER_REASONING_PYTHON",
        "N4LA_PAPER_GSM8K_PYTHON",
        "PYTHON",
    )
    initial = [os.getenv(key) for key in configured]
    initial.extend(
        str(Path(value) / "bin/python")
        for key in ("VIRTUAL_ENV", "CONDA_PREFIX")
        if (value := os.getenv(key))
    )
    initial.extend(
        [
            previous.get("quality_python"),
            previous.get("gsm_python"),
            *previous.get("reasoning_python", {}).values(),
            previous.get("python"),
            sys.executable,
            shutil.which("python3.11"),
            str(ROOT / ".venv/bin/python"),
        ]
    )
    try:
        registered = (home / ".conda/environments.txt").read_text().splitlines()
    except OSError:
        registered = []
    roots = [
        *filter(None, os.getenv("CONDA_ENVS_PATH", "").split(os.pathsep)),
        home / ".conda/envs",
        home / "miniforge3/envs",
        home / "miniconda3/envs",
        home / "anaconda3/envs",
    ]
    if conda := os.getenv("CONDA_EXE"):
        roots.insert(0, Path(conda).expanduser().parent.parent / "envs")
    candidates = initial + [
        str(Path(prefix.strip()) / "bin/python")
        for prefix in registered
        if prefix.strip()
    ]
    for root in roots:
        candidates.extend(
            str(p) for p in sorted(Path(root).expanduser().glob("*/bin/python"))
        )
    candidates.extend(
        str(p)
        for p in sorted(
            (ROOT / "results").glob("setup-*/envs/paper-*/bin/python"), reverse=True
        )
    )
    for candidate in filter(None, candidates):
        path = Path(shutil.which(candidate) or candidate).expanduser().absolute()
        # Preserve the venv interpreter path even when it points to a shared binary.
        if path in seen or not path.is_file() or not os.access(path, os.X_OK):
            continue
        seen.add(path)
        yield path
        if len(seen) >= MAX_CANDIDATES:
            return


def matches(role, available, wanted):
    for name, version in wanted.items():
        installed = available.get(name)
        if installed is None:
            return False
        if role != "gsm8k":
            if name == "torch" and installed.endswith("+cpu"):
                return False
            installed = installed.split("+", 1)[0]
        if version is not None and installed != version:
            return False
    return True


def discover(previous):
    requirements = profiles()
    names = sorted({name for wanted in requirements.values() for name in wanted})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
    rows = []
    for path in python_candidates(previous):
        try:
            result = subprocess.run(
                [str(path), "-I", "-B", "-c", INSPECT, *names],
                text=True,
                capture_output=True,
                timeout=5,
                check=True,
                env=env,
            )
            info = json.loads(result.stdout.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            continue
        if info["python"] != [3, 11]:
            continue
        roles = [
            role
            for role, wanted in requirements.items()
            if matches(role, info["packages"], wanted)
        ]
        rows.append({"python": str(path), "packages": info["packages"], "roles": roles})
    return rows


def choose_existing(ui, rows, role, title):
    candidates = [row for row in rows if role in row["roles"]]
    if not candidates:
        ui.say(f"No installed package match found for {title}.")
        return None
    home = str(Path.home()) + "/"
    labels = [
        "Reuse "
        + (
            row["python"].replace(home, "~/", 1)
            if row["python"].startswith(home)
            else row["python"]
        )
        for row in candidates
    ]
    (choice,) = ui.choose(
        f"{title} · installed package matches",
        (*labels, "Let setup choose an interpreter"),
        default="1",
    )
    return candidates[choice - 1]["python"] if choice <= len(candidates) else None
