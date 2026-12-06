"""Read-only host discovery and shared cache configuration."""

import json
import os
import shutil
import subprocess
from pathlib import Path


def default_hf_home(environ):
    if environ.get("HF_HOME"):
        return environ["HF_HOME"]
    cache = environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return str(Path(cache) / "huggingface")


def hf_cache_environment(path):
    root = Path(path).expanduser().resolve()
    env = dict(
        HF_HOME=str(root),
        HF_HUB_CACHE=str(root / "hub"),
        HUGGINGFACE_HUB_CACHE=str(root / "hub"),
        HF_DATASETS_CACHE=str(root / "datasets"),
        HF_MODULES_CACHE=str(root / "modules"),
        HF_XET_CACHE=str(root / "xet"),
    )
    token = root / "token"
    if (
        not os.getenv("HF_TOKEN_PATH")
        and token.exists()
        and not os.access(token, os.R_OK)
    ):
        # Shared caches may have an owner-only token beside public model blobs.
        user_cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        env["HF_TOKEN_PATH"] = str(user_cache / "huggingface" / "token")
    return env


def path_check(path):
    if not path:
        return None
    target = Path(path).expanduser().resolve()
    parent = target
    while not parent.exists():
        parent = parent.parent
    disk = shutil.disk_usage(parent)
    return dict(
        path=str(target),
        exists=target.exists(),
        writable=parent.is_dir() and os.access(parent, os.W_OK | os.X_OK),
        free_gib=round(disk.free / (1 << 30), 2),
    )


def probe(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(ok=False, error=str(error))
    return dict(
        ok=result.returncode == 0,
        output=result.stdout.strip(),
        error=result.stderr.strip(),
    )


def python_check(python):
    script = (
        "import importlib.util as u,json,sys; "
        "print(json.dumps(dict(executable=sys.executable,version=sys.version.split()[0],"
        "modules={x:u.find_spec(x)is not None for x in "
        "('venv','pip','sqlite3','torch','transformers','huggingface_hub','datasets')})))"
    )
    report = probe([str(Path(python).expanduser()), "-c", script])
    if report["ok"]:
        return dict(ok=True, **json.loads(report["output"]))
    return report


def host_check(config):
    interpreters = {"bootstrap": config["base_python"]}
    if config["scope"] != "reasoning":
        interpreters["quality"] = config["quality_python"]
    if config["scope"] != "quality":
        if config.get("reasoning_python"):
            interpreters["reasoning_math"] = config["reasoning_python"]
        supplied = config["reasoning"].get("python", {})
        if isinstance(supplied, str):
            supplied = {"math": supplied}
        interpreters.update({"reasoning_" + k: v for k, v in supplied.items()})
    return dict(
        python={k: python_check(v) for k, v in interpreters.items()},
        gpu=probe(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader",
            ]
        ),
        cuda_compiler=shutil.which("nvcc"),
        c_compiler=shutil.which(os.getenv("CC") or "gcc") or shutil.which("clang"),
        cache=path_check(config["hf_home"]),
        work=path_check(config.get("work_dir")),
        requested_gpus=config.get("gpus", []),
    )
