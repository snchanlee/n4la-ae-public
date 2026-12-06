"""CPU-only runtime ABI preflight and private, verified C++ runtime override."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE = "import torch; import sqlite3; print('Torch/sqlite3 imports compatible')"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge_preload(existing, candidate):
    """Prepend the selected library once; preserve other user preload entries."""
    entries = re.split(r"[\s:]+", existing.strip()) if existing.strip() else []
    return " ".join([candidate, *[entry for entry in entries if entry != candidate]])


def apply_override(env, record):
    """Apply only a library whose contents still match the successful probe."""
    path = Path(record)
    if not path.exists():
        return env
    data = json.loads(path.read_text())
    if data.get("schema") != 1 or data.get("status") not in {"compatible", "preload"}:
        raise ValueError("Invalid private runtime environment record: " + str(path))
    if data["status"] == "preload":
        candidate = data["library"]
        if not Path(candidate).is_absolute() or sha256(candidate) != data["sha256"]:
            raise ValueError(
                "Verified C++ runtime changed; rerun environment preflight"
            )
        env["LD_PRELOAD"] = merge_preload(env.get("LD_PRELOAD", ""), candidate)
    return env


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".runtime-env-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def ensure_runtime(record, *, python=None, environ=None, run=None):
    """Probe the selected Python, repairing only a demonstrated libstdc++ ABI error."""
    python = python or sys.executable
    run = run or subprocess.run
    env = dict(os.environ if environ is None else environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    apply_override(env, record)

    def probe(probe_env):
        return run(
            [python, "-c", PROBE],
            env=probe_env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    result = probe(env)
    if result.returncode == 0:
        if (
            not Path(record).exists()
            or json.loads(Path(record).read_text())["status"] != "preload"
        ):
            _write(record, {"schema": 1, "status": "compatible", "python": python})
        print("CPU runtime preflight: Torch/sqlite3 compatible", flush=True)
        return
    diagnostic = (result.stdout or "") + (result.stderr or "")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if env.get(key):
            diagnostic = diagnostic.replace(env[key], "[REDACTED]")
    if "libstdc++" not in diagnostic or not re.search(
        r"(?:CXXABI|GLIBCXX)_", diagnostic
    ):
        raise RuntimeError(
            "CPU runtime import preflight failed; repair the selected private environment:\n"
            + diagnostic[-4000:]
        )
    base = run(
        [python, "-c", "import sys; print(sys.base_prefix)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()
    candidate = Path(base) / "lib/libstdc++.so.6"
    if not candidate.is_absolute() or not candidate.is_file():
        raise RuntimeError(
            "C++ ABI mismatch: no matching base-Python libstdc++.so.6 found; use a compatible BASE_PYTHON and fresh WORK_DIR"
        )
    digest = sha256(candidate)
    repaired = dict(env)
    repaired["LD_PRELOAD"] = merge_preload(env.get("LD_PRELOAD", ""), str(candidate))
    retry = probe(repaired)
    if retry.returncode or sha256(candidate) != digest:
        raise RuntimeError(
            "Base-Python C++ runtime did not repair imports; use a compatible BASE_PYTHON and fresh WORK_DIR. Original failure:\n"
            + diagnostic[-4000:]
        )
    _write(
        record,
        {
            "schema": 1,
            "status": "preload",
            "python": python,
            "library": str(candidate),
            "sha256": digest,
            "diagnostic": diagnostic[-4000:],
        },
    )
    print(
        "CPU runtime preflight: verified private C++ runtime override "
        + str(candidate),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    ensure_runtime(args.record)


if __name__ == "__main__":
    main()
