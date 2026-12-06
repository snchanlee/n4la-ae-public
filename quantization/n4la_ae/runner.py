"""Exclusive run supervision, stage reuse and completion receipts."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .cache_io import fingerprint_file, sha256_file
from .common import ROOT, read, require, write
from .identity import code_fingerprint, input_files


def run_job(p, resume, *, root=ROOT, source_fingerprint=code_fingerprint):
    ROOT = root
    code_fingerprint = source_fingerprint
    require(
        __debug__,
        "Run without Python -O/PYTHONOPTIMIZE: backend validation assertions are required",
    )
    out = Path(p["output"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Output directory is already running")
        old_path = out / "plan.json"
        meaningful = [x for x in out.iterdir() if x.name != ".run.lock"]
        require(
            resume or not meaningful,
            "Output is not empty; choose a fresh path or --resume",
        )
        inputs = {}
        paths = [Path(p["model_dir"])] + [
            Path(p[k]) for k in ("checkpoint", "calibration", "texts") if p[k]
        ]
        for path in paths:
            for file in input_files(path):
                inputs[str(file.resolve())] = dict(
                    fingerprint=fingerprint_file(file),
                    sha256=sha256_file(
                        file, memo_dir=out / ".hash_memo" if p["hash_memo"] else None
                    ),
                )
        identity = hashlib.sha256(
            json.dumps(dict(plan=p, inputs=inputs), sort_keys=True).encode()
        ).hexdigest()
        if old_path.exists():
            require(
                read(old_path)["identity"] == identity,
                "Inputs, options or source changed; choose a new output path",
            )
        write(old_path, dict(identity=identity, plan=p, inputs=inputs))
        for step in p["steps"]:
            receipt = out / (step + "_complete.json")
            if receipt.exists():
                done = read(receipt)
                require(
                    done["identity"] == identity,
                    "Completion belongs to different input",
                )
                for entry in done["outputs"]:
                    f = out / entry["path"]
                    require(
                        f.is_file()
                        and sha256_file(
                            f, memo_dir=out / ".hash_memo" if p["hash_memo"] else None
                        )
                        == entry["sha256"],
                        "Completed output changed: " + str(f),
                    )
                print("REUSE_VERIFIED_STAGE", step, flush=True)
                continue
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS=str(p["workers"]),
                MKL_NUM_THREADS=str(p["workers"]),
                TOKENIZERS_PARALLELISM="false",
                SMS_ATTN_IMPLEMENTATION="eager",
                SMS_FADVISE_DONTNEED="1",
                NVFP4_HOSS_FAST="0",
            )
            if not p["allow_network"]:
                env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            with (out / (step + ".log")).open("a") as log:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        str(ROOT / "worker.py"),
                        "--plan",
                        str(old_path),
                        "--step",
                        step,
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                write(
                    out / "process.json",
                    dict(
                        pid=child.pid,
                        step=step,
                        identity=identity,
                        started_unix=time.time(),
                    ),
                )
                code = child.wait()
            require(code == 0, f"{step} failed (exit {code}); see {step}.log")
            require(receipt.exists(), f"{step} exited without validated completion")
            require(
                read(receipt)["identity"] == identity,
                "Worker completion identity differs",
            )
            require(
                code_fingerprint() == p["code_fingerprint"],
                "Source changed during execution",
            )
        write(
            out / "completion.json",
            dict(
                status="complete",
                identity=identity,
                steps=p["steps"],
                limited_check=not p["accuracy"]
                or p["ppl_windows"] is not None
                or p["acc_limit"] is not None,
                provenance=p["scope"],
            ),
        )
        print("COMPLETE", out, flush=True)
