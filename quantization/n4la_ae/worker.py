"""One isolated CUDA worker: dispatch a backend, validate, then write receipts."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from . import model_loading
from .backends import run_baseline, run_evaluate, run_quantize
from .cache_io import sha256_file
from .common import ROOT, read, require, write
from .evaluation import COUNTS as COUNTS
from .evaluation import evaluation_flags as evaluation_flags
from .inputs import checkpoint_view as checkpoint_view
from .inputs import load_calibration as load_calibration
from .inputs import source_checkpoint as source_checkpoint
from .model_loading import NANO_SOURCE_SHA256
from .model_loading import native_loader as native_loader
from .validation import validate_stage


def verify_nano_source(model):
    """Compatibility entry point for callers overriding the expected source digest."""
    return model_loading.verify_nano_source(model, expected_sha256=NANO_SOURCE_SHA256)


def main():
    require(__debug__, "Run without Python optimization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--step", choices=["quantize", "evaluate", "baseline"], required=True
    )
    a = parser.parse_args()
    record = read(a.plan)
    p = record["plan"]
    out = Path(p["output"])
    step = a.step
    runtime = p["recipe"]["runtime"] if step == "quantize" else "runtime"
    sys.path[:0] = [
        str(ROOT / runtime),
        str(ROOT / runtime / "Baselines/UnifiedQuantEval"),
    ]
    import numpy as np
    import torch

    # isort: split
    # Import after PyTorch to preserve the validated native-library load order.
    import sqlite3  # noqa: F401

    import sqlitedict  # noqa: F401

    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Expose exactly one CUDA GPU before running",
    )
    torch.set_num_threads(p["workers"])
    random.seed(p["seed"])
    np.random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    audit = dict(
        step=step,
        source_runtime=runtime,
        torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        math_changed=False,
        cache_mmap=p["mmap_cache"],
    )
    started = time.time()
    artifacts = []
    previous = sys.argv
    try:
        execute = {
            "quantize": run_quantize,
            "evaluate": run_evaluate,
            "baseline": run_baseline,
        }[step]
        metrics, artifacts = execute(p, out, audit, record)
        validate_stage(p, out, step, metrics, audit, record, artifacts)
        write(out / (step + "_runtime.json"), audit)
        artifacts.append(out / (step + "_runtime.json"))
        outputs = [
            dict(
                path=str(file.relative_to(out)),
                bytes=file.stat().st_size,
                sha256=sha256_file(
                    file, memo_dir=out / ".hash_memo" if p["hash_memo"] else None
                ),
            )
            for file in artifacts
        ]
        write(
            out / (step + "_complete.json"),
            dict(
                status="complete_validated_stage",
                identity=record["identity"],
                seconds=time.time() - started,
                outputs=outputs,
                controlled_regeneration=step == "quantize",
            ),
        )
    finally:
        sys.argv = previous
