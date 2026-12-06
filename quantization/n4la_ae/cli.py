"""Portable CLI: inspect the environment, plan a run, or supervise execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import identity, planning, runner
from .common import ROOT
from .common import read as read
from .common import require as require
from .common import write as write
from .identity import input_files as input_files


def code_fingerprint():
    """Compatibility entry point using the CLI's current package root."""
    return identity.code_fingerprint(ROOT)


def plan(args):
    return planning.plan(args, root=ROOT, source_fingerprint=code_fingerprint)


def run_job(p, resume):
    return runner.run_job(p, resume, root=ROOT, source_fingerprint=code_fingerprint)


def doctor():
    import importlib.metadata

    names = [
        "torch",
        "transformers",
        "accelerate",
        "datasets",
        "lm_eval",
        "safetensors",
        "triton",
        "numpy",
        "sqlitedict",
        "mamba-ssm",
        "causal-conv1d",
    ]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    print(
        json.dumps(
            dict(python=sys.version, versions=versions, gpu_not_allocated=True),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    for command in ("plan", "run"):
        q = sub.add_parser(command)
        q.add_argument(
            "--model", choices=["qwen3-8b", "nano9b", "llama3.3-70b"], required=True
        )
        q.add_argument(
            "--method", choices=["nvfp4", "spr", "m2xfp", "msq-a8"], required=True
        )
        q.add_argument(
            "--phase", choices=["quantize", "evaluate", "all"], default="all"
        )
        q.add_argument("--ratio", choices=["1:2", "1:4", "1:8", "1:16"], default="1:4")
        q.add_argument("--model-dir", type=Path, required=True)
        q.add_argument("--checkpoint", type=Path)
        q.add_argument("--calibration", type=Path)
        q.add_argument("--texts", type=Path)
        q.add_argument("--output", type=Path, required=True)
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--batch-size", type=int, default=4)
        q.add_argument("--seed", type=int)
        q.add_argument("--eager-cache", action="store_true")
        q.add_argument("--no-hash-memo", action="store_true")
        q.add_argument("--allow-network", action="store_true")
        q.add_argument("--ppl-windows", type=int)
        q.add_argument("--skip-accuracy", action="store_true")
        q.add_argument("--acc-limit", type=float)
        q.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            doctor()
        else:
            value = plan(args)
            if args.command == "plan":
                print(json.dumps(value, indent=2))
            else:
                run_job(value, args.resume)
    except (ValueError, RuntimeError, OSError) as error:
        print("ERROR:", error, file=sys.stderr)
        return 1
    return 0
