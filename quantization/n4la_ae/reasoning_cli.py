"""Local frozen-input verification of the paper's DeepSeek reasoning model."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .cache_io import fingerprint_file, sha256_file
from .common import ROOT, read, require, write
from .identity import code_fingerprint, input_files
from .reasoning_inputs import (
    checkpoint_format,
    read_requests,
    validate_model_directory,
    validate_paths,
)
from .reasoning_scoring import summarize_rows

KEYS = {
    "CUDA_VISIBLE_DEVICES",
    "N4LA_REASONING_MODEL_DIR",
    "N4LA_REASONING_NVFP4",
    "N4LA_REASONING_SPR_1_4",
    "N4LA_REASONING_TASKS_DIR",
    "N4LA_REASONING_OUTPUT_DIR",
    "N4LA_REASONING_TASKS",
    "N4LA_REASONING_VARIANTS",
    "N4LA_REASONING_BACKEND",
    "N4LA_REASONING_LOAD_STRATEGY",
    "N4LA_REASONING_QUICK_LIMIT",
    "N4LA_REASONING_QUICK_TOKENS",
    "N4LA_REASONING_CONTEXT",
    "N4LA_REASONING_WORKERS",
    "N4LA_REASONING_GPU_MEMORY_UTILIZATION",
}


class Settings:
    def __init__(self, config=None, *, environ=None, interactive=True, stream=None):
        environ = os.environ if environ is None else environ
        self.values = dict(config or {})
        require(
            not (set(self.values) - KEYS), "Unknown reasoning configuration setting"
        )
        require(
            all(
                isinstance(v, (str, int, float)) and not isinstance(v, bool)
                for v in self.values.values()
            ),
            "Reasoning configuration values must be strings or numbers",
        )
        self.values.update({k: environ[k] for k in KEYS if k in environ})
        self.stream = sys.stdin if stream is None else stream
        self.interactive = interactive and self.stream.isatty()
        self.used = {}

    def get(self, key, default=None):
        value = self.values.get(key, default)
        if value is None or not str(value).strip():
            if self.interactive:
                print(key + ": ", end="", file=sys.stderr, flush=True)
                value = self.stream.readline().rstrip("\r\n")
                self.values[key] = value
            require(
                value is not None and bool(str(value).strip()),
                "Missing reasoning setting: " + key,
            )
        self.used[key] = str(value)
        return str(value)

    def integer(self, key, default):
        try:
            value = int(self.get(key, default))
        except ValueError as error:
            raise ValueError(key + " must be a positive integer") from error
        require(value > 0, key + " must be positive")
        return value

    def path(self, key):
        return Path(self.get(key)).expanduser().resolve()


def select(value, allowed):
    result = [x.strip() for x in value.split(",") if x.strip()]
    require(
        result and len(result) == len(set(result)) and set(result) <= set(allowed),
        "Invalid or duplicate selection: " + value,
    )
    return result


def environment_versions():
    versions = {}
    for name in [
        "torch",
        "transformers",
        "vllm",
        "lm_eval",
        "lighteval",
        "math-verify",
    ]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, executable=sys.executable, packages=versions)


def build_plan(mode, settings, *, root=ROOT):
    profile = read(root / "recipes/reasoning_profiles.json")
    tasks = select(
        settings.get(
            "N4LA_REASONING_TASKS",
            "math500" if mode == "quick" else ",".join(profile["tasks"]),
        ),
        profile["tasks"],
    )
    variants = select(
        settings.get("N4LA_REASONING_VARIANTS", "nvfp4,spr-1:4"), profile["variants"]
    )
    backend = settings.get("N4LA_REASONING_BACKEND", "vllm-bfp8")
    require(backend in {"native-hf", "vllm-bfp8"}, "Unsupported reasoning backend")
    load_strategy = settings.get("N4LA_REASONING_LOAD_STRATEGY", "eager")
    require(load_strategy in {"eager", "lazy"}, "Unsupported reasoning load strategy")
    model = settings.path("N4LA_REASONING_MODEL_DIR")
    validate_model_directory(model, profile)
    task_dir = settings.path("N4LA_REASONING_TASKS_DIR")
    output = settings.path("N4LA_REASONING_OUTPUT_DIR") / mode
    limit = (
        settings.integer("N4LA_REASONING_QUICK_LIMIT", 2) if mode == "quick" else None
    )
    max_tokens = (
        settings.integer("N4LA_REASONING_QUICK_TOKENS", 1024)
        if mode == "quick"
        else profile["full_generation_tokens"]
    )
    context = settings.integer("N4LA_REASONING_CONTEXT", profile["full_context_tokens"])
    require(
        mode != "full" or context >= profile["full_context_tokens"],
        "Full reasoning requires at least40960 context tokens",
    )
    require(context > max_tokens, "Context must leave room for prompt plus generation")
    workers = settings.integer("N4LA_REASONING_WORKERS", 4)
    utilization = float(settings.get("N4LA_REASONING_GPU_MEMORY_UTILIZATION", ".92"))
    require(0 < utilization < 0.98, "GPU memory utilization must be between0 and.98")
    checkpoints = {}
    for variant in variants:
        key = "N4LA_REASONING_NVFP4" if variant == "nvfp4" else "N4LA_REASONING_SPR_1_4"
        path = settings.path(key)
        validate_model_directory(path if backend == "vllm-bfp8" else model, profile)
        checkpoints[variant] = dict(
            path=str(path), storage=checkpoint_format(path, variant, backend)
        )
    require(
        len({v["path"] for v in checkpoints.values()}) == len(variants),
        "NVFP4 and SPR checkpoints must be distinct",
    )
    requests, manifest = read_requests(task_dir, tasks, profile, mode, limit, 1)
    inputs = [model, task_dir, *(Path(v["path"]) for v in checkpoints.values())]
    validate_paths(output, inputs)
    payload = dict(
        schema_version=1,
        environment=environment_versions(),
        mode=mode,
        model=profile["model"],
        model_dir=str(model),
        backend=backend,
        safetensors_load_strategy=load_strategy,
        checkpoints=checkpoints,
        tasks=tasks,
        task_dir=str(task_dir),
        output=str(output),
        max_new_tokens=max_tokens,
        context_tokens=context,
        workers=workers,
        gpu_memory_utilization=utilization,
        profile=profile,
        task_manifest=manifest,
        requests=requests,
        request_count=len(requests),
        source_fingerprint=code_fingerprint(root),
        limited_check=mode == "quick",
        paper_protocol_identity_established=False,
        scope="Frozen local prompts and paper-specified model/tasks; historical prompt/seed/weight identity not independently established; no automatic paper-reproduction claim",
    )
    return payload


def request_key(row):
    return row["task"], str(row["question_id"]), row["repeat"]


def run_plan(plan, settings, *, resume=False, root=ROOT, execute=subprocess.run):
    require(__debug__, "Run without Python optimization")
    device = settings.get("CUDA_VISIBLE_DEVICES").strip()
    require(
        bool(re.fullmatch(r"(?:\d+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", device)),
        "Expose exactly one eligible GPU index or UUID",
    )
    require(
        code_fingerprint(root) == plan["source_fingerprint"],
        "Source changed after planning",
    )
    out = Path(plan["output"])
    inputs = [
        Path(plan["model_dir"]),
        Path(plan["task_dir"]),
        *(Path(x["path"]) for x in plan["checkpoints"].values()),
    ]
    validate_paths(out, inputs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            resume or not any(p.name != ".lock" for p in out.iterdir()),
            "Output exists; use a new directory or --resume",
        )
        files = {}
        for path in inputs:
            for file in input_files(path):
                files[str(file.resolve())] = dict(
                    fingerprint=fingerprint_file(file),
                    sha256=sha256_file(file, memo_dir=out / ".hash_memo"),
                )
        identity = hashlib.sha256(
            json.dumps(dict(plan=plan, inputs=files), sort_keys=True).encode()
        ).hexdigest()
        record = dict(identity=identity, plan=plan, inputs=files)
        if (out / "plan.json").exists():
            require(
                read(out / "plan.json")["identity"] == identity,
                "Inputs/options/source changed; choose a new output",
            )
        write(out / "plan.json", record)
        (out / "completion.json").unlink(missing_ok=True)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=device,
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            SMS_ATTN_IMPLEMENTATION="eager",
            OMP_NUM_THREADS=str(plan["workers"]),
            MKL_NUM_THREADS=str(plan["workers"]),
            TOKENIZERS_PARALLELISM="false",
        )
        rows = []
        for variant in plan["checkpoints"]:
            with (out / (variant.replace(":", "_") + ".log")).open("a") as log:
                execute(
                    [
                        sys.executable,
                        "-m",
                        "n4la_ae.reasoning_worker",
                        "--plan",
                        str(out / "plan.json"),
                        "--variant",
                        variant,
                    ],
                    cwd=root,
                    env=dict(
                        env,
                        PYTHONPATH=str(root) + os.pathsep + env.get("PYTHONPATH", ""),
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            variant_dir = out / variant.replace(":", "_")
            complete = read(variant_dir / "completion.json")
            require(
                complete["identity"] == identity, "Variant completion identity differs"
            )
            path = variant_dir / "responses.jsonl"
            require(
                sha256_file(path) == complete["responses_sha256"],
                "Response journal changed",
            )
            with path.open() as stream:
                values = [json.loads(line) for line in stream if line.strip()]
            expected = {request_key(r) for r in plan["requests"]}
            require(
                len(values) == len(expected)
                and {request_key(r) for r in values} == expected,
                "Incomplete response grid",
            )
            rows.extend(values)
        require(
            code_fingerprint(root) == plan["source_fingerprint"],
            "Source changed during execution",
        )
        for name, entry in files.items():
            require(
                fingerprint_file(name) == entry["fingerprint"],
                "Original input changed during execution",
            )
        summaries = summarize_rows(rows)
        comparisons = []
        for task in plan["tasks"]:
            paired = {
                (x["variant"], request_key(x)): x for x in rows if x["task"] == task
            }
            if len(plan["checkpoints"]) == 2:
                delta = []
                for request in [x for x in plan["requests"] if x["task"] == task]:
                    a, b = (
                        paired[v, request_key(request)] for v in ["nvfp4", "spr-1:4"]
                    )
                    require(
                        all(a[k] == b[k] for k in ["gold", "prompt_sha256", "seed"]),
                        "Unpaired comparison",
                    )
                    delta.append(b["correct"] - a["correct"])
                comparisons.append(
                    dict(
                        task=task,
                        spr_minus_nvfp4_pp=100 * sum(delta) / len(delta),
                        paper_delta_comparable=False,
                    )
                )
        result = dict(
            status=(
                "quick_limited_complete"
                if plan["limited_check"]
                else "full_frozen_input_complete"
            ),
            identity=identity,
            scope=plan["scope"],
            paper_protocol_identity_established=False,
            limited_check=plan["limited_check"],
            summaries=summaries,
            paired_comparisons=comparisons,
        )
        write(out / "summary.json", result)
        write(out / "completion.json", result)
        print(json.dumps(result, indent=2))
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "full"])
    parser.add_argument(
        "--config", type=Path, default=os.environ.get("N4LA_REASONING_CONFIG")
    )
    parser.add_argument("--dry-run", "--plan", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = read(args.config) if args.config else {}
        require(isinstance(config, dict), "Reasoning config must be an object")
        settings = Settings(config, interactive=not args.non_interactive)
        plan = build_plan(args.mode, settings)
        if args.dry_run:
            # Do not dump benchmark prompts into a shared terminal transcript.
            display = {k: v for k, v in plan.items() if k != "requests"}
            print(json.dumps(dict(status="planned_not_executed", **display), indent=2))
        else:
            run_plan(plan, settings, resume=args.resume)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print("ERROR:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
