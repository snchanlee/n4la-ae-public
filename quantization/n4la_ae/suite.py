"""Preflight and run representative quick checks or the full fourteen-case matrix.

Only orchestration is added here. Each case calls the existing run.py executor,
which retains input hashes, output validation, isolated stages and resume rules.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .common import ROOT, read, require, write
from .evaluation import COUNTS
from .identity import code_fingerprint
from .planning import plan as canonical_plan
from .suite_config import MODEL_PREFIXES, Settings, read_config, save_config

RATIOS = ("1:2", "1:4", "1:8", "1:16")
MODELS = tuple(MODEL_PREFIXES)
METHODS = ("nvfp4", "m2xfp", "msq-a8", "spr")


def tokens(value, allowed, label):
    values = [x.strip() for x in value.split(",") if x.strip()]
    require(
        values and len(set(values)) == len(values), label + " is empty or duplicated"
    )
    require(set(values) <= set(allowed), "Unsupported " + label + ": " + value)
    return values


def selected_cases(profile, settings):
    models = tokens(settings.get("N4LA_MODELS", ",".join(MODELS)), MODELS, "models")
    defaults = "nvfp4,spr" if profile == "quick" else ",".join(METHODS)
    methods = tokens(settings.get("N4LA_METHODS", defaults), METHODS, "methods")
    ratio_default = "1:4" if profile == "quick" else ",".join(RATIOS)
    ratios = tokens(settings.get("N4LA_RATIOS", ratio_default), RATIOS, "SPR ratios")
    return [
        (model, method, ratio)
        for model in models
        for method in methods
        for ratio in (ratios if method == "spr" else [None])
    ]


def require_dense_model(path, key):
    config = read(path / "config.json") if (path / "config.json").is_file() else {}
    require(
        not config.get("quantization_config"),
        key + " must be an original dense model, not an NVFP4/quantized snapshot",
    )
    metadata = (
        read(path / "metadata.json") if (path / "metadata.json").is_file() else {}
    )
    require(
        not metadata.get("quant_method")
        and "packed" not in str(metadata.get("storage", "")).lower(),
        key + " must be an HF dense snapshot, not a packed checkpoint",
    )


def validate_texts(path):
    for filename, minimum in [
        ("wikitext2_raw_test.json", 1),
        ("c4_validation_first_2048.json", 2048),
    ]:
        file = path / filename
        require(file.is_file(), "N4LA_TEXTS_DIR is missing " + filename)
        payload = read(file)
        rows = payload.get("texts") if isinstance(payload, dict) else payload
        require(
            isinstance(rows, list)
            and len(rows) >= minimum
            and all(isinstance(x, str) and x.strip() for x in rows),
            "Invalid frozen evaluation corpus: " + filename,
        )


def validate_packed_metadata(checkpoint, *, method, phase, ratio):
    """Use the checkpoint's own identity, never its caller's chosen label."""
    metadata_path = checkpoint / "metadata.json"
    needs_pruned_checkpoint = method == "spr" and phase == "evaluate"
    require(
        metadata_path.is_file() or not needs_pruned_checkpoint,
        "Supplied SPR checkpoint requires its own metadata.json: " + str(checkpoint),
    )
    if not metadata_path.is_file():
        # Original HF NVFP4 snapshots may not contain SMS metadata. The existing
        # worker still validates packed U8 codes and scale tensors before loading.
        return
    metadata = read(metadata_path)
    require(isinstance(metadata, dict), "Checkpoint metadata.json must be an object")
    if needs_pruned_checkpoint:
        require(
            metadata.get("stage") == "pruning" and metadata.get("structured") == ratio,
            "SPR checkpoint metadata must declare stage=pruning and structured="
            + str(ratio)
            + ": "
            + str(checkpoint),
        )
    else:
        structured = metadata.get("structured")
        unstructured = (
            structured is None
            or structured is False
            or (
                isinstance(structured, str)
                and structured.strip().lower() in {"", "none", "unstructured"}
            )
        )
        require(
            str(metadata.get("stage", "")).lower() != "pruning" and unstructured,
            "NVFP4 baseline/generation source must not be a pruned checkpoint: "
            + str(checkpoint),
        )


def protected_input_paths(suite):
    """Collect the union of every case's actual inputs, resolving aliases."""
    return {
        Path(job["plan"][key]).resolve()
        for job in suite["jobs"]
        for key in ("model_dir", "checkpoint", "texts", "calibration")
        if job["plan"][key] is not None
    }


def validate_suite_paths(suite):
    """Protect all inputs from suite bookkeeping and every case's output."""
    outputs = {
        Path(suite["output"]).resolve(),
        *(Path(job["plan"]["output"]).resolve() for job in suite["jobs"]),
    }
    # Bookkeeping writes must never follow pre-existing file aliases. Input
    # views inside individual jobs are deliberately not swept: their shard
    # symlinks are read-only inputs created by the canonical worker.
    suite_root = Path(suite["output"]).resolve()
    for name in (
        ".suite.lock",
        "suite_plan.json",
        "suite_plan.json.tmp",
        "summary.json",
        "summary.json.tmp",
        "summary.csv",
        "suite_complete.json",
        "suite_complete.json.tmp",
    ):
        require(
            not (suite_root / name).is_symlink(),
            "Suite bookkeeping must not be a symlink: " + str(suite_root / name),
        )
    for output in outputs:
        for input_path in protected_input_paths(suite):
            require(
                output != input_path
                and not input_path.is_relative_to(output)
                and not output.is_relative_to(input_path),
                "Suite output overlaps an input path: "
                + str(output)
                + " <-> "
                + str(input_path),
            )


def validate_save_config(path, suite):
    """Keep configuration writes outside all input trees and owned outputs."""
    requested = Path(path).expanduser()
    require(
        not requested.is_symlink(), "Saved config destination must not be a symlink"
    )
    target = requested.resolve()
    for input_path in protected_input_paths(suite):
        require(
            target != input_path
            and not (input_path.is_dir() and target.is_relative_to(input_path)),
            "Saved config must not overwrite or be inside an input: " + str(target),
        )
    output = Path(suite["output"]).resolve()
    require(
        target != output and not target.is_relative_to(output),
        "Saved config must be outside the suite-owned output directory",
    )
    return target


def key_for(model, suffix):
    return f"N4LA_{MODEL_PREFIXES[model]}_{suffix}"


def build_suite(profile, settings, *, generate=False, root=ROOT):
    require(profile in {"quick", "full"}, "Unknown suite profile")
    source_identity = code_fingerprint(root)
    if generate:
        settings.explicit.add("N4LA_GENERATE")
    generate = generate or settings.boolean("N4LA_GENERATE")
    settings.used["N4LA_GENERATE"] = "1" if generate else "0"
    cases = selected_cases(profile, settings)
    texts = settings.path("N4LA_TEXTS_DIR")
    validate_texts(texts)
    output = settings.path("N4LA_OUTPUT_DIR")
    mode = "generate" if generate else "checkpoints"
    suite_root = output / profile / mode
    workers = settings.positive_int("N4LA_WORKERS", 4)
    batch_size = settings.positive_int("N4LA_BATCH_SIZE", 4)
    quick_accuracy = profile == "quick" and settings.boolean("N4LA_QUICK_ACCURACY")
    windows = (
        settings.positive_int("N4LA_QUICK_PPL_WINDOWS", 1)
        if profile == "quick"
        else None
    )
    acc_limit = (
        settings.positive_int("N4LA_QUICK_ACC_LIMIT", 32) if quick_accuracy else None
    )
    allow_network = settings.boolean("N4LA_ALLOW_NETWORK")
    eager_cache = settings.boolean("N4LA_EAGER_CACHE")
    no_hash_memo = settings.boolean("N4LA_NO_HASH_MEMO")
    jobs = []
    for model, method, ratio in cases:
        native = method in {"nvfp4", "spr"}
        model_key = key_for(model, "MODEL_DIR" if native else "DENSE_MODEL_DIR")
        model_dir = settings.path(model_key)
        if not native:
            require_dense_model(model_dir, model_key)
        phase = "all" if generate and method != "nvfp4" else "evaluate"
        calibration = None
        if method == "nvfp4" or (method == "spr" and generate):
            checkpoint = settings.path(key_for(model, "NVFP4"))
        elif method == "spr":
            checkpoint = settings.path(key_for(model, "SPR_" + ratio.replace(":", "_")))
        elif phase == "evaluate":
            checkpoint = settings.path(
                key_for(model, "M2XFP_CACHE" if method == "m2xfp" else "MSQA8_CACHE")
            )
        else:
            checkpoint = None
        if checkpoint is not None:
            require(
                checkpoint.is_dir() if native else checkpoint.is_file(),
                "Checkpoint type differs for " + model + "/" + method,
            )
        if native:
            validate_packed_metadata(
                checkpoint, method=method, phase=phase, ratio=ratio
            )
        if phase == "all" and method in {"spr", "msq-a8"}:
            calib_key = (
                "N4LA_NANO_MIXED_CALIBRATION_JSONL"
                if model == "nano9b" and method == "spr" and ratio == "1:8"
                else "N4LA_CALIBRATION_JSONL"
            )
            calibration = settings.path(calib_key)
        case_id = method if ratio is None else "spr-" + ratio.replace(":", "_")
        arguments = SimpleNamespace(
            model=model,
            method=method,
            phase=phase,
            ratio=ratio or "1:4",
            model_dir=model_dir,
            checkpoint=checkpoint,
            calibration=calibration,
            texts=texts,
            output=suite_root / "jobs" / model / case_id,
            workers=workers,
            batch_size=batch_size,
            seed=None,
            eager_cache=eager_cache,
            no_hash_memo=no_hash_memo,
            allow_network=allow_network,
            ppl_windows=windows,
            skip_accuracy=profile == "quick" and not quick_accuracy,
            acc_limit=acc_limit,
        )
        # Validate every selected case before starting any subprocess/GPU work.
        validated = canonical_plan(
            arguments, root=root, source_fingerprint=lambda: source_identity
        )
        argv = command_arguments(arguments, root=root)
        jobs.append(
            dict(
                model=model,
                method=method,
                ratio=ratio,
                case_id=case_id,
                plan=validated,
                argv=argv,
            )
        )
    require(
        code_fingerprint(root) == source_identity,
        "Source changed during suite preflight",
    )
    expected = {
        (m, method, ratio)
        for m in MODELS
        for method in METHODS
        for ratio in (RATIOS if method == "spr" else [None])
    }
    payload = dict(
        paper_grid_complete=set(cases) == expected,
        schema_version=1,
        profile=profile,
        source_mode=mode,
        output=str(suite_root),
        jobs=jobs,
    )
    validate_suite_paths(payload)
    payload["identity"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return payload


def command_arguments(args, *, root=ROOT):
    argv = [
        sys.executable,
        str(root / "run.py"),
        "run",
        "--model",
        args.model,
        "--method",
        args.method,
        "--phase",
        args.phase,
        "--ratio",
        args.ratio,
        "--model-dir",
        str(args.model_dir),
        "--texts",
        str(args.texts),
        "--output",
        str(args.output),
        "--workers",
        str(args.workers),
        "--batch-size",
        str(args.batch_size),
    ]
    for name in ("checkpoint", "calibration", "ppl_windows", "acc_limit"):
        value = getattr(args, name)
        if value is not None:
            argv += ["--" + name.replace("_", "-"), str(value)]
    for name in ("skip_accuracy", "eager_cache", "no_hash_memo", "allow_network"):
        if getattr(args, name):
            argv.append("--" + name.replace("_", "-"))
    return argv


def cuda_device(settings):
    value = settings.get("CUDA_VISIBLE_DEVICES", required=True).strip()
    require(
        bool(re.fullmatch(r"(?:\d+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", value)),
        "CUDA_VISIBLE_DEVICES must explicitly name exactly one eligible GPU index/UUID",
    )
    return value


def collected_result(job, profile, reference):
    out = Path(job["plan"]["output"])
    completed = read(out / "completion.json")
    execution = read(out / "plan.json")
    require(
        completed.get("status") == "complete",
        "Case did not complete: " + job["case_id"],
    )
    require(
        completed.get("identity") == execution.get("identity"),
        "Case completion identity differs",
    )
    require(
        execution.get("plan") == job["plan"],
        "Case source/options changed after suite preflight",
    )
    limited = (
        job["plan"]["ppl_windows"] is not None
        or not job["plan"]["accuracy"]
        or job["plan"]["acc_limit"] is not None
    )
    require(completed.get("limited_check") is limited, "Case evaluation scope differs")
    if job["method"] in {"nvfp4", "spr"}:
        metrics = read(out / "metrics.json")["evaluation"]
        wiki, c4 = metrics["ppl"], metrics["ppl_c4"]
    else:
        rows = read(out / "baseline/combined.json")["rows"]
        require(len(rows) == 1, "Expected one baseline result")
        metrics = rows[0]["evaluation"]
        wiki, c4 = metrics["wiki_ppl"], metrics["c4_ppl"]
    require(
        all(not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in (wiki, c4)),
        "Invalid PPL metrics",
    )
    avg = metrics.get("avg_acc") if job["plan"]["accuracy"] else None
    if job["plan"]["accuracy"]:
        require(
            set(metrics.get("acc", {})) == set(COUNTS),
            "Incomplete six-task accuracy result",
        )
        require(
            avg is not None and math.isfinite(avg) and 0 <= avg <= 100,
            "Invalid accuracy mean",
        )
    row = dict(
        model=job["model"],
        method=job["method"],
        ratio=job["ratio"],
        status="quick_limited_complete" if limited else "full_case_complete",
        wiki_ppl=wiki,
        c4_ppl=c4,
        avg_acc_pct=avg,
        output=str(out),
        limited_check=limited,
    )
    expected = reference.get((job["model"], job["method"], job["ratio"]))
    if expected:
        row.update(
            paper_wiki_ppl=expected["paper_wiki_ppl"],
            paper_c4_ppl=expected["paper_c4_ppl"],
            paper_avg_acc_pct=expected["paper_avg_acc_pct"],
        )
        # A subset/window cap changes the experiment: paper deltas would mislead.
        if not limited:
            row.update(
                wiki_delta=wiki - float(expected["paper_wiki_ppl"]),
                c4_delta=c4 - float(expected["paper_c4_ppl"]),
                accuracy_delta_pp=avg - float(expected["paper_avg_acc_pct"]),
            )
    return row


def reference_rows(root=ROOT):
    path = root / "reference/previous_full_evaluations.json"
    if not path.is_file():
        return {}
    result = {}
    models = {"qwen3_8b": "qwen3-8b", "nemotron_nano_9b": "nano9b"}
    for row in read(path)["rows"]:
        method = row["method"]
        ratio = method.split("SPR-", 1)[1] if method.startswith("SPR-") else None
        key = (
            "spr"
            if ratio
            else {"NVFP4": "nvfp4", "M2XFP": "m2xfp", "MSQ-A8": "msq-a8"}[method]
        )
        result[models[row["model"]], key, ratio] = row
    return result


def write_summary(out, rows, state):
    write(out / "summary.json", dict(**state, rows=rows))
    fields = [
        "model",
        "method",
        "ratio",
        "status",
        "wiki_ppl",
        "c4_ppl",
        "avg_acc_pct",
        "limited_check",
        "paper_wiki_ppl",
        "paper_c4_ppl",
        "paper_avg_acc_pct",
        "wiki_delta",
        "c4_delta",
        "accuracy_delta_pp",
        "output",
    ]
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def execute_suite(suite, settings, *, resume=False, run=subprocess.run, root=ROOT):
    validate_suite_paths(suite)
    device = cuda_device(settings)
    require(
        all(
            j["plan"]["code_fingerprint"] == code_fingerprint(root)
            for j in suite["jobs"]
        ),
        "Source changed after suite preflight",
    )
    out = Path(suite["output"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Suite is already running") from error
        old = out / "suite_plan.json"
        meaningful = [p for p in out.iterdir() if p.name != ".suite.lock"]
        require(
            resume or not meaningful,
            "Suite output exists; choose a new output root or --resume",
        )
        if old.exists():
            require(
                read(old)["identity"] == suite["identity"],
                "Suite plan changed; choose a new output root",
            )
        write(old, suite)
        (out / "suite_complete.json").unlink(missing_ok=True)
        rows = []
        state = dict(
            status="running",
            identity=suite["identity"],
            profile=suite["profile"],
            cases=len(suite["jobs"]),
            completed_cases=0,
        )
        write_summary(out, rows, state)
        reference = reference_rows(root)
        try:
            for job in suite["jobs"]:
                argv = [*job["argv"], *(["--resume"] if resume else [])]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                print("RUN", job["model"], job["case_id"], flush=True)
                run(argv, check=True, env=env, cwd=root)
                rows.append(collected_result(job, suite["profile"], reference))
                state["completed_cases"] = len(rows)
                write_summary(out, rows, state)
        except Exception as error:
            state.update(status="failed", error=str(error))
            write_summary(out, rows, state)
            raise
        state["status"] = (
            "quick_limited_complete"
            if suite["profile"] == "quick"
            else (
                "full_paper_matrix_complete"
                if suite["paper_grid_complete"]
                else "full_selected_matrix_complete"
            )
        )
        write_summary(out, rows, state)
        write(out / "suite_complete.json", state)
        print(state["status"], out, flush=True)
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["quick", "full", "configure"])
    parser.add_argument(
        "--profile",
        choices=["quick", "full"],
        default="quick",
        help="Profile for configure",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=os.environ.get("N4LA_CONFIG"),
        help="Flat JSON settings; environment overrides it",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        help="Create private JSON settings without overwriting an existing file",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate SPR/baseline caches from supplied packed/dense originals before evaluation",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        "--plan",
        action="store_true",
        help="Validate all cases and print a plan without GPU allocation",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Fail with named missing settings instead of prompting",
    )
    args = parser.parse_args(argv)
    try:
        settings = Settings(
            read_config(args.config), interactive=not args.non_interactive
        )
        profile = args.profile if args.command == "configure" else args.command
        suite = build_suite(profile, settings, generate=args.generate)
        settings.get(
            "CUDA_VISIBLE_DEVICES",
            required=(args.command == "configure" and settings.interactive)
            or (args.command != "configure" and not args.dry_run),
        )
        if args.save_config:
            save_config(validate_save_config(args.save_config, suite), settings)
        if args.command == "configure":
            print(
                json.dumps(
                    {k: v for k, v in settings.used.items() if k in settings.explicit},
                    indent=2,
                )
            )
        elif args.dry_run:
            print(json.dumps(dict(status="planned_not_executed", **suite), indent=2))
        else:
            execute_suite(suite, settings, resume=args.resume)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print("ERROR:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
