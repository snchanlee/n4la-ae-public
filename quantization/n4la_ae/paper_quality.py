"""Six paper models: fresh native SPR generation and measured PPL/AvgAcc.

Planning uses only the standard library. Stage workers are isolated so the
coordinator can acquire the required GPU leases for each phase separately.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .common import ROOT, read, require, write
from .evaluation import COUNTS, accuracy_validation
from .paper_identity import verify_identity, warm_external_code
from .paper_resources import batch_limit, quality_batch_caps, stage_disk_gib

RUNTIME = ROOT / "runtime_paper"
RECIPE_FILE = ROOT / "recipes/paper_models.json"


def model_profiles():
    return read(RECIPE_FILE)["models"]


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_identity(model_dir, checkpoint):
    result = {}
    for label, root in (("model", model_dir), ("checkpoint", checkpoint)):
        require(root.is_dir(), f"Missing {label} directory: {root}")
        files = {}
        for p in sorted(root.iterdir()):
            if not p.is_file():
                continue
            stat = p.stat()
            item = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if p.suffix in (".json", ".py"):
                item["sha256"] = _digest(p)
            files[p.name] = item
        result[label] = files
    require("config.json" in result["model"], "Model configuration missing")
    return result


def _verify_runtime():
    manifest = read(RUNTIME / "source_manifest.json")
    for row in manifest["files"]:
        require(
            _digest(RUNTIME / row["path"]) == row["packaged_sha256"],
            "Paper numerical source changed: " + row["path"],
        )


def plan_quality(config, model_key, method, output):
    """Plan NVFP4 or newly generated SPR1:4; no CUDA or network calls."""
    profiles = model_profiles()
    require(model_key in profiles, "Unsupported paper model: " + model_key)
    require(method in {"nvfp4", "spr"}, "Paper quality supports NVFP4 and SPR")
    profile = profiles[model_key]
    ratio = config.get("ratio", "1:4")
    require(ratio in profile["spr_ratios"], "Unregistered SPR recipe: " + ratio)
    mode = config.get("profile", "quick")
    require(mode in {"quick", "full"}, "Expected quick or full profile")
    inputs = config.get("model_inputs", {}).get(model_key, {})
    require(
        inputs.get("model_dir") and inputs.get("checkpoint"),
        "Missing prepared original/model metadata for " + model_key,
    )
    model_dir = Path(inputs["model_dir"]).expanduser().resolve()
    checkpoint = Path(inputs["checkpoint"]).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    require(
        not output.is_relative_to(checkpoint) and not checkpoint.is_relative_to(output),
        "Outputs must not overlap original checkpoint",
    )
    require(
        not output.is_relative_to(model_dir) and not model_dir.is_relative_to(output),
        "Outputs must not overlap model metadata",
    )
    texts = Path(inputs.get("texts") or config.get("texts", "")).expanduser().resolve()
    for filename in ("wikitext2_raw_test.json", "c4_validation_first_2048.json"):
        require((texts / filename).is_file(), "Missing evaluation texts: " + filename)
    calibration = inputs.get("calibration") or config.get("calibration")
    if method == "spr":
        require(
            calibration and Path(calibration).is_file(), "SPR needs a calibration JSONL"
        )
    cap = config.get("ppl_windows", 1) if mode == "quick" else None
    ppl_only = mode == "quick" and config.get("ppl_only", False)
    limit = config.get("acc_limit", 4) if mode == "quick" and not ppl_only else None
    if mode == "quick":
        require(
            isinstance(cap, int) and not isinstance(cap, bool) and cap > 0,
            "Quick requires a positive PPL window cap",
        )
        if not ppl_only:
            require(
                isinstance(limit, (float, int))
                and not isinstance(limit, bool)
                and limit > 0,
                "Quick requires a positive accuracy document limit",
            )
    identity = _source_identity(model_dir, checkpoint)
    metadata_file = checkpoint / "metadata.json"
    if metadata_file.exists():
        metadata = read(metadata_file)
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
            metadata.get("stage") != "pruning" and unstructured,
            "Paper cases must start from original NVFP4, not an adopted SPR checkpoint",
        )
        require(
            metadata.get("quant_method") in (None, "nvidia_nvfp4"),
            "Expected original native NVIDIA NVFP4 input",
        )
        source_model = metadata.get(
            "canonical_source_model", metadata.get("source_model")
        )
        require(
            not source_model or source_model == profile["hf_repo"],
            "Original checkpoint model identity differs from selected paper model",
        )
    registered_identity = verify_identity(model_key, model_dir, checkpoint)
    base = dict(
        model=model_key,
        method=method,
        profile=mode,
        recipe=profile,
        model_dir=str(model_dir),
        original_checkpoint=str(checkpoint),
        output=str(output),
        texts=str(texts),
        calibration=str(Path(calibration).resolve()) if calibration else None,
        batch_size=batch_limit(config.get("batch_size", "auto")),
        workers=int(config.get("workers", 4)),
        ppl_windows=cap,
        ppl_only=ppl_only,
        acc_limit=limit,
        allow_network=bool(
            config.get("allow_network", config.get("allow_download", False))
        ),
        ratio=ratio,
        input_identity=identity,
        runtime_manifest_sha256=_digest(RUNTIME / "source_manifest.json"),
        registered_identity=registered_identity,
        identity_memo=(
            str(Path(config["work_dir"]) / ".hash_memo")
            if config.get("work_dir")
            else None
        ),
    )
    require(base["workers"] > 0, "Worker count must be positive")
    stages = []
    stage_environment = {
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "NVFP4_PIN": "0",
        "OMP_NUM_THREADS": str(base["workers"]),
        "MKL_NUM_THREADS": str(base["workers"]),
    }
    runtime_record = (
        config.get("environment_receipts", {}).get("quality", {}).get("runtime_record")
    )
    if runtime_record:
        from .runtime_env import apply_override

        stage_environment = apply_override(stage_environment, runtime_record)
    generated = output / "generate/generated/max4_pruned_nvidia_nvfp4_s1of4f"
    for phase in ["generate", "evaluate"] if method == "spr" else ["evaluate"]:
        job = dict(
            base,
            phase=phase,
            stage_output=str(output / phase),
            checkpoint=str(
                generated if method == "spr" and phase == "evaluate" else checkpoint
            ),
        )
        argv = [
            str(config.get("quality_python") or config.get("python") or sys.executable),
            "-u",
            "-m",
            "n4la_ae.paper_quality",
            "worker",
            "--job-json",
            json.dumps(job),
        ]
        stages.append(
            dict(
                name=phase,
                argv=argv,
                cwd=str(ROOT),
                env=stage_environment,
                estimated_disk_gib=stage_disk_gib(checkpoint, phase),
                gpu_count=profile[
                    (
                        "generation_gpu_count"
                        if phase == "generate"
                        else "evaluation_gpu_count"
                    )
                ],
                output=job["stage_output"],
                log=str(output / (phase + ".log")),
            )
        )
    return dict(
        schema=1,
        kind="quality",
        **base,
        stages=stages,
        expected_outputs=[
            str(output / "evaluate/metrics.json"),
            *([] if ppl_only else [str(output / "evaluate/accuracy_capture.json")]),
            str(output / "evaluate/completion.json"),
        ],
        generated_checkpoint=str(generated) if method == "spr" else None,
    )


def collect_quality(plan):
    out = Path(plan["output"]) / "evaluate"
    completion = read(out / "completion.json")
    require(
        completion.get("status") == "complete_qualified_quality",
        "Quality stage did not complete validation",
    )
    metrics = read(out / "metrics.json")["evaluation"]
    limited = plan["profile"] != "full"
    ppl_only = plan.get("ppl_only", False)
    if ppl_only:
        require(
            limited and completion.get("accuracy") is None, "Invalid PPL-only receipt"
        )
    else:
        validation = accuracy_validation(
            out / "accuracy_capture.json", metrics, limited
        )
    require(
        all(math.isfinite(metrics[k]) and metrics[k] > 0 for k in ("ppl", "ppl_c4")),
        "Non-finite or missing PPL",
    )
    result = dict(
        kind="quality",
        model=plan["model"],
        method=plan["method"],
        profile=plan["profile"],
        wiki_ppl=metrics["ppl"],
        c4_ppl=metrics["ppl_c4"],
        accuracy_scope="skipped" if ppl_only else ("limited" if limited else "full"),
        generated_checkpoint=plan.get("generated_checkpoint"),
        evidence={
            "metrics": str(out / "metrics.json"),
            "completion": str(out / "completion.json"),
        },
    )
    if not ppl_only:
        capture = read(out / "accuracy_capture.json")["result"]
        result.update(
            avg_acc=metrics["avg_acc"],
            task_scores=validation["task_scores"],
            document_counts={k: len(v) for k, v in capture["samples"].items()},
        )
        result["evidence"]["accuracy"] = str(out / "accuracy_capture.json")
    if plan["method"] == "spr":
        generated = Path(plan["generated_checkpoint"])
        require(
            generated.resolve().is_relative_to(
                (Path(plan["output"]) / "generate").resolve()
            ),
            "SPR checkpoint must be generated within this case",
        )
        generation = read(Path(plan["output"]) / "generate/stage_complete.json")
        require(
            generation.get("status") == "complete"
            and generation.get("fresh_pruner") is True,
            "Fresh pruner completion receipt is missing",
        )
        metadata = read(generated / "metadata.json")
        require(
            metadata.get("stage") == "pruning"
            and metadata.get("structured") == plan["ratio"],
            "Fresh SPR output metadata differs",
        )
    return result


def run_quality(plan, execute=None):
    if execute is None:

        def execute(stage):
            env = dict(os.environ, **stage["env"])
            target = Path(stage["log"])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as log:
                subprocess.run(
                    stage["argv"],
                    cwd=stage["cwd"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    for stage in plan["stages"]:
        execute(stage)
    return collect_quality(plan)


@contextmanager
def _accuracy_capture(path):
    """Logging-only wrapper: retain official per-document scores and denominators."""
    import lm_eval

    from .capture import capture_accuracy

    with capture_accuracy(path):
        captured = lm_eval.simple_evaluate

        def logged(*args, **kwargs):
            return captured(*args, **{**kwargs, "log_samples": True})

        lm_eval.simple_evaluate = logged
        try:
            yield
        finally:
            lm_eval.simple_evaluate = captured


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _generation(job, output, checkpoint):
    recipe = job["recipe"]
    entry = dict(
        id=recipe["legacy_key"] + "_1of4",
        model=recipe["legacy_key"],
        n=4,
        source=str(checkpoint),
        calibration=job["calibration"],
        original_generation_job=str(output / "template/job.json"),
        reference_checkpoint="max4_pruned_nvidia_nvfp4_s1of4f",
        recipe_metadata=recipe["recipe_metadata"],
        new_checkpoint_root=str(output / "generated"),
    )
    args = [
        a.format(
            model_dir=job["model_dir"],
            checkpoint=str(checkpoint),
            output=str(output / "generated"),
        )
        for a in recipe["prune_args"]
    ]
    entry["original_prune_args"] = args
    (output / "template").mkdir()
    write(output / "template/job.json", {"gpu_count": recipe["generation_gpu_hint"]})
    write(output / "plan.json", {"jobs": [entry]})
    driver = (
        "nemotron3_super_120b_run_spr_fast_sweep_generation.py"
        if recipe["family"] == "nemotron"
        else "qwen35_122b_a10b_run_spr_fast_sweep_generation.py"
    )
    module = _module(RUNTIME / "scripts" / driver, "paper_generation")
    module.CANON = RUNTIME
    module.REPO = RUNTIME
    module.ROOT = output
    sys.argv = [str(RUNTIME / "scripts" / driver), "--id", entry["id"]]
    module.main()
    write(
        output / "stage_complete.json",
        {
            "status": "complete",
            "fresh_pruner": True,
            "checkpoint": str(output / "generated/max4_pruned_nvidia_nvfp4_s1of4f"),
        },
    )


def _evaluation(job, output, checkpoint):
    recipe = job["recipe"]
    ppl_only = job.get("ppl_only", False)
    import torch

    available = [
        {
            "name": torch.cuda.get_device_name(i),
            "free_bytes": torch.cuda.mem_get_info(i)[0],
        }
        for i in range(torch.cuda.device_count())
    ]
    ppl_cap, acc_cap = quality_batch_caps(
        job["batch_size"],
        [device["free_bytes"] for device in available],
        recipe["family"],
    )
    write(
        output / "batch_policy.json",
        {
            "requested": job["batch_size"],
            "devices": available,
            "ppl_probe_ceiling": ppl_cap,
            "accuracy_probe_ceiling": acc_cap,
        },
    )
    args = [
        "--model",
        job["model_dir"],
        "--checkpoint",
        str(checkpoint),
        "--native_runtime",
        "--device_map",
        "sms_auto",
        "--c4",
        "--c4_samples",
        "2048",
        "--ppl_batch",
        "auto",
        "--ppl_max_batch_size",
        str(ppl_cap),
        "--acc_suite",
        "base",
        "--acc_tasks",
        ",".join(COUNTS),
        "--acc_num_fewshot",
        "0",
        "--acc_batch",
        "auto",
        "--acc_max_batch_size",
        str(acc_cap),
        "--act_quant",
        "bfp",
        "--act_bits",
        "8",
        "--act_block_size",
        "16",
        "--act_bfp_scale",
        "e8m0",
        "--act_bfp_scale_mult",
        "1.0",
        "--act_skip_lm_head",
        "--eval_text_cache_dir",
        job["texts"],
        "--eval_resume_dir",
        str(output / "eval_resume"),
        "--save_json",
        str(output / "metrics.json"),
    ]
    if ppl_only:
        args += ["--skip_acc"]
    if job["ppl_windows"] is not None:
        args += [
            "--ppl_iters",
            str(job["ppl_windows"]),
            "--c4_ppl_iters",
            str(job["ppl_windows"]),
        ]
    if job["acc_limit"] is not None:
        args += ["--acc_limit", str(job["acc_limit"])]
    expected = recipe["evaluation"].get("expected_windows", {"wiki": 586, "c4": 1866})
    if job["ppl_windows"] is not None:
        expected = {k: min(v, job["ppl_windows"]) for k, v in expected.items()}
    payload = dict(
        recipe["evaluation"],
        work=str(output),
        checkpoint=str(checkpoint),
        canonical_code=str(RUNTIME),
        text_cache=job["texts"],
        model_key=recipe["legacy_key"],
        model_id=job["model_dir"],
        gpus=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
        expected_windows=expected,
        eval_args=args,
        quality_accuracy=not ppl_only,
        qualified_model_class=None,
    )
    write(output / "job.json", payload)
    module = _module(RUNTIME / "scripts/run_spr_qualified_ppl.py", "paper_evaluation")
    sys.argv = ["paper_evaluation", "--job", str(output / "job.json")]
    capture = (
        nullcontext()
        if ppl_only
        else _accuracy_capture(output / "accuracy_capture.json")
    )
    with capture:
        module.main()
    metrics = read(output / "metrics.json")["evaluation"]
    audit = (
        None
        if ppl_only
        else accuracy_validation(
            output / "accuracy_capture.json", metrics, job["profile"] != "full"
        )
    )
    completion = read(output / "completion.json")
    completion.update(
        status="complete_qualified_quality",
        accuracy=audit,
        coverage="full" if job["profile"] == "full" else "limited",
    )
    write(output / "completion.json", completion)


def network_policy(job):
    """Explicitly control HF access; local snapshots remain usable offline."""
    offline = not job["allow_network"]
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if offline:
            os.environ[key] = "1"
        else:
            os.environ.pop(key, None)


def worker(job):
    require(__debug__, "Run without Python optimization")
    network_policy(job)
    external = warm_external_code(
        job["model"], job["model_dir"], allow_network=job["allow_network"]
    )
    verify_identity(
        job["model"],
        job["model_dir"],
        job["original_checkpoint"],
        payload=True,
        memo_dir=job.get("identity_memo"),
    )
    _verify_runtime()
    require(
        _source_identity(Path(job["model_dir"]), Path(job["original_checkpoint"]))
        == job["input_identity"],
        "Original model inputs changed since planning",
    )
    sys.path[:0] = [str(RUNTIME), str(RUNTIME / "scripts")]
    import torch

    require(torch.cuda.is_available(), "CUDA is required for quality execution")
    expected = job["recipe"][
        "generation_gpu_count" if job["phase"] == "generate" else "evaluation_gpu_count"
    ]
    require(
        torch.cuda.device_count() == expected,
        "Wrong visible GPU count for quality phase",
    )
    torch.set_num_threads(job["workers"])
    output = Path(job["stage_output"])
    output.mkdir(parents=True, exist_ok=False)
    from .inputs import checkpoint_view

    checkpoint = checkpoint_view(Path(job["checkpoint"]), output)
    context = nullcontext()
    if job["phase"] == "generate" and job["recipe"]["family"] == "nemotron":
        from large_spr_nemo_remote_dense import nvidia_remote_dense_loader

        context = nvidia_remote_dense_loader(job["model_dir"], fuse_experts=False)
    audit = {}
    pinned_loader = nullcontext()
    if job["model"] == "nano9b":
        from .model_loading import native_loader

        pinned_loader = native_loader(
            {"model": "nano9b", "profile": {"code_revision": external["revision"]}},
            audit,
        )
    with pinned_loader, context:
        if job["phase"] == "generate":
            _generation(job, output, checkpoint)
        else:
            _evaluation(job, output, checkpoint)
    if external:
        write(
            output / "external_code_audit.json", {"binding": external, "runtime": audit}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["worker"])
    parser.add_argument("--job-json", required=True)
    args = parser.parse_args()
    worker(json.loads(args.job_json))


if __name__ == "__main__":
    main()
