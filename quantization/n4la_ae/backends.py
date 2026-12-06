"""Adapters for isolated SPR, native evaluation and external baselines.

Each adapter invokes the preserved backend under the original command-line
arguments and returns its metrics and output artifacts. It does not decide
whether a run has completed; the worker performs those checks afterwards.
"""

import math
import os
import sys
from pathlib import Path

from .cache_io import load_quant_cache, sha256_file
from .capture import capture_accuracy
from .common import read, require, write
from .evaluation import evaluation_flags
from .inputs import load_calibration, source_checkpoint
from .model_loading import native_loader, verify_nano_source


def run_quantize(p, out, audit, record):
    import sms.pruner as pruner

    calib = load_calibration(p)
    calib_source = p["recipe"]["calibration_source"]

    def frozen(quick_test=False, calib_source=calib_source):
        require(
            not quick_test and calib_source == p["recipe"]["calibration_source"],
            "Calibration recipe mismatch",
        )
        return calib, []

    pruner.load_calib_and_eval_texts = frozen
    source = source_checkpoint(p, out)
    sys.argv = [
        "sms.pruner",
        "--model",
        p["model_dir"],
        "--source_checkpoint",
        str(source),
        "--output_dir",
        str(out / "generated"),
        "--device_map",
        "auto",
        *p["recipe"]["pruner_args"],
    ]
    with native_loader(p, audit):
        pruner.main()
    candidates = []
    for file in (out / "generated").rglob("metadata.json"):
        metadata = read(file)
        if (
            metadata.get("stage") == "pruning"
            and metadata.get("structured") == p["ratio"]
        ):
            candidates.append(file.parent)
    require(len(candidates) == 1, "Expected one generated SPR checkpoint")
    write(
        out / "generated_checkpoint.json",
        dict(
            path=str(candidates[0]),
            ratio=p["ratio"],
            historical_identity_established=False,
            label="controlled_regeneration",
        ),
    )
    artifacts = [
        out / "generated_checkpoint.json",
        *[x for x in candidates[0].iterdir() if x.is_file()],
    ]
    return None, artifacts


def run_evaluate(p, out, audit, record):
    import sms.evaluator as evaluator

    texts = read(Path(p["texts"]) / "wikitext2_raw_test.json")
    wiki = texts["texts"] if isinstance(texts, dict) else texts
    evaluator.load_calib_and_eval_texts = lambda *a, **kw: ([], wiki)
    checkpoint = (
        Path(read(out / "generated_checkpoint.json")["path"])
        if p["method"] == "spr" and p["phase"] == "all"
        else source_checkpoint(p, out)
    )
    sys.argv = [
        "sms.evaluator",
        "--model",
        p["model_dir"],
        "--checkpoint",
        str(checkpoint),
        "--native_runtime",
        "--no_fp4_sim",
        "--device_map",
        "auto",
        *evaluation_flags(p, out),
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
        "--save_json",
        str(out / "metrics.json"),
    ]
    with native_loader(p, audit), capture_accuracy(out / "accuracy_harness.json"):
        evaluator.main()
    metrics = read(out / "metrics.json")["evaluation"]
    artifacts = [out / "metrics.json"]
    return metrics, artifacts


def run_baseline(p, out, audit, record):
    from unified_quant_eval import cli

    # The outer identity includes input hashes, options and source.
    # It remains stable when a failed evaluation reuses its saved cache.
    os.environ["N4LA_AE_EVAL_IDENTITY"] = record["identity"]
    method = "microscopiq_a8" if p["method"] == "msq-a8" else "m2xfp"
    cache = out / "quant_cache/tensor.pt"
    cache.parent.mkdir(exist_ok=True)
    cli.load_quant_cache = lambda path: load_quant_cache(path, mmap=p["mmap_cache"])
    cache_receipt = out / "cache_ready.json"
    use_cache = Path(p["checkpoint"]) if p["phase"] == "evaluate" else None
    if p["phase"] == "all" and cache_receipt.exists():
        saved = read(cache_receipt)
        require(
            saved["identity"] == record["identity"]
            and sha256_file(
                cache, memo_dir=out / ".hash_memo" if p["hash_memo"] else None
            )
            == saved["sha256"],
            "Saved quant cache changed",
        )
        use_cache = cache
    original_save = cli.save_quant_cache

    def saved_cache(path, *args, **kw):
        result = original_save(path, *args, **kw)
        write(
            cache_receipt,
            dict(
                identity=record["identity"],
                path=str(result),
                sha256=sha256_file(
                    result, memo_dir=out / ".hash_memo" if p["hash_memo"] else None
                ),
            ),
        )
        return result

    cli.save_quant_cache = saved_cache
    if p["model"] == "nano9b":
        original_load = cli.load_for_quant_eval

        def checked_load(*args, **kwargs):
            loaded = original_load(*args, **kwargs)
            audit["remote_code_sha256"] = verify_nano_source(loaded.model)
            modules = [
                x
                for x in loaded.model.modules()
                if type(x).__name__ == "NemotronHMamba2Mixer"
            ]
            require(
                len(modules) == 27
                and all(
                    float(x.time_step_limit[0]) == 0
                    and float(x.time_step_limit[1]) == math.inf
                    for x in modules
                ),
                "Incorrect Mamba time-step bounds",
            )
            audit["mamba_mixers"] = 27
            return loaded

        cli.load_for_quant_eval = checked_load
    sys.argv = [
        "unified_quant_eval.cli",
        "--method",
        method,
        "--model",
        p["model_dir"],
        "--input_kind",
        "hf_dense",
        "--device_map",
        "auto",
        "--seed",
        str(p["seed"]),
        "--output_dir",
        str(out / "baseline"),
        "--eval_resume_dir",
        str(out / "eval_resume"),
    ]
    if use_cache:
        sys.argv += ["--quant_cache_load", str(use_cache)]
    else:
        sys.argv += ["--quant_cache_save", str(cache)]
    if method == "microscopiq_a8":
        sys.argv += [
            "--micro_load_device_map",
            "auto",
            "--micro_eval_device_map",
            "single",
            "--micro_outlier_elem_format",
            "fp8_e4m3",
            "--micro_activation_elem_format",
            "int8",
            "--micro_activation_outlier_elem_format",
            "int8",
            "--micro_activation_block_size",
            "128",
            "--micro_dataset",
            "pgfw",
        ]
        if p["calibration"]:
            os.environ["SMS_PG19_FINEWEB_CACHE"] = p["calibration"]
    if p["phase"] == "quantize":
        sys.argv += ["--quant_only"]
    else:
        sys.argv += evaluation_flags(p, out, external=True)
    with capture_accuracy(out / "accuracy_harness.json"):
        cli.main()
    artifacts = [out / "baseline/combined.json"]
    if cache.exists():
        artifacts += [cache, *([cache_receipt] if cache_receipt.exists() else [])]
    metrics = read(out / "baseline/combined.json")["rows"][0].get("evaluation", {})
    return metrics, artifacts
