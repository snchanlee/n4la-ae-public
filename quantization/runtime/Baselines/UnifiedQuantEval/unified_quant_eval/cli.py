from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import time
from collections.abc import Mapping, Sequence

import torch

from .evaluation import (
    eval_acc,
    eval_ppl,
    get_input_device,
    get_output_device,
    load_eval_texts,
)
from .io import write_json
from .loading import load_for_quant_eval
from .micro_partial_align import MicroPartialAlignConfig, install_microscopiq_partial_align
from .methods import (
    M2XFPConfig,
    NVM2XFPConfig,
    MicroScopiQConfig,
    apply_m2xfp,
    apply_nv_m2xfp,
    apply_microscopiq,
)
from .modeling import linear_scope_summary
from .quant_cache import apply_quant_cache, load_quant_cache, save_quant_cache
from .resume_identity import evaluation_resume_id
from sms.rounding import (
    RTLFullSimConfig,
    RTL_POSTSCALE_QUANTS,
    RTL_POSTSCALE_SCALE_MODES,
    install_rtl_full_sim,
)
from sms.reasoning import REASONING_PRESETS, evaluate_reasoning

MICROSCOPIQ_METHODS = {"microscopiq", "microscopiq_a8"}
METHOD_CHOICES = ["bf16", "m2xfp", "nv_m2xfp", "microscopiq", "microscopiq_a8"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _method_config(args, method: str):
    if method == "bf16":
        return None
    if method == "m2xfp":
        return M2XFPConfig(
            w_bit=args.m2xfp_w_bit,
            w_mode=args.m2xfp_w_mode,
            a_bit=args.m2xfp_a_bit,
            a_mode=args.m2xfp_a_mode,
            group_size=args.m2xfp_group_size,
            activation_backend=args.m2xfp_activation_backend,
        )
    if method == "nv_m2xfp":
        return NVM2XFPConfig(
            w_bit=args.m2xfp_w_bit,
            w_mode=args.m2xfp_w_mode,
            a_bit=args.m2xfp_a_bit,
            a_mode=args.m2xfp_a_mode,
            group_size=args.m2xfp_group_size,
        )
    if method in MICROSCOPIQ_METHODS:
        activation_elem_format = args.micro_activation_elem_format
        activation_outlier_elem_format = args.micro_activation_outlier_elem_format
        if method == "microscopiq_a8":
            activation_elem_format = "int8"
            activation_outlier_elem_format = "int8"
        return MicroScopiQConfig(
            dataset=args.micro_dataset,
            nsamples=args.micro_nsamples,
            seqlen=args.micro_seqlen,
            percdamp=args.micro_percdamp,
            groupsize=args.micro_groupsize,
            act_order=args.micro_act_order,
            static_groups=args.micro_static_groups,
            true_sequential=args.micro_true_sequential,
            inlier_scale_bits=args.micro_inlier_scale_bits,
            outlier_scale_bits=args.micro_outlier_scale_bits,
            inlier_elem_format=args.micro_inlier_elem_format,
            outlier_elem_format=args.micro_outlier_elem_format,
            shared_exp_method=args.micro_shared_exp_method,
            std_dev=args.micro_std_dev,
            axes=tuple(int(x) for x in args.micro_axes.split(",") if x.strip()),
            block_size=args.micro_block_size,
            round=args.micro_round,
            flush_fp32_subnorms=args.micro_flush_fp32_subnorms,
            custom_cuda=args.micro_custom_cuda,
            activation_quant=args.micro_activation_quant,
            activation_scale_bits=args.micro_activation_scale_bits,
            activation_elem_format=activation_elem_format,
            activation_outlier_elem_format=activation_outlier_elem_format,
            activation_block_size=args.micro_activation_block_size,
            activation_axes=tuple(int(x) for x in args.micro_activation_axes.split(",") if x.strip()),
            activation_backend=args.micro_activation_backend,
            activation_to_weight_smooth=args.micro_activation_to_weight_smooth,
            activation_smooth_alpha=args.micro_activation_smooth_alpha,
            activation_smooth_min_scale=args.micro_activation_smooth_min_scale,
            activation_smooth_max_scale=args.micro_activation_smooth_max_scale,
            activation_smooth_eps=args.micro_activation_smooth_eps,
        )
    raise ValueError(method)


def _rtl_config(args) -> RTLFullSimConfig:
    return RTLFullSimConfig(
        enabled=bool(args.rtl_full_sim),
        postscale_quant=args.rtl_postscale_quant,
        postscale_bits=args.rtl_postscale_bits,
        postscale_block_size=args.rtl_postscale_block_size,
        postscale_scale=args.rtl_postscale_scale,
        include_lm_head=bool(args.rtl_include_lm_head),
        accum_quant=args.rtl_accum_quant,
    )


def _micro_partial_align_config(args) -> MicroPartialAlignConfig:
    return MicroPartialAlignConfig(
        enabled=bool(args.micro_partial_align_proxy),
        partial_bits=args.micro_partial_align_bits,
        partial_block_size=args.micro_partial_align_block_size,
        partial_scale=args.micro_partial_align_scale,
        input_chunk_size=args.micro_partial_align_input_chunk,
        split_outlier=bool(args.micro_partial_align_split_outlier),
        recon_switch_proxy=bool(args.micro_recon_switch_proxy),
        recon_switch_levels=args.micro_recon_switch_levels,
        obuf_proxy=bool(args.micro_obuf_proxy),
        accum_reround_proxy=bool(args.micro_accum_reround_proxy),
        pe_accum_proxy=bool(args.micro_pe_accum_proxy),
        pe_accum_group_size=args.micro_pe_accum_group_size,
    )


def _apply_micro_rtl_preset(args) -> None:
    preset = getattr(args, "micro_rtl_preset", "off")
    if preset == "off":
        return
    if preset == "aggressive":
        raise ValueError(
            "MicroScopiQ RTL preset 'aggressive' is deprecated for main "
            "comparisons. Use 'balanced' for the RTL/paper-aligned proxy; "
            "experimental re-rounding flags must be enabled explicitly."
        )
    if preset not in {"balanced"}:
        raise ValueError(f"Unknown MicroScopiQ RTL preset: {preset!r}")

    args.micro_partial_align_proxy = True
    args.micro_partial_align_bits = 16
    args.micro_partial_align_block_size = 16
    args.micro_partial_align_scale = "e8m0"
    if not args.micro_partial_align_input_chunk:
        args.micro_partial_align_input_chunk = args.micro_activation_block_size
    args.micro_partial_align_split_outlier = True
    args.rtl_full_sim = True
    args.rtl_postscale_quant = "bfp"
    args.rtl_postscale_bits = 8
    args.rtl_postscale_block_size = 16
    args.rtl_postscale_scale = "e8m0"


def _parse_device_map_arg(value):
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped.startswith("@"):
        return json.loads(Path(stripped[1:]).read_text())
    if stripped.startswith("{"):
        return json.loads(stripped)
    return value


def _module_exec_device(module: torch.nn.Module) -> torch.device | None:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if tensor.device.type != "meta":
            return tensor.device
    return None


def _move_tensor_tree(value, device: torch.device):
    if torch.is_tensor(value):
        if value.device == device:
            return value
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_tensor_tree(x, device) for x in value)
    if isinstance(value, list):
        return [_move_tensor_tree(x, device) for x in value]
    if isinstance(value, Mapping):
        return {k: _move_tensor_tree(v, device) for k, v in value.items()}
    return value


def _is_device_sensitive_module(name: str, module: torch.nn.Module) -> bool:
    cls = module.__class__.__name__.lower()
    lname = name.lower()
    if "norm" in cls or "norm" in lname:
        return True
    if "router" in lname or "gate" in lname:
        return True
    weight = getattr(module, "weight", None)
    if torch.is_tensor(weight) and weight.ndim == 1:
        return True
    return False


def _install_device_align_hooks(model: torch.nn.Module) -> list:
    """Align norm/router inputs to their local parameter device.

    Some remote-code MoE models do not keep residual streams and small
    parameter-only modules on the same CUDA device after external quantizer
    wrappers are inserted.  This hook is a placement fix only; it does not
    modify quantization math or stored weights.
    """
    handles = []

    def make_hook():
        def hook(module, args, kwargs):
            dev = _module_exec_device(module)
            if dev is None or dev.type == "cpu":
                return args, kwargs
            return _move_tensor_tree(args, dev), _move_tensor_tree(kwargs, dev)
        return hook

    for name, module in model.named_modules():
        if not _is_device_sensitive_module(name, module):
            continue
        try:
            handles.append(module.register_forward_pre_hook(make_hook(), with_kwargs=True))
        except TypeError:
            def legacy_hook(mod, inputs):
                dev = _module_exec_device(mod)
                if dev is None or dev.type == "cpu":
                    return inputs
                return _move_tensor_tree(inputs, dev)

            handles.append(module.register_forward_pre_hook(legacy_hook))
    return handles


def _run_one(args, method: str, wiki_texts, c4_texts):
    t0 = time.time()
    resume_payload = {
        key: value
        for key, value in vars(args).items()
        if key not in {"eval_resume_dir", "monitor_jsonl", "output_dir"}
    }
    resume_payload["method"] = method
    resume_id = evaluation_resume_id(
        resume_payload, method, os.environ.get('N4LA_AE_EVAL_IDENTITY')
    )
    resume_root = (
        Path(args.eval_resume_dir or Path(args.output_dir) / ".eval_resume")
        / method
        / resume_id
    )
    load_device_map = args.micro_load_device_map if method in MICROSCOPIQ_METHODS else args.device_map
    load_device_map = _parse_device_map_arg(load_device_map)
    do_eval = bool(args.wiki or args.c4 or args.acc or args.reasoning_preset)
    micro_partial_hook = None
    micro_partial_stats = None
    rtl_hook = None
    rtl_stats = None
    device_align_hooks = []
    loaded = load_for_quant_eval(
        args.model,
        input_kind=args.input_kind,
        checkpoint=args.checkpoint,
        device_map=load_device_map,
        dtype=args.dtype,
        disable_nemotron_fast_path_eval=args.disable_nemotron_fast_path,
    )
    try:
        if args.device_align_hooks:
            device_align_hooks = _install_device_align_hooks(loaded.model)
        config = _method_config(args, method)
        before_scope = linear_scope_summary(loaded.model)
        if args.quant_cache_load:
            cache = load_quant_cache(args.quant_cache_load)
            cache_method = cache.get("method")
            same_micro_family = method in MICROSCOPIQ_METHODS and cache_method in MICROSCOPIQ_METHODS
            if cache_method != method and not same_micro_family:
                raise ValueError(
                    f"Quant cache method mismatch: cache has {cache_method!r}, "
                    f"but current method is {method!r}"
                )
            if method == "m2xfp":
                cache = dict(cache)
                cache["config"] = dict(cache.get("config", {}))
                cache["config"]["activation_backend"] = config.activation_backend
            if method == "microscopiq_a8":
                cache = dict(cache)
                cache["config"] = dict(cache.get("config", {}))
                cache["config"]["activation_elem_format"] = "int8"
                cache["config"]["activation_outlier_elem_format"] = "int8"
                cache["quantization"] = dict(cache.get("quantization", {}))
                cache["quantization"]["method_variant"] = "microscopiq_a8_eval"
                cache["quantization"]["method_label"] = (
                    str(cache["quantization"].get("method_label", "MicroScopiQ"))
                    .replace("Aint4_", "Aint8_")
                    + "_evalA8"
                )
                if isinstance(cache["quantization"].get("config"), dict):
                    cache["quantization"]["config"] = dict(cache["quantization"]["config"])
                    cache["quantization"]["config"]["activation_elem_format"] = "int8"
                    cache["quantization"]["config"]["activation_outlier_elem_format"] = "int8"
            quant = apply_quant_cache(loaded.model, cache)
            if method == "m2xfp":
                quant["config"] = asdict(config)
                quant["activation_backend"] = config.activation_backend
                if config.activation_backend == "triton":
                    quant["activation_backend_note"] = (
                        "Fused Triton execution reproduces the official M2XFP MXEM "
                        "fake-quant output exactly; it changes kernel scheduling, not quantization math."
                    )
            if method in MICROSCOPIQ_METHODS and do_eval:
                _place_microscopiq_for_eval(loaded.model, args)
        elif method == "bf16":
            quant = {
                "method": "bf16",
                "method_label": "BF16_dense_source",
                "quant_time_sec": 0.0,
                "config": {"dtype": args.dtype, "input_kind": args.input_kind},
                "module_scope": before_scope,
                "algorithm_note": "No external quantization is applied; this is the dense BF16 source evaluation.",
            }
        elif method == "m2xfp":
            quant = apply_m2xfp(loaded.model, config)
        elif method == "nv_m2xfp":
            quant = apply_nv_m2xfp(loaded.model, config)
        elif method in MICROSCOPIQ_METHODS:
            quant = apply_microscopiq(
                loaded.model,
                args.model,
                config,
                device=args.micro_device,
                seed=args.seed,
            )
            if method != "microscopiq":
                quant["method_variant"] = method
                quant["method_label"] = f"{quant['method_label']}_{method}"
            if args.quant_cache_save:
                cache_path = save_quant_cache(
                    args.quant_cache_save,
                    model=loaded.model,
                    method=method,
                    model_id=args.model,
                    input_kind=args.input_kind,
                    checkpoint=args.checkpoint,
                    source_kind=loaded.source_kind,
                    config=config,
                    quantization=quant,
                )
                quant["quant_cache_path"] = str(cache_path)
            if do_eval:
                _place_microscopiq_for_eval(loaded.model, args)
                if args.device_align_hooks:
                    for handle in device_align_hooks:
                        handle.remove()
                    device_align_hooks = _install_device_align_hooks(loaded.model)
        else:
            raise ValueError(method)

        if method in {"m2xfp", "nv_m2xfp"} and args.quant_cache_save and not args.quant_cache_load:
            cache_path = save_quant_cache(
                args.quant_cache_save,
                model=loaded.model,
                method=method,
                model_id=args.model,
                input_kind=args.input_kind,
                checkpoint=args.checkpoint,
                source_kind=loaded.source_kind,
                config=config,
                quantization=quant,
            )
            quant["quant_cache_path"] = str(cache_path)

        if method in MICROSCOPIQ_METHODS and do_eval:
            micro_partial_hook = install_microscopiq_partial_align(
                loaded.model,
                _micro_partial_align_config(args),
                config,
            )
            micro_partial_stats = (
                micro_partial_hook.stats() if micro_partial_hook is not None else None
            )

        rtl_hook = install_rtl_full_sim(loaded.model, _rtl_config(args)) if do_eval else None
        rtl_stats = rtl_hook.stats() if rtl_hook else None

        evaluation = {}

        def write_partial(stage: str) -> None:
            payload = {
                "created_at_utc": now_iso(),
                "method": method,
                "model": args.model,
                "checkpoint": args.checkpoint,
                "input_kind": args.input_kind,
                "source_kind": loaded.source_kind,
                "quantization": quant,
                "evaluation": dict(evaluation),
                "partial_stage": stage,
                "partial": True,
                "micro_partial_align_proxy": bool(args.micro_partial_align_proxy and method in MICROSCOPIQ_METHODS),
                "micro_partial_align": micro_partial_stats,
                "micro_rtl_preset": (
                    args.micro_rtl_preset if method in MICROSCOPIQ_METHODS else None
                ),
                "rtl_full_sim": bool(args.rtl_full_sim),
                "rtl_sim": rtl_stats,
                "pre_quant_module_scope": before_scope,
                "total_time_sec": round(time.time() - t0, 1),
                "strictness_note": "External quantization math is kept unchanged; this framework owns loading, traversal, and evaluation only.",
            }
            write_json(Path(args.output_dir) / f"{method}.json", payload)

        if args.wiki:
            if wiki_texts is None:
                wiki_texts = load_eval_texts("wikitext", cache_dir=args.eval_text_cache_dir)
            evaluation["wiki_ppl"] = round(
                eval_ppl(
                    loaded.model,
                    loaded.tokenizer,
                    wiki_texts,
                    max_iters=args.ppl_iters,
                    batch_size=args.ppl_batch,
                    max_batch_size=args.ppl_max_batch_size,
                    resume_path=resume_root / "wiki_ppl.json",
                    resume_identity=f"{args.model}:{args.checkpoint}:{method}:wiki",
                ),
                4,
            )
            write_partial("wiki")
        if args.c4:
            if c4_texts is None:
                c4_texts = load_eval_texts(
                    "c4",
                    c4_samples=args.c4_samples,
                    cache_dir=args.eval_text_cache_dir,
                )
            evaluation["c4_ppl"] = round(
                eval_ppl(
                    loaded.model,
                    loaded.tokenizer,
                    c4_texts,
                    max_iters=args.c4_ppl_iters,
                    batch_size=args.ppl_batch,
                    max_batch_size=args.ppl_max_batch_size,
                    resume_path=resume_root / "c4_ppl.json",
                    resume_identity=f"{args.model}:{args.checkpoint}:{method}:c4",
                ),
                4,
            )
            write_partial("c4")
        if args.acc:
            acc, summary = eval_acc(
                loaded.model,
                loaded.tokenizer,
                suite=args.acc_suite,
                tasks=args.acc_tasks,
                batch_size=args.acc_batch,
                limit=args.acc_limit,
                max_batch_size=args.acc_max_batch_size,
                resume_dir=resume_root / "acc",
            )
            evaluation["acc"] = acc
            evaluation.update(summary)
            write_partial("acc")
        if args.reasoning_preset:
            evaluation["reasoning"] = evaluate_reasoning(
                loaded.model,
                loaded.tokenizer,
                preset=args.reasoning_preset,
                batch_size=args.reasoning_batch,
                max_batch_size=args.reasoning_max_batch_size,
                limit=args.reasoning_limit,
                input_device=get_input_device(loaded.model),
                output_device=get_output_device(loaded.model),
                selected_tasks=tuple(args.reasoning_tasks) if args.reasoning_tasks else None,
                resume_dir=resume_root / "reasoning",
            )
            write_partial("reasoning")

        payload = {
            "created_at_utc": now_iso(),
            "method": method,
            "model": args.model,
            "checkpoint": args.checkpoint,
            "input_kind": args.input_kind,
            "source_kind": loaded.source_kind,
            "quantization": quant,
            "evaluation": evaluation,
            "micro_partial_align_proxy": bool(args.micro_partial_align_proxy and method in MICROSCOPIQ_METHODS),
            "micro_partial_align": micro_partial_stats,
            "micro_rtl_preset": (
                args.micro_rtl_preset if method in MICROSCOPIQ_METHODS else None
            ),
            "rtl_full_sim": bool(args.rtl_full_sim),
            "rtl_sim": rtl_stats,
            "pre_quant_module_scope": before_scope,
            "total_time_sec": round(time.time() - t0, 1),
            "strictness_note": "External quantization math is kept unchanged; this framework owns loading, traversal, and evaluation only.",
        }
        out_path = Path(args.output_dir) / f"{method}.json"
        write_json(out_path, payload)
        if args.hw_artifact_save:
            _write_hw_artifact_manifest(args, method, payload)
        return payload
    finally:
        if rtl_hook is not None:
            rtl_hook.remove()
        if micro_partial_hook is not None:
            micro_partial_hook.remove()
        for handle in device_align_hooks:
            handle.remove()
        del loaded
        _clear()


def _place_microscopiq_for_eval(model, args) -> None:
    if args.micro_eval_device_map == "preserve":
        return
    if args.micro_eval_device_map == "single":
        model.to(torch.device(args.micro_device))
        return

    from accelerate import dispatch_model, infer_auto_device_map

    max_memory = {}
    for idx in range(torch.cuda.device_count()):
        free_bytes, _total_bytes = torch.cuda.mem_get_info(idx)
        free_gib = max(1, int(free_bytes // (1024 ** 3)) - args.micro_eval_reserve_gib)
        max_memory[idx] = f"{free_gib}GiB"
    max_memory["cpu"] = args.micro_eval_cpu_memory
    no_split = [
        "LlamaDecoderLayer",
        "Qwen2DecoderLayer",
        "Qwen3DecoderLayer",
        "Qwen3MoeDecoderLayer",
        "Qwen3_5MoeDecoderLayer",
        "NemotronHBlock",
    ]
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=no_split,
    )
    dispatch_model(model, device_map=device_map)


def _write_hw_artifact_manifest(args, method: str, payload: dict) -> None:
    base = Path(args.hw_artifact_save)
    artifact_dir = base / method if not base.suffix else base.parent / f"{base.stem}_{method}"
    quant = payload.get("quantization", {})
    cache_path = quant.get("quant_cache_path") or args.quant_cache_load
    manifest = {
        "created_at_utc": now_iso(),
        "artifact_type": "hardware_comparison_proxy_manifest",
        "method": method,
        "model": payload.get("model"),
        "input_kind": payload.get("input_kind"),
        "checkpoint": payload.get("checkpoint"),
        "source_kind": payload.get("source_kind"),
        "fake_quant_cache_path": cache_path,
        "evaluation": payload.get("evaluation", {}),
        "quantization": quant,
        "micro_partial_align_proxy": payload.get("micro_partial_align_proxy", False),
        "micro_partial_align": payload.get("micro_partial_align"),
        "rtl_full_sim": payload.get("rtl_full_sim", False),
        "rtl_sim": payload.get("rtl_sim"),
        "accuracy_strictness_note": (
            "The referenced quant cache stores the fake-dequantized weights "
            "that were actually evaluated. Reloading the cache skips dense "
            "weights and does not improve accuracy relative to the saved "
            "fake-quantized tensors."
        ),
        "packed_exactness_note": (
            "This manifest is suitable for hardware-facing bookkeeping and "
            "proxy comparisons. It does not claim bit-exact packed hardware "
            "codes/scales unless the method-specific quantization payload "
            "explicitly exposes them."
        ),
    }
    write_json(artifact_dir / "hw_artifact_manifest.json", manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified external quantization/evaluation runner for M2XFP and MicroScopiQ.")
    ap.add_argument("--methods", nargs="+", default=None, choices=METHOD_CHOICES)
    ap.add_argument("--method", choices=METHOD_CHOICES, default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input_kind", default="hf_dense", choices=["hf_dense", "hf_nvfp4", "sms_nvfp4_checkpoint"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument(
        "--eval_resume_dir",
        default=None,
        help="Persistent per-method batch journal directory. Defaults to "
             "OUTPUT_DIR/.eval_resume.",
    )
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--disable_nemotron_fast_path", action="store_true",
                    help="For Nemotron-H models, route Mamba mixers through "
                         "the model's PyTorch reference path instead of the "
                         "fused CUDA path. This avoids fake-quant wrapper "
                         "collisions without changing quantization math.")
    ap.add_argument("--device_align_hooks", action=argparse.BooleanOptionalAction, default=True,
                    help="Install lightweight pre-forward hooks on norm/router "
                         "modules so external quantizer wrappers can run on "
                         "multi-GPU device maps without hidden-state/parameter "
                         "device mismatch. This is a placement fix only and "
                         "does not change quantization math.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant_cache_save", default=None)
    ap.add_argument("--quant_cache_load", default=None)
    ap.add_argument("--hw_artifact_save", default=None,
                    help="Directory for a hardware-comparison artifact "
                         "manifest. The manifest references the quant cache "
                         "and records whether the artifact is a proxy or an "
                         "exact packed representation.")

    ap.add_argument("--wiki", action="store_true")
    ap.add_argument("--c4", action="store_true")
    ap.add_argument("--acc", action="store_true")
    ap.add_argument("--quant_only", action="store_true",
                    help="Apply/save quantization and write metadata without "
                         "running WikiText, C4, or accuracy evaluation.")
    ap.add_argument("--eval_text_cache_dir", default=None,
                    help="Directory for small WikiText/C4 text caches used by "
                         "PPL eval. Defaults to UQE_EVAL_TEXT_CACHE_DIR or "
                         "Baselines/results/eval_text_cache.")
    ap.add_argument("--c4_samples", type=int, default=2048)
    ap.add_argument("--ppl_iters", type=int, default=None)
    ap.add_argument("--c4_ppl_iters", type=int, default=None)
    ap.add_argument("--ppl_batch", default="auto")
    ap.add_argument("--ppl_max_batch_size", type=int, default=16)
    ap.add_argument("--acc_suite", default="base")
    ap.add_argument("--acc_tasks", default=None)
    ap.add_argument("--acc_batch", default="auto")
    ap.add_argument("--acc_limit", type=float, default=None)
    ap.add_argument("--acc_max_batch_size", type=int, default=16)
    ap.add_argument(
        "--reasoning_preset",
        choices=sorted(REASONING_PRESETS),
        default=None,
    )
    ap.add_argument("--reasoning_batch", default="auto")
    ap.add_argument("--reasoning_max_batch_size", type=int, default=32)
    ap.add_argument("--reasoning_limit", type=float, default=None)
    ap.add_argument(
        "--reasoning_tasks",
        nargs="+",
        choices=["gsm8k_cot", "mmlu", "minerva_math500"],
        default=None,
    )

    ap.add_argument("--rtl_full_sim", action="store_true",
                    help="Enable RTL-style post-scaling accuracy simulation "
                         "by quantizing Linear-like module outputs after "
                         "GEMM. This models post-scale rounding/saturation, "
                         "not raw RTL accumulators.")
    ap.add_argument("--rtl_postscale_quant", default="bf16",
                    choices=RTL_POSTSCALE_QUANTS,
                    help="Post-scaling unit output format used by "
                         "--rtl_full_sim.")
    ap.add_argument("--rtl_postscale_bits", type=int, default=8,
                    help="Signed BFP output bits for "
                         "--rtl_postscale_quant bfp.")
    ap.add_argument("--rtl_postscale_block_size", type=int, default=16,
                    help="Last-dimension block size for "
                         "--rtl_postscale_quant bfp.")
    ap.add_argument("--rtl_postscale_scale", default="e8m0",
                    choices=RTL_POSTSCALE_SCALE_MODES,
                    help="BFP scale grid for --rtl_postscale_quant bfp.")
    ap.add_argument("--rtl_include_lm_head", action="store_true",
                    help="Also apply RTL postscale simulation to lm_head. "
                         "Default skips lm_head.")
    ap.add_argument("--rtl_accum_quant", default="none",
                    choices=["none"],
                    help="Accumulator quantization model. Only 'none' is "
                         "currently supported because the hook sees "
                         "post-matmul module outputs.")

    ap.add_argument("--m2xfp_w_bit", type=int, default=4)
    ap.add_argument("--m2xfp_w_mode", default="mxes")
    ap.add_argument("--m2xfp_a_bit", type=int, default=4)
    ap.add_argument("--m2xfp_a_mode", default="mxem")
    ap.add_argument("--m2xfp_group_size", type=int, default=32)
    ap.add_argument(
        "--m2xfp_activation_backend",
        choices=["torch", "triton"],
        default="torch",
    )

    ap.add_argument("--micro_dataset", default="pile")
    ap.add_argument("--micro_nsamples", type=int, default=256)
    ap.add_argument("--micro_seqlen", type=int, default=2048)
    ap.add_argument("--micro_percdamp", type=float, default=0.01)
    ap.add_argument("--micro_groupsize", type=int, default=-1)
    ap.add_argument("--micro_act_order", action="store_true")
    ap.add_argument("--micro_static_groups", action="store_true")
    ap.add_argument("--micro_true_sequential", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--micro_inlier_scale_bits", type=int, default=8)
    ap.add_argument("--micro_outlier_scale_bits", type=int, default=8)
    ap.add_argument("--micro_inlier_elem_format", default="int4")
    ap.add_argument("--micro_outlier_elem_format", default="int8")
    ap.add_argument("--micro_shared_exp_method", default="max")
    ap.add_argument("--micro_std_dev", type=float, default=2.0)
    ap.add_argument("--micro_axes", default="0")
    ap.add_argument("--micro_block_size", type=int, default=16)
    ap.add_argument("--micro_round", default="nearest")
    ap.add_argument("--micro_flush_fp32_subnorms", action="store_true")
    ap.add_argument("--micro_custom_cuda", action="store_true")
    ap.add_argument("--micro_activation_quant", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--micro_activation_scale_bits", type=int, default=8)
    ap.add_argument("--micro_activation_elem_format", default="int4")
    ap.add_argument("--micro_activation_outlier_elem_format", default="int4")
    ap.add_argument("--micro_activation_block_size", type=int, default=128)
    ap.add_argument("--micro_activation_axes", default="-1")
    ap.add_argument(
        "--micro_activation_backend",
        choices=["torch", "triton"],
        default="torch",
    )
    ap.add_argument("--micro_activation_to_weight_smooth", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--micro_activation_smooth_alpha", type=float, default=1.0)
    ap.add_argument("--micro_activation_smooth_min_scale", type=float, default=1.0)
    ap.add_argument("--micro_activation_smooth_max_scale", type=float, default=1.0e4)
    ap.add_argument("--micro_activation_smooth_eps", type=float, default=1.0e-5)
    ap.add_argument("--micro_partial_align_proxy", action="store_true",
                    help="For MicroScopiQ eval only, replace each quantized "
                         "Linear output with an inlier/outlier partial-align "
                         "proxy: input-channel chunks are multiplied as "
                         "separate partials, rounded to a common BFP output "
                         "scale, then accumulated. Use with --rtl_full_sim "
                         "to also quantize the final post-scale output.")
    ap.add_argument("--micro_partial_align_bits", type=int, default=16,
                    help="Signed BFP bits used when aligning MicroScopiQ "
                         "inlier/outlier partials before accumulation.")
    ap.add_argument("--micro_partial_align_block_size", type=int, default=16,
                    help="Output-channel block size for MicroScopiQ partial "
                         "alignment.")
    ap.add_argument("--micro_partial_align_scale", default="e8m0",
                    choices=RTL_POSTSCALE_SCALE_MODES,
                    help="Scale grid used by MicroScopiQ partial alignment.")
    ap.add_argument("--micro_partial_align_input_chunk", type=int, default=0,
                    help="Input-channel chunk for MicroScopiQ partials. 0 "
                         "uses --micro_activation_block_size.")
    ap.add_argument("--micro_partial_align_split_outlier",
                    action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Split MicroScopiQ partials into recomputed "
                         "inlier/outlier domains before alignment.")
    ap.add_argument("--micro_recon_switch_proxy", action="store_true",
                    help="For MicroScopiQ partial-align eval, re-round the "
                         "merged inlier/outlier chunk partial through one or "
                         "more fixed-width ReCoN switch proxy stages. This "
                         "approximates RTL switch/register LSB loss; it is "
                         "not bit-exact scope command simulation.")
    ap.add_argument("--micro_recon_switch_levels", type=int, default=1,
                    help="Number of ReCoN switch proxy re-rounding stages "
                         "applied after each inlier/outlier partial merge.")
    ap.add_argument("--micro_obuf_proxy", action="store_true",
                    help="Re-round each chunk partial once more before it is "
                         "added to the output accumulator, approximating a "
                         "fixed-width OBUF/register boundary.")
    ap.add_argument("--micro_accum_reround_proxy", action="store_true",
                    help="Re-round the running output accumulator after each "
                         "input-channel chunk. This is a conservative stress "
                         "proxy and should be reported separately from the "
                         "paper-aligned balanced partial-align axis.")
    ap.add_argument("--micro_pe_accum_proxy", action="store_true",
                    help="Approximate MicroScopiQ's fixed-width PE-to-PE "
                         "accumulation path by splitting each input chunk "
                         "into PE groups and re-aligning the running partial "
                         "after each group update.")
    ap.add_argument("--micro_pe_accum_group_size", type=int, default=8,
                    help="K-axis group size used by --micro_pe_accum_proxy. "
                         "Use the RTL array row count when matching a "
                         "specific MicroScopiQ instance.")
    ap.add_argument("--micro_rtl_preset",
                    default="off",
                    choices=["off", "balanced"],
                    help="Convenience preset for hardware-facing MicroScopiQ "
                         "evaluation. balanced enables inlier/outlier "
                         "partial alignment with 16-bit BFP partials plus "
                         "final BFP8 post-scale. Stress-style re-rounding "
                         "knobs must be enabled explicitly and reported "
                         "outside the main paper-aligned axis.")
    ap.add_argument("--micro_device", default="cuda:0")
    ap.add_argument("--micro_load_device_map", default="cpu")
    ap.add_argument("--micro_eval_device_map", choices=["single", "auto", "preserve"], default="single")
    ap.add_argument("--micro_eval_reserve_gib", type=int, default=8)
    ap.add_argument("--micro_eval_cpu_memory", default="256GiB")

    args = ap.parse_args()
    args.device_map = _parse_device_map_arg(args.device_map)
    args.micro_load_device_map = _parse_device_map_arg(args.micro_load_device_map)
    _apply_micro_rtl_preset(args)
    methods = args.methods or ([args.method] if args.method else ["m2xfp"])
    if args.quant_only:
        args.wiki = False
        args.c4 = False
        args.acc = False
    elif not (args.wiki or args.c4 or args.acc or args.reasoning_preset):
        args.wiki = True

    wiki_texts = None
    c4_texts = None
    rows = []
    for method in methods:
        rows.append(_run_one(args, method, wiki_texts, c4_texts))
    write_json(
        Path(args.output_dir) / "combined.json",
        {
            "created_at_utc": now_iso(),
            "model": args.model,
            "input_kind": args.input_kind,
            "checkpoint": args.checkpoint,
            "methods": methods,
            "reasoning_preset": args.reasoning_preset,
            "micro_partial_align_proxy": bool(args.micro_partial_align_proxy),
            "micro_partial_align": (
                _micro_partial_align_config(args).as_dict()
                if args.micro_partial_align_proxy else None
            ),
            "micro_rtl_preset": args.micro_rtl_preset,
            "rtl_full_sim": bool(args.rtl_full_sim),
            "rtl_sim": _rtl_config(args).as_dict() if args.rtl_full_sim else None,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
