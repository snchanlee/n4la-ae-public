"""Checkpoint-centric evaluation and inspection for SMS packed models."""

from .cli.evaluation import build_parser
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .bfp_triton import quant_bfp_e8m0_triton as _bfp_e8m0_quantize_triton
from .eval_resume import (
    install_resumable_lm_eval_cache,
    load_ppl_progress,
    ppl_identity,
    record_ppl_batch,
)
from .quantization import (
    build_pruned_tag,
    build_quant_tag,
    find_quant_result,
    list_quantized_variants,
)
from .rounding import (
    RTLFullSimConfig,
    RTL_POSTSCALE_QUANTS,
    RTL_POSTSCALE_SCALE_MODES,
    install_rtl_full_sim,
)
from .reasoning import REASONING_PRESETS, evaluate_reasoning
from .utils import (
    TASKS,
    TASK_SUITES,
    BLOCK_SIZE,
    CALIB_SOURCE_CHOICES,
    gm,
    get_linear_names,
    is_packed_meta,
    list_checkpoint_tensor_keys,
    list_checkpoint_weight_keys,
    load_calib_and_eval_texts,
    load_checkpoint,
    load_local_packed_checkpoint_model_and_tokenizer,
    load_model_and_tokenizer,
    load_native_packed_model_and_tokenizer,
    native_nvfp4_available,
    pack_fp4_weight,
    checkpoint_name,
    read_checkpoint_metadata,
    resolve_checkpoint_dir,
    dequantize_packed_fp4_weight,
    get_model_input_device,
    free_model,
    flush_gpu_memory,
)
from .utils.monitor import resource_monitor

# Compatibility exports; numerical implementations live in focused helper modules.
from .evaluation.tasks import (
    _dedupe_preserve_order as _dedupe_preserve_order,
    resolve_acc_tasks as resolve_acc_tasks,
    _mean_acc as _mean_acc,
    _acc_summary as _acc_summary,
)
from .evaluation.devices import (
    _device_from_map_value as _device_from_map_value,
    _model_output_device as _model_output_device,
    _model_cuda_devices as _model_cuda_devices,
    _is_nemotron_h_model as _is_nemotron_h_model,
    _patch_nemotron_h_generation_cache_position as _patch_nemotron_h_generation_cache_position,
    _default_acc_max_batch_size as _default_acc_max_batch_size,
    _default_ppl_max_batch_size as _default_ppl_max_batch_size,
    _cuda_cleanup as _cuda_cleanup,
    _cuda_sync_all as _cuda_sync_all,
    _is_cuda_oom as _is_cuda_oom,
)
from .evaluation.formats import (
    _normalize_bfp_scale_mode as _normalize_bfp_scale_mode,
    _normalize_positive_float as _normalize_positive_float,
    _normalize_percentile as _normalize_percentile,
    _bfp_block_abs as _bfp_block_abs,
    _bfp_apply_scale_mult as _bfp_apply_scale_mult,
    _bfp_quantize as _bfp_quantize,
    _bfp_exm0_quantize as _bfp_exm0_quantize,
    _bfp_e8m0_quantize as _bfp_e8m0_quantize,
    _bfp_e12m0_quantize as _bfp_e12m0_quantize,
    _exmy_grid_scale as _exmy_grid_scale,
    _exmy_exp_range as _exmy_exp_range,
    _parse_exmy_scale_mode as _parse_exmy_scale_mode,
    _exmy_floor_index as _exmy_floor_index,
    _exmy_scale_from_index as _exmy_scale_from_index,
    _exmy_mse_scale as _exmy_mse_scale,
    _bfp_exmy_quantize as _bfp_exmy_quantize,
    _e8m4_grid_scale as _e8m4_grid_scale,
    _e8m4_floor_index as _e8m4_floor_index,
    _e8m4_scale_from_index as _e8m4_scale_from_index,
    _bfp_e8m4_mse_scale as _bfp_e8m4_mse_scale,
    _bfp_e8m4_quantize as _bfp_e8m4_quantize,
    _bfp_e6m2_quantize as _bfp_e6m2_quantize,
    _fp8_e4m3_sat_quantize as _fp8_e4m3_sat_quantize,
    _mxint_quantize as _mxint_quantize,
    _FP4_BOUNDARIES as _FP4_BOUNDARIES,
    _FP4_CODEBOOK as _FP4_CODEBOOK,
    _fp4_round_pos as _fp4_round_pos,
    _nvfp4_quantize as _nvfp4_quantize,
    _fp4_pertensor_quantize as _fp4_pertensor_quantize,
)
from .evaluation.hooks import (
    _ActivationOutputQuantizer as _ActivationOutputQuantizer,
    _ActivationQuantHook as _ActivationQuantHook,
    _view_input_channel_scale as _view_input_channel_scale,
    _ActivationCompensatedQuantHook as _ActivationCompensatedQuantHook,
    _is_mlp_linear as _is_mlp_linear,
    _is_attention_linear as _is_attention_linear,
    _is_nonlinear_activation_consumer as _is_nonlinear_activation_consumer,
    _is_norm_module as _is_norm_module,
    _block_share_scale as _block_share_scale,
    _build_outlier_channel_mask as _build_outlier_channel_mask,
    _build_dynamic_outlier_mask as _build_dynamic_outlier_mask,
    _ActivationSmoothHook as _ActivationSmoothHook,
)
from .evaluation.smoothing import (
    _smoothquant_collect_absmax as _smoothquant_collect_absmax,
    apply_activation_smoothquant as apply_activation_smoothquant,
    _build_smooth_scales as _build_smooth_scales,
    _foldable_norm_linear_groups as _foldable_norm_linear_groups,
    apply_layernorm_fused_smoothquant as apply_layernorm_fused_smoothquant,
)
from .evaluation.activation import (
    build_act_quant_hook as build_act_quant_hook,
    _act_quant_fn as _act_quant_fn,
    build_activation_compensated_quant_hook as build_activation_compensated_quant_hook,
)
from .evaluation.metadata import (
    _metadata_lookup as _metadata_lookup,
    query_checkpoint_metadata as query_checkpoint_metadata,
    inspect_checkpoint as inspect_checkpoint,
)

EVAL_CACHE_VERSION = 6
_PPL_AUTO_BATCH_CACHE = {}


# ── Activation quantization simulation ──


# FP4 E2M1 codebook: {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}


def _effective_fp4_sim(checkpoint_path, meta, requested_fp4_sim):
    """Apply FP4 simulation only when evaluating non-packed weights."""
    return requested_fp4_sim and not (checkpoint_path is not None and is_packed_meta(meta))


def _precision_mode(checkpoint_path, meta, requested_fp4_sim):
    """Human-readable precision mode used for evaluation."""
    if _effective_fp4_sim(checkpoint_path, meta, requested_fp4_sim):
        return "fp4_sim"
    if checkpoint_path is not None and is_packed_meta(meta):
        return "saved_packed"
    return "dense"


def _should_use_native_runtime(model_name, checkpoint_path, meta, fp4_sim, prefer_native_runtime=False):
    """Whether a checkpoint can be evaluated through the packed native runtime."""
    if not prefer_native_runtime or fp4_sim or not native_nvfp4_available():
        return False
    if checkpoint_path is None:
        return "NVFP4" in model_name.upper()
    return is_packed_meta(meta)


def apply_fp4_sim(model, linear_names=None):
    """Replace each linear weight with its exact packed NVFP4 reconstruction."""
    bs = BLOCK_SIZE
    layer_names = linear_names or get_linear_names(model)
    for name in layer_names:
        weight = gm(model, name).weight.data
        if weight.device.type == "meta":
            continue
        packed, scale, scale2 = pack_fp4_weight(weight, bs=bs)
        weight_sim = dequantize_packed_fp4_weight(
            packed,
            scale,
            scale2,
            dtype=weight.dtype,
            bs=bs,
        )
        gm(model, name).weight.data.copy_(weight_sim)
        del packed, scale, scale2, weight_sim
    torch.cuda.empty_cache()


def _weights_fingerprint(checkpoint_path):
    """Fingerprint checkpoint weight files by (name, size, mtime)."""
    if not checkpoint_path:
        return None
    checkpoint_dir = resolve_checkpoint_dir(checkpoint_path)
    if not os.path.isdir(checkpoint_dir):
        return None

    entries = []
    for name in sorted(os.listdir(checkpoint_dir)):
        if name.endswith(".safetensors") and name.startswith("weights"):
            full_path = os.path.join(checkpoint_dir, name)
            stat = os.stat(full_path)
            entries.append([name, stat.st_size, round(stat.st_mtime, 3)])
    return entries or None


def _eval_cache_path(output_dir, label):
    if label == "original":
        return os.path.join(output_dir, "eval_cache_original.json")
    return os.path.join(output_dir, label, "eval_cache.json")


def _find_cached(output_dir, label, skip_acc, acc_limit, ppl_iters, fp4_sim,
                 checkpoint_path, acc_tasks=None):
    cache_path = _eval_cache_path(output_dir, label)
    if not os.path.exists(cache_path):
        return None

    meta = read_checkpoint_metadata(checkpoint_path) if checkpoint_path else None
    fingerprint = _weights_fingerprint(checkpoint_path)
    conditions = {
        "skip_acc": skip_acc,
        "acc_limit": acc_limit,
        "acc_tasks": list(acc_tasks or TASKS),
        "ppl_iters": ppl_iters,
        "precision_mode": _precision_mode(checkpoint_path, meta, fp4_sim),
        "cache_version": EVAL_CACHE_VERSION,
    }

    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (json.JSONDecodeError, IOError):
        return None

    for entry in cache:
        if (
            entry.get("conditions") == conditions
            and entry.get("weights_fingerprint") == fingerprint
        ):
            return entry.get("result")
    return None


def _save_cached(output_dir, label, skip_acc, acc_limit, ppl_iters, fp4_sim,
                 checkpoint_path, result, acc_tasks=None):
    cache_path = _eval_cache_path(output_dir, label)
    meta = read_checkpoint_metadata(checkpoint_path) if checkpoint_path else None
    fingerprint = _weights_fingerprint(checkpoint_path)
    conditions = {
        "skip_acc": skip_acc,
        "acc_limit": acc_limit,
        "acc_tasks": list(acc_tasks or TASKS),
        "ppl_iters": ppl_iters,
        "precision_mode": _precision_mode(checkpoint_path, meta, fp4_sim),
        "cache_version": EVAL_CACHE_VERSION,
    }

    cache = []
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                cache = json.load(f)
        except (json.JSONDecodeError, IOError):
            cache = []

    cache = [
        entry for entry in cache
        if not (
            entry.get("conditions") == conditions
            and entry.get("weights_fingerprint") == fingerprint
        )
    ]
    cache.append({
        "conditions": conditions,
        "weights_fingerprint": fingerprint,
        "result": result,
    })

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)


def _ppl_windows(seq_len, max_length, stride, max_iters=None):
    steps = list(range(0, seq_len, stride))
    if max_iters and max_iters < len(steps):
        steps = steps[:max_iters]

    windows = []
    prev_end = 0
    for begin in steps:
        end = min(begin + max_length, seq_len)
        target_begin = max(begin, prev_end)
        if end <= begin or end <= target_begin:
            break
        windows.append((begin, end, target_begin))
        prev_end = end
        if end == seq_len:
            break
    return windows


def _make_ppl_batch(ids, windows, pad_token_id):
    dev = ids.device
    max_len = max(end - begin for begin, end, _ in windows)
    input_ids = torch.full(
        (len(windows), max_len),
        int(pad_token_id),
        dtype=ids.dtype,
        device=dev,
    )
    attention_mask = torch.zeros(
        (len(windows), max_len),
        dtype=torch.long,
        device=dev,
    )
    labels = torch.full_like(input_ids, -100)
    target_tokens = 0
    for row, (begin, end, target_begin) in enumerate(windows):
        chunk = ids[0, begin:end]
        n = end - begin
        label_start = target_begin - begin
        input_ids[row, :n] = chunk
        attention_mask[row, :n] = 1
        labels[row, label_start:n] = chunk[label_start:n]
        target_tokens += end - target_begin
    return input_ids, attention_mask, labels, target_tokens


def _parse_ppl_batch_arg(batch_size):
    if batch_size is None:
        return "auto"
    if isinstance(batch_size, str):
        raw = batch_size.strip().lower()
        if raw in {"auto", "max"}:
            return "auto"
        if raw in {"", "none"}:
            return 1
        return max(1, int(raw))
    return max(1, int(batch_size))


@torch.no_grad()
def _probe_ppl_batch_size(model, ids, windows, pad_token_id, max_batch_size):
    max_batch_size = max(1, int(max_batch_size))
    if max_batch_size <= 1 or len(windows) <= 1:
        return 1

    probe_windows = windows[1:] if windows and windows[0][2] == windows[0][0] else windows
    if not probe_windows:
        probe_windows = windows

    candidates = []
    bsz = 1
    while bsz < max_batch_size:
        candidates.append(bsz)
        bsz *= 2
    candidates.append(max_batch_size)
    candidates = sorted(set(min(c, len(probe_windows)) for c in candidates))

    best = 1
    print(f"    [PPL] auto batch probe up to {max_batch_size}")
    for candidate in candidates:
        if candidate <= best:
            continue
        batch_windows = probe_windows[:candidate]
        output = input_ids = attention_mask = labels = None
        try:
            input_ids, attention_mask, labels, _ = _make_ppl_batch(
                ids, batch_windows, pad_token_id
            )
            output = model(input_ids, attention_mask=attention_mask, labels=labels)
            _ = float(output.loss.detach().cpu())
            del output, input_ids, attention_mask, labels
            _cuda_sync_all()
            _cuda_cleanup()
            best = candidate
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            print(f"    [PPL] batch={candidate} OOM; using batch={best}")
            del output, input_ids, attention_mask, labels
            _cuda_cleanup()
            break
    print(f"    [PPL] batch={best}")
    return best


def _resolve_ppl_batch_size(model, ids, windows, pad_token_id, batch_size,
                            max_batch_size, max_length, stride):
    parsed = _parse_ppl_batch_arg(batch_size)
    if parsed != "auto":
        return parsed

    if max_batch_size is None:
        max_batch_size = _default_ppl_max_batch_size(model)
    else:
        max_batch_size = max(1, int(max_batch_size))

    cache_key = (id(model), ids.device.type, ids.device.index, max_length, stride, max_batch_size)
    cached = _PPL_AUTO_BATCH_CACHE.get(cache_key)
    if cached is not None:
        print(f"    [PPL] batch={cached} (cached auto)")
        return cached

    selected = _probe_ppl_batch_size(model, ids, windows, pad_token_id, max_batch_size)
    _PPL_AUTO_BATCH_CACHE[cache_key] = selected
    return selected


@torch.no_grad()
def eval_ppl(model, tokenizer, texts, max_length=2048, stride=512, max_iters=None,
             batch_size="auto", max_batch_size=None, resume_path=None,
             resume_identity=""):
    """Sliding-window perplexity with batched windows."""
    dev = get_model_input_device(model)
    ids = tokenizer("\n\n".join(texts), return_tensors="pt").input_ids.to(dev)
    seq_len = ids.size(1)
    windows = _ppl_windows(seq_len, max_length, stride, max_iters=max_iters)
    if not windows:
        raise ValueError("No PPL windows were produced")

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0

    batch_size = _resolve_ppl_batch_size(
        model,
        ids,
        windows,
        pad_token_id,
        batch_size,
        max_batch_size,
        max_length,
        stride,
    )

    journal_path = Path(resume_path) if resume_path is not None else None
    identity = ppl_identity(
        resume_identity,
        texts,
        max_length=max_length,
        stride=stride,
        max_iters=max_iters,
    )
    saved = load_ppl_progress(
        journal_path,
        identity=identity,
        total_windows=len(windows),
    ) if journal_path is not None else None
    neg_log_likelihood = saved.nll if saved is not None else 0.0
    n_tokens = saved.n_tokens if saved is not None else 0
    pos = saved.next_window if saved is not None else 0
    progress = tqdm(total=len(windows), initial=pos, desc=f"  PPL bsz={batch_size}")
    try:
        while pos < len(windows):
            # Keep the first full-context window separate so the aggregation
            # matches the legacy single-window calculation exactly.
            if pos == 0 and windows[0][2] == windows[0][0]:
                batch_windows = [windows[0]]
            else:
                batch_windows = windows[pos:pos + batch_size]
            next_pos = pos + len(batch_windows)

            input_ids, attention_mask, labels, target_tokens = _make_ppl_batch(
                ids, batch_windows, pad_token_id
            )
            output = model(input_ids, attention_mask=attention_mask, labels=labels)
            nll_delta = output.loss.item() * target_tokens
            neg_log_likelihood += nll_delta
            n_tokens += target_tokens
            del output, input_ids, attention_mask, labels
            progress.update(len(batch_windows))
            if journal_path is not None and saved is not None:
                saved = record_ppl_batch(
                    journal_path,
                    saved,
                    next_window=next_pos,
                    nll_delta=nll_delta,
                    token_delta=target_tokens,
                )
            pos = next_pos
    finally:
        progress.close()
    return np.exp(neg_log_likelihood / n_tokens)


def _extract_lm_eval_score(metrics):
    for key in (
        "acc,none",
        "acc_norm,none",
        "exact_match,none",
        "exact_match,flexible-extract",
        "exact_match,strict-match",
        "mc2,none",
    ):
        if key in metrics:
            return key, metrics[key]
    return None, None


def eval_acc(model, tokenizer, bs="auto", limit=None, max_batch_size=None,
             tasks=None, num_fewshot=0, resume_dir=None):
    """Accuracy on standard lm-eval tasks."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    tasks = list(tasks or TASKS)
    input_dev = get_model_input_device(model)
    output_dev = _model_output_device(model)
    cuda_devices = _model_cuda_devices(model)
    is_model_parallel = len(cuda_devices) > 1
    max_batch_size = (
        int(max_batch_size)
        if max_batch_size is not None
        else _default_acc_max_batch_size(is_model_parallel)
    )
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=bs,
        device=str(input_dev),
        max_batch_size=max_batch_size,
    )
    if bs == "auto":
        print(f"    [lm-eval] auto batch probe max_batch_size={max_batch_size}")
    if is_model_parallel and output_dev != input_dev:
        # lm-eval creates continuation tensors on lm.device, while SMS
        # lightweight hooks move model inputs at module boundaries. Scoring on
        # the output/lm_head device keeps logits and target ids co-located.
        lm._device = output_dev
        print(
            f"    [lm-eval] model-parallel scoring device: {output_dev} "
            f"(input {input_dev}, max_batch_size={max_batch_size})"
        )
    dev = str(lm.device)
    cache_base = Path(resume_dir) / "responses" if resume_dir is not None else None
    if cache_base is not None:
        cache_base.parent.mkdir(parents=True, exist_ok=True)
    cache_context = (
        install_resumable_lm_eval_cache()
        if cache_base is not None
        else nullcontext()
    )
    with cache_context:
        result = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks,
            num_fewshot=None if int(num_fewshot) < 0 else int(num_fewshot),
            batch_size=bs,
            device=dev,
            limit=limit,
            use_cache=str(cache_base) if cache_base is not None else None,
        )

    out = {}
    for task, metrics in result["results"].items():
        score_key, score = _extract_lm_eval_score(metrics)
        if score_key is not None:
            out[task] = round(score * 100, 2)
    return out


def evaluate_checkpoint(model_name, checkpoint_path=None, device_map="auto",
                        eval_texts=None, acc_batch="auto", skip_acc=False,
                        acc_limit=None, acc_max_batch_size=None,
                        ppl_iters=None, skip_ppl=False, fp4_sim=False,
                        native_runtime=False, result_name=None,
                        act_quant="bf16", act_bits=8, act_block_size=16,
                        act_bfp_scale="float32",
                        act_bfp_scale_mult=1.0,
                        act_bfp_percentile=100.0,
                        act_bfp_mse_radius=2,
                        act_skip_lm_head=False,
                        act_skip_attention=False,
                        act_skip_nonlinear=False,
                        act_skip_mlp=False,
                        act_smoothquant=False,
                        act_smooth_calib_texts=None,
                        act_smooth_calib_source="pg19_fineweb",
                        act_smooth_calib_chunks=8,
                        act_smooth_ctx_size=256,
                        act_smooth_alpha=1.0,
                        act_smooth_min_scale=1.0,
                        act_smooth_max_scale=1.0e4,
                        act_smooth_power2=False,
                        act_smooth_include_lm_head=False,
                        act_smooth_activation_compensate=False,
                        act_smooth_scale_mode="smoothquant",
                        act_smooth_scale_block_size=16,
                        act_smooth_scale_block_reduce="geomean",
                        act_smooth_scale_beta=1.0,
                        act_smooth_outlier_per_block=0,
                        act_smooth_outlier_block_size=16,
                        act_smooth_outlier_format="bf16",
                        act_smooth_outlier_dynamic=False,
                        act_smooth_ln_fuse=False,
                        act_smooth_block_scale_size=0,
                        act_smooth_block_reduce="mean",
                        act_smooth_requant_nvfp4=False,
                        act_smooth_requant_quarter=8,
                        act_smooth_requant_keep_shift_add=1,
                        c4_texts=None, c4_ppl_iters=None,
                        ppl_batch="auto", ppl_max_batch_size=None,
                        acc_suite="base", acc_tasks=None,
                        acc_num_fewshot=0,
                        reasoning_preset=None,
                        reasoning_batch="auto",
                        reasoning_max_batch_size=32,
                        reasoning_limit=None,
                        rtl_full_sim=False,
                        rtl_postscale_quant="bf16",
                        rtl_postscale_bits=8,
                        rtl_postscale_block_size=16,
                        rtl_postscale_scale="e8m0",
                        rtl_include_lm_head=False,
                        rtl_accum_quant="none", resume_dir=None):
    """Evaluate a model or a specific checkpoint directory/shard."""
    label = result_name or ("original" if checkpoint_path is None else checkpoint_name(checkpoint_path))
    resume_root = Path(resume_dir) if resume_dir is not None else None
    selected_acc_tasks = resolve_acc_tasks(acc_suite, acc_tasks)
    act_bfp_scale = _normalize_bfp_scale_mode(act_bfp_scale)
    act_bfp_scale_mult = _normalize_positive_float(act_bfp_scale_mult)
    act_bfp_percentile = _normalize_percentile(act_bfp_percentile)
    act_bfp_mse_radius = max(1, int(act_bfp_mse_radius))
    rtl_cfg = RTLFullSimConfig(
        enabled=bool(rtl_full_sim),
        postscale_quant=rtl_postscale_quant,
        postscale_bits=rtl_postscale_bits,
        postscale_block_size=rtl_postscale_block_size,
        postscale_scale=rtl_postscale_scale,
        include_lm_head=bool(rtl_include_lm_head),
        accum_quant=rtl_accum_quant,
    )
    act_tag = act_quant if act_quant != "bf16" else ""
    if act_tag == "bfp":
        act_tag = f"bfp{act_bits}_bs{act_block_size}"
    if act_smoothquant:
        act_tag = f"{act_tag}+sq" if act_tag else "sq"
    eval_tags = []
    if act_tag:
        eval_tags.append(f"act={act_tag}")
    if rtl_cfg.enabled:
        rtl_tag = rtl_cfg.postscale_quant
        if rtl_tag == "bfp":
            rtl_tag = f"bfp{rtl_cfg.postscale_bits}_{rtl_cfg.postscale_scale}_bs{rtl_cfg.postscale_block_size}"
        eval_tags.append(f"rtl_postscale={rtl_tag}")
    print(f"\n  Evaluating: {label}" + (f"  [{', '.join(eval_tags)}]" if eval_tags else ""))
    if act_smooth_activation_compensate and act_smooth_ln_fuse:
        raise ValueError("--act_smooth_activation_compensate cannot be combined with --act_smooth_ln_fuse")
    t0 = time.time()

    if eval_texts is None:
        _, eval_texts = load_calib_and_eval_texts(False)

    meta = read_checkpoint_metadata(checkpoint_path) if checkpoint_path else None
    effective_fp4_sim = _effective_fp4_sim(checkpoint_path, meta, fp4_sim)
    precision_mode = _precision_mode(checkpoint_path, meta, fp4_sim)

    use_native = _should_use_native_runtime(
        model_name,
        checkpoint_path,
        meta,
        effective_fp4_sim,
        native_runtime,
    )

    if use_native:
        native_model = None
        _native_rtl_hook = None
        try:
            if checkpoint_path is None:
                native_model, tok = load_native_packed_model_and_tokenizer(model_name, device_map)
            else:
                native_model, tok, meta = load_local_packed_checkpoint_model_and_tokenizer(
                    model_name,
                    checkpoint_path,
                    device_map,
                )
                if native_model is None:
                    raise RuntimeError(f"Checkpoint not found: {checkpoint_path}")

            native_model.eval()
            _patch_nemotron_h_generation_cache_position(native_model)
            # Streaming-dequant loader returns BF16 dense model — apply the
            # same fp4_sim + activation quant hook used by the bulk path so
            # numbers stay comparable across runs.
            if effective_fp4_sim:
                apply_fp4_sim(native_model)
            _native_smooth_hook = None
            _native_smooth_stats = None
            _native_act_hook = None
            if act_smoothquant:
                if act_smooth_calib_texts is None:
                    act_smooth_calib_texts, _ = load_calib_and_eval_texts(
                        False,
                        calib_source=act_smooth_calib_source,
                    )
                if act_smooth_activation_compensate:
                    _native_act_hook, _native_smooth_stats = build_activation_compensated_quant_hook(
                        native_model,
                        tok,
                        act_smooth_calib_texts,
                        act_quant=act_quant,
                        act_bits=act_bits,
                        act_block_size=act_block_size,
                        act_bfp_scale=act_bfp_scale,
                        act_bfp_scale_mult=act_bfp_scale_mult,
                        act_bfp_percentile=act_bfp_percentile,
                        act_bfp_mse_radius=act_bfp_mse_radius,
                        alpha=act_smooth_alpha,
                        min_scale=act_smooth_min_scale,
                        max_scale=act_smooth_max_scale,
                        max_chunks=act_smooth_calib_chunks,
                        ctx_size=act_smooth_ctx_size,
                        power2=act_smooth_power2,
                        skip_lm_head=not act_smooth_include_lm_head,
                        scale_mode=act_smooth_scale_mode,
                        scale_block_size=act_smooth_scale_block_size,
                        scale_block_reduce=act_smooth_scale_block_reduce,
                        scale_beta=act_smooth_scale_beta,
                        outlier_per_block=act_smooth_outlier_per_block,
                        outlier_block_size=act_smooth_outlier_block_size,
                        outlier_format=act_smooth_outlier_format,
                        outlier_dynamic=act_smooth_outlier_dynamic,
                    )
                elif act_smooth_ln_fuse:
                    _native_smooth_hook, _native_smooth_stats = apply_layernorm_fused_smoothquant(
                        native_model,
                        tok,
                        act_smooth_calib_texts,
                        alpha=act_smooth_alpha,
                        min_scale=act_smooth_min_scale,
                        max_scale=act_smooth_max_scale,
                        max_chunks=act_smooth_calib_chunks,
                        ctx_size=act_smooth_ctx_size,
                        power2=act_smooth_power2,
                        skip_lm_head=not act_smooth_include_lm_head,
                        block_scale_size=act_smooth_block_scale_size,
                        block_reduce=act_smooth_block_reduce,
                        requant_nvfp4=act_smooth_requant_nvfp4,
                        requant_quarter=act_smooth_requant_quarter,
                        requant_keep_shift_add=act_smooth_requant_keep_shift_add,
                    )
                else:
                    _native_smooth_hook, _native_smooth_stats = apply_activation_smoothquant(
                        native_model,
                        tok,
                        act_smooth_calib_texts,
                        alpha=act_smooth_alpha,
                        min_scale=act_smooth_min_scale,
                        max_scale=act_smooth_max_scale,
                        max_chunks=act_smooth_calib_chunks,
                        ctx_size=act_smooth_ctx_size,
                        power2=act_smooth_power2,
                        skip_lm_head=not act_smooth_include_lm_head,
                        scale_mode=act_smooth_scale_mode,
                        scale_block_size=act_smooth_scale_block_size,
                        scale_block_reduce=act_smooth_scale_block_reduce,
                        scale_beta=act_smooth_scale_beta,
                        outlier_per_block=act_smooth_outlier_per_block,
                        outlier_block_size=act_smooth_outlier_block_size,
                        outlier_format=act_smooth_outlier_format,
                    )
            if _native_act_hook is None:
                _native_act_hook = build_act_quant_hook(
                    native_model, act_quant=act_quant,
                    act_bits=act_bits, act_block_size=act_block_size,
                    act_bfp_scale=act_bfp_scale,
                    act_bfp_scale_mult=act_bfp_scale_mult,
                    act_bfp_percentile=act_bfp_percentile,
                    act_bfp_mse_radius=act_bfp_mse_radius,
                    act_skip_lm_head=act_skip_lm_head,
                    act_skip_attention=act_skip_attention,
                    act_skip_nonlinear=act_skip_nonlinear,
                    act_skip_mlp=act_skip_mlp,
                )
            _native_rtl_hook = install_rtl_full_sim(native_model, rtl_cfg)
            _native_rtl_stats = _native_rtl_hook.stats() if _native_rtl_hook else None
            ppl = None if skip_ppl else eval_ppl(
                native_model, tok, eval_texts, max_iters=ppl_iters,
                batch_size=ppl_batch, max_batch_size=ppl_max_batch_size,
                resume_path=(resume_root / "wiki_ppl.json") if resume_root else None,
                resume_identity=f"{model_name}:{checkpoint_path}:{label}:wiki",
            )
            c4_ppl = None
            if c4_texts is not None and not skip_ppl:
                c4_ppl = eval_ppl(
                    native_model, tok, c4_texts, max_iters=c4_ppl_iters,
                    batch_size=ppl_batch, max_batch_size=ppl_max_batch_size,
                    resume_path=(resume_root / "c4_ppl.json") if resume_root else None,
                    resume_identity=f"{model_name}:{checkpoint_path}:{label}:c4",
                )
            acc = (
                eval_acc(
                    native_model, tok, acc_batch, limit=acc_limit,
                    max_batch_size=acc_max_batch_size,
                    tasks=selected_acc_tasks,
                    num_fewshot=acc_num_fewshot,
                    resume_dir=(resume_root / "acc") if resume_root else None,
                )
                if not skip_acc else {}
            )
            reasoning = (
                evaluate_reasoning(
                    native_model,
                    tok,
                    preset=reasoning_preset,
                    batch_size=reasoning_batch,
                    max_batch_size=reasoning_max_batch_size,
                    limit=reasoning_limit,
                    input_device=get_model_input_device(native_model),
                    output_device=_model_output_device(native_model),
                    resume_dir=(resume_root / "reasoning") if resume_root else None,
                )
                if reasoning_preset else None
            )
            duration = time.time() - t0
            acc_summary = _acc_summary(acc, selected_acc_tasks)
            avg_acc = acc_summary["avg_acc"]
            avg_selected = acc_summary["avg_acc_selected"]
            ppl_tag = f"PPL={ppl:.4f}" if ppl is not None else "PPL=skipped"
            c4_tag = f"  C4={c4_ppl:.4f}" if c4_ppl is not None else ""
            sel_tag = (
                f"  SelAvg={avg_selected:.2f}%"
                if avg_selected and avg_selected != avg_acc else ""
            )
            print(f"    {ppl_tag}{c4_tag}  AvgAcc={avg_acc:.2f}%{sel_tag}  ({duration:.0f}s) [native]")
            result = {
                "variant": label,
                "checkpoint": None if checkpoint_path is None else resolve_checkpoint_dir(checkpoint_path),
                "ppl": round(ppl, 4) if ppl is not None else None,
                "ppl_c4": round(c4_ppl, 4) if c4_ppl is not None else None,
                "acc": acc,
                **acc_summary,
                "acc_num_fewshot": acc_num_fewshot,
                "acc_suite": acc_suite,
                "reasoning": reasoning,
                "time": round(duration),
                "fp4_sim": effective_fp4_sim,
                "precision_mode": precision_mode,
                "act_quant": act_quant if act_quant != "bf16" else None,
                "act_bits": act_bits if act_quant == "bfp" else None,
                "act_block_size": act_block_size if act_quant == "bfp" else None,
                "act_bfp_scale": act_bfp_scale if act_quant == "bfp" else None,
                "act_bfp_scale_mult": act_bfp_scale_mult if act_quant == "bfp" else None,
                "act_bfp_percentile": act_bfp_percentile if act_quant == "bfp" else None,
                "act_bfp_mse_radius": act_bfp_mse_radius if act_quant == "bfp" else None,
                "act_skip_lm_head": bool(act_skip_lm_head) if act_quant != "bf16" else None,
                "act_skip_attention": bool(act_skip_attention) if act_quant != "bf16" else None,
                "act_skip_nonlinear": bool(act_skip_nonlinear) if act_quant != "bf16" else None,
                "act_skip_mlp": bool(act_skip_mlp) if act_quant != "bf16" else None,
                "act_smoothquant": bool(act_smoothquant),
                "act_smooth_calib_source": (
                    act_smooth_calib_source if act_smoothquant else None
                ),
                "act_smooth_calib_chunks": (
                    act_smooth_calib_chunks if act_smoothquant else None
                ),
                "act_smooth_ctx_size": (
                    act_smooth_ctx_size if act_smoothquant else None
                ),
                "act_smooth_alpha": act_smooth_alpha if act_smoothquant else None,
                "act_smooth_min_scale": (
                    act_smooth_min_scale if act_smoothquant else None
                ),
                "act_smooth_max_scale": (
                    act_smooth_max_scale if act_smoothquant else None
                ),
                "act_smooth_power2": bool(act_smooth_power2) if act_smoothquant else None,
                "act_smooth_include_lm_head": (
                    bool(act_smooth_include_lm_head) if act_smoothquant else None
                ),
                "act_smooth_activation_compensate": (
                    bool(act_smooth_activation_compensate) if act_smoothquant else None
                ),
                "act_smooth_scale_mode": (
                    act_smooth_scale_mode if act_smoothquant else None
                ),
                "act_smooth_scale_block_size": (
                    act_smooth_scale_block_size if act_smoothquant else None
                ),
                "act_smooth_scale_block_reduce": (
                    act_smooth_scale_block_reduce if act_smoothquant else None
                ),
                "act_smooth_scale_beta": (
                    act_smooth_scale_beta if act_smoothquant else None
                ),
                "act_smooth_outlier_per_block": (
                    act_smooth_outlier_per_block if act_smoothquant else None
                ),
                "act_smooth_outlier_block_size": (
                    act_smooth_outlier_block_size if act_smoothquant else None
                ),
                "act_smooth_outlier_format": (
                    act_smooth_outlier_format if act_smoothquant else None
                ),
                "act_smooth_outlier_dynamic": (
                    bool(act_smooth_outlier_dynamic) if act_smoothquant else None
                ),
                "act_smooth_ln_fuse": bool(act_smooth_ln_fuse) if act_smoothquant else None,
                "act_smooth_block_scale_size": (
                    act_smooth_block_scale_size if act_smoothquant else None
                ),
                "act_smooth_block_reduce": (
                    act_smooth_block_reduce if act_smoothquant else None
                ),
                "act_smooth_requant_nvfp4": (
                    bool(act_smooth_requant_nvfp4) if act_smoothquant else None
                ),
                "act_smooth_requant_quarter": (
                    act_smooth_requant_quarter if act_smoothquant else None
                ),
                "act_smooth_requant_keep_shift_add": (
                    act_smooth_requant_keep_shift_add if act_smoothquant else None
                ),
                "act_smooth_stats": _native_smooth_stats,
                "rtl_full_sim": bool(rtl_cfg.enabled),
                "rtl_sim": _native_rtl_stats,
            }
            if _native_rtl_hook is not None:
                _native_rtl_hook.remove()
            if _native_act_hook is not None:
                _native_act_hook.remove()
            if _native_smooth_hook is not None:
                _native_smooth_hook.remove()
            free_model(native_model)
            return result
        except Exception as exc:
            if _native_rtl_hook is not None:
                _native_rtl_hook.remove()
            if native_model is not None:
                free_model(native_model)
            if os.environ.get("SMS_EVAL_ALLOW_DENSE_FALLBACK") != "1":
                raise RuntimeError(
                    "Native packed runtime failed and dense fallback is "
                    "disabled. Set SMS_EVAL_ALLOW_DENSE_FALLBACK=1 to allow "
                    "the legacy fallback path."
                ) from exc
            print(f"    [WARN] Native packed runtime failed, falling back to dense eval: {exc}")

    model, tok = load_model_and_tokenizer(model_name, device_map)
    if checkpoint_path is not None:
        state_dict, meta, _checkpoint_dir = load_checkpoint(checkpoint_path)
        if state_dict is None:
            raise RuntimeError(f"Checkpoint not found: {checkpoint_path}")
        model.load_state_dict(state_dict, strict=False)
        del state_dict
        flush_gpu_memory()

    if effective_fp4_sim:
        apply_fp4_sim(model)
    model.eval()

    smooth_hook = None
    smooth_stats = None
    act_hook = None
    if act_smoothquant:
        if act_smooth_calib_texts is None:
            act_smooth_calib_texts, _ = load_calib_and_eval_texts(
                False,
                calib_source=act_smooth_calib_source,
            )
        if act_smooth_activation_compensate:
            act_hook, smooth_stats = build_activation_compensated_quant_hook(
                model,
                tok,
                act_smooth_calib_texts,
                act_quant=act_quant,
                act_bits=act_bits,
                act_block_size=act_block_size,
                act_bfp_scale=act_bfp_scale,
                act_bfp_scale_mult=act_bfp_scale_mult,
                act_bfp_percentile=act_bfp_percentile,
                act_bfp_mse_radius=act_bfp_mse_radius,
                alpha=act_smooth_alpha,
                min_scale=act_smooth_min_scale,
                max_scale=act_smooth_max_scale,
                max_chunks=act_smooth_calib_chunks,
                ctx_size=act_smooth_ctx_size,
                power2=act_smooth_power2,
                skip_lm_head=not act_smooth_include_lm_head,
                scale_mode=act_smooth_scale_mode,
                scale_block_size=act_smooth_scale_block_size,
                scale_block_reduce=act_smooth_scale_block_reduce,
                scale_beta=act_smooth_scale_beta,
                outlier_per_block=act_smooth_outlier_per_block,
                outlier_block_size=act_smooth_outlier_block_size,
                outlier_format=act_smooth_outlier_format,
                outlier_dynamic=act_smooth_outlier_dynamic,
            )
        elif act_smooth_ln_fuse:
            smooth_hook, smooth_stats = apply_layernorm_fused_smoothquant(
                model,
                tok,
                act_smooth_calib_texts,
                alpha=act_smooth_alpha,
                min_scale=act_smooth_min_scale,
                max_scale=act_smooth_max_scale,
                max_chunks=act_smooth_calib_chunks,
                ctx_size=act_smooth_ctx_size,
                power2=act_smooth_power2,
                skip_lm_head=not act_smooth_include_lm_head,
                block_scale_size=act_smooth_block_scale_size,
                block_reduce=act_smooth_block_reduce,
                requant_nvfp4=act_smooth_requant_nvfp4,
                requant_quarter=act_smooth_requant_quarter,
                requant_keep_shift_add=act_smooth_requant_keep_shift_add,
            )
        else:
            smooth_hook, smooth_stats = apply_activation_smoothquant(
                model,
                tok,
                act_smooth_calib_texts,
                alpha=act_smooth_alpha,
                min_scale=act_smooth_min_scale,
                max_scale=act_smooth_max_scale,
                max_chunks=act_smooth_calib_chunks,
                ctx_size=act_smooth_ctx_size,
                power2=act_smooth_power2,
                skip_lm_head=not act_smooth_include_lm_head,
            )
    if act_hook is None:
        act_hook = build_act_quant_hook(model, act_quant=act_quant,
                                        act_bits=act_bits,
                                        act_block_size=act_block_size,
                                        act_bfp_scale=act_bfp_scale,
                                        act_bfp_scale_mult=act_bfp_scale_mult,
                                        act_bfp_percentile=act_bfp_percentile,
                                        act_bfp_mse_radius=act_bfp_mse_radius,
                                        act_skip_lm_head=act_skip_lm_head,
                                        act_skip_attention=act_skip_attention,
                                        act_skip_nonlinear=act_skip_nonlinear,
                                        act_skip_mlp=act_skip_mlp)
    rtl_hook = install_rtl_full_sim(model, rtl_cfg)
    rtl_stats = rtl_hook.stats() if rtl_hook else None
    ppl = None if skip_ppl else eval_ppl(
        model, tok, eval_texts, max_iters=ppl_iters,
        batch_size=ppl_batch, max_batch_size=ppl_max_batch_size,
        resume_path=(resume_root / "wiki_ppl.json") if resume_root else None,
        resume_identity=f"{model_name}:{checkpoint_path}:{label}:wiki",
    )
    c4_ppl = None
    if c4_texts is not None and not skip_ppl:
        c4_ppl = eval_ppl(
            model, tok, c4_texts, max_iters=c4_ppl_iters,
            batch_size=ppl_batch, max_batch_size=ppl_max_batch_size,
            resume_path=(resume_root / "c4_ppl.json") if resume_root else None,
            resume_identity=f"{model_name}:{checkpoint_path}:{label}:c4",
        )
    acc = (
        eval_acc(
            model, tok, acc_batch, limit=acc_limit,
            max_batch_size=acc_max_batch_size,
            tasks=selected_acc_tasks,
            num_fewshot=acc_num_fewshot,
            resume_dir=(resume_root / "acc") if resume_root else None,
        )
        if not skip_acc else {}
    )
    reasoning = (
        evaluate_reasoning(
            model,
            tok,
            preset=reasoning_preset,
            batch_size=reasoning_batch,
            max_batch_size=reasoning_max_batch_size,
            limit=reasoning_limit,
            input_device=get_model_input_device(model),
            output_device=_model_output_device(model),
            resume_dir=(resume_root / "reasoning") if resume_root else None,
        )
        if reasoning_preset else None
    )
    if rtl_hook is not None:
        rtl_hook.remove()
    if act_hook is not None:
        act_hook.remove()
    if smooth_hook is not None:
        smooth_hook.remove()
    duration = time.time() - t0
    acc_summary = _acc_summary(acc, selected_acc_tasks)
    avg_acc = acc_summary["avg_acc"]
    avg_selected = acc_summary["avg_acc_selected"]
    ppl_tag = f"PPL={ppl:.4f}" if ppl is not None else "PPL=skipped"
    c4_tag = f"  C4={c4_ppl:.4f}" if c4_ppl is not None else ""
    sel_tag = (
        f"  SelAvg={avg_selected:.2f}%"
        if avg_selected and avg_selected != avg_acc else ""
    )
    print(f"    {ppl_tag}{c4_tag}  AvgAcc={avg_acc:.2f}%{sel_tag}  ({duration:.0f}s)")

    result = {
        "variant": label,
        "checkpoint": None if checkpoint_path is None else resolve_checkpoint_dir(checkpoint_path),
        "ppl": round(ppl, 4) if ppl is not None else None,
        "ppl_c4": round(c4_ppl, 4) if c4_ppl is not None else None,
        "acc": acc,
        **acc_summary,
        "acc_num_fewshot": acc_num_fewshot,
        "acc_suite": acc_suite,
        "reasoning": reasoning,
        "time": round(duration),
        "fp4_sim": effective_fp4_sim,
        "precision_mode": precision_mode,
        "act_quant": act_quant if act_quant != "bf16" else None,
        "act_bits": act_bits if act_quant == "bfp" else None,
        "act_block_size": act_block_size if act_quant == "bfp" else None,
        "act_bfp_scale": act_bfp_scale if act_quant == "bfp" else None,
        "act_bfp_scale_mult": act_bfp_scale_mult if act_quant == "bfp" else None,
        "act_bfp_percentile": act_bfp_percentile if act_quant == "bfp" else None,
        "act_bfp_mse_radius": act_bfp_mse_radius if act_quant == "bfp" else None,
        "act_skip_lm_head": bool(act_skip_lm_head) if act_quant != "bf16" else None,
        "act_skip_attention": bool(act_skip_attention) if act_quant != "bf16" else None,
        "act_skip_nonlinear": bool(act_skip_nonlinear) if act_quant != "bf16" else None,
        "act_skip_mlp": bool(act_skip_mlp) if act_quant != "bf16" else None,
        "act_smoothquant": bool(act_smoothquant),
        "act_smooth_calib_source": (
            act_smooth_calib_source if act_smoothquant else None
        ),
        "act_smooth_calib_chunks": (
            act_smooth_calib_chunks if act_smoothquant else None
        ),
        "act_smooth_ctx_size": act_smooth_ctx_size if act_smoothquant else None,
        "act_smooth_alpha": act_smooth_alpha if act_smoothquant else None,
        "act_smooth_min_scale": act_smooth_min_scale if act_smoothquant else None,
        "act_smooth_max_scale": act_smooth_max_scale if act_smoothquant else None,
        "act_smooth_power2": bool(act_smooth_power2) if act_smoothquant else None,
        "act_smooth_include_lm_head": (
            bool(act_smooth_include_lm_head) if act_smoothquant else None
        ),
        "act_smooth_activation_compensate": (
            bool(act_smooth_activation_compensate) if act_smoothquant else None
        ),
        "act_smooth_scale_mode": act_smooth_scale_mode if act_smoothquant else None,
        "act_smooth_scale_block_size": (
            act_smooth_scale_block_size if act_smoothquant else None
        ),
        "act_smooth_scale_block_reduce": (
            act_smooth_scale_block_reduce if act_smoothquant else None
        ),
        "act_smooth_scale_beta": act_smooth_scale_beta if act_smoothquant else None,
        "act_smooth_outlier_per_block": (
            act_smooth_outlier_per_block if act_smoothquant else None
        ),
        "act_smooth_outlier_block_size": (
            act_smooth_outlier_block_size if act_smoothquant else None
        ),
        "act_smooth_outlier_format": (
            act_smooth_outlier_format if act_smoothquant else None
        ),
        "act_smooth_outlier_dynamic": (
            bool(act_smooth_outlier_dynamic) if act_smoothquant else None
        ),
        "act_smooth_ln_fuse": bool(act_smooth_ln_fuse) if act_smoothquant else None,
        "act_smooth_block_scale_size": act_smooth_block_scale_size if act_smoothquant else None,
        "act_smooth_block_reduce": act_smooth_block_reduce if act_smoothquant else None,
        "act_smooth_requant_nvfp4": (
            bool(act_smooth_requant_nvfp4) if act_smoothquant else None
        ),
        "act_smooth_requant_quarter": (
            act_smooth_requant_quarter if act_smoothquant else None
        ),
        "act_smooth_requant_keep_shift_add": (
            act_smooth_requant_keep_shift_add if act_smoothquant else None
        ),
        "act_smooth_stats": smooth_stats,
        "rtl_full_sim": bool(rtl_cfg.enabled),
        "rtl_sim": rtl_stats,
    }
    free_model(model)
    return result


def evaluate_variant(model_name, output_dir, variant, device_map="auto",
                     eval_texts=None, acc_batch="auto", skip_acc=False,
                     acc_limit=None, ppl_iters=None, fp4_sim=False,
                     native_runtime=False, ppl_batch="auto",
                     ppl_max_batch_size=None, acc_suite="base",
                     acc_tasks=None):
    """Backward-compatible wrapper for an output-dir variant."""
    checkpoint_path = None if variant == "original" else os.path.join(output_dir, variant)
    if checkpoint_path is not None and not os.path.isdir(checkpoint_path):
        print(f"\n  Evaluating: {variant}")
        print(f"    [SKIP] {variant} not found")
        return None
    return evaluate_checkpoint(
        model_name,
        checkpoint_path=checkpoint_path,
        device_map=device_map,
        eval_texts=eval_texts,
        acc_batch=acc_batch,
        skip_acc=skip_acc,
        acc_limit=acc_limit,
        ppl_iters=ppl_iters,
        ppl_batch=ppl_batch,
        ppl_max_batch_size=ppl_max_batch_size,
        fp4_sim=fp4_sim,
        native_runtime=native_runtime,
        result_name=variant,
        acc_suite=acc_suite,
        acc_tasks=acc_tasks,
    )


def evaluate_all(model_name, output_dir, sr_list=None, device_map="auto",
                 quick_test=False, acc_batch="auto", skip_acc=False,
                 acc_limit=None, ppl_iters=None,
                 quant_method="omniquant", omniquant_iters=200,
                 gptq_group_size=128, prune_space=None, fp4_sim=False,
                 native_runtime=False, ppl_batch="auto",
                 ppl_max_batch_size=None, acc_suite="base",
                 acc_tasks=None):
    """Evaluate original plus discovered quantized/pruned checkpoints under an output dir."""
    short = model_name.split("/")[-1]
    acc_str = "skip" if skip_acc else (f"limit={acc_limit}" if acc_limit else "full")
    sim_str = "auto (FP4-sim on dense/original, saved-packed on packed)" if fp4_sim else "as-loaded / saved-packed"
    print(f"\n+{'─'*50}+")
    print(f"|{'Stage 3: Evaluation (PPL + Accuracy)':^50}|")
    print(f"+{'─'*50}+")
    print(f"|  Model: {short:<39} |")
    print(f"|  Precision: {sim_str:<36} |")
    print(f"|  Accuracy: {acc_str:<37} |")
    print(f"+{'─'*50}+")

    _, eval_texts = load_calib_and_eval_texts(quick_test)
    selected_acc_tasks = resolve_acc_tasks(acc_suite, acc_tasks)

    variants = ["original"]
    quant_tags = []
    if os.path.isdir(output_dir):
        for name, meta in list_quantized_variants(output_dir):
            if quant_method and meta and meta.get("quant_method") == quant_method:
                quant_tags.append(name)
            elif not quant_method:
                quant_tags.append(name)
            elif quant_method == "omniquant" and name.startswith("omniquant_i"):
                quant_tags.append(name)

        if not quant_tags and quant_method:
            fallback = build_quant_tag(
                quant_method=quant_method,
                omniquant_iters=omniquant_iters,
                gptq_group_size=gptq_group_size,
            )
            if os.path.isdir(os.path.join(output_dir, fallback)):
                quant_tags.append(fallback)

        variants.extend(sorted(set(quant_tags)))
        for name in sorted(os.listdir(output_dir)):
            meta_path = os.path.join(output_dir, name, "metadata.json")
            if not os.path.exists(meta_path):
                if name.startswith("pruned_sr"):
                    variants.append(name)
                continue
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except Exception:
                if name.startswith("pruned_sr"):
                    variants.append(name)
                continue

            if meta.get("stage") == "enforcement":
                variants.append(name)
                continue

            if not name.startswith("pruned_sr"):
                continue
            prune_method = meta.get("quant_method", "omniquant")
            if quant_method is None or prune_method == quant_method:
                variants.append(name)

    if sr_list and quant_tags:
        for sr in sr_list:
            tag = build_pruned_tag(
                sr,
                quant_method=quant_method,
                prune_space=prune_space,
            )
            if tag not in variants:
                variants.append(tag)

    results = []
    n_cached = 0
    for variant in variants:
        checkpoint_path = None if variant == "original" else os.path.join(output_dir, variant)
        cached = _find_cached(
            output_dir,
            variant,
            skip_acc,
            acc_limit,
            ppl_iters,
            fp4_sim,
            checkpoint_path,
            selected_acc_tasks,
        )
        if cached is not None:
            print(f"\n  Evaluating: {variant}")
            acc_note = f"  AvgAcc={cached['avg_acc']:.2f}%" if cached.get("avg_acc") else ""
            mode = cached.get("precision_mode")
            sim_tag = f" [{mode}]" if mode else ""
            print(f"    [CACHED{sim_tag}] PPL={cached['ppl']:.4f}{acc_note}")
            results.append(cached)
            n_cached += 1
            continue

        if checkpoint_path is not None and not os.path.isdir(checkpoint_path):
            print(f"\n  Evaluating: {variant}")
            print(f"    [SKIP] {variant} not found")
            continue

        result = evaluate_checkpoint(
            model_name,
            checkpoint_path=checkpoint_path,
            device_map=device_map,
            eval_texts=eval_texts,
            acc_batch=acc_batch,
            skip_acc=skip_acc,
            acc_limit=acc_limit,
            ppl_iters=ppl_iters,
            ppl_batch=ppl_batch,
            ppl_max_batch_size=ppl_max_batch_size,
            fp4_sim=fp4_sim,
            native_runtime=native_runtime,
            result_name=variant,
            acc_suite=acc_suite,
            acc_tasks=selected_acc_tasks,
        )
        results.append(result)
        _save_cached(
            output_dir,
            variant,
            skip_acc,
            acc_limit,
            ppl_iters,
            fp4_sim,
            checkpoint_path,
            result,
            selected_acc_tasks,
        )

    if n_cached:
        print(f"\n  ({n_cached} variant(s) loaded from cache)")

    if results:
        bf_ppl = results[0]["ppl"] if results[0]["variant"] == "original" else None
        quant_result = find_quant_result(results)
        quant_ppl = quant_result["ppl"] if quant_result else None
        bf_acc = results[0].get("avg_acc", 0) if results else 0

        width = 78
        print(f"\n+{'─'*width}+")
        print(f"|{'Results':^{width}}|")
        print(f"+{'═'*width}+")
        print(f"|  {'Variant':<22} {'PPL':>8} {'vsBF16':>8} {'vsQuant':>8} {'AvgAcc':>8} {'AccDrop':>8}    |")
        print(f"|  {'─'*72}  |")
        for result in results:
            vs_bf = (
                f"{(result['ppl'] - bf_ppl) / bf_ppl * 100:+.2f}%"
                if bf_ppl and result["variant"] != "original" else "—"
            )
            is_quant = quant_result and result["variant"] == quant_result["variant"]
            vs_quant = (
                f"{(result['ppl'] - quant_ppl) / quant_ppl * 100:+.2f}%"
                if quant_ppl and result["variant"] != "original" and not is_quant else "—"
            )
            acc_drop = f"{result['avg_acc'] - bf_acc:+.2f}%" if result["variant"] != "original" else "—"
            print(
                f"|  {result['variant']:<22} {result['ppl']:>8.4f} {vs_bf:>8} {vs_quant:>8} "
                f"{result['avg_acc']:>7.2f}% {acc_drop:>8}    |"
            )
        print(f"+{'─'*width}+")

    out_path = os.path.join(output_dir, "eval_results.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved -> {out_path}")
    return results


def main():
    parser = build_parser(CALIB_SOURCE_CHOICES, REASONING_PRESETS, RTL_POSTSCALE_QUANTS, RTL_POSTSCALE_SCALE_MODES, TASK_SUITES)
    args = parser.parse_args()
    if args.eval_resume_dir:
        eval_resume_dir = Path(args.eval_resume_dir)
    elif args.save_json:
        eval_resume_dir = Path(args.save_json).with_suffix(".resume")
    else:
        resume_hash = hashlib.sha256(
            json.dumps(vars(args), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        eval_resume_dir = Path("outputs/eval_resume") / resume_hash

    with resource_monitor(args.monitor_jsonl, label="evaluator",
                          interval_s=args.monitor_interval) as mon:
        mon.sample("args", argv=vars(args))

        payload = {}
        if args.checkpoint and (args.show_metadata or args.list_weights or args.list_tensors or args.query):
            with mon.stage("inspect_checkpoint"):
                payload.update(
                    inspect_checkpoint(
                        args.checkpoint,
                        show_metadata=args.show_metadata,
                        list_weights=args.list_weights,
                        list_tensors=args.list_tensors,
                        queries=args.query,
                    )
                )

        should_eval = args.model is not None
        if should_eval:
            _, eval_texts = load_calib_and_eval_texts(args.quick_test)
            c4_texts = None
            if args.c4:
                from .utils import load_c4_eval_texts
                c4_texts = load_c4_eval_texts(
                    n_samples=args.c4_samples,
                    quick_test=args.quick_test,
                    cache_dir=args.eval_text_cache_dir,
                )
            with mon.stage("evaluate_checkpoint"):
                payload["evaluation"] = evaluate_checkpoint(
                    args.model,
                    checkpoint_path=args.checkpoint,
                    device_map=args.device_map,
                    eval_texts=eval_texts,
                    acc_batch=args.acc_batch,
                    skip_acc=args.skip_acc,
                    acc_limit=args.acc_limit,
                    acc_max_batch_size=args.acc_max_batch_size,
                    acc_suite=args.acc_suite,
                    acc_tasks=args.acc_tasks,
                    acc_num_fewshot=args.acc_num_fewshot,
                    reasoning_preset=args.reasoning_preset,
                    reasoning_batch=args.reasoning_batch,
                    reasoning_max_batch_size=args.reasoning_max_batch_size,
                    reasoning_limit=args.reasoning_limit,
                    ppl_iters=args.ppl_iters,
                    skip_ppl=args.skip_ppl,
                    ppl_batch=args.ppl_batch,
                    ppl_max_batch_size=args.ppl_max_batch_size,
                    fp4_sim=not args.no_fp4_sim,
                    native_runtime=args.native_runtime,
                    result_name="original" if not args.checkpoint else checkpoint_name(args.checkpoint),
                    act_quant=args.act_quant,
                    act_bits=args.act_bits,
                    act_block_size=args.act_block_size,
                    act_bfp_scale=args.act_bfp_scale,
                    act_bfp_scale_mult=args.act_bfp_scale_mult,
                    act_bfp_percentile=args.act_bfp_percentile,
                    act_bfp_mse_radius=args.act_bfp_mse_radius,
                    act_skip_lm_head=args.act_skip_lm_head,
                    act_skip_attention=args.act_skip_attention,
                    act_skip_nonlinear=args.act_skip_nonlinear,
                    act_skip_mlp=args.act_skip_mlp,
                    act_smoothquant=args.act_smoothquant,
                    act_smooth_calib_source=args.act_smooth_calib_source,
                    act_smooth_calib_chunks=args.act_smooth_calib_chunks,
                    act_smooth_ctx_size=args.act_smooth_ctx_size,
                    act_smooth_alpha=args.act_smooth_alpha,
                    act_smooth_min_scale=args.act_smooth_min_scale,
                    act_smooth_max_scale=args.act_smooth_max_scale,
                    act_smooth_power2=args.act_smooth_power2,
                    act_smooth_include_lm_head=args.act_smooth_include_lm_head,
                    act_smooth_activation_compensate=args.act_smooth_activation_compensate,
                    act_smooth_scale_mode=args.act_smooth_scale_mode,
                    act_smooth_scale_block_size=args.act_smooth_scale_block_size,
                    act_smooth_scale_block_reduce=args.act_smooth_scale_block_reduce,
                    act_smooth_scale_beta=args.act_smooth_scale_beta,
                    act_smooth_outlier_per_block=args.act_smooth_outlier_per_block,
                    act_smooth_outlier_block_size=args.act_smooth_outlier_block_size,
                    act_smooth_outlier_format=args.act_smooth_outlier_format,
                    act_smooth_outlier_dynamic=args.act_smooth_outlier_dynamic,
                    act_smooth_ln_fuse=args.act_smooth_ln_fuse,
                    act_smooth_block_scale_size=args.act_smooth_block_scale_size,
                    act_smooth_block_reduce=args.act_smooth_block_reduce,
                    act_smooth_requant_nvfp4=args.act_smooth_requant_nvfp4,
                    act_smooth_requant_quarter=args.act_smooth_requant_quarter,
                    act_smooth_requant_keep_shift_add=args.act_smooth_requant_keep_shift_add,
                    rtl_full_sim=args.rtl_full_sim,
                    rtl_postscale_quant=args.rtl_postscale_quant,
                    rtl_postscale_bits=args.rtl_postscale_bits,
                    rtl_postscale_block_size=args.rtl_postscale_block_size,
                    rtl_postscale_scale=args.rtl_postscale_scale,
                    rtl_include_lm_head=args.rtl_include_lm_head,
                    rtl_accum_quant=args.rtl_accum_quant,
                    c4_texts=c4_texts,
                    c4_ppl_iters=args.c4_ppl_iters,
                    resume_dir=eval_resume_dir,
                )
        elif not payload:
            parser.error("Provide --model for evaluation and/or --checkpoint with inspection flags.")

        if args.save_json:
            save_dir = os.path.dirname(os.path.abspath(args.save_json))
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            with open(args.save_json, "w") as f:
                json.dump(payload, f, indent=2)
            print(f"\nSaved -> {args.save_json}")

        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
