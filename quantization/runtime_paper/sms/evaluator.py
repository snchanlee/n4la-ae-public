"""Checkpoint-centric evaluation and inspection for SMS packed models."""

import argparse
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
from .rtl_sim import (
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

EVAL_CACHE_VERSION = 6
_PPL_AUTO_BATCH_CACHE = {}


def _dedupe_preserve_order(items):
    out = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def resolve_acc_tasks(acc_suite="base", acc_tasks=None):
    """Resolve lm-eval task names from a named suite or comma-separated list."""
    if acc_tasks:
        if isinstance(acc_tasks, str):
            tasks = [part.strip() for part in acc_tasks.split(",")]
        else:
            tasks = list(acc_tasks)
        tasks = [task for task in tasks if task]
        if not tasks:
            raise ValueError("--acc_tasks was provided but no task names were parsed")
        return _dedupe_preserve_order(tasks)

    if acc_suite not in TASK_SUITES:
        known = ", ".join(sorted(TASK_SUITES))
        raise ValueError(f"Unknown acc suite '{acc_suite}'. Known suites: {known}")
    return list(TASK_SUITES[acc_suite])


def _mean_acc(acc, tasks=None):
    if tasks is None:
        vals = list(acc.values())
    else:
        vals = [acc[task] for task in tasks if task in acc]
    return float(np.mean(vals)) if vals else 0.0


def _acc_summary(acc, selected_tasks):
    """Keep avg_acc as historical base AvgAcc when base tasks are present."""
    avg_base = _mean_acc(acc, TASKS)
    avg_selected = _mean_acc(acc)
    avg_acc = avg_base if avg_base else avg_selected
    return {
        "avg_acc": round(avg_acc, 2),
        "avg_acc_base": round(avg_base, 2) if avg_base else None,
        "avg_acc_selected": round(avg_selected, 2),
        "acc_tasks": list(selected_tasks),
    }


def _device_from_map_value(dev):
    if isinstance(dev, int):
        return torch.device(f"cuda:{dev}")
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str) and dev not in {"cpu", "disk", "meta"}:
        return torch.device(dev)
    return None


def _model_output_device(model):
    """Best-effort logits/lm_head device for sharded inference models."""
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        preferred_suffixes = (
            "lm_head",
            "embed_out",
            "output",
            "score",
        )
        for suffix in preferred_suffixes:
            for name, dev in device_map.items():
                if name == suffix or name.endswith(f".{suffix}"):
                    out = _device_from_map_value(dev)
                    if out is not None:
                        return out

        last = None
        for dev in device_map.values():
            out = _device_from_map_value(dev)
            if out is not None:
                last = out
        if last is not None:
            return last

    for name, module in model.named_modules():
        if name == "lm_head" or name.endswith(".lm_head"):
            for p in module.parameters(recurse=False):
                if p.device.type != "meta":
                    return p.device
    return get_model_input_device(model)


def _model_cuda_devices(model):
    devices = set()
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for dev in device_map.values():
            out = _device_from_map_value(dev)
            if out is not None and out.type == "cuda":
                devices.add(str(out))
    if devices:
        return devices
    for p in model.parameters():
        if p.device.type == "cuda":
            devices.add(str(p.device))
    return devices


def _is_nemotron_h_model(model):
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "")).lower()
    archs = " ".join(str(x).lower() for x in getattr(cfg, "architectures", []) or [])
    cls_name = type(model).__name__.lower()
    return (
        "nemotron" in model_type
        or "nemotron" in archs
        or "nemotron" in cls_name
    ) and (
        hasattr(cfg, "n_routed_experts")
        or hasattr(cfg, "num_experts_per_tok")
        or "nemotronh" in archs
        or "nemotronh" in cls_name
    )


def _patch_nemotron_h_generation_cache_position(model):
    if not _is_nemotron_h_model(model):
        return
    if getattr(model, "_sms_cache_position_patch", False):
        return

    prepare = getattr(model, "prepare_inputs_for_generation", None)
    if prepare is None:
        return

    def _sms_prepare_inputs_for_generation(
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        if cache_position is None and past_key_values is not None:
            source = input_ids if input_ids is not None else inputs_embeds
            if source is not None:
                cache_position = torch.arange(
                    source.shape[1],
                    device=source.device,
                    dtype=torch.long,
                )
        return prepare(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )

    model.prepare_inputs_for_generation = _sms_prepare_inputs_for_generation
    model._sms_cache_position_patch = True


def _default_acc_max_batch_size(is_model_parallel):
    """Heuristic cap for lm-eval's auto batch-size search.

    The cap is not the final batch size: lm-eval starts here and backs off on
    OOM. A low cap therefore silently leaves throughput on the table. B200/H100
    class multi-GPU runs have enough activation headroom to probe above 16.
    """
    raw = os.environ.get("SMS_EVAL_ACC_MAX_BATCH_SIZE")
    if raw:
        return int(raw)
    if not is_model_parallel:
        return 64
    if not torch.cuda.is_available():
        return 16
    min_total_gib = min(
        torch.cuda.get_device_properties(i).total_memory
        for i in range(torch.cuda.device_count())
    ) / (1024 ** 3)
    if min_total_gib >= 140:
        return 64
    if min_total_gib >= 75:
        return 32
    return 16


def _default_ppl_max_batch_size(model):
    """Heuristic upper bound for PPL batch probing.

    This is only a probe cap. The actual selected batch is found by running
    increasingly large forwards and backing off on OOM.
    """
    raw = os.environ.get("SMS_EVAL_PPL_MAX_BATCH_SIZE")
    if raw:
        return max(1, int(raw))
    if not torch.cuda.is_available():
        return 1
    if _is_nemotron_h_model(model):
        # NemotronH hybrid/MoE kernels can leave the CUDA context poisoned when
        # probing very large sliding-window batches. Batch 8 has been validated
        # on the 120B checkpoint and still gives real batched PPL throughput.
        return 8

    devices = _model_cuda_devices(model)
    cuda_idxs = []
    for dev in devices:
        try:
            cuda_idxs.append(torch.device(dev).index)
        except Exception:
            pass
    if not cuda_idxs:
        cuda_idxs = list(range(torch.cuda.device_count()))

    min_total_gib = min(
        torch.cuda.get_device_properties(i).total_memory
        for i in cuda_idxs
    ) / (1024 ** 3)
    if min_total_gib >= 140:
        return 64
    if min_total_gib >= 75:
        return 32
    if min_total_gib >= 40:
        return 16
    return 8


def _cuda_cleanup():
    import gc

    gc.collect()
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def _cuda_sync_all():
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def _is_cuda_oom(exc):
    msg = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in msg
        or "cuda error: out of memory" in msg
    )


# ── Activation quantization simulation ──

def _normalize_bfp_scale_mode(mode):
    mode = str(mode or "float32").strip().lower()
    if mode in {"", "none", "fp32"}:
        mode = "float32"
    known = {
        "float32",
        "e8m0",
        "e12m0",
        "e8m4",
        "e8m4_ceil",
        "e8m4_nearest",
        "e8m4_mse",
        "e6m2",
        "e6m2_ceil",
        "e6m2_nearest",
    }
    if mode in known or _parse_exmy_scale_mode(mode) is not None:
        return mode
    raise ValueError(f"Unknown BFP activation scale mode: {mode!r}")


def _normalize_positive_float(value, default=1.0):
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val) or val <= 0:
        return float(default)
    return val


def _normalize_percentile(value, default=100.0):
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val):
        return float(default)
    return min(100.0, max(0.0, val))


def _bfp_block_abs(blocks, percentile=100.0):
    pct = _normalize_percentile(percentile)
    vals = blocks.abs()
    if pct >= 100.0:
        return vals.amax(1, keepdim=True)
    if pct <= 0.0:
        return vals.amin(1, keepdim=True)
    return torch.quantile(vals, pct / 100.0, dim=1, keepdim=True)


def _bfp_apply_scale_mult(scale, scale_mult=1.0):
    mult = _normalize_positive_float(scale_mult)
    if mult == 1.0:
        return scale
    return scale * mult


def _bfp_quantize(x, bits=8, block_size=16, *, scale_mult=1.0, percentile=100.0):
    """Block Floating Point: shared float32 scale per block + integer mantissa."""
    if x.numel() == 0 or bits >= 16:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    max_int = (1 << (bits - 1)) - 1
    scale = _bfp_block_abs(blocks, percentile=percentile).clamp(min=1e-30) / max_int
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _bfp_exm0_quantize(x, bits=8, block_size=16, *, exp_min=-127, exp_max=127,
                       scale_mult=1.0, percentile=100.0):
    """BFP with one power-of-two scale per block."""
    if x.numel() == 0 or bits >= 16:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    max_int = (1 << (bits - 1)) - 1
    # The simulated tensor is float32, so scale values below the representable
    # normal range collapse to zero even if a wider hardware exponent could
    # encode them. Guard the software simulation against zero-scale blocks.
    sim_exp_min = max(int(exp_min), -126)
    raw_scale = _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0 ** sim_exp_min) / max_int
    exp = torch.ceil(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    scale = torch.pow(torch.tensor(2.0, device=blocks.device, dtype=blocks.dtype), exp)
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _bfp_e8m0_quantize(x, bits=8, block_size=16, *, scale_mult=1.0, percentile=100.0):
    """BFP with one E8M0-style power-of-two scale per block."""
    if (
        x.is_cuda
        and x.numel() > 0
        and bits == 8
        and block_size == 16
        and scale_mult == 1.0
        and percentile == 100.0
    ):
        return _bfp_e8m0_quantize_triton(x, bits=bits, block_size=block_size)
    return _bfp_exm0_quantize(
        x, bits=bits, block_size=block_size, exp_min=-127, exp_max=127,
        scale_mult=scale_mult, percentile=percentile,
    )


def _bfp_e12m0_quantize(x, bits=8, block_size=16, *, scale_mult=1.0, percentile=100.0):
    """BFP with one E12M0-style power-of-two scale per block."""
    return _bfp_exm0_quantize(
        x, bits=bits, block_size=block_size, exp_min=-2047, exp_max=2047,
        scale_mult=scale_mult, percentile=percentile,
    )


def _exmy_grid_scale(raw_scale, *, exp_min, exp_max, mant_bits, rounding="ceil"):
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    norm = (raw_scale / base).clamp(min=1.0, max=torch.nextafter(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
    ))
    mant_levels = float(1 << mant_bits)
    frac = (norm - 1.0) * mant_levels
    if rounding == "ceil":
        mant = torch.ceil(frac)
    elif rounding == "nearest":
        mant = torch.round(frac)
    elif rounding == "floor":
        mant = torch.floor(frac)
    else:
        raise ValueError(f"Unknown scale rounding mode: {rounding}")
    carry = mant >= mant_levels
    exp = torch.where(carry, (exp + 1.0).clamp(exp_min, exp_max), exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant).clamp(0.0, mant_levels - 1.0)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    return base * (1.0 + mant / mant_levels)


def _exmy_exp_range(exp_bits):
    exp_bits = int(exp_bits)
    if exp_bits <= 1:
        return 0, 0
    max_exp = (1 << (exp_bits - 1)) - 1
    return -max_exp, max_exp


def _parse_exmy_scale_mode(mode):
    mode = str(mode or "").strip().lower()
    if not mode.startswith("e") or "m" not in mode:
        return None
    head, _, tail = mode.partition("m")
    exp_raw = head[1:]
    mant_raw = tail
    rounding = "ceil"
    for suffix in ("_nearest", "_mse", "_ceil"):
        if mant_raw.endswith(suffix):
            mant_raw = mant_raw[: -len(suffix)]
            rounding = suffix[1:]
            break
    if not exp_raw.isdigit() or not mant_raw.isdigit():
        return None
    exp_bits = int(exp_raw)
    mant_bits = int(mant_raw)
    if exp_bits <= 0 or mant_bits < 0:
        return None
    return exp_bits, mant_bits, rounding


def _exmy_floor_index(raw_scale, *, exp_bits, mant_bits):
    exp_min, exp_max = _exmy_exp_range(exp_bits)
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max).to(torch.int32)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp.to(raw_scale.dtype))
    if mant_bits <= 0:
        return exp
    norm = (raw_scale / base).clamp(min=1.0, max=torch.nextafter(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
    ))
    levels = int(1 << mant_bits)
    mant = torch.floor((norm - 1.0) * float(levels)).clamp(0.0, float(levels - 1)).to(torch.int32)
    return exp * levels + mant


def _exmy_scale_from_index(index, *, exp_bits, mant_bits, dtype, device):
    exp_min, exp_max = _exmy_exp_range(exp_bits)
    if mant_bits <= 0:
        exp = index.clamp(exp_min, exp_max)
        mant = torch.zeros_like(exp)
        levels = 1
    else:
        levels = int(1 << mant_bits)
        exp = torch.div(index, levels, rounding_mode="floor").clamp(exp_min, exp_max)
        mant = (index - exp * levels).clamp(0, levels - 1)
    base = torch.pow(torch.tensor(2.0, device=device, dtype=dtype), exp.to(dtype))
    return base * (1.0 + mant.to(dtype) / float(levels))


def _exmy_mse_scale(blocks, raw_scale, max_int, *, exp_bits, mant_bits, mse_radius=2):
    radius = max(1, int(mse_radius))
    base_index = _exmy_floor_index(raw_scale, exp_bits=exp_bits, mant_bits=mant_bits)
    offsets = torch.arange(-radius, radius + 2, device=blocks.device, dtype=torch.int32)
    exp_min, exp_max = _exmy_exp_range(exp_bits)
    levels = int(1 << max(int(mant_bits), 0))
    min_index = exp_min * levels
    max_index = exp_max * levels + levels - 1
    cand_index = (base_index + offsets).clamp(min_index, max_index)
    scales = _exmy_scale_from_index(
        cand_index,
        exp_bits=exp_bits,
        mant_bits=mant_bits,
        dtype=blocks.dtype,
        device=blocks.device,
    )
    vals = blocks.unsqueeze(-1)
    scales_for_vals = scales.unsqueeze(1)
    q = (vals / scales_for_vals).round().clamp(-max_int, max_int)
    err = ((q * scales_for_vals - vals) ** 2).mean(dim=1)
    best = err.argmin(dim=1, keepdim=True)
    return scales.gather(1, best)


def _bfp_exmy_quantize(x, bits=8, block_size=16, *, exp_bits=8, mant_bits=4,
                       rounding="ceil", scale_mult=1.0, percentile=100.0,
                       mse_radius=2):
    """BFP with one ExMy-like positive scale per block."""
    if x.numel() == 0 or bits >= 16:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    max_int = (1 << (bits - 1)) - 1
    exp_min, _ = _exmy_exp_range(exp_bits)
    raw_scale = _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0 ** max(exp_min, -126)) / max_int
    if rounding == "mse":
        scale = _exmy_mse_scale(
            blocks, raw_scale, max_int, exp_bits=exp_bits, mant_bits=mant_bits,
            mse_radius=mse_radius,
        )
    else:
        exp_min, exp_max = _exmy_exp_range(exp_bits)
        scale = _exmy_grid_scale(
            raw_scale,
            exp_min=exp_min,
            exp_max=exp_max,
            mant_bits=mant_bits,
            rounding=rounding,
        )
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _e8m4_grid_scale(raw_scale, rounding="ceil"):
    return _exmy_grid_scale(
        raw_scale, exp_min=-127, exp_max=127, mant_bits=4, rounding=rounding
    )


def _e8m4_floor_index(raw_scale):
    exp = torch.floor(torch.log2(raw_scale)).clamp(-127, 127).to(torch.int32)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp.to(raw_scale.dtype))
    norm = (raw_scale / base).clamp(min=1.0, max=torch.nextafter(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
    ))
    mant = torch.floor((norm - 1.0) * 16.0).clamp(0.0, 15.0).to(torch.int32)
    return exp * 16 + mant


def _e8m4_scale_from_index(index, dtype, device):
    exp = torch.div(index, 16, rounding_mode="floor").clamp(-127, 127)
    mant = (index - exp * 16).clamp(0, 15)
    base = torch.pow(torch.tensor(2.0, device=device, dtype=dtype), exp.to(dtype))
    return base * (1.0 + mant.to(dtype) / 16.0)


def _bfp_e8m4_mse_scale(blocks, raw_scale, max_int, mse_radius=2):
    radius = max(1, int(mse_radius))
    base_index = _e8m4_floor_index(raw_scale)
    offsets = torch.arange(-radius, radius + 2, device=blocks.device, dtype=torch.int32)
    min_index = -127 * 16
    max_index = 127 * 16 + 15
    cand_index = (base_index + offsets).clamp(min_index, max_index)
    scales = _e8m4_scale_from_index(cand_index, blocks.dtype, blocks.device)
    vals = blocks.unsqueeze(-1)
    scales_for_vals = scales.unsqueeze(1)
    q = (vals / scales_for_vals).round().clamp(-max_int, max_int)
    err = ((q * scales_for_vals - vals) ** 2).mean(dim=1)
    best = err.argmin(dim=1, keepdim=True)
    return scales.gather(1, best)


def _bfp_e8m4_quantize(x, bits=8, block_size=16, rounding="ceil", *,
                       scale_mult=1.0, percentile=100.0, mse_radius=2):
    """BFP with one E8M4-like positive scale per block.

    The default scale is rounded up to the nearest E8M4 grid point so the block
    amax remains representable by the integer mantissa range. Other rounding
    modes are quality probes and may allow clipping if that lowers local MSE.
    """
    if x.numel() == 0 or bits >= 16:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    max_int = (1 << (bits - 1)) - 1
    raw_scale = _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0 ** -127) / max_int
    if rounding == "mse":
        scale = _bfp_e8m4_mse_scale(blocks, raw_scale, max_int, mse_radius=mse_radius)
    else:
        scale = _e8m4_grid_scale(raw_scale, rounding=rounding)

    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _bfp_e6m2_quantize(x, bits=8, block_size=16, rounding="ceil", *,
                       scale_mult=1.0, percentile=100.0):
    """BFP with one E6M2-like positive scale per block."""
    if x.numel() == 0 or bits >= 16:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    max_int = (1 << (bits - 1)) - 1
    raw_scale = _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0 ** -31) / max_int
    scale = _exmy_grid_scale(raw_scale, exp_min=-31, exp_max=31, mant_bits=2, rounding=rounding)
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _fp8_e4m3_sat_quantize(x):
    """FP8 E4M3fn with hardware-style saturation (clamp to ±448)."""
    if x.numel() == 0:
        return x
    mx = torch.finfo(torch.float8_e4m3fn).max
    return x.clamp(-mx, mx).to(torch.float8_e4m3fn).to(x.dtype)


def _mxint_quantize(x, bits=8, block_size=128):
    """MicroScopiQ-style MX-INT activation fake quant along the last dimension."""
    if x.numel() == 0 or bits >= 16:
        return x
    if bits < 2:
        raise ValueError("MX-INT activation bits must be >= 2")
    orig = x.shape
    last = int(orig[-1])
    if last == 0:
        return x
    rows = x.reshape(-1, last).float()
    bs = max(1, int(block_size))
    pad = (-last) % bs
    if pad:
        rows_p = torch.nn.functional.pad(rows, (0, pad))
    else:
        rows_p = rows
    blocks = rows_p.reshape(rows_p.shape[0], -1, bs)
    # MicroScopiQ's integer element formats use mbits bits and encode values
    # as signed integer / 2^(mbits-2) under a shared power-of-two scale.
    frac = float(1 << (bits - 2))
    max_code = float((1 << (bits - 1)) - 1)
    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    exp = torch.floor(torch.log2(max_abs + (max_abs == 0).to(max_abs.dtype)))
    exp = exp.clamp(min=-127, max=127)
    scale = torch.pow(torch.tensor(2.0, device=blocks.device, dtype=blocks.dtype), exp)
    scale = torch.where(max_abs > 0, scale, torch.ones_like(scale))
    q = torch.sign(blocks / scale) * torch.floor((blocks / scale).abs() * frac + 0.5)
    dq = q.clamp(-max_code, max_code) / frac * scale
    out = dq.reshape(rows_p.shape)
    if pad:
        out = out[:, :last]
    return out.reshape(orig).to(x.dtype)


# FP4 E2M1 codebook: {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
_FP4_BOUNDARIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
_FP4_CODEBOOK   = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _fp4_round_pos(y):
    """Round non-negative y to nearest FP4 E2M1 codepoint via bucketize."""
    b = _FP4_BOUNDARIES.to(y.device, y.dtype)
    c = _FP4_CODEBOOK.to(y.device, y.dtype)
    idx = torch.bucketize(y, b)
    return c[idx]


def _nvfp4_quantize(x, block_size=16):
    """NVFP4 fake-quant: per-`block_size` absmax scale + FP4 E2M1 elements.

    Matches the numerical core of `sms.utils.fp4.fp4_nearest` but uses a
    bucketize codebook (fast enough for the activation hot path)."""
    if x.numel() == 0:
        return x
    orig = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    scale = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    normalized = blocks / scale * 6.0
    sgn = normalized.sign()
    mag = _fp4_round_pos(normalized.abs().clamp(max=6.0))
    dq = (sgn * mag / 6.0 * scale).reshape(-1)
    return dq[:dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _fp4_pertensor_quantize(x):
    """Plain FP4 fake-quant: per-tensor absmax scale + FP4 E2M1 elements.

    Same element format as NVFP4 but one scale per call (no block structure)
    — the "naive 4-bit without block-shared exponent" baseline."""
    if x.numel() == 0:
        return x
    orig = x.shape
    flat = x.reshape(-1).float()
    scale = flat.abs().amax().clamp(min=1e-12)
    normalized = flat / scale * 6.0
    sgn = normalized.sign()
    mag = _fp4_round_pos(normalized.abs().clamp(max=6.0))
    dq = sgn * mag / 6.0 * scale
    return dq.reshape(orig).to(x.dtype)


class _ActivationOutputQuantizer(torch.nn.Module):
    def __init__(self, activation, quant_fn):
        super().__init__()
        self.activation = activation
        self.quant_fn = quant_fn

    def forward(self, values):
        return self.quant_fn(self.activation(values))


class _ActivationQuantHook:
    """Forward pre-hook that quantizes Linear inputs to a target format."""

    def __init__(self, model, quant_fn, *, skip_lm_head=False,
                 skip_nonlinear=False, skip_mlp=False, skip_attention=False):
        self._hooks = []
        self._activation_restores = []
        for name, mod in list(model.named_modules()):
            if isinstance(mod, torch.nn.Linear):
                if skip_lm_head and ("lm_head" in name or "embed_out" in name):
                    continue
                if skip_attention and _is_attention_linear(name):
                    continue
                if skip_mlp and _is_mlp_linear(name):
                    continue
                if skip_nonlinear and _is_nonlinear_activation_consumer(name):
                    continue
                self._hooks.append(
                    mod.register_forward_pre_hook(self._make(quant_fn))
                )
            elif (
                type(mod).__name__ == "NemotronHExperts"
                and torch.is_tensor(getattr(mod, "up_proj", None))
                and torch.is_tensor(getattr(mod, "down_proj", None))
            ):
                self._hooks.append(
                    mod.register_forward_pre_hook(self._make(quant_fn))
                )
                original_activation = mod.act_fn
                mod.act_fn = _ActivationOutputQuantizer(
                    original_activation,
                    quant_fn,
                )
                self._activation_restores.append((mod, original_activation))

    @staticmethod
    def _make(fn):
        def hook(mod, inputs):
            values = inputs[0]
            for parameter in mod.parameters(recurse=False):
                if values.device != parameter.device:
                    values = values.to(parameter.device)
                break
            return (fn(values), *inputs[1:])
        hook._sms_grouped_key = ("activation_quant", id(fn))
        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()
        for module, activation in self._activation_restores:
            module.act_fn = activation

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()


def _view_input_channel_scale(scale, x):
    shape = [1] * x.ndim
    shape[-1] = scale.numel()
    return scale.to(device=x.device, dtype=x.dtype).view(*shape)


class _ActivationCompensatedQuantHook:
    """Forward pre-hook for per-channel companded activation quantization."""

    def __init__(self, model, module_scales, quant_fn, *,
                 module_outlier_masks=None, outlier_fn=None,
                 dynamic_outlier_per_block=0, dynamic_outlier_block_size=16):
        self._hooks = []
        module_outlier_masks = module_outlier_masks or {}
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                scale = module_scales.get(name)
                mask = module_outlier_masks.get(name)
                self._hooks.append(
                    mod.register_forward_pre_hook(
                        self._make(
                            scale,
                            quant_fn,
                            mask=mask,
                            outlier_fn=outlier_fn,
                            dynamic_outlier_per_block=dynamic_outlier_per_block,
                            dynamic_outlier_block_size=dynamic_outlier_block_size,
                        )
                    )
                )

    @staticmethod
    def _make(scale, fn, *, mask=None, outlier_fn=None,
              dynamic_outlier_per_block=0, dynamic_outlier_block_size=16):
        def hook(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            x = inputs[0]
            if scale is None or x.shape[-1] != scale.numel():
                y = fn(x)
            else:
                sc = _view_input_channel_scale(scale, x)
                y = fn(x / sc) * sc
            if mask is not None and x.shape[-1] == mask.numel():
                mask_view = _view_input_channel_scale(mask, x).bool()
                outlier_y = outlier_fn(x) if outlier_fn is not None else x
                y = torch.where(mask_view, outlier_y, y)
            if int(dynamic_outlier_per_block or 0) > 0:
                dyn_mask = _build_dynamic_outlier_mask(
                    x,
                    per_block=dynamic_outlier_per_block,
                    block_size=dynamic_outlier_block_size,
                )
                outlier_y = outlier_fn(x) if outlier_fn is not None else x
                y = torch.where(dyn_mask, outlier_y, y)
            return (y, *inputs[1:])
        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()


def _is_mlp_linear(name):
    return any(
        token in name
        for token in (
            ".mlp.",
            ".feed_forward.",
            ".ffn.",
        )
    )


def _is_attention_linear(name):
    return any(
        token in name
        for token in (
            ".self_attn.",
            ".attention.",
            ".attn.",
        )
    )


def _is_nonlinear_activation_consumer(name):
    return any(
        token in name
        for token in (
            ".down_proj",
            ".w2",
            ".fc2",
            ".fc_out",
            ".c_proj",
        )
    )


def _is_norm_module(mod):
    if getattr(mod, "weight", None) is None:
        return False
    if getattr(mod.weight, "ndim", None) != 1:
        return False
    name = mod.__class__.__name__.lower()
    return isinstance(mod, torch.nn.LayerNorm) or "rmsnorm" in name or "layernorm" in name


def _block_share_scale(scale, block_size, reduce="mean"):
    block_size = int(block_size or 0)
    if block_size <= 1:
        return scale
    flat = scale.flatten()
    n = flat.numel()
    if n == 0:
        return scale
    pad = (-n) % block_size
    if pad:
        flat = torch.cat([flat, flat.new_ones(pad)])
    blocks = flat.view(-1, block_size)
    if reduce == "max":
        shared = blocks.amax(dim=1, keepdim=True)
    elif reduce == "geomean":
        shared = torch.exp(torch.log(blocks.clamp(min=1.0e-12)).mean(dim=1, keepdim=True))
    else:
        shared = blocks.mean(dim=1, keepdim=True)
    return shared.expand_as(blocks).reshape(-1)[:n].view_as(scale)


def _build_outlier_channel_mask(act, per_block=0, block_size=16):
    per_block = int(per_block or 0)
    block_size = int(block_size or 0)
    if per_block <= 0 or block_size <= 0:
        return None
    flat = act.detach().float().flatten().cpu()
    n = flat.numel()
    if n == 0:
        return torch.zeros_like(flat, dtype=torch.bool)
    pad = (-n) % block_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block_size)
    k = min(per_block, block_size)
    idx = torch.topk(blocks, k=k, dim=1, largest=True).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask.reshape(-1)[:n]


def _build_dynamic_outlier_mask(x, per_block=0, block_size=16):
    """Select runtime top-K activation lanes inside each last-dim block."""
    per_block = int(per_block or 0)
    block_size = int(block_size or 0)
    if per_block <= 0 or block_size <= 0:
        return torch.zeros_like(x, dtype=torch.bool)
    n = int(x.shape[-1])
    if n == 0:
        return torch.zeros_like(x, dtype=torch.bool)
    if per_block >= block_size:
        return torch.ones_like(x, dtype=torch.bool)
    rows = x.detach().abs().float().reshape(-1, n)
    pad = (-n) % block_size
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    blocks = rows.view(rows.shape[0], -1, block_size)
    k = min(per_block, block_size)
    idx = torch.topk(blocks, k=k, dim=-1, largest=True).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    mask = mask.reshape(rows.shape[0], -1)
    if pad:
        mask = mask[:, :n]
    return mask.reshape(x.shape)


class _ActivationSmoothHook:
    """Forward pre-hook that applies SmoothQuant's x/s runtime transform."""

    def __init__(self, modules_and_scales):
        self._hooks = []
        for mod, scale in modules_and_scales:
            self._hooks.append(mod.register_forward_pre_hook(self._make(scale)))

    @staticmethod
    def _make(scale):
        def hook(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            x = inputs[0]
            if x.shape[-1] != scale.numel():
                return inputs
            return (x / _view_input_channel_scale(scale, x), *inputs[1:])
        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()


def _smoothquant_collect_absmax(model, tokenizer, calib_texts, *,
                                max_chunks=8, ctx_size=256, seqlen=2048):
    """Collect per-input-channel activation absmax for Linear modules."""
    modules = {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    stats = {}
    for name, mod in modules.items():
        if getattr(mod, "weight", None) is None or mod.weight.ndim != 2:
            continue
        stats[name] = torch.zeros(
            int(mod.weight.shape[1]), dtype=torch.float32, device="cpu",
        )

    hooks = []

    def _make_hook(name):
        def hook(mod, inputs, output):
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0].detach()
            if x.shape[-1] != stats[name].numel():
                return
            x2 = x.float().reshape(-1, x.shape[-1])
            if x2.numel() == 0:
                return
            cur = x2.abs().amax(dim=0).cpu()
            stats[name] = torch.maximum(stats[name], cur)
        return hook

    for name, mod in modules.items():
        if name in stats:
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    dev = get_model_input_device(model)
    mx_len = max(1, int(max_chunks) + 1) * int(seqlen)
    encoded = tokenizer(
        "\n\n".join(calib_texts[:max(1, int(ctx_size))]),
        return_tensors="pt",
        truncation=True,
        max_length=mx_len,
    )
    input_ids = encoded.input_ids.to(dev)
    n_chunks = min(int(max_chunks), input_ids.shape[1] // int(seqlen))
    if n_chunks <= 0 and input_ids.shape[1] > 0:
        n_chunks = 1
    try:
        for idx in tqdm(range(n_chunks), desc="    SmoothCalib", leave=False):
            sl = input_ids[:, idx * seqlen:(idx + 1) * seqlen]
            if sl.numel() == 0:
                continue
            with torch.no_grad():
                model(sl)
    finally:
        for h in hooks:
            h.remove()
        del input_ids, encoded
        flush_gpu_memory()

    return modules, stats


def apply_activation_smoothquant(model, tokenizer, calib_texts, *,
                                 alpha=1.0, min_scale=1.0, max_scale=1.0e4,
                                 eps=1.0e-5, max_chunks=8, ctx_size=256,
                                 power2=False, skip_lm_head=True,
                                 **_unused):
    """Apply SmoothQuant preconditioning and return the runtime x/s hook.

    This is an eval-time preconditioner: it mutates dense Linear weights with
    W <- W*s and registers a pre-hook that applies x <- x/s before activation
    quantization. It does not repack W*s into NVFP4; use this as a fast
    quality probe before promoting the transform into a deployable checkpoint.
    """
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    smooth_pairs = []
    stats = {
        "num_smoothed": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
    }
    all_min = None
    all_max = None
    for name, mod in modules.items():
        if name not in act_absmax:
            continue
        if skip_lm_head and ("lm_head" in name or "embed_out" in name):
            continue
        W = getattr(mod, "weight", None)
        if W is None or W.ndim != 2 or W.shape[1] != act_absmax[name].numel():
            continue
        act = act_absmax[name].float().clamp(min=eps).to(W.device)
        w_absmax = W.detach().abs().float().amax(dim=0).clamp(min=eps)
        scale = act.pow(float(alpha)) / w_absmax.pow(1.0 - float(alpha))
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, device=scale.device, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        mod.weight.data.mul_(scale.to(dtype=W.dtype).view(1, -1))
        scale_cpu = scale.detach().float().cpu()
        smooth_pairs.append((mod, scale_cpu))
        stats["num_smoothed"] += 1
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del act, w_absmax, scale

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = (
        stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    )
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    print(
        "    [SmoothQuant] "
        f"smoothed={stats['num_smoothed']} "
        f"alpha={float(alpha):g} "
        f"scale=[{stats['scale_min']}, {stats['scale_max']}] "
        f"power2={bool(power2)}"
    )
    return _ActivationSmoothHook(smooth_pairs), stats


def _build_smooth_scales(model, tokenizer, calib_texts, *,
                         alpha=1.0, min_scale=1.0, max_scale=1.0e4,
                         eps=1.0e-5, max_chunks=8, ctx_size=256,
                         power2=False, skip_lm_head=True,
                         scale_mode="smoothquant",
                         scale_block_size=16,
                         scale_block_reduce="geomean",
                         scale_beta=1.0,
                         outlier_per_block=0,
                         outlier_block_size=16):
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    module_scales = {}
    module_outlier_masks = {}
    stats = {
        "mode": "activation_compensated",
        "num_smoothed": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
        "outlier_per_block": int(outlier_per_block or 0),
        "outlier_block_size": int(outlier_block_size or 0),
        "outlier_channels": 0,
    }
    all_min = None
    all_max = None
    for name, mod in modules.items():
        if name not in act_absmax:
            continue
        if skip_lm_head and ("lm_head" in name or "embed_out" in name):
            continue
        W = getattr(mod, "weight", None)
        if W is None or W.ndim != 2 or W.shape[1] != act_absmax[name].numel():
            continue
        act = act_absmax[name].float().clamp(min=eps).to(W.device)
        w_absmax = W.detach().abs().float().amax(dim=0).clamp(min=eps)
        if scale_mode == "smoothquant":
            scale = act.pow(float(alpha)) / w_absmax.pow(1.0 - float(alpha))
        elif scale_mode == "act_abs":
            scale = act.pow(float(scale_beta))
        elif scale_mode == "act_block":
            base = _block_share_scale(
                act,
                int(scale_block_size or 0),
                reduce=scale_block_reduce,
            ).clamp(min=eps)
            scale = (act / base).clamp(min=eps).pow(float(scale_beta))
        else:
            raise ValueError(f"Unknown activation compensation scale mode: {scale_mode}")
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, device=scale.device, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        scale_cpu = scale.detach().float().cpu()
        module_scales[name] = scale_cpu
        mask = _build_outlier_channel_mask(
            act,
            per_block=outlier_per_block,
            block_size=outlier_block_size,
        )
        if mask is not None:
            module_outlier_masks[name] = mask
            stats["outlier_channels"] += int(mask.sum().item())
        stats["num_smoothed"] += 1
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del act, w_absmax, scale

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = (
        stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    )
    stats["scale_mode"] = scale_mode
    stats["scale_block_size"] = int(scale_block_size or 0)
    stats["scale_block_reduce"] = scale_block_reduce
    stats["scale_beta"] = float(scale_beta)
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    return module_scales, module_outlier_masks, stats


def _foldable_norm_linear_groups(model, skip_lm_head=True):
    modules = dict(model.named_modules())
    linears = {
        name: mod
        for name, mod in modules.items()
        if isinstance(mod, torch.nn.Linear)
    }
    norms = {name: mod for name, mod in modules.items() if _is_norm_module(mod)}
    groups = {}

    def add(norm_name, linear_name):
        if norm_name not in norms or linear_name not in linears:
            return
        if skip_lm_head and ("lm_head" in linear_name or "embed_out" in linear_name):
            return
        groups.setdefault(norm_name, []).append(linear_name)

    def first_norm(prefix, candidates):
        for suffix in candidates:
            name = prefix + suffix
            if name in norms:
                return name
        return None

    attn_norms = (
        ".input_layernorm",
        ".pre_attention_layernorm",
        ".self_attn_layer_norm",
        ".attention_norm",
        ".ln1",
        ".norm1",
    )
    mlp_norms = (
        ".post_attention_layernorm",
        ".pre_mlp_layernorm",
        ".mlp_layernorm",
        ".ffn_norm",
        ".ln2",
        ".norm2",
    )
    attn_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.qkv_proj",
        ".self_attn.qkv",
        ".self_attn.Wqkv",
        ".self_attn.in_proj",
        ".attention.q_proj",
        ".attention.k_proj",
        ".attention.v_proj",
        ".attention.qkv_proj",
        ".attention.in_proj",
    )
    mlp_suffixes = (
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".mlp.gate_up_proj",
        ".mlp.fc1",
        ".mlp.w1",
        ".mlp.w3",
        ".feed_forward.w1",
        ".feed_forward.w3",
    )

    for lname in linears:
        if ".mixer." in lname:
            layer_prefix, mixer_suffix = lname.split(".mixer.", 1)
            if mixer_suffix in {
                "in_proj",
                "q_proj",
                "k_proj",
                "v_proj",
                "up_proj",
            }:
                add(f"{layer_prefix}.norm", lname)
            elif mixer_suffix == "out_proj":
                add(f"{layer_prefix}.mixer.norm", lname)

        for suffix in attn_suffixes:
            if lname.endswith(suffix):
                norm_name = first_norm(lname[: -len(suffix)], attn_norms)
                if norm_name:
                    add(norm_name, lname)
                break
        for suffix in mlp_suffixes:
            if lname.endswith(suffix):
                norm_name = first_norm(lname[: -len(suffix)], mlp_norms)
                if norm_name:
                    add(norm_name, lname)
                break
        if ".mlp.experts." in lname and (
            lname.endswith(".gate_proj")
            or lname.endswith(".up_proj")
            or lname.endswith(".gate_up_proj")
        ):
            prefix = lname.split(".mlp.experts.", 1)[0]
            norm_name = first_norm(prefix, mlp_norms)
            if norm_name:
                add(norm_name, lname)

    return {
        norm_name: _dedupe_preserve_order(linear_names)
        for norm_name, linear_names in groups.items()
        if linear_names
    }


def apply_layernorm_fused_smoothquant(model, tokenizer, calib_texts, *,
                                      alpha=1.0, min_scale=1.0, max_scale=1.0e4,
                                      eps=1.0e-5, max_chunks=8, ctx_size=256,
                                      power2=False, skip_lm_head=True,
                                      block_scale_size=16,
                                      block_reduce="mean",
                                      requant_nvfp4=False,
                                      requant_quarter=8,
                                      requant_keep_shift_add=1):
    """Fold SmoothQuant into norm weights and linear weights.

    This approximates a deployable path: x/s is absorbed into the preceding
    LayerNorm/RMSNorm affine weight, while W*s is applied to downstream
    norm-fed projections. A single scale is shared by all projections fed by
    the same norm, so q/k/v or gate/up groups remain functionally consistent.
    """
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    all_modules = dict(model.named_modules())
    groups = _foldable_norm_linear_groups(model, skip_lm_head=skip_lm_head)
    stats = {
        "mode": "layernorm_fused",
        "num_groups": 0,
        "num_smoothed": 0,
        "num_candidate_groups": len(groups),
        "block_scale_size": int(block_scale_size or 0),
        "block_reduce": block_reduce,
        "requant_nvfp4": bool(requant_nvfp4),
        "requant_quarter": int(requant_quarter),
        "requant_keep_shift_add": int(requant_keep_shift_add),
        "requant_linears": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
        "skipped_groups": 0,
    }
    all_min = None
    all_max = None
    for norm_name, linear_names in groups.items():
        norm = all_modules.get(norm_name)
        if norm is None or getattr(norm, "weight", None) is None:
            stats["skipped_groups"] += 1
            continue
        width = int(norm.weight.numel())
        act_group = None
        w_group = None
        valid = []
        for lname in linear_names:
            mod = modules.get(lname)
            if mod is None or lname not in act_absmax:
                continue
            W = getattr(mod, "weight", None)
            if W is None or W.ndim != 2 or int(W.shape[1]) != width:
                continue
            act = act_absmax[lname].float()
            if act.numel() != width:
                continue
            w_abs = W.detach().abs().float().amax(dim=0).cpu()
            act_group = act if act_group is None else torch.maximum(act_group, act)
            w_group = w_abs if w_group is None else torch.maximum(w_group, w_abs)
            valid.append((lname, mod))
        if not valid or act_group is None or w_group is None:
            stats["skipped_groups"] += 1
            continue

        scale = act_group.clamp(min=eps).pow(float(alpha)) / w_group.clamp(min=eps).pow(
            1.0 - float(alpha)
        )
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        scale = _block_share_scale(scale, block_scale_size, reduce=block_reduce)
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        scale = scale.float()

        norm_dev = norm.weight.device
        inv = (1.0 / scale).to(device=norm_dev, dtype=norm.weight.dtype)
        norm.weight.data.mul_(inv)
        bias = getattr(norm, "bias", None)
        if bias is not None:
            bias.data.mul_(inv.to(dtype=bias.dtype))

        for _lname, mod in valid:
            W = mod.weight
            mod.weight.data.mul_(scale.to(device=W.device, dtype=W.dtype).view(1, -1))
            if requant_nvfp4:
                packed, scale_fp8, scale2 = pack_fp4_weight(
                    mod.weight.data,
                    bs=BLOCK_SIZE,
                    enforce_1q=True,
                    quarter=int(requant_quarter),
                    keep_shift_add=int(requant_keep_shift_add),
                )
                w_roundtrip = dequantize_packed_fp4_weight(
                    packed,
                    scale_fp8,
                    scale2,
                    dtype=mod.weight.dtype,
                    bs=BLOCK_SIZE,
                )
                mod.weight.data.copy_(w_roundtrip)
                stats["requant_linears"] += 1
                del packed, scale_fp8, scale2, w_roundtrip

        scale_cpu = scale.detach().cpu()
        stats["num_groups"] += 1
        stats["num_smoothed"] += len(valid)
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del scale, scale_cpu, act_group, w_group
        flush_gpu_memory()

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = (
        stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    )
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    print(
        "    [SmoothQuant:LNFuse] "
        f"groups={stats['num_groups']}/{stats['num_candidate_groups']} "
        f"linears={stats['num_smoothed']} "
        f"alpha={float(alpha):g} "
        f"scale=[{stats['scale_min']}, {stats['scale_max']}] "
        f"block={stats['block_scale_size']} reduce={block_reduce} "
        f"requant_nvfp4={bool(requant_nvfp4)} "
        f"power2={bool(power2)}"
    )
    return None, stats


def build_act_quant_hook(model, act_quant="bf16", act_bits=8, act_block_size=16,
                         *, act_bfp_scale="float32",
                         act_bfp_scale_mult=1.0,
                         act_bfp_percentile=100.0,
                         act_bfp_mse_radius=2,
                         act_skip_lm_head=False,
                         act_skip_attention=False,
                         act_skip_nonlinear=False,
                         act_skip_mlp=False):
    """Build an activation quantization hook (or None for bf16 = no-op).

    Args:
        act_quant: "bf16" (none), "bfp" (block FP), "fp8_e4m3" (FP8 E4M3 saturated),
                   "nvfp4" (FP4 E2M1 + per-block amax scale),
                   "fp4" (FP4 E2M1 + per-tensor amax scale)
        act_bits: mantissa bits for BFP (default 8)
        act_block_size: block size for BFP / NVFP4 (default 16)
    """
    fn = _act_quant_fn(
        act_quant,
        act_bits,
        act_block_size,
        act_bfp_scale=act_bfp_scale,
        act_bfp_scale_mult=act_bfp_scale_mult,
        act_bfp_percentile=act_bfp_percentile,
        act_bfp_mse_radius=act_bfp_mse_radius,
    )
    if fn is None:
        return None
    return _ActivationQuantHook(
        model,
        fn,
        skip_lm_head=act_skip_lm_head,
        skip_attention=act_skip_attention,
        skip_nonlinear=act_skip_nonlinear,
        skip_mlp=act_skip_mlp,
    )


def _act_quant_fn(act_quant="bf16", act_bits=8, act_block_size=16, *,
                  act_bfp_scale="float32",
                  act_bfp_scale_mult=1.0,
                  act_bfp_percentile=100.0,
                  act_bfp_mse_radius=2):
    if act_quant == "bf16" or act_quant is None:
        return None
    if act_quant == "bfp":
        scale_mode = _normalize_bfp_scale_mode(act_bfp_scale)
        scale_mult = _normalize_positive_float(act_bfp_scale_mult)
        percentile = _normalize_percentile(act_bfp_percentile)
        mse_radius = max(1, int(act_bfp_mse_radius))
        if scale_mode == "e8m0":
            quant = lambda x, bits=8, block_size=16: _bfp_e8m0_quantize(
                x,
                bits=bits,
                block_size=block_size,
                scale_mult=scale_mult,
                percentile=percentile,
            )
        elif scale_mode == "e12m0":
            quant = lambda x, bits=8, block_size=16: _bfp_e12m0_quantize(
                x,
                bits=bits,
                block_size=block_size,
                scale_mult=scale_mult,
                percentile=percentile,
            )
        elif scale_mode in {"e8m4", "e8m4_ceil"}:
            quant = lambda x, bits=8, block_size=16: _bfp_e8m4_quantize(
                x, bits=bits, block_size=block_size, rounding="ceil",
                scale_mult=scale_mult, percentile=percentile,
            )
        elif scale_mode == "e8m4_nearest":
            quant = lambda x, bits=8, block_size=16: _bfp_e8m4_quantize(
                x, bits=bits, block_size=block_size, rounding="nearest",
                scale_mult=scale_mult, percentile=percentile,
            )
        elif scale_mode == "e8m4_mse":
            quant = lambda x, bits=8, block_size=16: _bfp_e8m4_quantize(
                x, bits=bits, block_size=block_size, rounding="mse",
                scale_mult=scale_mult, percentile=percentile,
                mse_radius=mse_radius,
            )
        elif scale_mode in {"e6m2", "e6m2_ceil"}:
            quant = lambda x, bits=8, block_size=16: _bfp_e6m2_quantize(
                x, bits=bits, block_size=block_size, rounding="ceil",
                scale_mult=scale_mult, percentile=percentile,
            )
        elif scale_mode == "e6m2_nearest":
            quant = lambda x, bits=8, block_size=16: _bfp_e6m2_quantize(
                x, bits=bits, block_size=block_size, rounding="nearest",
                scale_mult=scale_mult, percentile=percentile,
            )
        else:
            parsed = _parse_exmy_scale_mode(scale_mode)
            if parsed is None:
                quant = lambda x, bits=8, block_size=16: _bfp_quantize(
                    x,
                    bits=bits,
                    block_size=block_size,
                    scale_mult=scale_mult,
                    percentile=percentile,
                )
            else:
                exp_bits, mant_bits, rounding = parsed
                quant = lambda x, bits=8, block_size=16, eb=exp_bits, mb=mant_bits, r=rounding: _bfp_exmy_quantize(
                    x,
                    bits=bits,
                    block_size=block_size,
                    exp_bits=eb,
                    mant_bits=mb,
                    rounding=r,
                    scale_mult=scale_mult,
                    percentile=percentile,
                    mse_radius=mse_radius,
                )
        return lambda x, b=act_bits, bs=act_block_size, q=quant: q(x, bits=b, block_size=bs)
    if act_quant == "fp8_e4m3":
        return _fp8_e4m3_sat_quantize
    if act_quant == "mxint":
        return lambda x, b=act_bits, bs=act_block_size: _mxint_quantize(
            x, bits=b, block_size=bs
        )
    if act_quant == "nvfp4":
        return lambda x, bs=act_block_size: _nvfp4_quantize(x, block_size=bs)
    if act_quant == "fp4":
        return _fp4_pertensor_quantize
    raise ValueError(
        f"Unknown act_quant: {act_quant!r}. "
        "Use bf16, bfp, fp8_e4m3, mxint, nvfp4, or fp4."
    )


def build_activation_compensated_quant_hook(model, tokenizer, calib_texts, *,
                                            act_quant="bfp", act_bits=4,
                                            act_block_size=16,
                                            act_bfp_scale="float32",
                                            act_bfp_scale_mult=1.0,
                                            act_bfp_percentile=100.0,
                                            act_bfp_mse_radius=2,
                                            alpha=1.0, min_scale=1.0,
                                            max_scale=1.0e4, max_chunks=8,
                                            ctx_size=256, power2=True,
                                            skip_lm_head=True,
                                            scale_mode="smoothquant",
                                            scale_block_size=16,
                                            scale_block_reduce="geomean",
                                            scale_beta=1.0,
                                            outlier_per_block=0,
                                            outlier_block_size=16,
                                            outlier_format="bf16",
                                            outlier_dynamic=False):
    quant_fn = _act_quant_fn(
        act_quant,
        act_bits,
        act_block_size,
        act_bfp_scale=act_bfp_scale,
        act_bfp_scale_mult=act_bfp_scale_mult,
        act_bfp_percentile=act_bfp_percentile,
        act_bfp_mse_radius=act_bfp_mse_radius,
    )
    if quant_fn is None:
        raise ValueError("--act_smooth_activation_compensate requires --act_quant")
    module_scales, module_outlier_masks, stats = _build_smooth_scales(
        model,
        tokenizer,
        calib_texts,
        alpha=alpha,
        min_scale=min_scale,
        max_scale=max_scale,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
        power2=power2,
        skip_lm_head=skip_lm_head,
        scale_mode=scale_mode,
        scale_block_size=scale_block_size,
        scale_block_reduce=scale_block_reduce,
        scale_beta=scale_beta,
        outlier_per_block=0 if bool(outlier_dynamic) else outlier_per_block,
        outlier_block_size=outlier_block_size,
    )
    if outlier_format == "fp8_e4m3":
        outlier_fn = _fp8_e4m3_sat_quantize
    elif outlier_format == "bf16":
        outlier_fn = None
    else:
        raise ValueError(f"Unknown activation outlier format: {outlier_format}")
    stats["outlier_format"] = (
        outlier_format if int(outlier_per_block or 0) > 0 else None
    )
    stats["outlier_per_block"] = int(outlier_per_block or 0)
    stats["outlier_block_size"] = int(outlier_block_size or 0)
    stats["outlier_dynamic"] = bool(outlier_dynamic)
    stats["act_quant"] = act_quant
    stats["act_bits"] = int(act_bits)
    stats["act_block_size"] = int(act_block_size)
    stats["act_bfp_scale"] = (
        _normalize_bfp_scale_mode(act_bfp_scale) if act_quant == "bfp" else None
    )
    stats["act_bfp_scale_mult"] = (
        _normalize_positive_float(act_bfp_scale_mult) if act_quant == "bfp" else None
    )
    stats["act_bfp_percentile"] = (
        _normalize_percentile(act_bfp_percentile) if act_quant == "bfp" else None
    )
    stats["act_bfp_mse_radius"] = (
        max(1, int(act_bfp_mse_radius)) if act_quant == "bfp" else None
    )
    print(
        "    [SmoothQuant:ActComp] "
        f"smoothed={stats['num_smoothed']} "
        f"alpha={float(alpha):g} "
        f"mode={scale_mode} "
        f"scale=[{stats['scale_min']}, {stats['scale_max']}] "
        f"outlier={stats['outlier_per_block']}/"
        f"{stats['outlier_block_size']}:{stats['outlier_format']} "
        f"dynamic={bool(outlier_dynamic)} "
        f"power2={bool(power2)} "
        f"act={act_quant}{act_bits if act_quant == 'bfp' else ''}"
    )
    return _ActivationCompensatedQuantHook(
        model,
        module_scales,
        quant_fn,
        module_outlier_masks=module_outlier_masks,
        outlier_fn=outlier_fn,
        dynamic_outlier_per_block=(
            outlier_per_block if bool(outlier_dynamic) else 0
        ),
        dynamic_outlier_block_size=outlier_block_size,
    ), stats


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


def _metadata_lookup(meta, dotted_key):
    value = meta
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(dotted_key)
        value = value[part]
    return value


def query_checkpoint_metadata(checkpoint_path, query):
    """Query checkpoint metadata by key or key=value."""
    meta = read_checkpoint_metadata(checkpoint_path) or {}
    if "=" in query:
        key, expected = query.split("=", 1)
        actual = _metadata_lookup(meta, key)
        return {
            "query": query,
            "key": key,
            "expected": expected,
            "actual": actual,
            "match": str(actual) == expected,
        }
    key = query
    return {
        "query": query,
        "key": key,
        "value": _metadata_lookup(meta, key),
    }


def inspect_checkpoint(checkpoint_path, show_metadata=False, list_weights=False,
                       list_tensors=False, queries=None):
    """Return inspection data for a saved checkpoint."""
    checkpoint_dir = resolve_checkpoint_dir(checkpoint_path)
    payload = {"checkpoint": checkpoint_dir}

    if show_metadata:
        payload["metadata"] = read_checkpoint_metadata(checkpoint_dir) or {}
    if list_weights:
        payload["weights"] = list_checkpoint_weight_keys(checkpoint_dir)
    if list_tensors:
        payload["tensors"] = list_checkpoint_tensor_keys(checkpoint_dir, include_auxiliary=True)
    if queries:
        payload["queries"] = [query_checkpoint_metadata(checkpoint_dir, query) for query in queries]
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate or inspect a saved SMS checkpoint",
        epilog=(
            "Examples:\n"
            "  python -m sms.evaluator --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f --show_metadata\n"
            "  python -m sms.evaluator --model nvidia/Llama-3.1-8B-Instruct-NVFP4 --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f --skip_acc\n"
            "  python -m sms.evaluator --checkpoint output/final_sms_20260510/8b_1of8/Llama-3.1-8B-Instruct-NVFP4/checkpoint/max2_pruned_nvidia_nvfp4_s1of8f/weights-00000.safetensors --list_weights\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, help="HF model name/path for evaluation")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint dir, shard, or metadata.json")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--skip_acc", action="store_true")
    parser.add_argument("--acc_batch", default="auto")
    parser.add_argument("--acc_limit", type=float, default=None)
    parser.add_argument("--acc_suite", default="base",
                        choices=sorted(TASK_SUITES),
                        help="lm-eval downstream accuracy suite. Default "
                             "'base' preserves the historical SMS AvgAcc. "
                             "Use 'qa' or 'base_qa' for common QA tasks; "
                             "'popular' additionally includes MMLU and "
                             "TruthfulQA MC2.")
    parser.add_argument("--acc_tasks", type=str, default=None,
                        help="Comma-separated lm-eval task names. Overrides "
                             "--acc_suite when provided.")
    parser.add_argument("--acc_num_fewshot", type=int, default=0,
                        help="lm-eval num_fewshot. Use -1 to keep each "
                             "task's default few-shot setting.")
    parser.add_argument("--acc_max_batch_size", type=int, default=None,
                        help="Upper bound for lm-eval auto batch-size probing. "
                             "Defaults to a GPU-memory heuristic; "
                             "SMS_EVAL_ACC_MAX_BATCH_SIZE is used when this is omitted.")
    parser.add_argument(
        "--reasoning_preset",
        choices=sorted(REASONING_PRESETS),
        default=None,
    )
    parser.add_argument("--reasoning_batch", default="auto")
    parser.add_argument("--reasoning_max_batch_size", type=int, default=32)
    parser.add_argument("--reasoning_limit", type=float, default=None)
    parser.add_argument("--ppl_iters", type=int, default=None)
    parser.add_argument("--skip_ppl", action="store_true",
                        help="Skip Wiki/C4 PPL and run accuracy only.")
    parser.add_argument("--ppl_batch", default="auto",
                        help="Sliding-window PPL batch size. Use an integer, "
                             "or 'auto' to probe the largest safe batch "
                             "(default: auto).")
    parser.add_argument("--ppl_max_batch_size", type=int, default=None,
                        help="Upper bound for --ppl_batch auto probing. "
                             "SMS_EVAL_PPL_MAX_BATCH_SIZE is used when omitted.")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--no_fp4_sim", action="store_true",
                        help="Disable FP4 simulation for original/dense evals. Packed checkpoints are always evaluated as saved.")
    parser.add_argument("--native_runtime", action="store_true")
    parser.add_argument("--list_weights", action="store_true")
    parser.add_argument("--list_tensors", action="store_true")
    parser.add_argument("--show_metadata", action="store_true")
    parser.add_argument("--query", action="append", default=[],
                        help="Metadata lookup or equality check: key or key=value")
    parser.add_argument("--save_json", type=str, default=None,
                        help="Optional JSON output path")
    parser.add_argument(
        "--eval_resume_dir",
        type=str,
        default=None,
        help="Persistent batch journal directory. Defaults beside --save_json "
             "or to outputs/eval_resume/<configuration hash>.",
    )
    parser.add_argument("--act_quant", type=str, default="bf16",
                        choices=["bf16", "bfp", "fp8_e4m3", "mxint"],
                        help="Activation quantization: bf16 (none), bfp (block FP), fp8_e4m3 (FP8 E4M3 saturated), mxint (MicroScopiQ-style MX-INT)")
    parser.add_argument("--act_bits", type=int, default=8,
                        help="BFP mantissa bits (default: 8)")
    parser.add_argument("--act_block_size", type=int, default=16,
                        help="BFP block size (default: 16)")
    parser.add_argument("--act_bfp_scale", default="float32",
                        help="BFP activation shared-scale mode. Use e8m0 "
                             "for the main SMS BFP8 setting; float32 keeps "
                             "the legacy unconstrained software scale.")
    parser.add_argument("--act_bfp_scale_mult", type=float, default=1.0,
                        help="Positive multiplier applied to BFP activation "
                             "block scales.")
    parser.add_argument("--act_bfp_percentile", type=float, default=100.0,
                        help="Percentile used for BFP activation block scale "
                             "selection. 100 uses absmax.")
    parser.add_argument("--act_bfp_mse_radius", type=int, default=2,
                        help="Candidate radius for *_mse BFP scale modes.")
    parser.add_argument("--act_skip_lm_head", action="store_true",
                        help="Skip activation quantization on lm_head/embed_out.")
    parser.add_argument("--act_skip_attention", action="store_true",
                        help="Skip activation quantization on attention Linear modules.")
    parser.add_argument("--act_skip_nonlinear", action="store_true",
                        help="Skip activation quantization on known nonlinear consumers.")
    parser.add_argument("--act_skip_mlp", action="store_true",
                        help="Skip activation quantization on MLP/FFN Linear modules.")
    parser.add_argument("--rtl_full_sim", action="store_true",
                        help="Enable RTL-style post-scaling accuracy "
                             "simulation by quantizing Linear-like module "
                             "outputs after GEMM. This models post-scale "
                             "rounding/saturation, not raw RTL accumulators.")
    parser.add_argument("--rtl_postscale_quant", default="bf16",
                        choices=RTL_POSTSCALE_QUANTS,
                        help="Post-scaling unit output format used by "
                             "--rtl_full_sim.")
    parser.add_argument("--rtl_postscale_bits", type=int, default=8,
                        help="Signed BFP output bits for "
                             "--rtl_postscale_quant bfp.")
    parser.add_argument("--rtl_postscale_block_size", type=int, default=16,
                        help="Last-dimension block size for "
                             "--rtl_postscale_quant bfp.")
    parser.add_argument("--rtl_postscale_scale", default="e8m0",
                        choices=RTL_POSTSCALE_SCALE_MODES,
                        help="BFP scale grid for --rtl_postscale_quant bfp.")
    parser.add_argument("--rtl_include_lm_head", action="store_true",
                        help="Also apply RTL postscale simulation to lm_head. "
                             "Default skips lm_head.")
    parser.add_argument("--rtl_accum_quant", default="none",
                        choices=["none"],
                        help="Accumulator quantization model. Only 'none' is "
                             "currently supported because the hook sees "
                             "post-matmul module outputs.")
    parser.add_argument("--act_smoothquant", action="store_true",
                        help="Apply eval-time SmoothQuant preconditioning "
                             "before activation quantization: W*=s offline "
                             "in the loaded dense model and runtime x/=s "
                             "via pre-hook. This is a fast quality probe; it "
                             "does not repack W*s into a deployable NVFP4 "
                             "checkpoint.")
    parser.add_argument("--act_smooth_calib_source", default="pg19_fineweb",
                        choices=CALIB_SOURCE_CHOICES,
                        help="Calibration corpus for --act_smoothquant.")
    parser.add_argument("--act_smooth_calib_chunks", type=int, default=8,
                        help="Number of 2048-token chunks for "
                             "--act_smoothquant calibration.")
    parser.add_argument("--act_smooth_ctx_size", type=int, default=256,
                        help="Number of calibration texts concatenated for "
                             "--act_smoothquant.")
    parser.add_argument("--act_smooth_alpha", type=float, default=1.0,
                        help="SmoothQuant alpha for --act_smoothquant.")
    parser.add_argument("--act_smooth_min_scale", type=float, default=1.0,
                        help="Minimum SmoothQuant scale.")
    parser.add_argument("--act_smooth_max_scale", type=float, default=1.0e4,
                        help="Maximum SmoothQuant scale.")
    parser.add_argument("--act_smooth_power2", action="store_true",
                        help="Round SmoothQuant scales to nearest power of "
                             "two, approximating cheaper exponent-bias "
                             "hardware.")
    parser.add_argument("--act_smooth_include_lm_head", action="store_true",
                        help="Also apply SmoothQuant to lm_head/embed_out. "
                             "Default skips them to avoid tied embedding "
                             "side effects.")
    parser.add_argument("--act_smooth_activation_compensate", action="store_true",
                        help="Do not mutate weights. Quantize Linear inputs "
                             "as q(x/s)*s using SmoothQuant per-channel "
                             "scales. With --act_smooth_power2, this "
                             "approximates a per-lane exponent-bias hardware "
                             "path while preserving aligned activation blocks.")
    parser.add_argument("--act_smooth_scale_mode", default="smoothquant",
                        choices=["smoothquant", "act_abs", "act_block"],
                        help="Scale rule used by "
                             "--act_smooth_activation_compensate. "
                             "smoothquant uses the original SmoothQuant "
                             "formula; act_abs uses activation absmax only; "
                             "act_block only compensates activation outliers "
                             "relative to their local channel block.")
    parser.add_argument("--act_smooth_scale_block_size", type=int, default=16,
                        help="Channel block size for "
                             "--act_smooth_scale_mode act_block.")
    parser.add_argument("--act_smooth_scale_block_reduce", default="geomean",
                        choices=["mean", "max", "geomean"],
                        help="Reducer for the local activation block baseline "
                             "used by --act_smooth_scale_mode act_block.")
    parser.add_argument("--act_smooth_scale_beta", type=float, default=1.0,
                        help="Exponent applied to activation-only scale modes.")
    parser.add_argument("--act_smooth_outlier_per_block", type=int, default=0,
                        help="For --act_smooth_activation_compensate, preserve "
                             "the top-K calibration activation channels in "
                             "each block outside the main BFP quantizer.")
    parser.add_argument("--act_smooth_outlier_block_size", type=int, default=16,
                        help="Channel block size for "
                             "--act_smooth_outlier_per_block.")
    parser.add_argument("--act_smooth_outlier_format", default="bf16",
                        choices=["bf16", "fp8_e4m3"],
                        help="Representation used for preserved activation "
                             "outlier channels.")
    parser.add_argument("--act_smooth_outlier_dynamic", action="store_true",
                        help="Select activation outlier lanes per runtime "
                             "input block instead of using calibration-fixed "
                             "channel masks.")
    parser.add_argument("--act_smooth_ln_fuse", action="store_true",
                        help="Simulate a deployable SmoothQuant path by "
                             "absorbing x/s into the preceding LayerNorm/"
                             "RMSNorm and applying W*=s to norm-fed linears "
                             "instead of using a runtime activation pre-hook.")
    parser.add_argument("--act_smooth_block_scale_size", type=int, default=0,
                        help="Share SmoothQuant scale across fixed input "
                             "channel blocks before folding. Use 16 to "
                             "approximate fusing W*=s into NVFP4 microblock "
                             "scales. 0 keeps per-channel scales.")
    parser.add_argument("--act_smooth_block_reduce", default="mean",
                        choices=["mean", "max", "geomean"],
                        help="Reducer used when --act_smooth_block_scale_size "
                             "is nonzero.")
    parser.add_argument("--act_smooth_requant_nvfp4", action="store_true",
                        help="After LayerNorm/RMSNorm fused SmoothQuant, "
                             "requantize affected Linear weights through "
                             "packed NVFP4 with the structural SHIFT+ADD "
                             "constraint, then evaluate the dequantized "
                             "roundtrip weights.")
    parser.add_argument("--act_smooth_requant_quarter", type=int, default=8,
                        help="Structured group size for "
                             "--act_smooth_requant_nvfp4. Use 8 for 1:8.")
    parser.add_argument("--act_smooth_requant_keep_shift_add", type=int, default=1,
                        help="Allowed SHIFT+ADD codepoints per structured "
                             "group during --act_smooth_requant_nvfp4.")
    parser.add_argument("--c4", action="store_true",
                        help="Also compute C4-validation PPL")
    parser.add_argument("--c4_samples", type=int, default=2048,
                        help="Number of C4 validation documents to use")
    parser.add_argument("--eval_text_cache_dir", type=str, default=None,
                        help="Optional directory containing reproducible "
                             "WikiText/C4 evaluation text caches")
    parser.add_argument("--c4_ppl_iters", type=int, default=None,
                        help="Optional cap on C4 sliding windows")
    parser.add_argument("--monitor_jsonl", type=str, default=None,
                        help="Write resource samples/events as JSONL.")
    parser.add_argument("--monitor_interval", type=float, default=None,
                        help="Resource monitor sample interval in seconds.")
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
