"""Hessian-guided shift/shift+add pruner for packed NVFP4 checkpoints."""

import argparse
import json
import os, time
import re
from contextlib import nullcontext
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .quantization import build_enforced_tag, build_pruned_tag, find_quantized_variant
from .utils import (
    FP4V, FP4M, FP4C, M0F, BLOCK_SIZE,
    gm, get_linear_names, qn_chunked, qn_nearest_vals,
    linear_weight_keys,
    count_categories, compute_shift_pct, compute_energy_pct,
    count_fp4_categories,
    BlockHessianCollector,
    checkpoint_name, load_raw_checkpoint,
    resolve_checkpoint_dir, save_state_dict,
    dequantize_packed_state_dict, state_dict_has_packed_weights,
    load_model_and_tokenizer, load_calib_and_eval_texts, get_model_input_device, free_model,
    CALIB_SOURCE_CHOICES, flush_gpu_memory, pack_fp4_weight, dequantize_packed_fp4_weight,
)
from .utils.nvfp4_trainable import NVFP4PackedLinear, _materialize_dense, _unpack_nibbles
from .utils.nvfp4 import (
    FP8_SCALE_DTYPE,
    PACKED_STORAGE,
    _quantize_scale_to_fp8,
    packed_weight_scale_key,
    packed_weight_scale2_key,
)
from .utils.monitor import resource_monitor


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _env_str(name, default=""):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip()


def _sms_runtime_config():
    """Runtime knobs that historically came from env vars; record explicitly."""
    return {
        "fp8_final_reround": _env_bool("SMS_FP8_FINAL_REROUND", False),
        "hoss_max_mult": _env_float("SMS_HOSS_MAX_MULT", 1.0),
        "hoss_extra_step": _env_float("SMS_HOSS_EXTRA_STEP", 0.05),
        "nvfp4_hoss_fast": _env_bool("NVFP4_HOSS_FAST", False),
    }


# ── Activation-quantized Hessian helpers ────────────────────────────────────

def _bfp_scale_mode_for_hessian():
    """Deployment BFP scale grid used by pruner-side activation quantization."""
    return (
        _env_str("SMS_PRUNER_ACT_BFP_SCALE")
        or _env_str("SMS_ACT_BFP_SCALE")
        or "e8m0"
    ).lower()


def _bfp_scale_mult_for_hessian():
    try:
        val = float(_env_str("SMS_PRUNER_ACT_BFP_SCALE_MULT")
                    or _env_str("SMS_ACT_BFP_SCALE_MULT")
                    or "1.0")
    except ValueError:
        return 1.0
    return val if val > 0 else 1.0


def _bfp_percentile_for_hessian():
    try:
        val = float(_env_str("SMS_PRUNER_ACT_BFP_PERCENTILE")
                    or _env_str("SMS_ACT_BFP_PERCENTILE")
                    or "100")
    except ValueError:
        return 100.0
    return min(100.0, max(0.0, val))


def _bfp_block_abs_for_hessian(blocks):
    pct = _bfp_percentile_for_hessian()
    vals = blocks.abs()
    if pct >= 100.0:
        return vals.amax(dim=-1, keepdim=True)
    if pct <= 0.0:
        return vals.amin(dim=-1, keepdim=True)
    return torch.quantile(vals, pct / 100.0, dim=-1, keepdim=True)


def _exmy_exp_range_for_hessian(exp_bits):
    exp_bits = int(exp_bits)
    if exp_bits <= 1:
        return 0, 0
    max_exp = (1 << (exp_bits - 1)) - 1
    return -max_exp, max_exp


def _parse_exmy_scale_mode_for_hessian(mode):
    mode = str(mode or "").strip().lower()
    if not mode.startswith("e") or "m" not in mode:
        return None
    head, _, tail = mode.partition("m")
    exp_raw = head[1:]
    rounding = "ceil"
    for suffix in ("_nearest", "_mse", "_ceil"):
        if tail.endswith(suffix):
            tail = tail[:-len(suffix)]
            rounding = suffix[1:]
            break
    if not exp_raw.isdigit() or not tail.isdigit():
        return None
    exp_bits = int(exp_raw)
    mant_bits = int(tail)
    if exp_bits <= 0 or mant_bits < 0:
        return None
    return exp_bits, mant_bits, rounding


def _exmy_floor_index_for_hessian(raw_scale, *, exp_bits, mant_bits):
    exp_min, exp_max = _exmy_exp_range_for_hessian(exp_bits)
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max).to(torch.int32)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
                     exp.to(raw_scale.dtype))
    if mant_bits <= 0:
        return exp
    norm = (raw_scale / base).clamp(
        min=1.0,
        max=torch.nextafter(
            torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
            torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
        ),
    )
    levels = int(1 << mant_bits)
    mant = torch.floor((norm - 1.0) * float(levels)).clamp(
        0.0, float(levels - 1)
    ).to(torch.int32)
    return exp * levels + mant


def _exmy_scale_from_index_for_hessian(index, *, exp_bits, mant_bits, dtype, device):
    exp_min, exp_max = _exmy_exp_range_for_hessian(exp_bits)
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


def _bfp_exmy_scale_for_hessian(blocks, raw_scale, qmax, *, exp_bits, mant_bits,
                                rounding):
    if rounding == "mse":
        radius = max(1, int(os.environ.get("SMS_PRUNER_ACT_BFP_MSE_RADIUS",
                                           os.environ.get("SMS_ACT_BFP_EXMY_MSE_RADIUS", "2"))))
        base_index = _exmy_floor_index_for_hessian(
            raw_scale, exp_bits=exp_bits, mant_bits=mant_bits,
        )
        offsets = torch.arange(-radius, radius + 2, device=blocks.device,
                               dtype=torch.int32)
        exp_min, exp_max = _exmy_exp_range_for_hessian(exp_bits)
        levels = int(1 << max(int(mant_bits), 0))
        min_index = exp_min * levels
        max_index = exp_max * levels + levels - 1
        cand_index = (base_index + offsets).clamp(min_index, max_index)
        scales = _exmy_scale_from_index_for_hessian(
            cand_index,
            exp_bits=exp_bits,
            mant_bits=mant_bits,
            dtype=blocks.dtype,
            device=blocks.device,
        )
        vals = blocks.unsqueeze(-1)
        q = (vals / scales.unsqueeze(1)).round().clamp(min=-qmax, max=qmax)
        err = ((q * scales.unsqueeze(1) - vals) ** 2).mean(dim=1)
        best = err.argmin(dim=1, keepdim=True)
        return scales.gather(1, best)

    exp_min, exp_max = _exmy_exp_range_for_hessian(exp_bits)
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    if mant_bits <= 0:
        return base
    norm = (raw_scale / base).clamp(
        min=1.0,
        max=torch.nextafter(
            torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
            torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
        ),
    )
    levels = float(1 << mant_bits)
    frac = (norm - 1.0) * levels
    if rounding == "nearest":
        mant = torch.round(frac)
    elif rounding == "floor":
        mant = torch.floor(frac)
    else:
        mant = torch.ceil(frac)
    carry = mant >= levels
    exp = torch.where(carry, (exp + 1.0).clamp(exp_min, exp_max), exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant).clamp(0.0, levels - 1.0)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    return base * (1.0 + mant / levels)


def _bfp_quantize_for_hessian(x, bits=4, block_size=16):
    """Fake-quantize activations to BFP for Hessian/refine statistics.

    This is intentionally local to the pruner so Hessian/statistics collection
    can be made deployment-aware without importing evaluator-side CLI state.
    ``bits`` includes sign; for BFP4 that leaves 3 magnitude bits.
    """
    if bits <= 1 or block_size <= 0 or not torch.is_floating_point(x):
        return x
    orig_dtype = x.dtype
    xf = x.float()
    last = xf.shape[-1]
    pad = (block_size - last % block_size) % block_size
    if pad:
        xf = nn.functional.pad(xf, (0, pad))
    xb = xf.reshape(-1, block_size)
    absmax = _bfp_block_abs_for_hessian(xb)
    qmax = float((1 << (int(bits) - 1)) - 1)
    mode = _bfp_scale_mode_for_hessian()
    raw_scale = absmax.clamp(min=1e-30) / max(qmax, 1.0)
    if mode == "float32":
        scale = raw_scale
    elif mode == "e12m0":
        exp = torch.ceil(torch.log2(raw_scale)).clamp(-2047, 2047)
        scale = torch.pow(torch.tensor(2.0, device=xb.device, dtype=xb.dtype), exp)
    else:
        parsed = _parse_exmy_scale_mode_for_hessian(mode)
        if parsed is None or parsed[1] == 0 and parsed[0] == 8 and mode in {"e8m0", ""}:
            exp = torch.ceil(torch.log2(raw_scale)).clamp(-127, 127)
            scale = torch.pow(torch.tensor(2.0, device=xb.device, dtype=xb.dtype), exp)
        else:
            exp_bits, mant_bits, rounding = parsed
            scale = _bfp_exmy_scale_for_hessian(
                xb, raw_scale, qmax,
                exp_bits=exp_bits,
                mant_bits=mant_bits,
                rounding=rounding,
            )
    scale = scale * _bfp_scale_mult_for_hessian()
    scale = torch.where(absmax > 0, scale, torch.ones_like(scale))
    q = torch.round(xb / scale).clamp(min=-qmax, max=qmax) * scale
    q = q.reshape(*xf.shape)
    if pad:
        q = q[..., :last]
    return q.to(orig_dtype)


def _mxint_quantize_for_hessian(x, bits=8, block_size=128):
    """Fake-quantize activations to MicroScopiQ-style MX-INT.

    ``bits`` includes sign. The scale is a power-of-two shared exponent per
    last-dimension block, matching the evaluator-side MX-INT activation path.
    """
    if bits <= 1 or block_size <= 0 or not torch.is_floating_point(x):
        return x
    orig_dtype = x.dtype
    orig_shape = x.shape
    last = int(orig_shape[-1])
    if last == 0:
        return x
    rows = x.reshape(-1, last).float()
    pad = (block_size - last % block_size) % block_size
    if pad:
        rows = nn.functional.pad(rows, (0, pad))
    blocks = rows.reshape(rows.shape[0], -1, block_size)
    frac = float(1 << (int(bits) - 2))
    max_code = float((1 << (int(bits) - 1)) - 1)
    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    exp = torch.floor(torch.log2(max_abs + (max_abs == 0).to(max_abs.dtype)))
    exp = exp.clamp(min=-127, max=127)
    scale = torch.pow(torch.tensor(2.0, device=blocks.device, dtype=blocks.dtype), exp)
    scale = torch.where(max_abs > 0, scale, torch.ones_like(scale))
    q = torch.sign(blocks / scale) * torch.floor((blocks / scale).abs() * frac + 0.5)
    dq = q.clamp(-max_code, max_code) / frac * scale
    out = dq.reshape(rows.shape)
    if pad:
        out = out[:, :last]
    return out.reshape(orig_shape).to(orig_dtype)


def _register_hessian_activation_quant_hooks(model, layer_names, *,
                                             act_quant=None, bits=4,
                                             block_size=16,
                                             store_prequant_samples=False):
    """Install forward pre-hooks so collectors see deployment-quantized inputs."""
    if not act_quant or act_quant == "none":
        return []
    if act_quant not in {"bfp", "mxint"}:
        raise ValueError(f"Unsupported hessian activation quant: {act_quant}")
    ln_set = set(layer_names)
    hooks = []

    def _hook(_mod, inputs):
        if not inputs:
            return inputs
        x = inputs[0]
        if not torch.is_tensor(x):
            return inputs
        if store_prequant_samples:
            _mod._sms_prequant_input = x.detach()
        if act_quant == "mxint":
            qx = _mxint_quantize_for_hessian(x, bits=bits, block_size=block_size)
        else:
            qx = _bfp_quantize_for_hessian(x, bits=bits, block_size=block_size)
        return (qx, *inputs[1:])

    for nm, mod in model.named_modules():
        if nm in ln_set and _is_linear_like_module(mod):
            hooks.append(mod.register_forward_pre_hook(_hook))
    return hooks


def _maybe_quantize_refine_samples(samples, *, act_quant=None, bits=8,
                                   block_size=16):
    """Optionally quantize retained activation samples for output refinements."""
    if samples is None or not act_quant or act_quant == "none":
        return samples
    if act_quant == "bfp":
        return _bfp_quantize_for_hessian(
            samples, bits=bits, block_size=block_size,
        )
    if act_quant == "mxint":
        return _mxint_quantize_for_hessian(
            samples, bits=bits, block_size=block_size,
        )
    if act_quant == "fp8_e4m3":
        mx = torch.finfo(torch.float8_e4m3fn).max
        return samples.float().clamp(-mx, mx).to(torch.float8_e4m3fn).to(samples.dtype)
    raise ValueError(f"Unsupported refine activation quant: {act_quant}")


# ── NVFP4-native helpers (read/write dense weight, transparent to packed/dense modules) ──

def _layer_dense_weight(model, name, dtype=torch.bfloat16):
    """Get dense BF16 weight for `name`. Materializes a transient dense tensor
    for NVFP4PackedLinear (no persistent BF16 copy); direct .data view for
    plain nn.Linear (BF16-source layers from selective NVFP4 quant)."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return _materialize_dense(
            mod.packed_w, mod.scale, mod._codebook_fp32, out_dtype=dtype,
        )
    return mod.weight.data


def _layer_set_dense(model, name, W_new, blk_scale_combined=None,
                     quarter=4, keep_shift_add=1):
    """Write back a (possibly modified) dense weight to layer `name`.
    For NVFP4PackedLinear: re-encode codes from W_new under the SAME PSRO
    scale used at solve time so codes/scale stay self-consistent (and the
    pack-time post 1:Q fix-up runs on the right scale).
    For plain nn.Linear: copy-in the dense tensor directly."""
    ctx = torch.cuda.device(W_new.device) if W_new.device.type == "cuda" else nullcontext()
    with ctx:
        mod = gm(model, name)
        if isinstance(mod, NVFP4PackedLinear):
            if blk_scale_combined is not None:
                scale_fp32 = blk_scale_combined.float().to(W_new.device)
                # pack_fp4_weight expects per-block FP4 scale = scale_combined / 6
                # but actually it stores `scale` directly (assumes already in the
                # form value/code = scale, code in [0..6]). Pruner's blk_sc is
                # `sc_psro/6` (line 1317). Use it as-is.
                new_packed_w, fitted_fp8, fitted_s2 = pack_fp4_weight(
                    W_new, bs=BLOCK_SIZE, block_scale=scale_fp32,
                    enforce_1q=True, quarter=quarter,
                    keep_shift_add=keep_shift_add,
                )
            else:
                new_packed_w, fitted_fp8, fitted_s2 = pack_fp4_weight(
                    W_new, bs=BLOCK_SIZE, enforce_1q=True, quarter=quarter,
                    keep_shift_add=keep_shift_add,
                )
            mod.packed_w.data = new_packed_w.to(mod.packed_w.device).contiguous()
            if blk_scale_combined is not None:
                new_combined = blk_scale_combined.float().to(mod.scale.device)
            else:
                new_combined = (fitted_fp8.float() * fitted_s2.float()).to(mod.scale.device)
            mod.scale.data = new_combined.reshape_as(mod.scale).contiguous()
        else:
            mod.weight.data.copy_(W_new)


def _layer_device(model, name):
    """Device of a layer's primary weight (NVFP4Packed → packed_w; nn.Linear → weight)."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return mod.packed_w.device
    return mod.weight.device


def _binary_choice_table(bs, device):
    """All 2^bs binary choice rows, used by reduced exact block refinement."""
    n = 1 << bs
    vals = torch.arange(n, device=device, dtype=torch.long)
    shifts = torch.arange(bs, device=device, dtype=torch.long)
    return ((vals[:, None] >> shifts[None, :]) & 1).long()


def _choice_table(width, base, device):
    """All base^width choice rows for small per-quarter candidate tables."""
    n = int(base) ** int(width)
    vals = torch.arange(n, device=device, dtype=torch.long)
    divs = (int(base) ** torch.arange(width, device=device, dtype=torch.long))
    return (vals[:, None] // divs[None, :]) % int(base)


def _topk_shift_codes(mg, fm, mf, topk):
    """Top-k nearest SHIFT-compatible FP4 code indices for normalized magnitudes."""
    k = min(max(int(topk), 1), int(fm.numel()))
    if k == 1:
        m0_idx, _ = qn_chunked(mg, fm)
        return mf[m0_idx.long()].unsqueeze(-1)
    dist = (mg.unsqueeze(-1) - fm.view(1, 1, -1)).abs()
    top = dist.topk(k, dim=-1, largest=False).indices
    del dist
    return mf[top.long()]


def _lane_diag_structural_refine(idx, m0_idx, sg, flat_ref, hp, fa, fc, mf,
                                 quarter, max_per_quarter,
                                 chunk_rows=1_000_000):
    """Diagonal-H group search for 1:N SHIFT+ADD assignment.

    The initial collapse pass quickly makes the assignment legal.  This pass
    then re-opens each group and directly evaluates which lane, including an
    originally SHIFT-only lane, should receive the single SHIFT+ADD budget.
    Candidate scores use the diagonal-H PSRO objective with closed-form scale:

        max_r (h*w*r)^2 / (h*r^2)

    Non-SHIFT+ADD lanes use their nearest SHIFT-compatible code.  The chosen
    SHIFT+ADD lane is searched over {1.5, 3, 6}.  This is intentionally a
    compact structural search, not a full 8^16 codepoint enumeration.
    """
    if max_per_quarter != 1:
        return 0

    nf, bs = idx.shape
    dev = idx.device
    mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long().to(dev)
    if mul_codes.numel() == 0:
        return 0

    changed_total = 0
    eps = 1e-8
    neg_inf = torch.tensor(float("-inf"), device=dev)
    for st in range(0, nf, chunk_rows):
        en = min(st + chunk_rows, nf)
        idx_c = idx[st:en]
        m0_c = m0_idx[st:en]
        sg_c = sg[st:en]
        flat_c = flat_ref[st:en]
        hp_c = hp[st:en]

        r = sg_c * fa[idx_c.long()] / 6
        num_blk = (hp_c * flat_c * r).sum(1)
        den_blk = (hp_c * r.pow(2)).sum(1)
        base_score = torch.where((den_blk > 1e-30) & (num_blk > 0),
                                 num_blk.pow(2) / den_blk.clamp(min=1e-30),
                                 neg_inf)

        shift_codes_all = mf[m0_c.long()]
        for qs in range(0, bs, quarter):
            qe = qs + quarter
            cur_codes = idx_c[:, qs:qe]
            cur_valid = (fc[cur_codes.long()] == 2).sum(1) <= max_per_quarter
            cur_r = sg_c[:, qs:qe] * fa[cur_codes.long()] / 6
            cur_num = (hp_c[:, qs:qe] * flat_c[:, qs:qe] * cur_r).sum(1)
            cur_den = (hp_c[:, qs:qe] * cur_r.pow(2)).sum(1)
            rest_num = num_blk - cur_num
            rest_den = den_blk - cur_den

            best_score = torch.where(cur_valid, base_score, neg_inf)
            best_codes = cur_codes.clone()
            shift_codes = shift_codes_all[:, qs:qe]

            def _try_candidate(codes):
                nonlocal best_score, best_codes
                rr = sg_c[:, qs:qe] * fa[codes.long()] / 6
                cand_num = rest_num + (hp_c[:, qs:qe] * flat_c[:, qs:qe] * rr).sum(1)
                cand_den = rest_den + (hp_c[:, qs:qe] * rr.pow(2)).sum(1)
                score = torch.where((cand_den > 1e-30) & (cand_num > 0),
                                    cand_num.pow(2) / cand_den.clamp(min=1e-30),
                                    neg_inf)
                improve = score > best_score * (1.0 + eps)
                if improve.any():
                    best_codes[improve] = codes[improve]
                    best_score[improve] = score[improve]
                del rr, cand_num, cand_den, score, improve

            _try_candidate(shift_codes)
            for lane in range(quarter):
                for c in mul_codes:
                    cand = shift_codes.clone()
                    cand[:, lane] = c
                    _try_candidate(cand)
                    del cand

            changed = (best_codes != cur_codes).any(1)
            if changed.any():
                idx_c[:, qs:qe] = best_codes
                changed_total += int(changed.sum().item())
                new_r = sg_c[:, qs:qe] * fa[best_codes.long()] / 6
                new_num = (hp_c[:, qs:qe] * flat_c[:, qs:qe] * new_r).sum(1)
                new_den = (hp_c[:, qs:qe] * new_r.pow(2)).sum(1)
                num_blk = rest_num + new_num
                den_blk = rest_den + new_den
                base_score = torch.where((den_blk > 1e-30) & (num_blk > 0),
                                         num_blk.pow(2) / den_blk.clamp(min=1e-30),
                                         neg_inf)
                del new_r, new_num, new_den
            del cur_codes, cur_valid, cur_r, cur_num, cur_den, rest_num, rest_den
            del best_score, best_codes, shift_codes, changed
        idx[st:en] = idx_c
        del idx_c, m0_c, sg_c, flat_c, hp_c, r, num_blk, den_blk
        del base_score, shift_codes_all
    return changed_total


def _lane_fullh_structural_refine(idx, m0_idx, sg, mg, flat_ref, H_blocks, ng,
                                  fa, fm, fc, mf, quarter, max_per_quarter,
                                  hess_damp=0.0, shift_topk=1,
                                  chunk_rows=262_144):
    """Full-H group search for 1:N SHIFT+ADD assignment.

    Scores each candidate with the full block-Hessian PSRO objective:

        max_s -(w - s r)^T H (w - s r)
        equivalent to maximizing (r^T H w)^2 / (r^T H r).

    When shift_topk=1 this matches lane_diag's compact candidate set.  Larger
    top-k values also vary the non-SHIFT+ADD lanes over their nearest
    SHIFT-compatible codepoints.  Since one quarter changes at a time,
    candidate scores are updated from the current full-block quantities with
    the exact off-diagonal terms:

        den' = den + 2 d^T H r + d^T H d
        num' = num + d^T H w
    """
    if max_per_quarter != 1 or H_blocks is None:
        return 0

    nf, bs = idx.shape
    dev = idx.device
    mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long().to(dev)
    if mul_codes.numel() == 0:
        return 0

    changed_total = 0
    eps = 1e-8
    neg_inf = torch.tensor(float("-inf"), device=dev)
    pos = torch.arange(bs, device=dev)

    try:
        env_rows = int(os.environ.get("SMS_LANE_FULLH_ROWS", str(chunk_rows)))
        chunk_rows = max(1, env_rows)
    except Exception:
        pass

    for st in range(0, nf, chunk_rows):
        en = min(st + chunk_rows, nf)
        idx_c = idx[st:en]
        m0_c = m0_idx[st:en]
        sg_c = sg[st:en]
        mg_c = mg[st:en]
        flat_c = flat_ref[st:en]
        rows = en - st
        g_c = (torch.arange(st, en, device=dev) % ng).long()
        Hc = H_blocks[g_c].float()
        if hess_damp > 0:
            diag_view = Hc[:, pos, pos]
            diag_view.add_(hess_damp * diag_view.mean(1, keepdim=True))

        r = sg_c * fa[idx_c.long()] / 6
        Hw = torch.bmm(Hc, flat_c.unsqueeze(-1)).squeeze(-1)
        Hr = torch.bmm(Hc, r.unsqueeze(-1)).squeeze(-1)
        num_blk = (r * Hw).sum(1)
        den_blk = (r * Hr).sum(1)
        base_score = torch.where((den_blk > 1e-30) & (num_blk > 0),
                                 num_blk.pow(2) / den_blk.clamp(min=1e-30),
                                 neg_inf)

        if shift_topk <= 1:
            shift_codes_all = mf[m0_c.long()]
            choice_rows = None
        else:
            shift_choices_all = _topk_shift_codes(mg_c, fm, mf, shift_topk)
            choice_rows = _choice_table(quarter, shift_choices_all.shape[-1], dev)
        for qs in range(0, bs, quarter):
            qe = qs + quarter
            cur_codes = idx_c[:, qs:qe]
            cur_valid = (fc[cur_codes.long()] == 2).sum(1) <= max_per_quarter
            cur_r = r[:, qs:qe]
            Hq = Hc[:, :, qs:qe]
            Hqq = Hc[:, qs:qe, qs:qe]

            best_score = torch.where(cur_valid, base_score, neg_inf)
            best_num = num_blk.clone()
            best_den = den_blk.clone()
            best_codes = cur_codes.clone()
            if shift_topk <= 1:
                shift_codes = shift_codes_all[:, qs:qe]
            else:
                shift_choices = shift_choices_all[:, qs:qe, :]

            def _try_candidate(codes):
                nonlocal best_score, best_num, best_den, best_codes
                rr = sg_c[:, qs:qe] * fa[codes.long()] / 6
                d = rr - cur_r
                cand_num = num_blk + (d * Hw[:, qs:qe]).sum(1)
                Hd = torch.bmm(Hqq, d.unsqueeze(-1)).squeeze(-1)
                cand_den = (den_blk
                            + 2.0 * (d * Hr[:, qs:qe]).sum(1)
                            + (d * Hd).sum(1))
                score = torch.where((cand_den > 1e-30) & (cand_num > 0),
                                    cand_num.pow(2) / cand_den.clamp(min=1e-30),
                                    neg_inf)
                improve = score > best_score * (1.0 + eps)
                if improve.any():
                    best_codes[improve] = codes[improve]
                    best_score[improve] = score[improve]
                    best_num[improve] = cand_num[improve]
                    best_den[improve] = cand_den[improve]
                del rr, d, cand_num, Hd, cand_den, score, improve

            if shift_topk <= 1:
                _try_candidate(shift_codes)
                for lane in range(quarter):
                    for c in mul_codes:
                        cand = shift_codes.clone()
                        cand[:, lane] = c
                        _try_candidate(cand)
                        del cand
            else:
                for choice in choice_rows:
                    gather_idx = choice.view(1, quarter, 1).expand(rows, -1, 1)
                    shift_codes = shift_choices.gather(2, gather_idx).squeeze(-1)
                    _try_candidate(shift_codes)
                    for lane in range(quarter):
                        for c in mul_codes:
                            cand = shift_codes.clone()
                            cand[:, lane] = c
                            _try_candidate(cand)
                            del cand
                    del gather_idx, shift_codes

            changed = (best_codes != cur_codes).any(1)
            if changed.any():
                new_r = sg_c[:, qs:qe] * fa[best_codes.long()] / 6
                d_best = new_r - cur_r
                idx_c[:, qs:qe] = best_codes
                r[:, qs:qe] = new_r
                Hr.add_(torch.bmm(Hq, d_best.unsqueeze(-1)).squeeze(-1))
                num_blk = best_num
                den_blk = best_den
                base_score = best_score
                changed_total += int(changed.sum().item())
                del new_r, d_best

            del cur_codes, cur_valid, cur_r, Hq, Hqq, best_score, best_num
            del best_den, best_codes, changed
            if shift_topk <= 1:
                del shift_codes
            else:
                del shift_choices
        idx[st:en] = idx_c
        del idx_c, m0_c, sg_c, mg_c, flat_c, g_c, Hc, r, Hw, Hr, num_blk
        del den_blk, base_score
        if shift_topk <= 1:
            del shift_codes_all
        else:
            del shift_choices_all, choice_rows
    return changed_total


def _layer_shape(model, name):
    """Dense logical weight shape for packed or plain linear layers."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return (mod.out_f, mod.in_f)
    return tuple(mod.weight.shape)


def _is_linear_like_module(mod):
    return isinstance(mod, (nn.Linear, NVFP4PackedLinear))


def _linear_like_shape(mod):
    if isinstance(mod, NVFP4PackedLinear):
        return (mod.out_f, mod.in_f)
    return tuple(mod.weight.shape)


def _linear_like_ptr(mod):
    if isinstance(mod, NVFP4PackedLinear):
        return mod.packed_w.data_ptr()
    return mod.weight.data_ptr()


def _pack_nibbles(codes):
    codes = codes.to(torch.uint8).contiguous()
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def _packed_permute_cols(mod, perm):
    """Column-permute packed NVFP4 codes without re-quantizing.

    The residual-stream permutation is block-local, so per-block scales remain
    attached to the same 16-wide block. This preserves source codes exactly.
    """
    gp = perm.to(mod.packed_w.device)
    codes = _unpack_nibbles(mod.packed_w)
    mod.packed_w.data.copy_(_pack_nibbles(codes[:, gp]))


def _packed_permute_rows(mod, perm):
    gp = perm.to(mod.packed_w.device)
    mod.packed_w.data.copy_(mod.packed_w.data.index_select(0, gp).contiguous())
    mod.scale.data.copy_(mod.scale.data.index_select(0, gp.to(mod.scale.device)).contiguous())
    if mod.bias is not None and mod.bias.numel() == gp.numel():
        mod.bias.data.copy_(mod.bias.data.index_select(0, gp.to(mod.bias.device)).contiguous())


def _model_export_packed_state_dict(model, *, enforce_1q=False, quarter=4,
                                    keep_shift_add=1):
    """Walk `model` and return a state_dict in on-disk packed NVFP4 format.

    Output keys (per Linear):
      - "<name>.weight"        uint8 packed codes (out_f, in_f//2)
      - "<name>.weight_scale"  FP8_e4m3 (out_f, in_f//bs)
      - "<name>.weight_scale_2" FP32 scalar
      - "<name>.bias"          dtype-as-stored (BF16 typically), if present
    Plain nn.Linear (BF16-source) and other modules are kept as-is via their
    own state_dict() calls. Saves zero CPU bf16-shadow.
    """
    out = {}
    skip_internal = set()

    fused_scale_overrides = getattr(model, "_sms_fused_moe_scales", {})
    fused_weight_scale_overrides = getattr(
        model, "_sms_fused_moe_weight_scales", {}
    )

    def _add_packed_weight(wkey, weight, scale_override=None):
        scale_override = fused_weight_scale_overrides.get(wkey, scale_override)
        block_scale = None
        if scale_override is not None:
            stored_scale, stored_scale2 = scale_override
            block_scale = (
                stored_scale.float().to(weight.device)
                * stored_scale2.float().to(weight.device)
            )
        packed, scale, scale2 = pack_fp4_weight(
            weight,
            bs=BLOCK_SIZE,
            block_scale=block_scale,
            enforce_1q=enforce_1q,
            quarter=quarter,
            keep_shift_add=keep_shift_add,
        )
        if scale_override is not None:
            scale, scale2 = scale_override
        out[wkey] = packed.detach().cpu().contiguous().to(torch.uint8)
        out[packed_weight_scale_key(wkey)] = scale.detach().cpu().contiguous()
        out[packed_weight_scale2_key(wkey)] = scale2.detach().cpu().contiguous()

    def _export_fused_moe(name, param):
        """Save HF fused expert params back into per-expert NVFP4 keys.

        Gemma MoE checkpoints store experts as `experts.N.{gate,up,down}_proj`
        packed tensors, while the HF module exposes fused BF16 Parameters
        `experts.gate_up_proj` and `experts.down_proj`. Native prune mutates
        the fused Parameters, so export must split and repack them; otherwise
        downstream packed-native FT/eval silently treats the experts as dense
        BF16 and the 1:Q audit sees zero packed tensors.
        """
        if param.device.type == "meta" or param.dim() != 3:
            return False, 0
        if name.endswith(".experts.gate_up_proj"):
            prefix = name[: -len(".gate_up_proj")]
            n_experts = int(param.shape[0])
            mid = int(param.shape[1] // 2)
            scale_override = fused_scale_overrides.get(name)
            for e in range(n_experts):
                gate = param[e, :mid, :]
                up = param[e, mid:, :]
                gate_scale = None
                up_scale = None
                if scale_override is not None:
                    stored_scale, stored_scale2 = scale_override
                    gate_scale = (stored_scale[e, :mid], stored_scale2)
                    up_scale = (stored_scale[e, mid:], stored_scale2)
                _add_packed_weight(
                    f"{prefix}.{e}.gate_proj.weight", gate, gate_scale
                )
                _add_packed_weight(f"{prefix}.{e}.up_proj.weight", up, up_scale)
            return True, n_experts * 2
        if name.endswith(".experts.down_proj"):
            prefix = name[: -len(".down_proj")]
            n_experts = int(param.shape[0])
            scale_override = fused_scale_overrides.get(name)
            for e in range(n_experts):
                expert_scale = None
                if scale_override is not None:
                    stored_scale, stored_scale2 = scale_override
                    expert_scale = (stored_scale[e], stored_scale2)
                _add_packed_weight(
                    f"{prefix}.{e}.down_proj.weight", param[e], expert_scale
                )
            return True, n_experts
        return False, 0

    for name, mod in model.named_modules():
        if isinstance(mod, NVFP4PackedLinear):
            sc = mod.scale.detach().float().clamp(min=1e-6)
            fp8, sc2 = _quantize_scale_to_fp8(sc)
            out[f"{name}.weight"] = mod.packed_w.detach().cpu().contiguous().to(torch.uint8)
            out[f"{name}.weight_scale"] = fp8.cpu().contiguous()
            out[f"{name}.weight_scale_2"] = sc2.cpu().contiguous()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
            skip_internal.update({
                f"{name}.scale",
                f"{name}.packed_w",
                f"{name}._codebook_fp32",
            })
        elif isinstance(mod, nn.Linear):
            if mod.weight.device.type == "meta":
                continue
            out[f"{name}.weight"] = mod.weight.detach().cpu().contiguous()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
    # Pull all remaining non-Linear params/buffers (norms, embeddings, lm_head)
    seen = set(out.keys())
    n_fused_packed = 0
    for name, p in model.named_parameters():
        if name in seen or name in skip_internal or p.device.type == "meta":
            continue
        exported, count = _export_fused_moe(name, p.detach())
        if exported:
            skip_internal.add(name)
            n_fused_packed += count
            continue
        out[name] = p.detach().cpu().contiguous()
    for name, b in model.named_buffers():
        if name in seen or name in skip_internal or b.device.type == "meta":
            continue
        out[name] = b.detach().cpu().contiguous()
    if n_fused_packed:
        print(f"  [Native] exported {n_fused_packed} fused MoE expert weights "
              "as packed per-expert NVFP4 tensors")
    return out

ABLATION_DEFAULTS = {
    "hoss": True,          # block scale selection (7 candidates vs absmax)
    "cost_mode": "coupled", # "coupled" (H row-norm), "diagonal", "uniform"
    "hwr": True,           # 2nd-nearest refinement for free weights
    "scale_co_opt": True,  # H-weighted LS scale co-optimization
    "isac_iters": 5,       # iterative assignment iterations
    "banned_codes": None,  # list of FP4V indices to force-prune (e.g. [3] bans code 1.5)
}


def _summarize_recode_score(values, *, sample_cap=1_000_000):
    """Compact summary for H_ii * delta^2 recoding scores."""
    if values is None or values.numel() == 0:
        return {"count": 0}
    vals = values.detach().float().reshape(-1)
    vals = vals[torch.isfinite(vals)]
    if vals.numel() == 0:
        return {"count": 0}
    count = int(vals.numel())
    if vals.numel() > sample_cap:
        idx = torch.linspace(0, vals.numel() - 1, sample_cap,
                             device=vals.device).long()
        q_vals = vals[idx]
    else:
        q_vals = vals
    qs = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0],
                      device=q_vals.device)
    quant = torch.quantile(q_vals, qs).detach().cpu().tolist()
    log_vals = torch.log10(vals.clamp(min=1e-40))
    hist = torch.histc(log_vals, bins=80, min=-40.0, max=5.0).long()
    return {
        "count": count,
        "mean": float(vals.mean().item()),
        "q00": float(quant[0]),
        "q10": float(quant[1]),
        "q25": float(quant[2]),
        "q50": float(quant[3]),
        "q75": float(quant[4]),
        "q90": float(quant[5]),
        "q99": float(quant[6]),
        "q100": float(quant[7]),
        "log10_hist_min": -40.0,
        "log10_hist_max": 5.0,
        "log10_hist_bins": hist.detach().cpu().tolist(),
    }


# ── Block Hessian context ──

class _HessCtx:
    """Lightweight container for block Hessian operations in pruning."""
    __slots__ = ('H_blocks', 'h_pb', 'n_groups', 'n_full', 'n_blocks', 'bs')

    def __init__(self, H_blocks, h_pb, n_groups, n_full, n_blocks, bs):
        self.H_blocks = H_blocks
        self.h_pb = h_pb
        self.n_groups = n_groups
        self.n_full = n_full
        self.n_blocks = n_blocks
        self.bs = bs

    def block_hmse(self, err):
        """err^T H err per block, using full block Hessian."""
        if self.n_groups > 0 and self.n_full > 0:
            e3 = err[:self.n_full].reshape(-1, self.n_groups, self.bs)
            hm = torch.einsum('ogi,gij,ogj->og', e3, self.H_blocks, e3).reshape(-1, 1)
            if self.n_full < self.n_blocks:
                rem = (err[self.n_full:].pow(2) * self.h_pb[self.n_full:]).sum(-1, keepdim=True)
                hm = torch.cat([hm, rem], dim=0)
            return hm
        return (err.pow(2) * self.h_pb).sum(-1, keepdim=True)

    def block_hls(self, blk, qp_v):
        """H-weighted LS scale: s = (qp^T H blk) / (qp^T H qp) per block."""
        if self.n_groups > 0 and self.n_full > 0:
            b3 = blk[:self.n_full].reshape(-1, self.n_groups, self.bs)
            q3 = qp_v[:self.n_full].reshape(-1, self.n_groups, self.bs)
            Hq = torch.einsum('gij,ogj->ogi', self.H_blocks, q3)
            nu = (Hq * b3).sum(-1, keepdim=True)
            de = (Hq * q3).sum(-1, keepdim=True).clamp(min=1e-12)
            s = (nu / de).reshape(-1, 1)
            if self.n_full < self.n_blocks:
                rem_nu = (self.h_pb[self.n_full:] * blk[self.n_full:] * qp_v[self.n_full:]).sum(-1, keepdim=True)
                rem_de = (self.h_pb[self.n_full:] * qp_v[self.n_full:].pow(2)).sum(-1, keepdim=True).clamp(min=1e-12)
                s = torch.cat([s, rem_nu / rem_de], dim=0)
            return s
        nu = (self.h_pb * blk * qp_v).sum(-1, keepdim=True)
        de = (self.h_pb * qp_v.pow(2)).sum(-1, keepdim=True).clamp(min=1e-12)
        return nu / de


# ── Block preparation helpers ──

def _prepare_blocks(W_target, bs):
    """Flatten, pad, and reshape weight tensor into fixed-size blocks."""
    dev = W_target.device
    flat = W_target.detach().float().reshape(-1)
    n = flat.numel()
    p = (bs - n % bs) % bs
    if p:
        flat = nn.functional.pad(flat, (0, p))
    blocks = flat.reshape(-1, bs)
    n_blocks = blocks.shape[0]
    in_f = W_target.shape[-1]
    n_groups = in_f // bs
    n_full = (n_blocks // max(n_groups, 1)) * max(n_groups, 1)
    return blocks, n, p, n_blocks, n_groups, n_full, dev


def _prepare_hessian(h_input, n_blocks, n_groups, n_full, bs, p, dev):
    """Build block Hessian context from raw input (3D block or 1D diagonal)."""
    h_input = h_input.to(dev)
    if h_input.dim() == 3:
        H_blocks = h_input
        h_blk = H_blocks.diagonal(dim1=-2, dim2=-1)
    else:
        hd = h_input
        if p:
            hd = nn.functional.pad(hd, (0, p))
        if n_groups > 0:
            h_blk = hd[:n_groups * bs].reshape(n_groups, bs)
        else:
            h_blk = torch.ones(1, bs, device=dev)
        H_blocks = torch.diag_embed(h_blk)
    g_idx = torch.arange(n_blocks, device=dev) % max(n_groups, 1)
    h_pb = h_blk[g_idx]
    return _HessCtx(H_blocks, h_pb, n_groups, n_full, n_blocks, bs), g_idx


def _project_runtime_weight(weight, bs=BLOCK_SIZE, ste=False):
    """Project a dense weight through the exact packed NVFP4 save path."""
    if weight.dim() != 2 or weight.shape[1] % bs != 0:
        return weight

    w = weight.float()
    packed, scale, scale2 = pack_fp4_weight(w, bs=bs)
    projected = dequantize_packed_fp4_weight(
        packed,
        scale,
        scale2,
        dtype=torch.float32,
        bs=bs,
    ).to(w.device)
    if ste:
        return w + (projected - w).detach()
    return projected


def _row_scale_refine(W_ref, W_out, X_samples, blk_sc=None, clip=0.25):
    """Closed-form per-output-row scale correction on calibration activations.

    This preserves the structural FP4 code assignment.  It only multiplies each
    output row's already-pruned weights, and the corresponding block scales when
    PSRO scales are supplied, by the least-squares alpha that maps
    X @ W_out.T toward X @ W_ref.T.
    """
    if X_samples is None or W_ref.dim() != 2 or W_out.dim() != 2:
        return W_out, blk_sc, None
    if W_ref.shape != W_out.shape or X_samples.dim() != 2:
        return W_out, blk_sc, None
    in_f = W_out.shape[1]
    if X_samples.shape[1] < in_f:
        return W_out, blk_sc, None

    dev = W_out.device
    X = X_samples[:, :in_f].detach().float().to(dev)
    if X.shape[0] == 0:
        del X
        return W_out, blk_sc, None

    try:
        row_chunk = int(os.environ.get("SMS_ROW_SCALE_REFINE_ROW_CHUNK", "2048"))
    except Exception:
        row_chunk = 2048
    row_chunk = max(1, row_chunk)
    lo = max(0.0, 1.0 - float(clip))
    hi = 1.0 + float(clip)

    W_ref_f = W_ref.detach().float().to(dev)
    W_new = W_out.detach().float().clone()
    alphas = []
    sse_before = 0.0
    sse_after = 0.0
    with torch.no_grad():
        for s in range(0, W_new.shape[0], row_chunk):
            e = min(s + row_chunk, W_new.shape[0])
            Y_ref = X.matmul(W_ref_f[s:e].t())
            Y_out = X.matmul(W_new[s:e].t())
            num = (Y_out * Y_ref).sum(0)
            den = Y_out.pow(2).sum(0)
            alpha = torch.where(den > 1e-30, num / den.clamp(min=1e-30),
                                torch.ones_like(num))
            alpha = torch.nan_to_num(alpha, nan=1.0, posinf=1.0, neginf=1.0)
            alpha = alpha.clamp(min=lo, max=hi)
            diff_before = Y_ref - Y_out
            diff_after = Y_ref - Y_out * alpha.unsqueeze(0)
            sse_before += float(diff_before.pow(2).sum().item())
            sse_after += float(diff_after.pow(2).sum().item())
            W_new[s:e].mul_(alpha.unsqueeze(1))
            if blk_sc is not None:
                blk_sc[s:e].mul_(alpha.to(blk_sc.device).reshape(-1, 1))
            alphas.append(alpha.detach().cpu())
            del Y_ref, Y_out, num, den, alpha, diff_before, diff_after

    alpha_all = torch.cat(alphas) if alphas else torch.ones(W_new.shape[0])
    stats = {
        "alpha_mean": float(alpha_all.mean().item()),
        "alpha_min": float(alpha_all.min().item()),
        "alpha_max": float(alpha_all.max().item()),
        "sse_before": sse_before,
        "sse_after": sse_after,
        "sse_ratio": float(sse_after / max(sse_before, 1e-30)),
    }
    del X, W_ref_f, alpha_all, alphas
    return W_new.to(W_out.dtype), blk_sc, stats


def _block_scale_refine(W_ref, W_out, X_samples, blk_sc=None, bs=BLOCK_SIZE,
                        passes=1, clip=0.25):
    """Coordinate-descent block scale correction on sampled activations.

    The 1:N FP4 code assignment is fixed.  Each block scale is re-solved against
    the current row output residual, so cross-block activation correlations are
    handled more directly than the local 16x16 PSRO objective.
    """
    if blk_sc is None or X_samples is None:
        return W_out, blk_sc, None
    if W_ref.dim() != 2 or W_out.dim() != 2 or W_ref.shape != W_out.shape:
        return W_out, blk_sc, None
    out_f, in_f = W_out.shape
    ng = in_f // bs
    if ng == 0 or X_samples.dim() != 2 or X_samples.shape[1] < ng * bs:
        return W_out, blk_sc, None

    dev = W_out.device
    X = X_samples[:, :ng * bs].detach().float().to(dev)
    if X.shape[0] == 0:
        del X
        return W_out, blk_sc, None
    Xg = X.reshape(X.shape[0], ng, bs)
    W_ref_f = W_ref[:, :ng * bs].detach().float().to(dev).reshape(out_f, ng, bs)
    W_out_f = W_out[:, :ng * bs].detach().float().to(dev).reshape(out_f, ng, bs)
    sc_old = blk_sc.detach().float().to(dev).reshape(out_f, ng)
    code = W_out_f / sc_old.clamp(min=1e-12).unsqueeze(-1)
    sc_new = sc_old.clone()

    try:
        row_chunk = int(os.environ.get("SMS_BLOCK_SCALE_REFINE_ROW_CHUNK", "128"))
    except Exception:
        row_chunk = 128
    row_chunk = max(1, row_chunk)
    n_passes = max(1, int(passes))
    rel_clip = float(clip)
    lo_mul = max(0.0, 1.0 - rel_clip)
    hi_mul = 1.0 + rel_clip
    sse_before = 0.0
    sse_after = 0.0

    with torch.no_grad():
        for start in range(0, out_f, row_chunk):
            end = min(start + row_chunk, out_f)
            wr = W_ref_f[start:end]
            cd = code[start:end]
            sc = sc_new[start:end]
            q = cd * sc.unsqueeze(-1)
            err_w = wr - q
            # Residual output per row: X @ (W_ref - W_cur)^T.
            resid = torch.einsum("sgb,rgb->rs", Xg, err_w)
            sse_before += float(resid.pow(2).sum().item())
            for _ in range(n_passes):
                for g in range(ng):
                    acts = torch.matmul(cd[:, g, :], Xg[:, g, :].t())  # [R, S]
                    old_out = acts * sc[:, g].unsqueeze(1)
                    target = resid + old_out
                    den = acts.pow(2).sum(1)
                    num = (acts * target).sum(1)
                    cand = torch.where(den > 1e-30, num / den.clamp(min=1e-30),
                                       sc[:, g])
                    cand = torch.where(torch.isfinite(cand), cand, sc[:, g])
                    cand = torch.where(cand > 0, cand, sc[:, g])
                    if rel_clip >= 0:
                        cand = cand.clamp(min=sc[:, g] * lo_mul,
                                           max=sc[:, g] * hi_mul)
                    resid = target - acts * cand.unsqueeze(1)
                    sc[:, g] = cand
                    del acts, old_out, target, den, num, cand
            sc_new[start:end] = sc
            sse_after += float(resid.pow(2).sum().item())
            del wr, cd, sc, q, err_w, resid

    W_new = W_out.detach().float().clone()
    W_new[:, :ng * bs] = (code * sc_new.unsqueeze(-1)).reshape(out_f, ng * bs)
    blk_new = blk_sc.detach().float().clone()
    blk_new[:, :ng] = sc_new.to(blk_new.device)
    ratio = (sc_new / sc_old.clamp(min=1e-12)).detach().cpu()
    stats = {
        "scale_ratio_mean": float(ratio.mean().item()),
        "scale_ratio_min": float(ratio.min().item()),
        "scale_ratio_max": float(ratio.max().item()),
        "sse_before": sse_before,
        "sse_after": sse_after,
        "sse_ratio": float(sse_after / max(sse_before, 1e-30)),
        "passes": int(n_passes),
    }
    del X, Xg, W_ref_f, W_out_f, sc_old, code, sc_new, ratio
    return W_new.to(W_out.dtype), blk_new.to(blk_sc.dtype), stats


def _collect_block_hessian(model, tok, layer_names, quick_test=False, max_chunks=64,
                           ctx_size=500, calib_source="wikitext",
                           routing_aware_moe=False,
                           routing_aware_fused_moe=False,
                           input_max_samples=0,
                           hess_act_quant=None, hess_act_bits=4,
                           hess_act_block_size=16,
                           prefer_prequant_samples=False):
    """Collect per-layer block Hessians for structured enforcement.

    ctx_size controls how many calibration paragraphs are concatenated. Default 500
    typically yields ~22 chunks at 2048 tokens; raise to unlock more chunks.
    calib_source: calibration source accepted by load_calib_and_eval_texts().
    routing_aware_moe: weight per-expert H by router gate² so each expert's
    H reflects its real routed-input distribution.
    """
    from .utils.collectors import (
        enable_routing_aware_moe, disable_routing_aware_moe,
    )
    ctx, _ = load_calib_and_eval_texts(quick_test, calib_source=calib_source)
    dev = get_model_input_device(model)
    mx_len = max(64, max_chunks + 8) * 2048
    encoded = tok(
        "\n\n".join(ctx[:ctx_size]),
        return_tensors="pt",
        truncation=True,
        max_length=mx_len,
    )
    input_ids = encoded.input_ids.to(dev)
    n_chunks = min(max_chunks, input_ids.shape[1] // 2048)
    act_quant_hooks = _register_hessian_activation_quant_hooks(
        model,
        layer_names,
        act_quant=hess_act_quant,
        bits=hess_act_bits,
        block_size=hess_act_block_size,
        store_prequant_samples=(
            prefer_prequant_samples and input_max_samples > 0
        ),
    )
    if act_quant_hooks:
        print(f"  [hessian-act-quant] {hess_act_quant}{hess_act_bits} "
              f"block={hess_act_block_size} hooks={len(act_quant_hooks)}")
    collector = BlockHessianCollector(
        model, layer_names, max_input_samples=input_max_samples,
        prefer_prequant_samples=prefer_prequant_samples,
    )
    qwen_expert_collector = None
    if routing_aware_fused_moe:
        from .utils.qwen_moe_hessian import QwenFusedExpertDiagonalCollector
        qwen_expert_collector = QwenFusedExpertDiagonalCollector(model)
        if qwen_expert_collector.module_count:
            print(f"  [routing-aware] collecting fused Qwen expert Hessians "
                  f"from {qwen_expert_collector.module_count} MoE blocks")
    moe_saved = enable_routing_aware_moe(model) if routing_aware_moe else []
    if moe_saved:
        print(f"  [routing-aware] patched {len(moe_saved)} MoE blocks for "
              f"gate-weighted H")
    try:
        for idx in tqdm(range(n_chunks), desc="  Hessian"):
            with torch.no_grad():
                model(input_ids[:, idx * 2048:(idx + 1) * 2048])
    finally:
        for h in act_quant_hooks:
            h.remove()
        if qwen_expert_collector is not None:
            qwen_expert_collector.remove()
        if moe_saved:
            disable_routing_aware_moe(moe_saved)
    collector.remove()
    collector.finalize()
    collector.qwen_fused_expert_hessian = qwen_expert_collector
    del input_ids, encoded
    flush_gpu_memory()
    return collector


def _manual_layer_hess_damp(name, is_attn, hess_damp,
                            hess_damp_attn=None, hess_damp_mlp=None,
                            hess_damp_lm_head=None):
    is_lm_head = ("lm_head" in name) or ("embed_out" in name)
    layer_hess_damp = hess_damp
    if hess_damp_lm_head is not None and is_lm_head:
        layer_hess_damp = hess_damp_lm_head
    elif hess_damp > 0 and hess_damp_attn is not None and is_attn:
        layer_hess_damp = hess_damp_attn
    elif hess_damp > 0 and hess_damp_mlp is not None and not is_attn:
        layer_hess_damp = hess_damp_mlp
    return float(layer_hess_damp)


def _auto_layer_hess_damp(H_blocks, is_attn, is_lm_head=False):
    """Pick a small Tikhonov damping value from Hessian diagonal stability.

    This intentionally uses a coarse bucketed rule rather than a continuous
    formula so the selected value is reproducible and easy to report.
    """
    if H_blocks is None:
        return 0.0
    with torch.no_grad():
        if H_blocks.dim() == 3:
            diag = H_blocks.diagonal(dim1=-2, dim2=-1)
        else:
            diag = H_blocks
        diag = diag.detach().float().abs().flatten()
        diag = diag[torch.isfinite(diag) & (diag > 0)]
        if diag.numel() < 8:
            return 0.0
        mean = diag.mean().clamp(min=1e-12)
        cv = (diag.std(unbiased=False) / mean).item()
        q = torch.quantile(diag, torch.tensor([0.05, 0.95], device=diag.device))
        spread = (q[1] / q[0].clamp(min=1e-12)).item()

    # MLP blocks are the usual source of unstable 1:N choices; attention gets
    # a more conservative cap unless its Hessian is very uneven.
    if cv >= 2.0 or spread >= 1000.0:
        damp = 0.2
    elif cv >= 1.0 or spread >= 100.0:
        damp = 0.1
    elif cv >= 0.5 or spread >= 20.0:
        damp = 0.05
    else:
        damp = 0.02

    if is_lm_head:
        return min(damp, 0.1)
    if is_attn:
        return min(damp, 0.1)
    return damp


def _select_layer_hess_damp(name, H_blocks, is_attn, hess_damp,
                            hess_damp_attn=None, hess_damp_mlp=None,
                            hess_damp_lm_head=None, hess_damp_auto=False):
    manual = _manual_layer_hess_damp(
        name, is_attn, hess_damp,
        hess_damp_attn=hess_damp_attn,
        hess_damp_mlp=hess_damp_mlp,
        hess_damp_lm_head=hess_damp_lm_head,
    )
    if not hess_damp_auto:
        return manual
    is_lm_head = ("lm_head" in name) or ("embed_out" in name)
    auto = _auto_layer_hess_damp(H_blocks, is_attn, is_lm_head=is_lm_head)
    return max(manual, auto)


def _parse_role_set(value, aliases=None):
    if not value:
        return None
    out = set()
    aliases = aliases or {}
    for raw in value.split(","):
        role = raw.strip()
        if not role:
            continue
        mapped = aliases.get(role, role)
        if isinstance(mapped, (tuple, list, set)):
            out.update(mapped)
        else:
            out.add(mapped)
    return out


def _aggregate_layer_categories(model, layer_names):
    """Aggregate final FP4 categories across selected linear layers."""
    totals = {"skip": 0, "shift": 0, "shift_add": 0, "total": 0}
    for name in layer_names:
        weight = _layer_dense_weight(model, name)
        stats = count_fp4_categories(weight)
        for key in totals:
            totals[key] += stats[key]
        del weight
    return totals


def _resolve_prune_space(requested):
    """Packed pruner only supports runtime-space optimization."""
    if requested in {None, "auto", "runtime"}:
        return "runtime"
    raise ValueError(
        f"Unsupported prune_space: {requested}. "
        "The packed pruner only supports runtime-space pruning."
    )


# ── Pruning sub-steps ──

def _select_scales(blocks, hctx, ablation, fa):
    """Select per-block scales: HOSS (7 candidates) or simple absmax."""
    dev = blocks.device
    n_blocks = blocks.shape[0]
    absmax = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    if not ablation["hoss"]:
        return absmax

    # If banned codes exist, use codebook without them for HOSS evaluation
    banned = ablation.get("banned_codes")
    if banned:
        allowed_mask = torch.ones(len(fa), dtype=torch.bool, device=dev)
        for ci in banned:
            allowed_mask[ci] = False
        fa_hoss = fa[allowed_mask]
    else:
        fa_hoss = fa

    mults = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
    best_scales = absmax.clone()
    best_mse = torch.full((n_blocks, 1), float('inf'), device=dev)
    abs_blocks = blocks.abs()
    signs_hoss = blocks.sign()
    for mult in mults:
        s_c = absmax * mult
        mg_c = abs_blocks / s_c.clamp(min=1e-12) * 6
        mq_c = qn_nearest_vals(mg_c, fa_hoss)
        del mg_c
        dq_c = signs_hoss * mq_c / 6 * s_c
        del mq_c
        hmse = hctx.block_hmse(blocks - dq_c)
        del dq_c
        improve = hmse < best_mse
        best_scales = torch.where(improve, s_c, best_scales)
        best_mse = torch.where(improve, hmse, best_mse)
        del hmse, improve, s_c
    del abs_blocks, best_mse, signs_hoss
    return best_scales


def _compute_prune_mask(blocks, scales, hctx, g_idx, sr, ablation, fa, fm, fc):
    """Compute cost-based pruning mask for shift-compatible selection."""
    dev = blocks.device
    mag = blocks.abs() / scales.clamp(min=1e-12) * 6

    idx_std, val_std = qn_chunked(mag, fa)
    val_m0 = qn_nearest_vals(mag, fm)
    cat_std = fc[idx_std.long()]
    is_mul = (cat_std == 2)

    delta_sq = (val_std - val_m0).pow(2) * (scales / 6).pow(2)
    if ablation["cost_mode"] == "coupled":
        h_w = hctx.H_blocks.abs().sum(-1)[g_idx]
    elif ablation["cost_mode"] == "diagonal":
        h_w = hctx.h_pb
    else:
        h_w = torch.ones_like(hctx.h_pb)
    cost = delta_sq * h_w
    cost[~is_mul] = 0.0
    del delta_sq, h_w

    k = int(cost.numel() * sr)
    if k > 0:
        flat_cost = cost.reshape(-1)
        if flat_cost.numel() > 10_000_000:
            sample_n = 2_000_000
            indices = torch.randint(0, flat_cost.numel(), (sample_n,), device=dev)
            th = flat_cost[indices].kthvalue(max(int(sample_n * sr), 1)).values.item()
            del indices
        else:
            th = flat_cost.kthvalue(max(k, 1)).values.item()
        del flat_cost
    else:
        th = float('-inf')
    low_mask = cost <= th

    # ── Banned codes: force-prune specific FP4 code indices ──
    banned = ablation.get("banned_codes")
    if banned:
        for code_idx in banned:
            low_mask |= (idx_std == code_idx)

    del idx_std, val_std, val_m0, cat_std, is_mul, cost
    return low_mask


def _iterative_assign(blocks, scales, low_mask, hctx, n_iter, ablation, fa, fm, mf):
    """ISAC: iterative assignment with HWR and scale co-optimization."""
    n_blocks, bs = blocks.shape
    dev = blocks.device
    signs = blocks.sign()
    signs[signs == 0] = 1.0
    idx_final = torch.zeros(n_blocks, bs, dtype=torch.long, device=dev)

    # ── Banned codes: build allowed codebook for free weights ──
    banned = ablation.get("banned_codes")
    if banned:
        banned_set = set(banned)
        # For free weights (not forced to SHIFT), use codebook without banned codes.
        allowed_mask = torch.ones(len(fa), dtype=torch.bool, device=dev)
        for ci in banned:
            allowed_mask[ci] = False
        fa_free = fa[allowed_mask]                       # allowed FP4 values
        fa_free_idx = allowed_mask.nonzero(as_tuple=True)[0]  # map back to original index
    else:
        banned_set = set()

    for iteration in range(n_iter):
        mag = blocks.abs() / scales.clamp(min=1e-12) * 6
        idx_final.zero_()

        for pos in range(bs):
            is_m0 = low_mask[:, pos]
            mag_p = mag[:, pos]

            if banned_set:
                # Free weights: nearest from allowed codebook (excludes banned)
                d_free = (mag_p.unsqueeze(-1) - fa_free.unsqueeze(0)).abs()
                idx_near = fa_free_idx[d_free.argmin(-1)]
            else:
                d_all = (mag_p.unsqueeze(-1) - fa.unsqueeze(0)).abs()
                idx_near = d_all.argmin(-1)

            idx_m0_local, _ = qn_chunked(mag_p, fm)
            idx_m0n = mf[idx_m0_local]

            idx_p = torch.where(is_m0, idx_m0n, idx_near)

            # HWR: for free weights, try 2nd nearest (from allowed codebook)
            if ablation["hwr"] and not is_m0.all():
                if banned_set:
                    idx_2nd = fa_free_idx[d_free.argsort(dim=-1)[:, 1]]
                else:
                    d_all_hwr = (mag_p.unsqueeze(-1) - fa.unsqueeze(0)).abs()
                    idx_2nd = d_all_hwr.argsort(dim=-1)[:, 1]
                dq_cur = signs[:, pos] * fa[idx_p] / 6 * scales.squeeze(1)
                err_cur = (blocks[:, pos] - dq_cur).pow(2) * hctx.h_pb[:, pos]
                dq_2nd = signs[:, pos] * fa[idx_2nd] / 6 * scales.squeeze(1)
                err_2nd = (blocks[:, pos] - dq_2nd).pow(2) * hctx.h_pb[:, pos]
                use2 = (err_2nd < err_cur) & (~is_m0)
                idx_p = torch.where(use2, idx_2nd, idx_p)

            idx_final[:, pos] = idx_p

        del mag

        # Scale co-optimization
        qp = signs * fa[idx_final.long()] / 6
        if ablation["scale_co_opt"]:
            nu = (blocks * qp).sum(1, keepdim=True)
            de = (qp * qp).sum(1, keepdim=True).clamp(min=1e-12)
            s_ls = (nu / de).clamp(min=1e-12)
            s_hw = hctx.block_hls(blocks, qp).clamp(min=1e-12)
            mse_ls = hctx.block_hmse(blocks - qp * s_ls)
            mse_hw = hctx.block_hmse(blocks - qp * s_hw)
            scales = torch.where(mse_hw < mse_ls, s_hw, s_ls)

    return idx_final, scales


def _chunked_argmin(vals_flat, codebook, chunk=8_000_000):
    """Chunked nearest-value lookup to avoid OOM on large tensors."""
    idx, _ = qn_chunked(vals_flat, codebook, chunk=chunk)
    return idx.reshape(-1)


def _correct_shift_ratio(idx_final, blocks, scales, n, sr, fa, fm, fc, mf,
                         banned_codes=None):
    """Post-hoc correction to match exact target shift ratio."""
    target_shift = round(n * sr)
    idx_flat = idx_final.reshape(-1)
    mag_corr = blocks.abs() / scales.clamp(min=1e-12) * 6
    mg_flat = mag_corr.reshape(-1)
    banned_set = set(banned_codes) if banned_codes else set()

    for _corr in range(5):
        cats_f = fc[idx_flat[:n].long()]
        actual_shift = (cats_f != 2).sum().item()
        diff = actual_shift - target_shift
        if diff == 0:
            break

        if diff > 0:
            # Too many shift-compatible codes: flip some back to shift+add
            # (but never to banned codes).
            new_std = _chunked_argmin(mg_flat[:n], fa)
            eligible = (cats_f != 2) & (fc[new_std.long()] == 2)
            # Exclude positions that would flip to a banned code
            if banned_set:
                for ci in banned_set:
                    eligible &= (new_std != ci)
            if eligible.sum().item() == 0:
                del new_std; break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            elig_cost = (fa[idx_flat[elig_idx].long()] - fa[new_std[elig_idx].long()]).pow(2)
            n_flip = min(diff, elig_idx.shape[0])
            _, topk = elig_cost.topk(n_flip, largest=False)
            flip_pos = elig_idx[topk]
            idx_flat[flip_pos] = new_std[flip_pos]
            del new_std, elig_idx, elig_cost, topk, flip_pos
        else:
            new_m0_idx = _chunked_argmin(mg_flat[:n], fm)
            new_m0 = mf[new_m0_idx]
            eligible = (cats_f == 2) & (fc[new_m0.long()] != 2)
            if eligible.sum().item() == 0:
                del new_m0, new_m0_idx; break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            elig_cost = (fa[idx_flat[elig_idx].long()] - fa[new_m0[elig_idx].long()]).pow(2)
            n_force = min(-diff, elig_idx.shape[0])
            _, topk = elig_cost.topk(n_force, largest=False)
            force_pos = elig_idx[topk]
            idx_flat[force_pos] = new_m0[force_pos]
            del new_m0, new_m0_idx, elig_idx, elig_cost, topk, force_pos

    del mag_corr


# ── Per-block max shift+add constraint ──

_ROUTER_SUFFIXES = (
    ".mlp.gate",
    ".block_sparse_moe.gate",
    ".router",
    ".router.gate",
    ".moe.gate",
)

_SSM_SUFFIXES = (
    ".mixer.in_proj",
    ".mixer.out_proj",
)


def _is_router(nm):
    """Detect MoE router/gate layers that must NOT be pruned (would scramble
    expert routing). Matches `.mlp.gate` exactly so MLP gate_proj
    (`.mlp.experts.X.gate_proj`) is preserved.
    """
    return any(nm.endswith(suf) for suf in _ROUTER_SUFFIXES)


def _is_ssm_proj(nm):
    """NemotronH (Mamba2) SSM in/out projections: structural shift+add
    pruning on these scrambles the SSM state-space dynamics. Skip pruning."""
    return any(nm.endswith(suf) for suf in _SSM_SUFFIXES)


def _is_moe_expert_linear(nm):
    return ".experts." in nm


def _is_attention(nm):
    """Attention projection (Llama-style or NemotronH-style)."""
    return ("self_attn" in nm or "attention" in nm
            or any(nm.endswith(s) for s in
                   (".mixer.q_proj", ".mixer.k_proj",
                    ".mixer.v_proj", ".mixer.o_proj")))


def _within_block_hessian_permutation(hess_diag, bs=BLOCK_SIZE, quarter=4):
    """Build a within-block permutation that distributes the top-K Hessian-
    importance channels of each block to lane-0 of every quarter, then lane 1, etc.
    Slot order: [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15].

    Returns (global_perm, local_perm): flat [n_groups*bs] index for W[:, perm]
    and [n_groups, bs] for Hessian re-indexing.
    """
    n_groups, bs_ = hess_diag.shape
    assert bs_ == bs, f"Hessian bs {bs_} ≠ expected {bs}"
    dev = hess_diag.device

    n_quarters = bs // quarter
    slot_order = []
    for off in range(quarter):
        for q in range(n_quarters):
            slot_order.append(q * quarter + off)
    slot_order_local = torch.tensor(slot_order[:bs], dtype=torch.long, device=dev)
    sorted_desc = torch.argsort(hess_diag, dim=1, descending=True)
    local_perm = torch.empty_like(sorted_desc)
    slot_expand = slot_order_local.unsqueeze(0).expand(n_groups, -1)
    local_perm.scatter_(1, slot_expand, sorted_desc)

    block_offsets = (torch.arange(n_groups, device=dev) * bs).unsqueeze(1)
    global_perm = (local_perm + block_offsets).reshape(-1)
    return global_perm, local_perm


def _permute_hessian_blocks(hess_blocks, local_perm):
    """Permute per-block Hessian matrices in both row and column dims.

    hess_blocks: [n_groups, bs, bs]
    local_perm:  [n_groups, bs]
    """
    n_groups, bs, _ = hess_blocks.shape
    idx_row = local_perm.unsqueeze(-1).expand(-1, -1, bs)
    h_rowperm = torch.gather(hess_blocks, 1, idx_row)
    idx_col = local_perm.unsqueeze(1).expand(-1, bs, -1)
    return torch.gather(h_rowperm, 2, idx_col)


def _is_moe_model(model):
    """Detect whether the model is a Mixture-of-Experts variant whose expert
    weights are stored as packed Parameters (not nn.Linear). Used to enable the
    MoE-aware code paths (packed expert permutation + structural enforcement).
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    if any(getattr(cfg, k, None) is not None for k in
           ("num_local_experts", "num_experts", "n_routed_experts", "moe_intermediate_size")):
        return True
    mt = getattr(cfg, "model_type", "") or ""
    if "moe" in mt.lower() or mt.lower() in ("mixtral", "gpt_oss"):
        return True
    return False


def _iter_moe_packed_targets(model, hidden):
    """Yield MoE expert / router packed Parameters that touch the residual-stream
    `hidden` dimension. Generic across architectures by inspecting Parameter shapes
    relative to `hidden`.

    Yields (full_name, parent_module, attr_name, parameter, role, hidden_axis):
      role = "consumer"  (column-style: Parameter has hidden as in_f → permute
              hidden axis, structurally enforce along non-hidden axis... actually
              same: enforce-direction is the in_f axis which IS hidden here)
      role = "producer"  (row-style: Parameter has hidden as out_f → permute
              hidden axis only, do not enforce along hidden)
      role = "router"    (router weight: shape [num_experts, hidden] →
              permute hidden axis, do NOT prune)
    hidden_axis = which axis of `parameter.shape` corresponds to hidden.
    """
    import torch.nn as nn
    for parent_name, parent in model.named_modules():
        cls_name = type(parent).__name__
        is_experts_container = "Experts" in cls_name and "Routed" not in cls_name
        is_router_container = ("Router" in cls_name) or ("Gate" in cls_name)
        if not (is_experts_container or is_router_container):
            continue
        for attr_name, attr_val in parent.__dict__.get("_parameters", {}).items():
            if attr_val is None or not isinstance(attr_val, nn.Parameter):
                continue
            shape = attr_val.shape
            if hidden not in shape:
                continue
            full_name = f"{parent_name}.{attr_name}" if parent_name else attr_name
            hidden_axis = list(shape).index(hidden)
            if is_router_container:
                yield (full_name, parent, attr_name, attr_val, "router", hidden_axis)
                continue
            if attr_val.dim() == 3:
                if hidden_axis == 2:
                    yield (full_name, parent, attr_name, attr_val, "consumer", hidden_axis)
                elif hidden_axis == 1:
                    yield (full_name, parent, attr_name, attr_val, "producer", hidden_axis)
            elif attr_val.dim() == 2:
                if hidden_axis == 1:
                    yield (full_name, parent, attr_name, attr_val, "consumer", hidden_axis)
                elif hidden_axis == 0:
                    yield (full_name, parent, attr_name, attr_val, "producer", hidden_axis)


def _residual_stream_permutation(model, hessians, bs=BLOCK_SIZE, quarter=4):
    """
    Build a single global permutation over the hidden (residual-stream) dim
    and apply it in-place to *every* parameter that touches hidden — generic
    over Llama / Qwen2 / Qwen3-MoE / Mistral / Mixtral by inspecting Linear
    shapes inside `model.layers.*` rather than relying on hard-coded names.

    Categorization (per-Linear under each transformer block):
      • consumer (column-permute)  : in_features == hidden  [q/k/v, up/gate, MoE expert up/gate, router]
      • producer (row-permute)     : out_features == hidden [o_proj, down_proj, MoE expert down]
    Norms (RMSNorm/LayerNorm) inside the block are detected by `weight.shape == (hidden,)`.
    Embeddings + lm_head + final norm are handled at the model root, with a
    tied-weight check so `embed_tokens.weight is lm_head.weight` doesn't
    compose σ∘σ.

    For MoE models whose experts are packed into a single Parameter we cannot
    reach the expert weights via nn.Linear walk — applying a partial permutation
    would corrupt the residual stream. Detect and skip in that case.
    """
    import torch.nn as nn
    try:
        hidden = int(model.config.hidden_size)
        n_layers = int(model.config.num_hidden_layers)
    except AttributeError:
        return None, 0

    if hidden % bs != 0:
        return None, 0

    def _layer_modules(layer_idx):
        for prefix in (f"model.layers.{layer_idx}", f"layers.{layer_idx}"):
            try:
                return prefix, gm(model, prefix)
            except AttributeError:
                continue
        return None, None

    # Linears with both dims == hidden (e.g. non-GQA o_proj) are ambiguous by
    # shape. These name suffixes are PRODUCERS only (non-residual input → residual output).
    _PRODUCER_ONLY_SUFFIXES = (
        "o_proj", "out_proj", "wo", "dense_out",
        "down_proj", "w2", "fc_out", "c_proj",
    )
    def _is_producer_only(name):
        return any(name.endswith(s) for s in _PRODUCER_ONLY_SUFFIXES)

    importance_consumer = torch.zeros(hidden, dtype=torch.float32)
    importance_producer = torch.zeros(hidden, dtype=torch.float32)
    for layer_idx in range(n_layers):
        prefix, layer_mod = _layer_modules(layer_idx)
        if layer_mod is None:
            continue
        for sub_name, sub_mod in layer_mod.named_modules():
            if not _is_linear_like_module(sub_mod):
                continue
            full_nm = f"{prefix}.{sub_name}" if sub_name else prefix
            w_shape = _linear_like_shape(sub_mod)
            producer_only = _is_producer_only(sub_name)
            if w_shape[1] == hidden and not producer_only:
                w = _layer_dense_weight(model, full_nm)
                w_f = w.detach().float()
                col_stat = w_f.pow(2).sum(0).cpu()
                if full_nm in hessians:
                    H = hessians[full_nm]
                    if H.shape[0] * H.shape[1] == hidden and H.shape[1] == bs:
                        diag = H.diagonal(dim1=-2, dim2=-1).reshape(-1).float()
                        importance_consumer += diag * col_stat
                    else:
                        importance_consumer += col_stat
                else:
                    importance_consumer += col_stat
                del w, w_f, col_stat
            if w_shape[0] == hidden:
                w = _layer_dense_weight(model, full_nm)
                w_f = w.detach().float()
                row_stat = w_f.pow(2).sum(1).cpu()
                importance_producer += row_stat
                del w, w_f, row_stat

    # MoE packed expert + router contribution to importance
    for full_name, parent, attr_name, param, role, hidden_axis in _iter_moe_packed_targets(model, hidden):
        w = param.data.detach().float()
        if role == "consumer":
            non_hidden_axes = tuple(a for a in range(w.dim()) if a != hidden_axis)
            col_norm_sq = w.pow(2).sum(dim=non_hidden_axes).cpu()
            if col_norm_sq.shape[0] == hidden:
                importance_consumer += col_norm_sq
        elif role == "producer":
            non_hidden_axes = tuple(a for a in range(w.dim()) if a != hidden_axis)
            row_norm_sq = w.pow(2).sum(dim=non_hidden_axes).cpu()
            if row_norm_sq.shape[0] == hidden:
                importance_producer += row_norm_sq

    importance = importance_consumer + 0.5 * importance_producer

    n_groups = hidden // bs
    importance_2d = importance.reshape(n_groups, bs)
    global_perm_cpu, local_perm_cpu = _within_block_hessian_permutation(
        importance_2d, bs=bs, quarter=quarter,
    )

    def _apply_col(mod):
        if isinstance(mod, NVFP4PackedLinear):
            _packed_permute_cols(mod, global_perm_cpu)
            return
        w = mod.weight.data
        gp = global_perm_cpu.to(w.device)
        mod.weight.data.copy_(w[:, gp].contiguous())

    def _apply_row(mod):
        if isinstance(mod, NVFP4PackedLinear):
            _packed_permute_rows(mod, global_perm_cpu)
            return
        w = mod.weight.data
        gp = global_perm_cpu.to(w.device)
        mod.weight.data.copy_(w[gp, :].contiguous())

    def _apply_vec(mod):
        w = mod.weight.data
        gp = global_perm_cpu.to(w.device)
        mod.weight.data.copy_(w[gp].contiguous())

    permuted_data_ptrs = set()

    def _apply_col_dedup(mod):
        ptr = _linear_like_ptr(mod)
        if ptr in permuted_data_ptrs:
            return False
        _apply_col(mod)
        permuted_data_ptrs.add(ptr)
        return True

    def _apply_row_dedup(mod):
        ptr = _linear_like_ptr(mod)
        if ptr in permuted_data_ptrs:
            return False
        _apply_row(mod)
        permuted_data_ptrs.add(ptr)
        return True

    def _apply_vec_dedup(mod):
        ptr = mod.weight.data_ptr()
        if ptr in permuted_data_ptrs:
            return False
        _apply_vec(mod)
        permuted_data_ptrs.add(ptr)
        return True

    n_touched = 0
    for layer_idx in range(n_layers):
        prefix, layer_mod = _layer_modules(layer_idx)
        if layer_mod is None:
            continue
        for sub_name, sub_mod in layer_mod.named_modules():
            full_nm = f"{prefix}.{sub_name}" if sub_name else prefix
            if _is_linear_like_module(sub_mod):
                w_shape = _linear_like_shape(sub_mod)
                producer_only = _is_producer_only(sub_name)
                if w_shape[1] == hidden and not producer_only:
                    if _apply_col_dedup(sub_mod):
                        n_touched += 1
                        if full_nm in hessians:
                            hessians[full_nm] = _permute_hessian_blocks(
                                hessians[full_nm], local_perm_cpu
                            )
                if w_shape[0] == hidden:
                    if _apply_row_dedup(sub_mod):
                        n_touched += 1
            elif hasattr(sub_mod, "weight") and getattr(sub_mod, "weight", None) is not None:
                w = sub_mod.weight.data
                if w.dim() == 1 and w.shape[0] == hidden:
                    _apply_vec_dedup(sub_mod)

    # Embeddings, lm_head, and final norm. Tied weights (embed.weight is
    # lm_head.weight) and shared norms are handled via the data_ptr dedup set.
    # Add NemotronH paths (`backbone.embed_tokens`, `backbone.norm_f`) — without
    # them the residual permutation is applied to packed Linear blocks but NOT
    # to the embed/lm_head/final norm, which scrambles every token's logits.
    for nm in ("model.embed_tokens", "backbone.embed_tokens", "lm_head"):
        try:
            mod = gm(model, nm)
        except AttributeError:
            continue
        w = mod.weight.data
        if w.dim() == 2 and w.shape[1] == hidden:
            _apply_col_dedup(mod)
        if nm in hessians:
            hessians[nm] = _permute_hessian_blocks(hessians[nm], local_perm_cpu)

    for nm in ("model.norm", "backbone.norm_f", "backbone.norm"):
        try:
            _apply_vec_dedup(gm(model, nm))
        except AttributeError:
            continue

    # MoE packed expert + router permutation along the hidden axis
    n_moe_touched = 0
    gp_long = global_perm_cpu
    for full_name, parent, attr_name, param, role, hidden_axis in _iter_moe_packed_targets(model, hidden):
        ptr = param.data.data_ptr()
        if ptr in permuted_data_ptrs:
            continue
        gp = gp_long.to(param.device)
        new_data = torch.index_select(param.data, hidden_axis, gp).contiguous()
        param.data.copy_(new_data)
        permuted_data_ptrs.add(ptr)
        n_moe_touched += 1
    if n_moe_touched:
        n_touched += n_moe_touched

    return global_perm_cpu, n_touched


def _structure_aware_hoss_scales(flat, hp, absmax, fa, fm, fc, mf,
                                 quarter, max_per_quarter,
                                 multipliers=(0.45, 0.50, 0.55, 0.60, 0.65,
                                              0.70, 0.75, 0.80, 0.85, 0.90,
                                              0.95, 1.00),
                                 psro_aware=False):
    """Per-block scale that minimizes error after a simulated 1:Q collapse.

    When ``psro_aware=True``, the scoring metric is E_psro = Σ h_i w_i² − R,
    the minimum H-weighted error after PSRO scale re-optimization (where
    R = (Σ h_i w_i r_i)² / (Σ h_i r_i²) and r is the normalized code vector).
    Otherwise falls back to diagonal H-weighted MSE against the ORIGINAL
    (unclipped) flat so clipping cost is accounted for.
    """
    nf, bs = flat.shape
    dev = flat.device
    best_scales = absmax.clone()
    best_score = torch.full((nf,), float('inf'), device=dev)

    if psro_aware:
        hw2 = (hp * flat.pow(2)).sum(1)

    for mult in multipliers:
        s_c = absmax * mult
        flat_c = torch.clamp(flat, min=-s_c, max=s_c)
        sg_c = flat_c.sign(); sg_c[sg_c == 0] = 1.0
        mg_c = flat_c.abs() / s_c.clamp(min=1e-12) * 6
        idx_c, _ = qn_chunked(mg_c, fa)
        cats_c = fc[idx_c.long()]
        is_m1_c = (cats_c == 2)

        m0_idx_c, _ = qn_chunked(mg_c, fm)

        idx_out = idx_c.clone()
        for qs in range(0, bs, quarter):
            qe = qs + quarter
            q_m1 = is_m1_c[:, qs:qe]
            q_m1c = q_m1.sum(1)
            viol = (q_m1c > max_per_quarter)
            if not viol.any():
                continue
            vs = fa[idx_out[:, qs:qe].long()]
            val_m0 = fm[m0_idx_c[:, qs:qe]]
            cost = ((vs - val_m0) * s_c / 6).pow(2) * hp[:, qs:qe]
            cost[~q_m1] = float('inf')
            sort_c, sort_p = cost[viol].sort(dim=1)
            isf = sort_c < float('inf')
            cf = isf.cumsum(dim=1)
            excess = (q_m1c[viol] - max_per_quarter).unsqueeze(1)
            should = isf & (cf <= excess)
            ent = should.nonzero(as_tuple=False)
            if ent.shape[0] > 0:
                viol_idx = viol.nonzero(as_tuple=True)[0]
                blk_i = viol_idx[ent[:, 0]]
                pos_in_q = sort_p[ent[:, 0], ent[:, 1]]
                abs_pos = qs + pos_in_q
                idx_out[blk_i, abs_pos] = mf[m0_idx_c[blk_i, abs_pos]]

        if psro_aware:
            r = sg_c * fa[idx_out.long()] / 6
            num = (hp * flat * r).sum(1)
            den = (hp * r.pow(2)).sum(1)
            R = num.pow(2) / den.clamp(min=1e-30)
            score = hw2 - R
            improve = score < best_score
            best_scales = torch.where(improve.unsqueeze(1), s_c, best_scales)
            best_score = torch.where(improve, score, best_score)
            del flat_c, sg_c, mg_c, idx_c, cats_c, is_m1_c, m0_idx_c, idx_out, r, num, den, R, score
        else:
            dq = sg_c * fa[idx_out.long()] / 6 * s_c
            residual = flat - dq
            score = (residual.pow(2) * hp).sum(1)
            improve = score < best_score
            best_scales = torch.where(improve.unsqueeze(1), s_c, best_scales)
            best_score = torch.where(improve, score, best_score)
            del flat_c, sg_c, mg_c, idx_c, cats_c, is_m1_c, m0_idx_c, idx_out, dq, residual, score

    return best_scales


def _stabilize_psro_scale(candidate, fallback, absmax):
    lower = absmax / 16.0
    upper = absmax * 16.0
    valid = torch.isfinite(candidate) & (candidate >= lower) & (candidate <= upper)
    return torch.where(valid, candidate, fallback).clamp(min=1e-12)


def enforce_quarter_structured(W, max_per_quarter=1, bs=BLOCK_SIZE, quarter=4,
                               n_swap=15, H_blocks=None, structured_hoss=True,
                               max_nf=30_000_000, use_psro=False,
                               hoss_points=12, psro_hoss=False,
                               recode_cost_mode="diagonal",
                               recode_trace=None,
                               trace_name=None,
                               trace_role=None,
                               shift_refine=False, mul_refine=False,
                               code_refine=False, code_refine_passes=1,
                               scr_passes=10, hess_damp=0.0,
                               use_fullh_psro=True,
                               fullh_refine=False,
                               use_fp8_scale_aware=False,
                               structural_search="swap",
                               exact_refine_frac=0.0,
                               exact_refine_max_blocks=0,
                               exact_refine_topk=2,
                               act_refine_frac=0.0,
                               act_refine_max_blocks=0,
                               act_refine_topk=2,
                               X_samples=None,
                               act_refine_match_raw=False,
                               act_refine_quant=None,
                               act_refine_bits=8,
                               act_refine_block_size=16):
    """Enforce structured 1:Q sparsity on SHIFT+ADD codes.

    Each quarter of `quarter` elements within a `bs`-element block may contain
    at most `max_per_quarter` SHIFT+ADD codes. 0.5 is SHIFT and is not counted.

    Pipeline: HOSS scale search → cost-ranked greedy collapse →
    structural search → PSRO scale re-optimization → SCR shift-code
    coordinate refinement → final write-back.

    `max_nf` guards against OOM on very large layers: if the block count
    exceeds this, the layer is returned unchanged.
    """
    if max_per_quarter is None or max_per_quarter >= quarter:
        return W, None

    dev = W.device
    fa, fm, fc, mf = FP4V.to(dev), FP4M.to(dev), FP4C.to(dev), M0F.to(dev)
    out_f, in_f = W.shape
    ng = in_f // bs; nu = ng * bs
    n_quarters = bs // quarter
    if ng == 0:
        return W, None

    nf_estimate = out_f * ng
    if max_nf is not None and nf_estimate > max_nf:
        return W, None

    runtime_config = _sms_runtime_config()
    fp8_final_reround = runtime_config["fp8_final_reround"]

    def _fp8_round_combined_scale(sc_in):
        """Round combined PSRO scale to the deployable NVFP4 FP8 scale grid."""
        from .utils.nvfp4 import _quantize_scale_to_fp8
        sc_save = (sc_in / 6).reshape(out_f, ng)
        fp8_s, scale2 = _quantize_scale_to_fp8(sc_save)
        return (fp8_s.float() * scale2.float() * 6).reshape(nf, 1).clamp(min=1e-12)

    # Hessian diagonal weights
    if H_blocks is not None and H_blocks.dim() == 3:
        hd = H_blocks.diagonal(dim1=-2, dim2=-1)
    else:
        hd = torch.ones(max(ng, 1), bs, device=dev)

    Wo = W.clone()
    flat = Wo[:, :nu].float().reshape(-1, bs); nf = flat.shape[0]
    hp = hd.unsqueeze(0).expand(out_f, -1, -1).reshape(nf, bs)
    if hess_damp > 0:
        hp = hp + hess_damp * hp.mean()
    absmax = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
    H_for_hoss = H_blocks if (H_blocks is not None and H_blocks.dim() == 3) else None
    g_idx_all = torch.arange(nf, device=dev) % ng
    # HOSS sweep allocates per-multiplier scratch tensors of size O(nf * bs).
    # For very large layers (e.g. lm_head on 30B+ models) this exceeds available
    # VRAM. Fall back to absmax in that case — structural enforcement still runs.
    HOSS_NF_LIMIT = 20_000_000
    use_hoss = structured_hoss and nf <= HOSS_NF_LIMIT
    if use_hoss:
        # Default: 12-pt grid (preserves quality). NVFP4_HOSS_FAST=1 → 6-pt
        # (~15% faster enforce, ~2% mean rel diff in output — quality risk
        # if PPL/Acc are tight).
        if runtime_config["nvfp4_hoss_fast"]:
            _BASE_MULTS = (0.45, 0.55, 0.65, 0.75, 0.85, 1.00)
        else:
            _BASE_MULTS = (0.45, 0.50, 0.55, 0.60, 0.65,
                           0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
        hoss_max_mult = runtime_config["hoss_max_mult"]
        if hoss_max_mult > 1.0:
            extra_step = runtime_config["hoss_extra_step"]
            extra_step = max(extra_step, 1e-3)
            extra = []
            cur = 1.0 + extra_step
            while cur <= hoss_max_mult + 1e-9:
                extra.append(round(cur, 4))
                cur += extra_step
            _BASE_MULTS = tuple(sorted(set(_BASE_MULTS + tuple(extra))))
        if 0 < hoss_points < len(_BASE_MULTS):
            if hoss_points == 1:
                hoss_mults = (1.0,)
            else:
                sel = torch.linspace(0, len(_BASE_MULTS) - 1, hoss_points)
                sel = sel.round().long().unique().tolist()
                hoss_mults = tuple(_BASE_MULTS[int(i)] for i in sel)
                if len(hoss_mults) < hoss_points and _BASE_MULTS[-1] not in hoss_mults:
                    hoss_mults = tuple(list(hoss_mults) + [_BASE_MULTS[-1]])
        elif hoss_points > 12:
            pts = set(_BASE_MULTS)
            n_inter = max((hoss_points - 12) // 11, 1)
            for i in range(len(_BASE_MULTS) - 1):
                lo, hi = _BASE_MULTS[i], _BASE_MULTS[i + 1]
                for j in range(1, n_inter + 1):
                    pts.add(round(lo + j * (hi - lo) / (n_inter + 1), 4))
            hoss_mults = tuple(sorted(pts))
        else:
            hoss_mults = _BASE_MULTS
        sc = _structure_aware_hoss_scales(
            flat, hp, absmax, fa, fm, fc, mf,
            quarter=quarter, max_per_quarter=max_per_quarter,
            psro_aware=psro_hoss,
            multipliers=hoss_mults,
        )
        if use_psro:
            flat_orig = flat
        flat = torch.clamp(flat, min=-sc, max=sc)
        Wo[:, :nu] = flat.reshape(out_f, nu).to(W.dtype)
    else:
        sc = absmax
        if use_psro:
            flat_orig = flat
    trace_sc = sc.detach().clone() if recode_trace is not None else None
    sg = flat.sign(); sg[sg == 0] = 1.0
    mg = flat.abs() / sc * 6
    idx, _ = qn_chunked(mg, fa)

    # Nearest SHIFT-compatible code for each position.
    m0_idx, _ = qn_chunked(mg, fm)
    orig_idx = idx.clone()

    cats = fc[idx.long()]
    is_m1 = (cats == 2)

    collapse_mask = torch.zeros(nf, bs, dtype=torch.bool, device=dev)
    # Diagonal-Hessian greedy collapse: within each violating quarter, collapse
    # the SHIFT+ADD positions with the smallest H-weighted collapse cost to
    # SHIFT-compatible codes.
    for qs in range(0, bs, quarter):
        qe = qs + quarter
        q_m1 = is_m1[:, qs:qe]
        q_m1c = q_m1.sum(1)
        viol = (q_m1c > max_per_quarter)
        if not viol.any():
            continue
        vs = fa[idx[:, qs:qe].long()]
        val_m0 = fm[m0_idx[:, qs:qe]]
        delta2 = ((vs - val_m0) * sc / 6).pow(2)
        if recode_cost_mode == "diagonal":
            cost = delta2 * hp[:, qs:qe]
        elif recode_cost_mode == "magnitude":
            cost = delta2
        elif recode_cost_mode == "uniform":
            cost = torch.zeros_like(delta2)
        else:
            raise ValueError(f"Unknown recode_cost_mode: {recode_cost_mode}")
        cost[~q_m1] = float('inf')
        sc2, sp = cost[viol].sort(dim=1)
        isf = sc2 < float('inf'); cf = isf.cumsum(dim=1)
        excess = (q_m1c[viol] - max_per_quarter).unsqueeze(1)
        should = isf & (cf <= excess)
        ent = should.nonzero(as_tuple=False)
        if ent.shape[0] > 0:
            viol_idx = viol.nonzero(as_tuple=True)[0]
            block_idx = viol_idx[ent[:, 0]]
            pos_in_q = sp[ent[:, 0], ent[:, 1]]
            abs_pos = qs + pos_in_q
            collapse_mask[block_idx, abs_pos] = True
            idx[block_idx, abs_pos] = mf[m0_idx[block_idx, abs_pos]]

    H_dev = H_for_hoss.to(dev) if H_for_hoss is not None else None

    if structural_search == "lane_diag":
        flat_ref = flat_orig if use_psro else flat
        _lane_diag_structural_refine(
            idx, m0_idx, sg, flat_ref, hp, fa, fc, mf,
            quarter=quarter, max_per_quarter=max_per_quarter,
        )
    elif structural_search in ("lane_fullh", "lane_fullh_wide"):
        flat_ref = flat_orig if use_psro else flat
        if H_dev is not None:
            _lane_fullh_structural_refine(
                idx, m0_idx, sg, mg, flat_ref, H_dev, ng, fa, fm, fc, mf,
                quarter=quarter, max_per_quarter=max_per_quarter,
                hess_damp=hess_damp,
                shift_topk=(2 if structural_search == "lane_fullh_wide" else 1),
            )
        else:
            _lane_diag_structural_refine(
                idx, m0_idx, sg, flat_ref, hp, fa, fc, mf,
                quarter=quarter, max_per_quarter=max_per_quarter,
            )
    else:
        # FHSA cross-quarter swap with incremental full-block Hessian scoring.
        # When the full block Hessian H is available, the swap delta is computed as:
        #   delta = 2 d^T H e + d^T H d  (rank-2 incremental update)
        # where d is non-zero only at the two swapped positions. This is both
        # faster (O(1) per block vs O(bs) for diagonal) and more accurate.
        qp_all = sg * fa[idx.long()] / 6 * sc
        e_all = flat - qp_all
        del qp_all

        if H_dev is not None:
            e3 = e_all.reshape(out_f, ng, bs)
            He = torch.einsum('gij,rgj->rgi', H_dev, e3).reshape(nf, bs)
            cur_err = (e_all * He).sum(1)
            del e3
        else:
            He = None
            cur_err = (e_all.pow(2) * hp).sum(1)

        was_m1 = (fc[orig_idx.long()] == 2)
        was_collapsed = was_m1 & collapse_mask

        for si in range(n_swap):
            improved = 0
            is_m1_now = (fc[idx.long()] == 2)
            for kp in range(bs):
                for cp in range(bs):
                    if kp == cp:
                        continue
                    kp_q = kp // quarter
                    cp_q = cp // quarter
                    can = is_m1_now[:, kp] & was_collapsed[:, cp]
                    if not can.any():
                        continue
                    if kp_q != cp_q:
                        cp_qs = cp_q * quarter
                        cp_m1c = is_m1_now[can][:, cp_qs:cp_qs+quarter].sum(1)
                        can_sub = (cp_m1c < max_per_quarter)
                        if not can_sub.any():
                            continue
                        can_idx = can.nonzero(as_tuple=True)[0]
                        can_filtered = can_idx[can_sub[:len(can_idx)]] if len(can_sub) >= len(can_idx) else can_idx[:0]
                        if len(can_filtered) == 0:
                            continue
                        aff = can_filtered
                    else:
                        aff = can.nonzero(as_tuple=True)[0]

                    if len(aff) > 1_000_000:
                        aff = aff[torch.randperm(len(aff), device=dev)[:1_000_000]]

                    new_idx_kp = mf[m0_idx[aff, kp]]
                    new_idx_cp = orig_idx[aff, cp]

                    if He is not None:
                        # Incremental full-H delta: O(1) per block
                        old_q_kp = sg[aff, kp] * fa[idx[aff, kp].long()] / 6 * sc[aff, 0]
                        new_q_kp = sg[aff, kp] * fa[new_idx_kp.long()] / 6 * sc[aff, 0]
                        old_q_cp = sg[aff, cp] * fa[idx[aff, cp].long()] / 6 * sc[aff, 0]
                        new_q_cp = sg[aff, cp] * fa[new_idx_cp.long()] / 6 * sc[aff, 0]
                        d_kp = old_q_kp - new_q_kp
                        d_cp = old_q_cp - new_q_cp

                        g_aff = g_idx_all[aff]
                        H_kk = H_dev[g_aff, kp, kp]
                        H_cc = H_dev[g_aff, cp, cp]
                        H_kc = H_dev[g_aff, kp, cp]
                        delta = (2 * (d_kp * He[aff, kp] + d_cp * He[aff, cp])
                                 + d_kp.pow(2) * H_kk
                                 + 2 * d_kp * d_cp * H_kc
                                 + d_cp.pow(2) * H_cc)
                        ne = cur_err[aff] + delta
                    else:
                        # Diagonal fallback
                        ni = idx[aff].clone()
                        ni[:, kp] = new_idx_kp
                        ni[:, cp] = new_idx_cp
                        qp = sg[aff] * fa[ni.long()] / 6 * sc[aff]
                        ne = ((flat[aff] - qp).pow(2) * hp[aff]).sum(1)
                        del ni, qp

                    better = ne < cur_err[aff]
                    if better.any():
                        ii = aff[better]
                        idx[ii, kp] = new_idx_kp[better]
                        idx[ii, cp] = new_idx_cp[better]
                        cur_err[ii] = ne[better]
                        collapse_mask[ii, kp] = True
                        collapse_mask[ii, cp] = False
                        was_collapsed[ii, kp] = True
                        was_collapsed[ii, cp] = False
                        is_m1_now = (fc[idx.long()] == 2)
                        improved += better.sum().item()

                        if He is not None:
                            d_kp_ii = d_kp[better]
                            d_cp_ii = d_cp[better]
                            e_all[ii, kp] += d_kp_ii
                            e_all[ii, cp] += d_cp_ii
                            g_ii = g_idx_all[ii]
                            He[ii] += (H_dev[g_ii, :, kp] * d_kp_ii.unsqueeze(1)
                                     + H_dev[g_ii, :, cp] * d_cp_ii.unsqueeze(1))
                    del ne
            if improved == 0:
                break
        del cur_err, e_all, was_collapsed, was_m1
        if He is not None:
            del He

    # ── PSRO + SCR ──────────────────────────────────────────────────────
    # PSRO: closed-form Hessian-weighted LS scale for the final code
    # assignment.  SCR: coordinate-descent over non-SHIFT+ADD positions.
    #
    # Full-H PSRO (use_fullh_psro=True, default): solve the exact block
    # quadratic s* = (r^T H w) / (r^T H r), using the same 16×16 H used
    # by the swap search. Diagonal-H PSRO is the approximation that
    # ignores off-diagonal input correlations within the block.
    #
    # Tikhonov damping on the full H: H_d = H + λ·tr(H)/bs·I. This
    # matches the diag-case rule `hp + λ·mean(hp)` in scale.
    use_full_h = use_psro and use_fullh_psro and (H_dev is not None)
    H_psro = None
    if use_full_h:
        H_psro = H_dev
        if hess_damp > 0:
            diag_mean = H_psro.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # [ng]
            eye_bs = torch.eye(bs, device=dev, dtype=H_psro.dtype)
            H_psro = H_psro + (hess_damp * diag_mean).view(-1, 1, 1) * eye_bs
    if use_psro:
        r = sg * fa[idx.long()] / 6                       # [nf, bs]
        if use_full_h:
            # Hr[r_out, g, i] = sum_j H[g, i, j] * r_block[r_out, g, j]
            r3 = r.reshape(out_f, ng, bs)
            Hr = torch.einsum('gij,rgj->rgi', H_psro, r3).reshape(nf, bs)
            num = (flat_orig * Hr).sum(1, keepdim=True)    # [nf, 1]
            den = (r * Hr).sum(1, keepdim=True)            # [nf, 1]
            del r3, Hr
        else:
            num = (hp * flat_orig * r).sum(1, keepdim=True)
            den = (hp * r.pow(2)).sum(1, keepdim=True)
        valid = den.abs() > 1e-30
        candidate_sc = torch.where(valid, num / den, sc)
        sc = _stabilize_psro_scale(candidate_sc, sc, absmax)
        del candidate_sc
        del r, num, den, valid

        # FP8-scale-aware rounding: the save path will quantize block scale
        # (sc / 6) to FP8 e4m3 with a per-tensor scale2. The PSRO FP32
        # optimum is then rounded at save time, introducing scale mismatch
        # between the codes (optimized for FP32 sc) and the actually-loaded
        # scale. Rounding sc to the FP8 grid BEFORE the subsequent SCR
        # passes lets codes compensate for the true deployable scale.
        if use_fp8_scale_aware:
            sc = _fp8_round_combined_scale(sc)

    # ── SCR + SACR (SHIFT+ADD-Code Refinement) ──
    # SCR walks non-SHIFT+ADD positions and searches over FP4M =
    # {0,0.5,1,2,4}/6. SACR walks SHIFT+ADD positions and searches over the
    # SHIFT+ADD code set {1.5,3,6}/6 (indices 3,5,7 in FP4V). Both optimize the
    # same projection ratio R and preserve the 1:Q structural constraint
    # because neither flips a position's SHIFT+ADD/non-SHIFT+ADD category.
    if (shift_refine or mul_refine) and use_psro:
        # Category-preserving coordinate masks per position.
        cat_now = fc[idx.long()]
        is_nonmul = (cat_now != 2)
        is_mul    = (cat_now == 2)
        # SHIFT+ADD FP4V indices (1.5, 3, 6). 0.5 is SHIFT.
        mul_f = torch.tensor([3, 5, 7], dtype=torch.long, device=dev)

        # Diagonal SCR/SACR optimizes a cheap approximation to the same
        # projection-ratio objective used by PSRO. With full-H enabled, the
        # exact block objective often matters for 1:8 because only one
        # SHIFT+ADD lane remains per half-block.
        use_full_h_refine = bool(fullh_refine and use_full_h)
        Hx_ref = None
        Hdiag_ref = None
        if use_full_h_refine:
            x3 = flat_orig.reshape(out_f, ng, bs)
            Hx_ref = torch.einsum('gij,rgj->rgi', H_psro, x3).reshape(nf, bs)
            Hdiag_ref = H_psro.diagonal(dim1=-2, dim2=-1)
            del x3

        scr_max_passes = scr_passes
        for scr_pass in range(scr_max_passes):
            r = sg * fa[idx.long()] / 6
            if use_full_h_refine:
                r3 = r.reshape(out_f, ng, bs)
                Hr_ref = torch.einsum('gij,rgj->rgi', H_psro, r3).reshape(nf, bs)
                num_blk = (r * Hx_ref).sum(1)
                den_blk = (r * Hr_ref).sum(1)
                del r3
            else:
                Hr_ref = None
                num_blk = (hp * flat_orig * r).sum(1)
                den_blk = (hp * r.pow(2)).sum(1)
            n_changed_scr = 0

            def _refine_axis(j, active_mask, code_indices):
                """Coordinate descent over one block position."""
                if not active_mask.any():
                    return 0
                nonlocal idx, r, num_blk, den_blk, Hr_ref
                r_j_old = r[:, j]
                best_code_j = idx[:, j].clone()
                best_R_j = num_blk.pow(2) / den_blk.clamp(min=1e-30)

                if use_full_h_refine:
                    hx_j = Hx_ref[:, j]
                    hr_j = Hr_ref[:, j]
                    h_jj = Hdiag_ref[g_idx_all, j]
                    for c_fpv in code_indices:
                        r_j_new = sg[:, j] * fa[c_fpv] / 6
                        delta = r_j_new - r_j_old
                        new_num = num_blk + delta * hx_j
                        new_den = (den_blk + 2 * delta * hr_j
                                   + delta.pow(2) * h_jj).clamp(min=1e-30)
                        new_R = new_num.pow(2) / new_den
                        improve = active_mask & (new_R > best_R_j)
                        if improve.any():
                            best_code_j[improve] = c_fpv
                            best_R_j[improve] = new_R[improve]
                else:
                    hw_j = hp[:, j] * flat_orig[:, j]
                    h_j  = hp[:, j]
                    num_rest = num_blk - hw_j * r_j_old
                    den_rest = den_blk - h_j * r_j_old.pow(2)
                    for c_fpv in code_indices:
                        r_j_new = sg[:, j] * fa[c_fpv] / 6
                        new_num = num_rest + hw_j * r_j_new
                        new_den = (den_rest + h_j * r_j_new.pow(2)).clamp(min=1e-30)
                        new_R = new_num.pow(2) / new_den
                        improve = active_mask & (new_R > best_R_j)
                        if improve.any():
                            best_code_j[improve] = c_fpv
                            best_R_j[improve] = new_R[improve]
                changed_j = (best_code_j != idx[:, j])
                n = int(changed_j.sum().item())
                if n > 0:
                    idx[changed_j, j] = best_code_j[changed_j]
                    r_j_final = sg[:, j] * fa[idx[:, j].long()] / 6
                    if use_full_h_refine:
                        delta_final = r_j_final - r_j_old
                        num_blk = num_blk + delta_final * hx_j
                        den_blk = (den_blk + 2 * delta_final * hr_j
                                   + delta_final.pow(2) * h_jj).clamp(min=1e-30)
                        changed_idx = changed_j.nonzero(as_tuple=True)[0]
                        Hr_ref[changed_idx] += (
                            H_psro[g_idx_all[changed_idx], :, j]
                            * delta_final[changed_idx].unsqueeze(1)
                        )
                    else:
                        num_blk = num_rest + hw_j * r_j_final
                        den_blk = den_rest + h_j * r_j_final.pow(2)
                    r[:, j] = r_j_final
                return n

            for j in range(bs):
                if shift_refine:
                    n_changed_scr += _refine_axis(j, is_nonmul[:, j],
                                                  [mf[c].long() for c in range(mf.numel())])
                if mul_refine:
                    n_changed_scr += _refine_axis(j, is_mul[:, j],
                                                  [mul_f[c] for c in range(mul_f.numel())])

            del r, num_blk, den_blk
            if Hr_ref is not None:
                del Hr_ref
            if n_changed_scr == 0:
                break
            # Re-PSRO after a pass (full-H when available, diag otherwise)
            r = sg * fa[idx.long()] / 6
            if use_full_h:
                r3 = r.reshape(out_f, ng, bs)
                Hr = torch.einsum('gij,rgj->rgi', H_psro, r3).reshape(nf, bs)
                num = (flat_orig * Hr).sum(1, keepdim=True)
                den = (r * Hr).sum(1, keepdim=True)
                del r3, Hr
            else:
                num = (hp * flat_orig * r).sum(1, keepdim=True)
                den = (hp * r.pow(2)).sum(1, keepdim=True)
            v = den.abs() > 1e-30
            candidate_sc = torch.where(v, num / den, sc)
            sc = _stabilize_psro_scale(candidate_sc, sc, absmax)
            del candidate_sc
            if fp8_final_reround and use_fp8_scale_aware:
                sc = _fp8_round_combined_scale(sc)
            del r, num, den, v
        if Hx_ref is not None:
            del Hx_ref, Hdiag_ref
        del is_nonmul, is_mul, cat_now, mul_f

    # Category-changing FP4 codepoint refinement.
    #
    # SCR/SACR above preserves the SHIFT vs SHIFT+ADD assignment.  This pass
    # opens the full FP4 codebook at each position and only enforces the 1:Q
    # structural count, then re-solves the PSRO scale after each pass.  It is a
    # direct test of whether local codepoint re-optimization helps beyond the
    # conservative swap + category-preserving refinement path.
    if code_refine and use_psro:
        all_codes = torch.arange(fa.numel(), dtype=torch.long, device=dev)
        all_is_m1 = (fc[all_codes] == 2).long()
        use_full_h_refine = bool(use_full_h)
        Hx_ref = None
        Hdiag_ref = None
        if use_full_h_refine:
            x3 = flat_orig.reshape(out_f, ng, bs)
            Hx_ref = torch.einsum('gij,rgj->rgi', H_psro, x3).reshape(nf, bs)
            Hdiag_ref = H_psro.diagonal(dim1=-2, dim2=-1)
            del x3

        max_passes = max(1, int(code_refine_passes))
        for cr_pass in range(max_passes):
            r = sg * fa[idx.long()] / 6
            if use_full_h_refine:
                r3 = r.reshape(out_f, ng, bs)
                Hr_ref = torch.einsum('gij,rgj->rgi', H_psro, r3).reshape(nf, bs)
                num_blk = (r * Hx_ref).sum(1)
                den_blk = (r * Hr_ref).sum(1)
                del r3
            else:
                Hr_ref = None
                num_blk = (hp * flat_orig * r).sum(1)
                den_blk = (hp * r.pow(2)).sum(1)

            changed_total = 0
            for j in range(bs):
                qs = (j // quarter) * quarter
                qe = qs + quarter
                cats_q = fc[idx[:, qs:qe].long()]
                q_m1c = (cats_q == 2).sum(1).long()
                cur_is_m1 = (fc[idx[:, j].long()] == 2).long()
                r_j_old = r[:, j]
                best_code = idx[:, j].clone()
                best_R = num_blk.pow(2) / den_blk.clamp(min=1e-30)

                if use_full_h_refine:
                    hx_j = Hx_ref[:, j]
                    hr_j = Hr_ref[:, j]
                    h_jj = Hdiag_ref[g_idx_all, j]
                    for c in all_codes:
                        legal = (q_m1c - cur_is_m1 + all_is_m1[c]) <= max_per_quarter
                        if not legal.any():
                            continue
                        r_j_new = sg[:, j] * fa[c] / 6
                        delta = r_j_new - r_j_old
                        new_num = num_blk + delta * hx_j
                        new_den = (den_blk + 2.0 * delta * hr_j
                                   + delta.pow(2) * h_jj).clamp(min=1e-30)
                        new_R = new_num.pow(2) / new_den
                        improve = legal & (new_R > best_R)
                        if improve.any():
                            best_code[improve] = c
                            best_R[improve] = new_R[improve]
                        del legal, r_j_new, delta, new_num, new_den, new_R, improve
                else:
                    hw_j = hp[:, j] * flat_orig[:, j]
                    h_j = hp[:, j]
                    num_rest = num_blk - hw_j * r_j_old
                    den_rest = den_blk - h_j * r_j_old.pow(2)
                    for c in all_codes:
                        legal = (q_m1c - cur_is_m1 + all_is_m1[c]) <= max_per_quarter
                        if not legal.any():
                            continue
                        r_j_new = sg[:, j] * fa[c] / 6
                        new_num = num_rest + hw_j * r_j_new
                        new_den = (den_rest + h_j * r_j_new.pow(2)).clamp(min=1e-30)
                        new_R = new_num.pow(2) / new_den
                        improve = legal & (new_R > best_R)
                        if improve.any():
                            best_code[improve] = c
                            best_R[improve] = new_R[improve]
                        del legal, r_j_new, new_num, new_den, new_R, improve

                changed = best_code != idx[:, j]
                n_changed = int(changed.sum().item())
                if n_changed > 0:
                    idx[changed, j] = best_code[changed]
                    r_j_final = sg[:, j] * fa[idx[:, j].long()] / 6
                    if use_full_h_refine:
                        delta_final = r_j_final - r_j_old
                        num_blk = num_blk + delta_final * hx_j
                        den_blk = (den_blk + 2.0 * delta_final * hr_j
                                   + delta_final.pow(2) * h_jj).clamp(min=1e-30)
                        changed_idx = changed.nonzero(as_tuple=True)[0]
                        Hr_ref[changed_idx] += (
                            H_psro[g_idx_all[changed_idx], :, j]
                            * delta_final[changed_idx].unsqueeze(1)
                        )
                        del delta_final, changed_idx
                    else:
                        num_blk = num_rest + hw_j * r_j_final
                        den_blk = den_rest + h_j * r_j_final.pow(2)
                    r[:, j] = r_j_final
                    changed_total += n_changed
                    del r_j_final
                del cats_q, q_m1c, cur_is_m1, r_j_old, best_code, best_R, changed

            del r, num_blk, den_blk
            if Hr_ref is not None:
                del Hr_ref
            print(f"    [code-refine] pass {cr_pass + 1}: changed {changed_total} codes")
            if changed_total == 0:
                break

            r = sg * fa[idx.long()] / 6
            if use_full_h:
                r3 = r.reshape(out_f, ng, bs)
                Hr = torch.einsum('gij,rgj->rgi', H_psro, r3).reshape(nf, bs)
                num = (flat_orig * Hr).sum(1, keepdim=True)
                den = (r * Hr).sum(1, keepdim=True)
                del r3, Hr
            else:
                num = (hp * flat_orig * r).sum(1, keepdim=True)
                den = (hp * r.pow(2)).sum(1, keepdim=True)
            valid = den.abs() > 1e-30
            candidate_sc = torch.where(valid, num / den, sc)
            sc = _stabilize_psro_scale(candidate_sc, sc, absmax)
            del candidate_sc
            if fp8_final_reround and use_fp8_scale_aware:
                sc = _fp8_round_combined_scale(sc)
            del r, num, den, valid

        if Hx_ref is not None:
            del Hx_ref, Hdiag_ref
        del all_codes, all_is_m1

    # Reduced exact refinement for a small set of high-error blocks.
    #
    # This enumerates a 2-way candidate set per position:
    #   lane 0 = current post-SCR code
    #   lane 1 = locally best opposite-category code
    # and solves the exact 2^16 constrained block problem under the current
    # Hessian objective.  The scale is the closed-form PSRO optimum for each
    # enumerated code vector, so the 16 codepoints and 1 scale are optimized
    # jointly within this reduced search space.  It is intentionally limited to
    # high-error blocks because 65,536 states per block is too expensive to run
    # everywhere in a large model.
    if (use_psro and exact_refine_frac > 0.0 and exact_refine_max_blocks > 0
            and bs == BLOCK_SIZE):
        if exact_refine_topk != 2:
            print("    [exact-refine] only topk=2 is implemented; using topk=2")
        r_now = sg * fa[idx.long()] / 6
        q_now = r_now * sc
        resid = flat_orig - q_now
        if use_full_h:
            e3 = resid.reshape(out_f, ng, bs)
            He_now = torch.einsum('gij,rgj->rgi', H_psro, e3).reshape(nf, bs)
            err_now = (resid * He_now).sum(1)
            del e3, He_now
        else:
            err_now = (resid.pow(2) * hp).sum(1)
        del q_now, resid

        n_pick = min(int(max(1, round(nf * exact_refine_frac))),
                     int(exact_refine_max_blocks), int(nf))
        improved_exact = 0
        if n_pick > 0:
            sel = torch.topk(err_now, k=n_pick, largest=True).indices
            choices = _binary_choice_table(bs, dev)
            pos = torch.arange(bs, device=dev)
            nonmul_codes = torch.nonzero(fc != 2, as_tuple=True)[0].long()
            mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long()
            neg_inf = torch.tensor(float("-inf"), device=dev)
            eps = 1e-8
            for b_t in sel:
                b = int(b_t.item())
                w_b = flat_orig[b]
                sg_b = sg[b]
                cur_codes = idx[b].long()
                cur_cats = fc[cur_codes]
                g_b = int(g_idx_all[b].item())
                if use_full_h:
                    H_b = H_psro[g_b]
                    hdiag_b = H_b.diagonal()
                    Hx_b = torch.mv(H_b, w_b)
                else:
                    H_b = None
                    hdiag_b = hp[b]
                    Hx_b = None

                cand = torch.empty(bs, 2, device=dev, dtype=torch.long)
                cand[:, 0] = cur_codes
                for j in range(bs):
                    pool = nonmul_codes if int(cur_cats[j].item()) == 2 else mul_codes
                    vals = sg_b[j] * fa[pool] / 6 * sc[b, 0]
                    costs = (w_b[j] - vals).pow(2) * hdiag_b[j].clamp(min=0)
                    cand[j, 1] = pool[torch.argmin(costs)]

                codes = cand[pos.unsqueeze(0), choices]
                cats = fc[codes.long()]
                valid = torch.ones(codes.shape[0], dtype=torch.bool, device=dev)
                for qs in range(0, bs, quarter):
                    valid &= (cats[:, qs:qs + quarter] == 2).sum(1) <= max_per_quarter
                if not valid.any():
                    del cand, codes, cats, valid
                    continue

                r_states = sg_b.unsqueeze(0) * fa[codes.long()] / 6
                if use_full_h:
                    Hr_states = torch.matmul(r_states, H_b)
                    num = (r_states * Hx_b.unsqueeze(0)).sum(1)
                    den = (r_states * Hr_states).sum(1)
                    del Hr_states
                else:
                    num = (r_states * (hp[b] * w_b).unsqueeze(0)).sum(1)
                    den = (r_states.pow(2) * hp[b].unsqueeze(0)).sum(1)
                score = torch.where(valid & (den > 1e-30) & (num > 0),
                                    num.pow(2) / den.clamp(min=1e-30),
                                    neg_inf)
                best_score, best_i = torch.max(score, dim=0)

                cur_r = sg_b * fa[cur_codes] / 6
                if use_full_h:
                    cur_Hr = torch.mv(H_b, cur_r)
                    cur_num = (cur_r * Hx_b).sum()
                    cur_den = (cur_r * cur_Hr).sum()
                    del cur_Hr
                else:
                    cur_num = (cur_r * hp[b] * w_b).sum()
                    cur_den = (cur_r.pow(2) * hp[b]).sum()
                cur_score = cur_num.pow(2) / cur_den.clamp(min=1e-30)
                if best_score > cur_score * (1.0 + eps):
                    best_codes = codes[best_i].long()
                    idx[b] = best_codes
                    sc[b, 0] = (num[best_i] / den[best_i]).clamp(min=1e-12)
                    improved_exact += 1
                del cand, codes, cats, valid, r_states, num, den, score, cur_r
                if Hx_b is not None:
                    del Hx_b
            print(f"    [exact-refine] improved {improved_exact}/{n_pick} high-error blocks")
            del sel, choices, pos, nonmul_codes, mul_codes
        del r_now, err_now
        if fp8_final_reround and use_fp8_scale_aware:
            sc = _fp8_round_combined_scale(sc)

    # Activation-residual refinement for a small set of high-error blocks.
    #
    # Unlike the reduced exact search above, this scores candidates by the
    # sampled layer-output reconstruction residual with all other blocks in
    # the same output row held fixed:
    #
    #   min_s || (X(W-Q)^T)_row + X_g q_old - s X_g r_candidate ||^2
    #
    # The optimal scale `s` is closed-form for each candidate code vector.
    # This keeps the search block-local while accounting for cross-block
    # activation correlations through the current row residual.
    if (use_psro and act_refine_frac > 0.0 and act_refine_max_blocks > 0
            and X_samples is not None and bs == BLOCK_SIZE):
        if act_refine_topk != 2:
            print("    [act-refine] only topk=2 is implemented; using topk=2")
        if X_samples.dim() != 2 or X_samples.shape[1] < nu:
            print("    [act-refine] skipped: activation sample shape mismatch")
        else:
            X_raw_dev = X_samples[:, :nu].detach().float().to(dev)
            if X_raw_dev.shape[0] == 0:
                del X_raw_dev
            else:
                if act_refine_match_raw and act_refine_quant and act_refine_quant != "none":
                    X_dev = _maybe_quantize_refine_samples(
                        X_raw_dev,
                        act_quant=act_refine_quant,
                        bits=act_refine_bits,
                        block_size=act_refine_block_size,
                    ).detach().float()
                    X_target_dev = X_raw_dev
                else:
                    X_dev = X_raw_dev
                    X_target_dev = X_dev
                r_now = sg * fa[idx.long()] / 6
                q_now = r_now * sc
                act_diag_terms = None
                if act_refine_match_raw and act_refine_quant and act_refine_quant != "none":
                    # Select hot blocks by the same raw-target/quant-activation
                    # domain used by act-refine scoring.  This keeps the cheap
                    # diagonal selector, but prevents BFP/MX activation outlier
                    # blocks from being hidden by the raw Hessian proxy.
                    xr = X_target_dev[:, :nu]
                    xq = X_dev[:, :nu]
                    xr2 = xr.pow(2).mean(0).reshape(ng, bs)
                    xq2 = xq.pow(2).mean(0).reshape(ng, bs)
                    xrq = (xr * xq).mean(0).reshape(ng, bs)
                    xr2_b = xr2[g_idx_all]
                    xq2_b = xq2[g_idx_all]
                    xrq_b = xrq[g_idx_all]
                    err_now = (
                        flat_orig.pow(2) * xr2_b
                        + q_now.pow(2) * xq2_b
                        - 2.0 * flat_orig * q_now * xrq_b
                    ).sum(1).clamp(min=0)
                    act_diag_terms = (xr2, xq2, xrq)
                    del xr, xq, xr2_b, xq2_b, xrq_b
                else:
                    resid = flat_orig - q_now
                    if use_full_h:
                        e3 = resid.reshape(out_f, ng, bs)
                        He_now = torch.einsum('gij,rgj->rgi', H_psro, e3).reshape(nf, bs)
                        err_now = (resid * He_now).sum(1)
                        del e3, He_now
                    else:
                        err_now = (resid.pow(2) * hp).sum(1)
                    del resid
                del q_now

                n_pick = min(int(max(1, round(nf * act_refine_frac))),
                             int(act_refine_max_blocks), int(nf))
                improved_act = 0
                if n_pick > 0:
                    sel = torch.topk(err_now, k=n_pick, largest=True).indices
                    choices = _binary_choice_table(bs, dev)
                    pos = torch.arange(bs, device=dev)
                    nonmul_codes = torch.nonzero(fc != 2, as_tuple=True)[0].long()
                    mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long()
                    inf = torch.tensor(float("inf"), device=dev)
                    eps = 1e-8
                    state_chunk = int(os.environ.get("SMS_ACT_REFINE_STATE_CHUNK", "4096"))
                    state_chunk = max(1, min(state_chunk, choices.shape[0]))
                    row_resid = {}

                    def _row_residual(row_i):
                        cached = row_resid.get(row_i)
                        if cached is not None:
                            return cached
                        b0 = row_i * ng
                        b1 = b0 + ng
                        r_row = sg[b0:b1] * fa[idx[b0:b1].long()] / 6
                        q_row = (r_row * sc[b0:b1]).reshape(-1)
                        if act_refine_match_raw:
                            w_row = flat_orig[b0:b1].reshape(-1)
                            y_ref = torch.mv(X_target_dev, w_row)
                            y_cur = torch.mv(X_dev, q_row)
                            y_resid = y_ref - y_cur
                            del w_row, y_ref, y_cur
                        else:
                            e_row = flat_orig[b0:b1].reshape(-1) - q_row
                            y_resid = torch.mv(X_dev, e_row)
                            del e_row
                        row_resid[row_i] = y_resid
                        del r_row, q_row
                        return y_resid

                    for b_t in sel:
                        b = int(b_t.item())
                        row = b // ng
                        group = b - row * ng
                        w_b = flat_orig[b]
                        sg_b = sg[b]
                        cur_codes = idx[b].long()
                        cur_cats = fc[cur_codes]
                        hdiag_b = (H_psro[group].diagonal()
                                   if use_full_h else hp[b])
                        if act_diag_terms is not None:
                            xr2_g, xq2_g, xrq_g = (t[group] for t in act_diag_terms)
                        else:
                            xr2_g = xq2_g = xrq_g = None
                        cand = torch.empty(bs, 2, device=dev, dtype=torch.long)
                        cand[:, 0] = cur_codes
                        for j in range(bs):
                            pool = nonmul_codes if int(cur_cats[j].item()) == 2 else mul_codes
                            vals = sg_b[j] * fa[pool] / 6 * sc[b, 0]
                            if xr2_g is not None:
                                costs = (
                                    w_b[j].pow(2) * xr2_g[j]
                                    + vals.pow(2) * xq2_g[j]
                                    - 2.0 * w_b[j] * vals * xrq_g[j]
                                )
                            else:
                                costs = (w_b[j] - vals).pow(2) * hdiag_b[j].clamp(min=0)
                            cand[j, 1] = pool[torch.argmin(costs)]

                        Xg = X_dev[:, group * bs:(group + 1) * bs]
                        cur_r = sg_b * fa[cur_codes] / 6
                        q_old = cur_r * sc[b, 0]
                        # Add back this block's current contribution; candidates
                        # then try to explain `target` with their own block output.
                        target = _row_residual(row) + torch.mv(Xg, q_old)
                        cur_out = torch.mv(Xg, q_old)
                        cur_sse = (target - cur_out).pow(2).sum()
                        target_norm2 = target.dot(target)
                        best_sse = cur_sse
                        best_codes = None
                        best_sc = None
                        best_out = None

                        for c0 in range(0, choices.shape[0], state_chunk):
                            ch = choices[c0:c0 + state_chunk]
                            codes = cand[pos.unsqueeze(0), ch]
                            cats = fc[codes.long()]
                            valid = torch.ones(codes.shape[0], dtype=torch.bool, device=dev)
                            for qs in range(0, bs, quarter):
                                valid &= (cats[:, qs:qs + quarter] == 2).sum(1) <= max_per_quarter
                            if not valid.any():
                                del ch, codes, cats, valid
                                continue
                            r_states = sg_b.unsqueeze(0) * fa[codes.long()] / 6
                            acts = torch.matmul(Xg, r_states.t())
                            num = torch.mv(acts.t(), target)
                            den = acts.pow(2).sum(0)
                            sse = torch.where(valid & (den > 1e-30) & (num > 0),
                                              target_norm2 - num.pow(2) / den.clamp(min=1e-30),
                                              inf)
                            chunk_best, chunk_i = torch.min(sse, dim=0)
                            if chunk_best < best_sse * (1.0 - eps):
                                best_sse = chunk_best
                                best_codes = codes[chunk_i].long().clone()
                                best_sc = (num[chunk_i] / den[chunk_i]).clamp(min=1e-12).clone()
                                best_out = (acts[:, chunk_i] * best_sc).clone()
                            del ch, codes, cats, valid, r_states, acts, num, den, sse

                        if best_codes is not None:
                            idx[b] = best_codes
                            sc[b, 0] = best_sc
                            row_resid[row] = target - best_out
                            improved_act += 1
                        del cand, Xg, cur_r, q_old, target, cur_out, cur_sse, target_norm2
                        if best_codes is not None:
                            del best_codes, best_sc, best_out

                    print(f"    [act-refine] improved {improved_act}/{n_pick} high-error blocks")
                    del sel, choices, pos, nonmul_codes, mul_codes
                    row_resid.clear()
                    del row_resid
                if X_target_dev is not X_dev:
                    del X_target_dev
                if act_diag_terms is not None:
                    del act_diag_terms
                del r_now, err_now, X_dev
        if fp8_final_reround and use_fp8_scale_aware:
            sc = _fp8_round_combined_scale(sc)

    if recode_trace is not None:
        with torch.no_grad():
            orig_sa = (fc[orig_idx.long()] == 2)
            final_sa = (fc[idx.long()] == 2)
            demoted = orig_sa & ~final_sa
            kept_sa = orig_sa & final_sa
            so_to_sa = (~orig_sa) & final_sa
            same_class_changed = (orig_sa == final_sa) & (orig_idx != idx)
            trace_delta = (fa[orig_idx.long()] - fm[m0_idx.long()]) * trace_sc / 6
            trace_score = hp * trace_delta.pow(2)
            recode_trace.append({
                "name": trace_name,
                "role": trace_role,
                "shape": [int(out_f), int(in_f)],
                "blocks": int(nf),
                "lanes": int(nf * bs),
                "quarter": int(quarter),
                "max_per_quarter": int(max_per_quarter),
                "recode_cost_mode": recode_cost_mode,
                "structured_hoss": bool(structured_hoss),
                "hoss_points": int(hoss_points),
                "use_psro": bool(use_psro),
                "structural_search": structural_search,
                "structural_swap_passes": int(n_swap),
                "shift_refine": bool(shift_refine),
                "shift_add_refine": bool(mul_refine),
                "original_sa_lanes": int(orig_sa.sum().item()),
                "final_sa_lanes": int(final_sa.sum().item()),
                "sa_to_so_lanes": int(demoted.sum().item()),
                "so_to_sa_lanes": int(so_to_sa.sum().item()),
                "same_class_code_changed_lanes": int(same_class_changed.sum().item()),
                "demoted_hii_delta2": _summarize_recode_score(trace_score[demoted]),
                "kept_sa_hii_delta2": _summarize_recode_score(trace_score[kept_sa]),
            })
            del orig_sa, final_sa, demoted, kept_sa, so_to_sa, same_class_changed
            del trace_delta, trace_score
        del trace_sc

    if 'was_collapsed' in locals():
        del was_collapsed
    if use_psro:
        del flat_orig
    if H_dev is not None:
        del H_dev
    if use_full_h:
        del H_psro

    # Write back quantized values
    if use_psro:
        # Full write-back: PSRO changed the scale for all positions
        qv = sg * fa[idx.long()] / 6 * sc                  # [nf, bs]
        Wo[:, :nu] = qv.reshape(out_f, nu).to(W.dtype)
        del qv
    elif collapse_mask.any():
        # Minimal-touch: write only collapsed positions
        entries = collapse_mask.nonzero(as_tuple=False)
        blk_idx = entries[:, 0]; pos_idx = entries[:, 1]
        target = sg[blk_idx, pos_idx] * fa[idx[blk_idx, pos_idx].long()] / 6 * sc[blk_idx, 0]
        row_idx = blk_idx // ng; col_idx = (blk_idx % ng) * bs + pos_idx
        Wo[row_idx, col_idx] = target.to(W.dtype)

    # Save PSRO block scale for scale-preserving packing (sc/6 = NVFP4 block scale)
    _psro_block_scale = (sc / 6).reshape(out_f, ng).detach()
    _psro_block_scale_flat = _psro_block_scale.reshape(-1)

    del flat, sc, sg, mg, idx, m0_idx, orig_idx, collapse_mask, hp, g_idx_all
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()

    # bf16 fixup.  Keep this chunked: very large MoE models can hit CUDA
    # illegal-address failures when the post-writeback check materializes all
    # block rows for a large layer at once.
    try:
        fixup_block_rows = int(os.environ.get("SMS_BF16_FIXUP_BLOCK_ROWS", "262144"))
    except Exception:
        fixup_block_rows = 262144
    fixup_block_rows = max(1, fixup_block_rows)
    fixup_device = os.environ.get("SMS_BF16_FIXUP_DEVICE", "cuda").strip().lower()
    fixup_on_cpu = fixup_device in ("cpu", "host")
    pos_all = torch.arange(bs, device=("cpu" if fixup_on_cpu else Wo.device))
    fa_fix = fa.detach().cpu() if fixup_on_cpu else fa
    fm_fix = fm.detach().cpu() if fixup_on_cpu else fm
    fc_fix = fc.detach().cpu() if fixup_on_cpu else fc
    n_blocks_total = out_f * ng
    for _ in range(5):
        any_viol = False
        for b0 in range(0, n_blocks_total, fixup_block_rows):
            b1 = min(b0 + fixup_block_rows, n_blocks_total)
            br_all = torch.arange(b0, b1, device=pos_all.device)
            row_all = torch.div(br_all, ng, rounding_mode="floor")
            grp_all = br_all - row_all * ng
            col_all = grp_all[:, None] * bs + pos_all[None, :]
            if fixup_on_cpu:
                row_dev = row_all.to(Wo.device)
                col_dev = col_all.to(Wo.device)
                fl = Wo[row_dev[:, None], col_dev].float().cpu()
                del row_dev, col_dev
            else:
                fl = Wo[row_all[:, None], col_all].float()
            # Classify codes under the same block scale that will be written
            # to the packed checkpoint. Recomputing absmax here breaks
            # PSRO/final-reround scale self-consistency and can demote extra
            # SHIFT+ADD codes that are legal under the saved NVFP4 scale.
            sc_ = (
                _psro_block_scale_flat[
                    br_all.to(_psro_block_scale_flat.device)
                ].to(pos_all.device).reshape(-1, 1) * 6
            ).clamp(min=1e-12)
            sg_ = fl.sign(); sg_[sg_ == 0] = 1.0
            mg_ = fl.abs() / sc_ * 6; ix_, _ = qn_chunked(mg_, fa_fix)
            is_m1_ = (fc_fix[ix_.long()] == 2)
            chunk_viol = False
            for qs in range(0, bs, quarter):
                if (is_m1_[:, qs:qs+quarter].sum(1) > max_per_quarter).any():
                    chunk_viol = True; break
            if not chunk_viol:
                del br_all, row_all, grp_all, col_all, fl, sc_, sg_, mg_, ix_, is_m1_
                continue
            any_viol = True
            m0x, _ = qn_chunked(mg_, fm_fix)
            for qs in range(0, bs, quarter):
                qm1 = is_m1_[:, qs:qs+quarter]; qmc = qm1.sum(1); vm = (qmc > max_per_quarter)
                if not vm.any(): continue
                cc = (fa_fix[ix_[:, qs:qs+quarter].long()] - fm_fix[m0x[:, qs:qs+quarter].long()]).abs()
                cc[~qm1] = float('inf')
                vi = vm.nonzero(as_tuple=True)[0]
                exc = qmc[vi] - max_per_quarter
                scc, spos = cc[vi].sort(dim=1)
                isf = scc < float('inf'); cf = isf.cumsum(dim=1)
                sh = isf & (cf <= exc.unsqueeze(1))
                ent = sh.nonzero(as_tuple=False)
                if ent.shape[0] > 0:
                    op = spos[ent[:, 0], ent[:, 1]]; br = vi[ent[:, 0]]
                    abs_p = qs + op
                    tgt = sg_[br, abs_p] * fm_fix[m0x[br, abs_p].long()] / 6 * sc_[br, 0]
                    gbr = br_all[br]
                    _psro_block_scale_flat[gbr.to(_psro_block_scale_flat.device)] = (
                        sc_[br, 0].to(_psro_block_scale_flat.device) / 6
                    )
                    if fixup_on_cpu:
                        Wo[(gbr // ng).to(Wo.device), ((gbr % ng) * bs + abs_p).to(Wo.device)] = tgt.to(device=Wo.device, dtype=W.dtype)
                    else:
                        Wo[gbr // ng, (gbr % ng) * bs + abs_p] = tgt.to(W.dtype)
            del br_all, row_all, grp_all, col_all, fl, sc_, sg_, mg_, ix_, is_m1_, m0x
            if Wo.device.type == "cuda":
                with torch.cuda.device(Wo.device):
                    torch.cuda.empty_cache()
        if not any_viol:
            break
    del pos_all
    del _psro_block_scale_flat

    return Wo, _psro_block_scale


def enforce_block_max_m1(W, max_m1, bs=BLOCK_SIZE, n_swap=3):
    """
    Enforce per-block max SHIFT+ADD constraint.  Every microblock of `bs`
    weights may contain at most `max_m1` SHIFT+ADD codes after absmax
    re-quantization. 0.5 is SHIFT and is not counted.

    Minimal-touch approach: only modify the specific weight positions that must
    change to satisfy the constraint. Non-violating blocks are left untouched,
    preserving the original OmniQuant quality.

    Returns tensor (same dtype as input) that is self-consistent.
    """
    if max_m1 is None or max_m1 >= bs:
        return W  # no constraint

    dev = W.device
    fa, fm, fc, mf = FP4V.to(dev), FP4M.to(dev), FP4C.to(dev), M0F.to(dev)
    out_f, in_f = W.shape
    ng = in_f // bs; nu = ng * bs
    if ng == 0:
        return W

    # Work on a copy — only touch positions that need changing
    Wo = W.clone()
    flat = Wo[:, :nu].float().reshape(-1, bs); nf = flat.shape[0]
    sc = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
    sg = flat.sign(); sg[sg == 0] = 1.0
    mg = flat.abs() / sc * 6
    idx, _ = qn_chunked(mg, fa)

    # Nearest SHIFT-compatible code for each position.
    m0_idx, _ = qn_chunked(mg, fm)
    orig_idx = idx.clone()

    # Greedy: collapse cheapest SHIFT+ADD positions in violating blocks.
    cats = fc[idx.long()]; m1 = (cats == 2); m1c = m1.sum(1)
    vs = fa[idx.long()]; val_m0 = fm[m0_idx]
    cost = ((vs - val_m0) * sc / 6).pow(2)
    cost[~m1] = float('inf')
    viol = (m1c > max_m1)

    # Track which positions get collapsed
    collapse_mask = torch.zeros(nf, bs, dtype=torch.bool, device=dev)

    if viol.any():
        sc2, sp = cost.sort(dim=1)
        isf = sc2 < float('inf'); cf = isf.cumsum(dim=1)
        ntc = (m1c - max_m1).clamp(min=0).unsqueeze(1)
        should = isf & (cf <= ntc) & viol.unsqueeze(1)
        ent = should.nonzero(as_tuple=False)
        if ent.shape[0] > 0:
            orig_pos = sp[ent[:, 0], ent[:, 1]]
            idx[ent[:, 0], orig_pos] = mf[m0_idx[ent[:, 0], orig_pos]]
            collapse_mask[ent[:, 0], orig_pos] = True
        del sc2, sp, should, ent
    del cost, vs, val_m0

    # Pairwise swap search (swap collapsed ↔ kept within same block)
    def _blk_err(ix, fl, sg_):
        qp = sg_ * fa[ix.long()] / 6
        nu_ = (qp * fl).sum(1, keepdim=True)
        de_ = (qp * qp).sum(1, keepdim=True).clamp(min=1e-15)
        return ((fl - qp * (nu_ / de_).clamp(min=1e-12)).pow(2)).sum(1)

    cur_err = _blk_err(idx, flat, sg)
    orig_cats = fc[orig_idx.long()]; was_m1 = (orig_cats == 2)
    is_m1_now = (fc[idx.long()] == 2); was_collapsed = was_m1 & ~is_m1_now

    for si in range(n_swap):
        improved = 0; is_m1_now = (fc[idx.long()] == 2)
        for kp in range(bs):
            for cp in range(bs):
                if kp == cp:
                    continue
                can = is_m1_now[:, kp] & was_collapsed[:, cp]
                if not can.any():
                    continue
                aff = can.nonzero(as_tuple=True)[0]
                if len(aff) > 2_000_000:
                    aff = aff[torch.randperm(len(aff), device=dev)[:2_000_000]]
                ni = idx[aff].clone()
                ni[:, kp] = mf[m0_idx[aff, kp]]
                ni[:, cp] = orig_idx[aff, cp]
                ne = _blk_err(ni, flat[aff], sg[aff])
                better = ne < cur_err[aff]
                if better.any():
                    ii = aff[better]
                    idx[ii, kp] = ni[better, kp]
                    idx[ii, cp] = ni[better, cp]
                    cur_err[ii] = ne[better]
                    # Update collapse tracking
                    collapse_mask[ii, kp] = True
                    collapse_mask[ii, cp] = False
                    was_collapsed[ii, kp] = True
                    was_collapsed[ii, cp] = False
                    is_m1_now = (fc[idx.long()] == 2)
                    improved += better.sum().item()
                del ni, ne
        if improved == 0:
            break
    del cur_err, was_collapsed, is_m1_now, was_m1, orig_cats

    # Minimal-touch: only write collapsed positions back to Wo
    # For each collapsed position, set weight = sign * m0_code / 6 * absmax
    if collapse_mask.any():
        coll_entries = collapse_mask.nonzero(as_tuple=False)  # [N, 2] → (block_idx, pos)
        blk_idx = coll_entries[:, 0]
        pos_idx = coll_entries[:, 1]
        target_val = sg[blk_idx, pos_idx] * fa[idx[blk_idx, pos_idx].long()] / 6 * sc[blk_idx, 0]
        # Map back to 2D weight indices
        row_idx = blk_idx // ng
        col_idx = (blk_idx % ng) * bs + pos_idx
        Wo[row_idx, col_idx] = target_val.to(W.dtype)

    del flat, sc, sg, mg, idx, m0_idx, orig_idx, collapse_mask
    torch.cuda.empty_cache()

    # Verify and fix any bf16 edge cases (should be very few)
    for _ in range(5):
        fl = Wo[:, :nu].float().reshape(-1, bs)
        sc_ = fl.abs().amax(1, keepdim=True).clamp(min=1e-12)
        sg_ = fl.sign(); sg_[sg_ == 0] = 1.0
        mg_ = fl.abs() / sc_ * 6
        ix_, _ = qn_chunked(mg_, fa)
        m1c_ = (fc[ix_.long()] == 2).sum(1)
        vm = (m1c_ > max_m1)
        if not vm.any():
            del fl, sc_, sg_, mg_, ix_, m1c_
            break
        # Fix remaining violations minimally
        is_m1_ = (fc[ix_.long()] == 2)
        m0x, _ = qn_chunked(mg_, fm)
        cc_ = (fa[ix_.long()] - fm[m0x]).abs()
        cc_[~is_m1_] = float('inf')
        vi = vm.nonzero(as_tuple=True)[0]
        exc = m1c_[vi] - max_m1
        scc_, spos_ = cc_[vi].sort(dim=1)
        isf_ = scc_ < float('inf'); cf_ = isf_.cumsum(dim=1)
        sh_ = isf_ & (cf_ <= exc.unsqueeze(1))
        ent_ = sh_.nonzero(as_tuple=False)
        if ent_.shape[0] > 0:
            op_ = spos_[ent_[:, 0], ent_[:, 1]]
            br_ = vi[ent_[:, 0]]
            tgt = sg_[br_, op_] * fm[m0x[br_, op_]] / 6 * sc_[br_, 0]
            Wo[br_ // ng, (br_ % ng) * bs + op_] = tgt.to(W.dtype)
        del fl, sc_, sg_, mg_, ix_, m1c_, is_m1_, m0x, cc_
        torch.cuda.empty_cache()

    return Wo


# ── Post-hoc constraint enforcement ──

def enforce_constraints(W, sr, bs=BLOCK_SIZE, banned_codes=None, max_m1=None):
    """
    Hard enforcement on final weights. Called AFTER Phase 2.
    1. Re-quantize with absmax to find current FP4 codes
    2. Snap any banned codes → nearest SHIFT-compatible code
    3. Correct SHIFT ratio to exactly match sr
    4. Reconstruct using ABSMAX scales (self-consistent: re-quantization
       of the output will produce identical codes)

    Returns (W_fixed, cats) with constraints strictly satisfied.
    """
    dev = W.device
    fa = FP4V.to(dev)
    fm = FP4M.to(dev)
    fc = FP4C.to(dev)
    mf = M0F.to(dev)
    banned_set = set(banned_codes) if banned_codes else set()

    w_flat = W.detach().float().reshape(-1)
    n = w_flat.numel()
    p = (bs - n % bs) % bs
    if p:
        w_flat = nn.functional.pad(w_flat, (0, p))
    blocks = w_flat.reshape(-1, bs)
    n_blocks = blocks.shape[0]

    # Step 1: quantize with absmax (standard NVFP4 path)
    scales = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    signs = blocks.sign()
    signs[signs == 0] = 1.0
    mg = blocks.abs() / scales * 6
    idx, _ = qn_chunked(mg, fa)

    # Step 2: snap banned codes to nearest SHIFT-compatible code.
    if banned_set:
        for ci in banned_set:
            mask = (idx == ci)
            if mask.any():
                banned_mg = mg[mask]
                m0_local, _ = qn_chunked(banned_mg, fm)
                idx[mask] = mf[m0_local]

    # Step 3: exact SHIFT-compatible correction.
    target_shift = round(n * sr)
    idx_flat = idx.reshape(-1)
    mg_flat = mg.reshape(-1)

    for _ in range(20):
        cats_f = fc[idx_flat[:n].long()]
        actual_shift = (cats_f != 2).sum().item()
        diff = actual_shift - target_shift
        if diff == 0:
            break

        if diff > 0:
            # Too many SHIFT-compatible codes: flip cheapest back to
            # SHIFT+ADD (never to banned).
            new_std = _chunked_argmin(mg_flat[:n], fa)
            eligible = (cats_f != 2) & (fc[new_std.long()] == 2)
            for ci in banned_set:
                eligible &= (new_std != ci)
            if eligible.sum().item() == 0:
                break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            cost = (fa[idx_flat[elig_idx].long()] - fa[new_std[elig_idx].long()]).pow(2)
            n_flip = min(diff, elig_idx.shape[0])
            _, topk = cost.topk(n_flip, largest=False)
            idx_flat[elig_idx[topk]] = new_std[elig_idx[topk]]
        else:
            # Not enough SHIFT-compatible codes: flip cheapest SHIFT+ADD
            # to SHIFT-compatible.
            new_m0 = mf[_chunked_argmin(mg_flat[:n], fm)]
            eligible = (cats_f == 2) & (fc[new_m0.long()] != 2)
            if eligible.sum().item() == 0:
                break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            cost = (fa[idx_flat[elig_idx].long()] - fa[new_m0[elig_idx].long()]).pow(2)
            n_force = min(-diff, elig_idx.shape[0])
            _, topk = cost.topk(n_force, largest=False)
            idx_flat[elig_idx[topk]] = new_m0[elig_idx[topk]]

    # Step 4: reconstruct and iterate until self-consistent
    # After reconstruction, re-quantizing the output must yield the same codes.
    for _sc in range(5):
        result_flat = (signs * fa[idx.long()] / 6 * scales).reshape(-1)[:n]

        # Re-quantize the output to check self-consistency
        r_padded = result_flat
        if p:
            r_padded = nn.functional.pad(result_flat, (0, p))
        r_blocks = r_padded.reshape(-1, bs)
        r_scales = r_blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
        r_mg = r_blocks.abs() / r_scales * 6
        r_idx, _ = qn_chunked(r_mg, fa)

        # Check: any banned codes reappeared?
        banned_count = 0
        for ci in banned_set:
            banned_count += (r_idx.reshape(-1)[:n] == ci).sum().item()

        # Check: SHIFT-compatible ratio still correct.
        r_cats = fc[r_idx.reshape(-1)[:n].long()]
        r_shift = (r_cats != 2).sum().item()

        if banned_count == 0 and r_shift == target_shift:
            # Self-consistent — use these codes and scales
            idx = r_idx
            scales = r_scales
            signs = r_blocks.sign()
            signs[signs == 0] = 1.0
            break

        # Not consistent: adopt the new scales/signs, fix codes, and retry
        scales = r_scales
        signs = r_blocks.sign()
        signs[signs == 0] = 1.0
        mg = r_blocks.abs() / scales * 6
        idx = r_idx

        # Re-enforce banned codes
        for ci in banned_set:
            mask = (idx == ci)
            if mask.any():
                m0_local, _ = qn_chunked(mg[mask], fm)
                idx[mask] = mf[m0_local]

        # Re-enforce SHIFT-compatible ratio.
        idx_flat = idx.reshape(-1)
        mg_flat = mg.reshape(-1)
        for __ in range(10):
            cats_f = fc[idx_flat[:n].long()]
            actual_shift = (cats_f != 2).sum().item()
            diff = actual_shift - target_shift
            if diff == 0:
                break
            if diff > 0:
                new_std = _chunked_argmin(mg_flat[:n], fa)
                eligible = (cats_f != 2) & (fc[new_std.long()] == 2)
                for ci in banned_set:
                    eligible &= (new_std != ci)
                if eligible.sum().item() == 0: break
                elig_idx = eligible.nonzero(as_tuple=True)[0]
                cost = (fa[idx_flat[elig_idx].long()] - fa[new_std[elig_idx].long()]).pow(2)
                n_flip = min(diff, elig_idx.shape[0])
                _, topk = cost.topk(n_flip, largest=False)
                idx_flat[elig_idx[topk]] = new_std[elig_idx[topk]]
            else:
                new_m0 = mf[_chunked_argmin(mg_flat[:n], fm)]
                eligible = (cats_f == 2) & (fc[new_m0.long()] != 2)
                if eligible.sum().item() == 0: break
                elig_idx = eligible.nonzero(as_tuple=True)[0]
                cost = (fa[idx_flat[elig_idx].long()] - fa[new_m0[elig_idx].long()]).pow(2)
                n_force = min(-diff, elig_idx.shape[0])
                _, topk = cost.topk(n_force, largest=False)
                idx_flat[elig_idx[topk]] = new_m0[elig_idx[topk]]

        del r_blocks, r_scales, r_mg, r_idx, r_cats

    result = (signs * fa[idx.long()] / 6 * scales).reshape(-1)[:n].reshape(W.shape)

    # Per-block max SHIFT+ADD constraint (applied after global sr enforcement).
    if max_m1 is not None and max_m1 < bs:
        result = enforce_block_max_m1(
            result.to(W.dtype).reshape(W.shape), max_m1, bs)

    cats = count_categories(idx, n)
    return result.to(W.dtype), cats


# ── Public API ──

def prune_layer(W_target, h_input, sr=0.65, bs=BLOCK_SIZE, n_iter=5, ablation=None):
    """Shift/shift+add pruning with configurable ablation flags."""
    ab = {**ABLATION_DEFAULTS, **(ablation or {})}
    n_iter = ab["isac_iters"]

    blocks, n, p, n_blocks, n_groups, n_full, dev = _prepare_blocks(W_target, bs)
    fa = FP4V.to(dev)
    fm = FP4M.to(dev)
    fc = FP4C.to(dev)
    mf = M0F.to(dev)
    hctx, g_idx = _prepare_hessian(h_input, n_blocks, n_groups, n_full, bs, p, dev)

    scales = _select_scales(blocks, hctx, ab, fa)
    low_mask = _compute_prune_mask(blocks, scales, hctx, g_idx, sr, ab, fa, fm, fc)
    idx_final, scales = _iterative_assign(blocks, scales, low_mask, hctx, n_iter, ab, fa, fm, mf)
    _correct_shift_ratio(idx_final, blocks, scales, n, sr, fa, fm, fc, mf,
                         banned_codes=ab.get("banned_codes"))

    signs = blocks.sign()
    signs[signs == 0] = 1.0
    mq = fa[idx_final.long()]
    result = (signs * mq / 6 * scales).reshape(-1)[:n].reshape(W_target.shape)
    cats = count_categories(idx_final, n)
    return result.to(W_target.dtype), cats


def estimate_layer_sensitivity(W, h_diag, bs=BLOCK_SIZE):
    """Estimate pruning sensitivity from diagonal Hessian."""
    blocks, n, p, n_blocks, n_groups, n_full, dev = _prepare_blocks(W, bs)
    fa = FP4V.to(dev)
    fm = FP4M.to(dev)
    fc = FP4C.to(dev)

    scales = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    mg = blocks.abs() / scales * 6

    hd = h_diag.to(dev)
    if p:
        hd = nn.functional.pad(hd, (0, p))
    if n_groups > 0:
        h_blk = hd[:n_groups * bs].reshape(n_groups, bs)
    else:
        h_blk = torch.ones(1, bs, device=dev)
    h_pb = h_blk[torch.arange(n_blocks, device=dev) % max(n_groups, 1)]

    idx_std, val_std = qn_chunked(mg, fa)
    _, val_m0 = qn_chunked(mg, fm)
    is_shift_add = (fc[idx_std.long()] == 2)

    cost = (val_std - val_m0).pow(2) * (scales / 6).pow(2) * h_pb
    cost[~is_shift_add] = 0.0
    shift_add_count = is_shift_add.sum().item()
    return cost.sum().item() / max(shift_add_count, 1)


def prune_model(model_name, output_dir, sr=0.70, device_map="auto",
                quant_method="omniquant", omniquant_iters=200, gptq_group_size=128,
                quick_test=False, use_adaptive_sr=True, ablation=None,
                max_m1=None, lm_head_free=False, prune_space="auto",
                source_checkpoint=None, structured=None,
                structured_hoss=True, channel_perm=True,
                use_psro=False, hoss_points=12,
                psro_hoss=False, psro_hoss_layers="all",
                shift_refine=False, mul_refine=False, scr_passes=10,
                code_refine=False, code_refine_passes=1,
                code_refine_roles=None,
                hess_damp=0.0, hess_damp_attn=None, hess_damp_mlp=None,
                hess_damp_lm_head=None,
                hess_refresh=False, hess_refresh_chunks=None,
                hess_refresh_intra=False, hess_refresh_intra_roles=None,
                hess_refresh_intra_skip_moe=False,
                hess_ctx_size=500, hess_max_chunks=64,
                use_fullh_psro=True, calib_source="wikitext",
                fullh_refine=False,
                hess_damp_auto=False,
                use_fp8_scale_aware=False,
                structural_search="swap",
                structural_search_roles=None,
                structural_swap_passes=15,
                recode_cost_mode="diagonal",
                recode_trace_path=None,
                exact_refine_frac=0.0,
                exact_refine_max_blocks=0,
                exact_refine_topk=2,
                exact_refine_roles=None,
                act_refine_frac=0.0,
                act_refine_max_blocks=0,
                act_refine_topk=2,
                act_refine_samples=512,
                act_refine_roles=None,
                hess_act_quant=None,
                hess_act_bits=4,
                hess_act_block_size=16,
                refine_act_quant=None,
                refine_act_bits=8,
                refine_act_block_size=16,
                act_refine_match_raw=False,
                row_scale_refine=False,
                row_scale_refine_clip=0.25,
                row_scale_refine_roles=None,
                block_scale_refine=False,
                block_scale_refine_passes=1,
                block_scale_refine_clip=0.25,
                block_scale_refine_roles=None,
                routing_aware_moe=False,
                moe_parallel=False,
                native_pruner=False,
                moe_fast_experts=False,
                skip_prune_regex=None,
                skip_moe_packed_prune=False):
    # moe_parallel batches MoE experts across threads; per-expert
    # refresh wouldn't compose because we issue many concurrent prunes
    # before any model state is updated. Force-skip MoE refresh.
    if moe_parallel:
        hess_refresh_intra_skip_moe = True
        if moe_fast_experts:
            # Routed expert matrices dominate Nemotron-H MoE layer count. Keep the
            # expensive Hessian path on shared/non-expert layers and use a cheaper
            # expert-local structural solve for the routed experts. Optional env
            # flags below can turn structure-aware scale/SCR back on inside the
            # batched expert solve without changing the common recipe defaults.
            hess_refresh_intra_skip_moe = True
    recode_trace_records = [] if recode_trace_path else None
    """Full model shift/shift+add pruning from a saved packed source checkpoint."""
    short = model_name.split("/")[-1]
    shift_add_limit_str = f"≤{max_m1}/block" + (" (lm_head free)" if lm_head_free else "") if max_m1 else "none"
    mode_str = f"structured {structured}" if structured else f"Target SR: {sr}"
    hoss_str = "ON" if structured_hoss else "OFF"
    cp_str = "ON" if channel_perm else "OFF"
    print(f"\n+{'─'*50}+")
    print(f"|{'Stage 2: Shift+Add Pruning (HWMS+HWR+ISAC)':^50}|")
    print(f"+{'─'*50}+")
    print(f"|  Model: {short:<39} |")
    print(f"|  {mode_str:<46} |")
    print(f"|  Max shift+add: {shift_add_limit_str:<32} |")
    print(f"|  Prune space: {prune_space:<34} |")
    if structured:
        print(f"|  Struct HOSS: {hoss_str:<34} |")
        print(f"|  Channel perm: {cp_str:<33} |")
        psro_str = "ON" if use_psro else "OFF"
        ph_str = "ON" if psro_hoss else "OFF"
        print(f"|  PSRO scale:  {psro_str:<34} |")
        print(f"|  PSRO-HOSS:   {ph_str:<34} |")
        fhr_str = "ON" if fullh_refine else "OFF"
        print(f"|  Full-H refine:{fhr_str:<33} |")
        print(f"|  Struct search:{structural_search:<33} |")
        if structural_search_roles:
            print(f"|  Struct roles: {','.join(sorted(structural_search_roles)):<34} |")
        er_str = (f"{exact_refine_frac:g}, max={exact_refine_max_blocks}"
                  if exact_refine_frac > 0 and exact_refine_max_blocks > 0
                  else "OFF")
        print(f"|  Exact refine:{er_str:<34} |")
        ar_str = (f"{act_refine_frac:g}, max={act_refine_max_blocks}, n={act_refine_samples}"
                  if act_refine_frac > 0 and act_refine_max_blocks > 0
                  else "OFF")
        print(f"|  Act refine:  {ar_str:<34} |")
        amt_str = "raw-target" if act_refine_match_raw else "same-domain"
        print(f"|  Act target:  {amt_str:<34} |")
        haq_str = (
            f"{hess_act_quant}{hess_act_bits}, block={hess_act_block_size}"
            if hess_act_quant and hess_act_quant != "none"
            else "OFF"
        )
        print(f"|  Hess act Q:  {haq_str:<34} |")
        raq_str = (
            f"{refine_act_quant}{refine_act_bits}, block={refine_act_block_size}"
            if refine_act_quant and refine_act_quant != "none"
            else "OFF"
        )
        print(f"|  Refine act Q:{raq_str:<34} |")
        rs_str = (
            f"ON, clip={row_scale_refine_clip:g}"
            if row_scale_refine else "OFF"
        )
        print(f"|  Row scale:   {rs_str:<34} |")
        bs_str = (
            f"ON, passes={block_scale_refine_passes}, clip={block_scale_refine_clip:g}"
            if block_scale_refine else "OFF"
        )
        print(f"|  Block scale: {bs_str:<34} |")
        if row_scale_refine_roles:
            print(f"|  Row roles:   {','.join(sorted(row_scale_refine_roles)):<34} |")
        if block_scale_refine_roles:
            print(f"|  Block roles: {','.join(sorted(block_scale_refine_roles)):<34} |")
        if act_refine_roles:
            print(f"|  Act roles:   {','.join(sorted(act_refine_roles)):<34} |")
        if exact_refine_roles:
            print(f"|  Exact roles: {','.join(sorted(exact_refine_roles)):<34} |")
        if code_refine_roles:
            print(f"|  Code roles:  {','.join(sorted(code_refine_roles)):<34} |")
        scr_str = "ON" if shift_refine else "OFF"
        print(f"|  Shift refine:{scr_str:<34} |")
        sacr_str = "ON" if mul_refine else "OFF"
        print(f"|  Shift+add refine:{sacr_str:<30} |")
        cr_str = (f"ON, passes={code_refine_passes}" if code_refine else "OFF")
        print(f"|  Code refine: {cr_str:<34} |")
        hd_str = f"{hess_damp}" if hess_damp > 0 else "OFF"
        if hess_damp_attn is not None or hess_damp_mlp is not None:
            attn_d = hess_damp_attn if hess_damp_attn is not None else hess_damp
            mlp_d = hess_damp_mlp if hess_damp_mlp is not None else hess_damp
            hd_str = f"{hess_damp} (attn={attn_d}, mlp={mlp_d})"
        if hess_damp_auto:
            hd_str = f"AUTO floor={hd_str}"
        print(f"|  Hess damp:   {hd_str:<34} |")
        hr_str = "ON" if hess_refresh else "OFF"
        print(f"|  Hess refresh:{hr_str:<34} |")
        if moe_fast_experts:
            fast_hoss = os.environ.get("SMS_MOE_FAST_HOSS", "0") == "1"
            fast_scr = os.environ.get("SMS_MOE_FAST_SCR_PASSES", "0")
            if routing_aware_moe:
                expert_str = "fast; fused Qwen router-H"
            else:
                expert_str = (
                    "fast HOSS/SCR path"
                    if fast_hoss or fast_scr != "0"
                    else "fast no-Hessian path"
                )
            print(f"|  MoE experts: {expert_str:<33} |")
        if skip_moe_packed_prune:
            print(f"|  MoE packed:  {'SKIP structural enforce':<33} |")
    print(f"+{'─'*50}+")

    t0 = time.time()
    if source_checkpoint:
        source_dir = resolve_checkpoint_dir(source_checkpoint)
    else:
        source_tag = find_quantized_variant(
            output_dir,
            quant_method=quant_method,
            omniquant_iters=omniquant_iters,
            gptq_group_size=gptq_group_size,
        )
        if source_tag is None:
            raise RuntimeError("Packed quantized output not found. Run quantizer first.")
        source_dir = os.path.join(output_dir, source_tag)

    raw_sd, quant_meta, source_dir = load_raw_checkpoint(source_dir)
    if raw_sd is None:
        raise RuntimeError(f"Packed checkpoint is missing or empty: {source_dir}")
    if not state_dict_has_packed_weights(raw_sd):
        raise ValueError(
            f"Pruner expects a packed NVFP4 checkpoint, but '{source_dir}' is not packed."
        )

    resolved_prune_space = _resolve_prune_space(prune_space)
    source_tag = checkpoint_name(source_dir)
    quant_method = quant_meta.get("quant_method", quant_method) if quant_meta else quant_method

    # Selective NVFP4 quantization (e.g. NemotronH keeps attention + Mamba
    # feeding-attention layers in BF16 per hf_quant_config.json). Capture the
    # set of linears that were NVFP4-packed in source via the presence of a
    # `.weight_scale` key. Layers without it were BF16-source: they will be
    # excluded from structural pruning AND from the final repack, preserving the
    # original BF16 dynamics through the pipeline.
    packed_source_prefixes = {
        k[: -len(".weight_scale")]
        for k in raw_sd.keys()
        if k.endswith(".weight_scale")
    }

    # For very large packed checkpoints (≥ 30 GB raw) the bulk dequant
    # → load_state_dict path peaks at ~3× BF16 size in CPU RAM (240 GB
    # for 120B). Use streaming dequant instead: each linear weight is
    # dequanted on-the-fly to its target GPU device.
    raw_size_gb = sum(t.numel() * t.element_size()
                      for t in raw_sd.values() if torch.is_tensor(t)) / 1e9
    # Streaming dequant is also faster than bulk on multi-GB MoE checkpoints
    # (per-layer GPU dequant vs Python-loop CPU dequant of 5k+ small tensors).
    # Lower the threshold to catch 30B-class Nemotron checkpoints (19 GB packed).
    _stream_min_gb = float(os.environ.get("QEAMS_STREAMING_MIN_GB", "5.0"))
    has_quantized_weights = state_dict_has_packed_weights(raw_sd)
    use_streaming = has_quantized_weights and raw_size_gb > _stream_min_gb
    if native_pruner and has_quantized_weights:
        # NVFP4-native pruner: keep packed throughout, dense materialized
        # only as a transient inside each linear's forward / per-layer prune.
        # Drops persistent weight memory by ~3.3× vs BF16-dense path so 120B
        # fits on a single B200 (~80 GB peak vs 240 GB BF16).
        from .utils.nvfp4_fast_load import load_packed_native_student
        print(f"  [Native] raw {raw_size_gb:.1f} GB packed → NVFP4PackedLinear "
              f"throughout (single-GPU friendly)")
        model, tok = load_packed_native_student(
            model_name, raw_sd, device_map=device_map,
            use_fp8_ste=False,  # inference-only at prune time
            dtype=torch.bfloat16,
        )
        del raw_sd
    elif use_streaming:
        from .utils.nvfp4_fast_load import load_dequantized_streaming_student
        print(f"  [Streaming] raw checkpoint {raw_size_gb:.1f} GB; "
              f"streaming dequant per-layer to avoid CPU RAM blow-up")
        model, tok = load_dequantized_streaming_student(
            model_name, raw_sd, device_map=device_map,
            dtype=torch.bfloat16,
        )
        del raw_sd
    else:
        quant_sd = dequantize_packed_state_dict(
            raw_sd,
            dtype=torch.bfloat16,
            bs=int(quant_meta.get("block_size", BLOCK_SIZE)) if quant_meta else BLOCK_SIZE,
        )
        del raw_sd
        model, tok = load_model_and_tokenizer(model_name, device_map)
        model.load_state_dict(quant_sd, strict=False)
        del quant_sd
    lns = get_linear_names(model)

    # Filter out BF16-source linears (selective NVFP4 quant). Linear names from
    # HF may differ from source state-dict keys by a `model.` ↔ `backbone.`
    # prefix; check common variants.
    def _was_packed_in_source(model_nm):
        if model_nm in packed_source_prefixes:
            return True
        for src_prefix, tgt_prefix in (("model.", "backbone."),
                                       ("model.", "model.language_model."),
                                       ("backbone.", "model."),
                                       ("model.", ""),
                                       ("", "model.")):
            if model_nm.startswith(src_prefix):
                alt = tgt_prefix + model_nm[len(src_prefix):]
                if alt in packed_source_prefixes:
                    return True
        return False

    bf16_source_lns = [nm for nm in lns if not _was_packed_in_source(nm)]
    if bf16_source_lns:
        print(f"  [Selective NVFP4] {len(bf16_source_lns)} linears are BF16 in "
              f"source — excluding from prune+repack:")
        for nm in bf16_source_lns[:8]:
            print(f"    {nm}")
        if len(bf16_source_lns) > 8:
            print(f"    ... and {len(bf16_source_lns)-8} more")
        bf16_source_set = set(bf16_source_lns)
        lns = [nm for nm in lns if nm not in bf16_source_set]

    skip_prune_lns = []
    if skip_prune_regex:
        skip_re = re.compile(skip_prune_regex)
        skip_prune_lns = [nm for nm in lns if skip_re.search(nm)]
        if skip_prune_lns:
            print(f"  [Skip prune] {len(skip_prune_lns)} linears match "
                  f"--skip_prune_regex and will stay as source NVFP4:")
            for nm in skip_prune_lns[:12]:
                print(f"    {nm}")
            if len(skip_prune_lns) > 12:
                print(f"    ... and {len(skip_prune_lns)-12} more")
            skip_prune_set = set(skip_prune_lns)
            lns = [nm for nm in lns if nm not in skip_prune_set]

    nparams = sum(p.numel() for p in model.parameters())
    print(f"  {nparams/1e9:.1f}B params, {len(lns)} linear layers")
    print(f"  Source checkpoint: {source_dir}")
    print(f"  Source variant: {source_tag}")
    print(f"  Using {resolved_prune_space} prune space")

    if structured:
        if max_m1 is None:
            try:
                keep, quarter = (int(part) for part in structured.split(":"))
            except Exception as exc:
                raise ValueError(f"Invalid structured pattern: {structured}") from exc
            max_m1 = (BLOCK_SIZE // quarter) * keep

        hessian_lns = lns
        if moe_fast_experts:
            hessian_lns = [nm for nm in lns if not _is_moe_expert_linear(nm)]
            n_fast = len(lns) - len(hessian_lns)
            if n_fast:
                print(f"  [MoE fast] excluding {n_fast} routed expert linears "
                      f"from Hessian collection")

        act_refine_enabled = (
            act_refine_frac > 0.0 and act_refine_max_blocks > 0
            and act_refine_samples > 0
        )
        input_sample_enabled = (
            act_refine_enabled or row_scale_refine or block_scale_refine
        )
        if hessian_lns or routing_aware_moe:
            print(f"  Collecting Hessian for structured constraint...")
            hess_col = _collect_block_hessian(model, tok, hessian_lns, quick_test=quick_test,
                                               max_chunks=hess_max_chunks, ctx_size=hess_ctx_size,
                                               calib_source=calib_source,
                                               routing_aware_moe=(routing_aware_moe
                                                                  and not moe_fast_experts),
                                               routing_aware_fused_moe=routing_aware_moe,
                                               input_max_samples=(
                                                   act_refine_samples if input_sample_enabled else 0
                                               ),
                                               hess_act_quant=hess_act_quant,
                                               hess_act_bits=hess_act_bits,
                                               hess_act_block_size=hess_act_block_size,
                                               prefer_prequant_samples=(
                                                   act_refine_match_raw
                                                   and input_sample_enabled
                                               ))
        else:
            print("  Hessian collection skipped: no packed linear layers require Hessian.")

            class _EmptyHessianCollector:
                def has(self, _name):
                    return False

                def get(self, _name):
                    raise KeyError(_name)

                def has_samples(self, _name):
                    return False

                def get_samples(self, _name):
                    raise KeyError(_name)

            hess_col = _EmptyHessianCollector()
        keep, quarter = (int(part) for part in structured.split(":"))

        hessians = {}
        act_samples = {}
        qwen_expert_hessian = getattr(
            hess_col, "qwen_fused_expert_hessian", None
        )
        if qwen_expert_hessian is not None and qwen_expert_hessian.module_count:
            print(f"  [routing-aware] observed "
                  f"{qwen_expert_hessian.observed_expert_count()} fused experts")
        for nm in lns:
            if hess_col.has(nm):
                hessians[nm] = hess_col.get(nm)
            if input_sample_enabled and hess_col.has_samples(nm):
                sample = hess_col.get_samples(nm)
                act_samples[nm] = (
                    sample if act_refine_match_raw
                    else _maybe_quantize_refine_samples(
                        sample,
                        act_quant=refine_act_quant,
                        bits=refine_act_bits,
                        block_size=refine_act_block_size,
                    )
                )

        rs_perm = None
        if channel_perm:
            print(f"\n  Applying residual-stream permutation (global hidden-dim)...")
            rs_perm, rs_touched = _residual_stream_permutation(
                model, hessians, bs=BLOCK_SIZE, quarter=quarter,
            )
            if rs_perm is None:
                print(f"  Residual-stream permutation skipped (hidden_size not divisible by {BLOCK_SIZE})")
            else:
                print(f"  Permuted residual stream across {rs_touched} linear layers "
                      f"+ LayerNorms / embed / lm_head / model.norm")

            print(f"\n  Applying Hessian-guided channel permutation (down_proj)...")
            n_permuted = 0
            for nm in tqdm(lns, desc="  Permute"):
                if not nm.endswith(".mlp.down_proj"):
                    continue
                if nm not in hessians:
                    continue
                target_mod = gm(model, nm)
                W_target = _layer_dense_weight(model, nm)
                if W_target.device.type == "meta":
                    continue

                prefix = nm.rsplit(".", 1)[0]
                up_name = f"{prefix}.up_proj"
                gate_name = f"{prefix}.gate_proj"
                try:
                    up_mod = gm(model, up_name)
                    gate_mod = gm(model, gate_name)
                except AttributeError:
                    continue

                H_cpu = hessians[nm]
                hess_diag = H_cpu.diagonal(dim1=-2, dim2=-1)
                col_norm_sq = W_target.detach().float().pow(2).sum(0).reshape(-1, BLOCK_SIZE).cpu()
                importance = hess_diag * col_norm_sq
                global_perm_cpu, local_perm_cpu = _within_block_hessian_permutation(
                    importance, bs=BLOCK_SIZE, quarter=quarter,
                )

                if isinstance(target_mod, NVFP4PackedLinear):
                    _packed_permute_cols(target_mod, global_perm_cpu)
                else:
                    gp_w = global_perm_cpu.to(W_target.device)
                    W_new = W_target[:, gp_w].contiguous()
                    target_mod.weight.data.copy_(W_new)
                    del W_new

                if isinstance(up_mod, NVFP4PackedLinear):
                    _packed_permute_rows(up_mod, global_perm_cpu)
                else:
                    Wu = up_mod.weight.data
                    gp_u = global_perm_cpu.to(Wu.device)
                    Wu_new = Wu[gp_u, :].contiguous()
                    up_mod.weight.data.copy_(Wu_new)
                    del Wu_new

                if isinstance(gate_mod, NVFP4PackedLinear):
                    _packed_permute_rows(gate_mod, global_perm_cpu)
                else:
                    Wg = gate_mod.weight.data
                    gp_g = global_perm_cpu.to(Wg.device)
                    Wg_new = Wg[gp_g, :].contiguous()
                    gate_mod.weight.data.copy_(Wg_new)
                    del Wg_new

                hessians[nm] = _permute_hessian_blocks(H_cpu, local_perm_cpu)
                if nm in act_samples:
                    act_samples[nm] = act_samples[nm][:, global_perm_cpu].contiguous()
                n_permuted += 1
                del W_target
                torch.cuda.empty_cache()
            print(f"  Permuted {n_permuted} down_proj layers (quarter-aligned by Hessian importance)")

        # SPBHR setup: group layers by transformer block for Hessian refresh
        # at block boundaries during structural pruning.
        block_groups_struct = None
        block_keys_struct = None
        if hess_refresh or hess_refresh_intra:
            block_groups_struct = {}
            for nm in lns:
                parts = nm.split(".")
                blk_key = None
                for i, p in enumerate(parts):
                    if p.isdigit():
                        blk_key = ".".join(parts[:i + 1])
                        break
                if blk_key is None:
                    blk_key = "__other__"
                block_groups_struct.setdefault(blk_key, []).append(nm)
            block_keys_struct = list(block_groups_struct.keys())
            nc_refresh_struct = hess_refresh_chunks if hess_refresh_chunks is not None else 16
            ib_str = " +intra" if hess_refresh_intra else ""
            print(f"\n  SPBHR{ib_str}: {len(block_keys_struct)} blocks, "
                  f"refreshing Hessians ({nc_refresh_struct} chunks)")

        def _layer_role(name):
            if any(k in name for k in [".q_proj", ".k_proj", ".v_proj"]):
                return "qkv"
            if ".o_proj" in name or ".out_proj" in name:
                return "o"
            if any(k in name for k in [".gate_proj", ".up_proj"]):
                return "gu"
            if ".down_proj" in name:
                return "d"
            return "other"

        def _projection_role(name):
            if ".q_proj" in name:
                return "q"
            if ".k_proj" in name:
                return "k"
            if ".v_proj" in name:
                return "v"
            if ".o_proj" in name or ".out_proj" in name:
                return "o"
            if ".gate_proj" in name:
                return "gate"
            if ".up_proj" in name:
                return "up"
            if ".down_proj" in name:
                return "down"
            return "other"

        def _role_enabled(name, roles):
            if roles is None:
                return True
            role = _projection_role(name)
            return role in roles

        print(f"\n  Enforcing structured {structured}...")
        n_ok = 0
        n_total = 0
        n_router_skipped = 0
        n_oom_skipped = 0
        layer_diag = []
        psro_block_scales = {}

        def _enforce_one(nm_local):
            """Run enforce_quarter_structured for a single layer. Pure
            CUDA work scoped to the layer's device — safe under threads
            for distinct layers on distinct devices. Returns
            (W_out, blk_sc, diag_dict | None, skipped_oom: bool) or None
            if the layer was skipped (router / SSM / lm_head_free / meta).
            """
            W = _layer_dense_weight(model, nm_local)  # transient if NVFP4Packed
            if W.device.type == "meta":
                return None
            layer_k = max_m1
            if lm_head_free and ("lm_head" in nm_local or "embed_out" in nm_local):
                layer_k = None
            if _is_router(nm_local):
                layer_k = None
            if _is_ssm_proj(nm_local):
                layer_k = None
            if layer_k is None:
                return None
            W_before = W.float()
            fast_moe_l = moe_fast_experts and _is_moe_expert_linear(nm_local)
            H_local = None if fast_moe_l else (
                hessians[nm_local].to(W.device) if nm_local in hessians else None
            )
            X_local = None if fast_moe_l else act_samples.get(nm_local)
            nf_est_l = W.shape[0] * (W.shape[1] // BLOCK_SIZE) if W.shape[1] >= BLOCK_SIZE else 0
            is_attn_l = _is_attention(nm_local)
            layer_psro_hoss_l = psro_hoss
            if psro_hoss and psro_hoss_layers != "all":
                if psro_hoss_layers == "attn" and not is_attn_l:
                    layer_psro_hoss_l = False
                elif psro_hoss_layers == "mlp" and is_attn_l:
                    layer_psro_hoss_l = False
            layer_hess_damp_l = _select_layer_hess_damp(
                nm_local, H_local, is_attn_l, hess_damp,
                hess_damp_attn=hess_damp_attn,
                hess_damp_mlp=hess_damp_mlp,
                hess_damp_lm_head=hess_damp_lm_head,
                hess_damp_auto=hess_damp_auto,
            )
            with torch.cuda.device(W.device):
                layer_exact_refine = (
                    (not fast_moe_l) and _role_enabled(nm_local, exact_refine_roles)
                )
                layer_act_refine = (
                    (not fast_moe_l) and _role_enabled(nm_local, act_refine_roles)
                )
                layer_structural_search = (
                    structural_search
                    if _role_enabled(nm_local, structural_search_roles)
                    else "swap"
                )
                layer_code_refine = (
                    (not fast_moe_l) and _role_enabled(nm_local, code_refine_roles)
                )
                W_out_l, blk_sc_l = enforce_quarter_structured(
                    W,
                    max_per_quarter=keep, quarter=quarter,
                    H_blocks=H_local,
                    structured_hoss=(structured_hoss and not fast_moe_l),
                    use_psro=use_psro,
                    n_swap=structural_swap_passes,
                    hoss_points=hoss_points,
                    psro_hoss=(layer_psro_hoss_l and not fast_moe_l),
                    recode_cost_mode=recode_cost_mode,
                    recode_trace=recode_trace_records,
                    trace_name=nm_local,
                    trace_role=_layer_role(nm_local),
                    shift_refine=(shift_refine and not fast_moe_l),
                    mul_refine=(mul_refine and not fast_moe_l),
                    code_refine=(code_refine and layer_code_refine),
                    code_refine_passes=code_refine_passes,
                    scr_passes=(0 if fast_moe_l else scr_passes),
                    hess_damp=(0.0 if fast_moe_l else layer_hess_damp_l),
                    use_fullh_psro=(use_fullh_psro and not fast_moe_l),
                    fullh_refine=(fullh_refine and not fast_moe_l),
                    use_fp8_scale_aware=use_fp8_scale_aware,
                    structural_search=layer_structural_search,
                    exact_refine_frac=(exact_refine_frac if layer_exact_refine else 0.0),
                    exact_refine_max_blocks=(exact_refine_max_blocks if layer_exact_refine else 0),
                    exact_refine_topk=exact_refine_topk,
                    act_refine_frac=(act_refine_frac if layer_act_refine else 0.0),
                    act_refine_max_blocks=(act_refine_max_blocks if layer_act_refine else 0),
                    act_refine_topk=act_refine_topk,
                    X_samples=X_local,
                    act_refine_match_raw=act_refine_match_raw,
                    act_refine_quant=refine_act_quant,
                    act_refine_bits=refine_act_bits,
                    act_refine_block_size=refine_act_block_size,
                )
            skipped_oom = (W_out_l is W and nf_est_l > 30_000_000)
            layer_block_scale_refine_l = (
                block_scale_refine
                and _role_enabled(nm_local, block_scale_refine_roles)
            )
            block_scale_stats_l = None
            if layer_block_scale_refine_l and (not skipped_oom) and (not fast_moe_l):
                W_out_l, blk_sc_l, block_scale_stats_l = _block_scale_refine(
                    W_before, W_out_l, X_local, blk_sc_l,
                    passes=block_scale_refine_passes,
                    clip=block_scale_refine_clip,
                )
            layer_row_scale_refine_l = (
                row_scale_refine
                and _role_enabled(nm_local, row_scale_refine_roles)
            )
            row_scale_stats_l = None
            if layer_row_scale_refine_l and (not skipped_oom) and (not fast_moe_l):
                W_out_l, blk_sc_l, row_scale_stats_l = _row_scale_refine(
                    W_before, W_out_l, X_local, blk_sc_l,
                    clip=row_scale_refine_clip,
                )
            diag_l = None
            if not skipped_oom:
                diff_l = W_before - W_out_l.float()
                diag_l = {
                    "name": nm_local,
                    "n_changed": int((diff_l.abs() > 1e-12).sum().item()),
                    "n_elem": int(W.numel()),
                    "frob_err": float(diff_l.pow(2).sum().item()),
                    "hess_damp": float(layer_hess_damp_l),
                    "shape": tuple(W.shape),
                }
                if block_scale_stats_l is not None:
                    diag_l["block_scale_refine"] = block_scale_stats_l
                if row_scale_stats_l is not None:
                    diag_l["row_scale_refine"] = row_scale_stats_l
                del diff_l
            del W_before
            if H_local is not None:
                del H_local
            return (W_out_l, blk_sc_l, diag_l, skipped_oom)

        def _enforce_fast_moe_batch(layer_names):
            """Batch Hessian-free MoE expert enforcement by concatenating rows.

            With --moe_fast_experts, routed experts use identical local
            constraints and no per-layer Hessian. Concatenating same-shaped
            experts along rows is mathematically equivalent to processing them
            one by one, while collapsing thousands of small kernel launches.
            The batch size is capped by block count so the swap search never
            trips its large-affinity random subsampling guard.
            """
            if not layer_names:
                return []
            shape = _layer_shape(model, layer_names[0])
            out_f_l, in_f_l = shape
            ng_l = in_f_l // BLOCK_SIZE if in_f_l >= BLOCK_SIZE else 0
            nf_one = out_f_l * ng_l
            if ng_l == 0:
                return [(nm, _enforce_one(nm)) for nm in layer_names]

            max_nf = int(os.environ.get("SMS_MOE_FAST_BATCH_NF", "900000"))
            max_layers = int(os.environ.get("SMS_MOE_FAST_BATCH_MAX", "8"))
            empty_every = int(os.environ.get("SMS_MOE_FAST_EMPTY_CACHE_EVERY", "0"))
            moe_fast_hoss = os.environ.get("SMS_MOE_FAST_HOSS", "0") == "1"
            moe_fast_psro_hoss = os.environ.get(
                "SMS_MOE_FAST_PSRO_HOSS",
                "1" if moe_fast_hoss else "0",
            ) == "1"
            try:
                moe_fast_hoss_points = int(os.environ.get("SMS_MOE_FAST_HOSS_POINTS", str(hoss_points)))
            except ValueError:
                moe_fast_hoss_points = hoss_points
            try:
                moe_fast_scr_passes = int(os.environ.get("SMS_MOE_FAST_SCR_PASSES", "0"))
            except ValueError:
                moe_fast_scr_passes = 0
            moe_fast_scr = moe_fast_scr_passes > 0
            batch_cap = max(1, min(max_layers, max_nf // max(nf_one, 1)))
            out_list = []
            for batch_idx, start in enumerate(range(0, len(layer_names), batch_cap), start=1):
                names = layer_names[start:start + batch_cap]
                Ws = [_layer_dense_weight(model, nm) for nm in names]
                W_cat = torch.cat(Ws, dim=0).contiguous()
                W_before = W_cat.float()
                with torch.cuda.device(W_cat.device):
                    W_out, blk_sc = enforce_quarter_structured(
                        W_cat,
                        max_per_quarter=keep,
                        quarter=quarter,
                        H_blocks=None,
                        structured_hoss=moe_fast_hoss,
                        use_psro=use_psro,
                        n_swap=structural_swap_passes,
                        hoss_points=moe_fast_hoss_points,
                        psro_hoss=moe_fast_psro_hoss,
                        recode_cost_mode=recode_cost_mode,
                        shift_refine=moe_fast_scr,
                        mul_refine=moe_fast_scr,
                        scr_passes=moe_fast_scr_passes,
                        hess_damp=0.0,
                        use_fullh_psro=False,
                        fullh_refine=False,
                        use_fp8_scale_aware=(use_fp8_scale_aware and use_psro),
                        structural_search=structural_search,
                    )
                row0 = 0
                for nm, W_src in zip(names, Ws):
                    row1 = row0 + W_src.shape[0]
                    W_part = W_out[row0:row1].contiguous()
                    sc_part = (None if blk_sc is None else
                               blk_sc[row0:row1].contiguous())
                    diff = W_before[row0:row1] - W_part.float()
                    diag = {
                        "name": nm,
                        "n_changed": int((diff.abs() > 1e-12).sum().item()),
                        "n_elem": int(W_src.numel()),
                        "frob_err": float(diff.pow(2).sum().item()),
                        "shape": tuple(W_src.shape),
                    }
                    out_list.append((nm, (W_part, sc_part, diag, False)))
                    row0 = row1
                    del diff
                del Ws, W_cat, W_before, W_out, blk_sc
                if empty_every > 0 and batch_idx % empty_every == 0:
                    torch.cuda.empty_cache()
            return out_list

        # Walk lns sequentially. On encountering a contiguous run of MoE
        # expert layers (e.g. 1024 ups+downs of one MoE block), batch them
        # through a per-GPU thread pool when --moe_parallel is on. The
        # experts within one MoE block share an input distribution but
        # their weights are independent, so the only synchronization is
        # writing W_out back to the (per-GPU) module — done after the
        # batch joins. Refresh isn't triggered for MoE layers (see
        # `hess_refresh_intra_skip_moe`), so reordering inside the batch
        # is safe.
        idx_layer = 0
        pbar = tqdm(total=len(lns), desc="  Structured")
        while idx_layer < len(lns):
            nm = lns[idx_layer]
            pbar.set_postfix_str(nm[-72:], refresh=False)
            if (moe_parallel or moe_fast_experts) and ".experts." in nm:
                end = idx_layer
                while end < len(lns) and ".experts." in lns[end]:
                    end += 1
                batch = lns[idx_layer:end]
                # Group experts by current device — each GPU runs its
                # own slice serially (one CUDA context per thread).
                per_dev = {}
                for layer_nm in batch:
                    dev = gm(model, layer_nm).weight.device
                    per_dev.setdefault(str(dev), []).append(layer_nm)

                def _worker(layer_list):
                    out_list = []
                    if moe_fast_experts:
                        by_shape = {}
                        slow = []
                        for layer_nm in layer_list:
                            if _is_moe_expert_linear(layer_nm):
                                by_shape.setdefault(_layer_shape(model, layer_nm), []).append(layer_nm)
                            else:
                                slow.append(layer_nm)
                        for shape_key in sorted(by_shape):
                            try:
                                out_list.extend(_enforce_fast_moe_batch(by_shape[shape_key]))
                            except Exception as ex:
                                out_list.append((by_shape[shape_key][0], ("__ERROR__", ex)))
                        layer_iter = slow
                    else:
                        layer_iter = layer_list
                    for layer_nm in layer_iter:
                        try:
                            res = _enforce_one(layer_nm)
                        except Exception as ex:
                            res = ("__ERROR__", ex)
                        out_list.append((layer_nm, res))
                    return out_list

                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=len(per_dev)) as ex_pool:
                    futures = [ex_pool.submit(_worker, per_dev[d]) for d in per_dev]
                    for fut in futures:
                        for layer_nm, res in fut.result():
                            if res is None:
                                continue
                            if isinstance(res, tuple) and res and res[0] == "__ERROR__":
                                raise res[1]
                            W_out_l, blk_sc_l, diag_l, skipped_oom_l = res
                            if skipped_oom_l:
                                n_oom_skipped += 1
                            elif diag_l is not None:
                                layer_diag.append(diag_l)
                            if blk_sc_l is not None:
                                psro_block_scales[f"{layer_nm}.weight"] = blk_sc_l.cpu()
                            _layer_set_dense(
                                model, layer_nm, W_out_l,
                                blk_scale_combined=blk_sc_l,
                                quarter=quarter, keep_shift_add=keep,
                            )
                            del W_out_l
                torch.cuda.empty_cache()
                pbar.update(len(batch))
                idx_layer = end
                continue
            pbar.update(1)
            idx_layer += 1
            W = _layer_dense_weight(model, nm)  # transient for NVFP4Packed
            if W.device.type == "meta":
                continue
            layer_k = max_m1
            if lm_head_free and ("lm_head" in nm or "embed_out" in nm):
                layer_k = None
            if _is_router(nm):
                layer_k = None
                n_router_skipped += 1
            if _is_ssm_proj(nm):
                # Skip Mamba2 SSM in/out projections — structural sparsity
                # damages state-space dynamics.
                layer_k = None
            if layer_k is None:
                continue

            W_before = W.float()
            fast_moe = moe_fast_experts and _is_moe_expert_linear(nm)
            H = None if fast_moe else (hessians[nm].to(W.device) if nm in hessians else None)
            X = None if fast_moe else act_samples.get(nm)
            nf_est = W.shape[0] * (W.shape[1] // BLOCK_SIZE) if W.shape[1] >= BLOCK_SIZE else 0
            is_attn = _is_attention(nm)
            layer_psro_hoss = psro_hoss
            if psro_hoss and psro_hoss_layers != "all":
                if psro_hoss_layers == "attn" and not is_attn:
                    layer_psro_hoss = False
                elif psro_hoss_layers == "mlp" and is_attn:
                    layer_psro_hoss = False
            layer_hess_damp = _select_layer_hess_damp(
                nm, H, is_attn, hess_damp,
                hess_damp_attn=hess_damp_attn,
                hess_damp_mlp=hess_damp_mlp,
                hess_damp_lm_head=hess_damp_lm_head,
                hess_damp_auto=hess_damp_auto,
            )

            with torch.cuda.device(W.device) if W.device.type == "cuda" else nullcontext():
                layer_exact_refine = (
                    (not fast_moe) and _role_enabled(nm, exact_refine_roles)
                )
                layer_act_refine = (
                    (not fast_moe) and _role_enabled(nm, act_refine_roles)
                )
                layer_structural_search = (
                    structural_search
                    if _role_enabled(nm, structural_search_roles)
                    else "swap"
                )
                layer_code_refine = (
                    (not fast_moe) and _role_enabled(nm, code_refine_roles)
                )
                W_out, blk_sc = enforce_quarter_structured(
                    W,
                    max_per_quarter=keep,
                    quarter=quarter,
                    H_blocks=H,
                    structured_hoss=(structured_hoss and not fast_moe),
                    use_psro=use_psro,
                    n_swap=structural_swap_passes,
                    hoss_points=hoss_points,
                    psro_hoss=(layer_psro_hoss and not fast_moe),
                    recode_cost_mode=recode_cost_mode,
                    recode_trace=recode_trace_records,
                    trace_name=nm,
                    trace_role=_layer_role(nm),
                    shift_refine=(shift_refine and not fast_moe),
                    mul_refine=(mul_refine and not fast_moe),
                    code_refine=(code_refine and layer_code_refine),
                    code_refine_passes=code_refine_passes,
                    scr_passes=(0 if fast_moe else scr_passes),
                    hess_damp=(0.0 if fast_moe else layer_hess_damp),
                    use_fullh_psro=(use_fullh_psro and not fast_moe),
                    fullh_refine=(fullh_refine and not fast_moe),
                    use_fp8_scale_aware=use_fp8_scale_aware,
                    structural_search=layer_structural_search,
                    exact_refine_frac=(exact_refine_frac if layer_exact_refine else 0.0),
                    exact_refine_max_blocks=(exact_refine_max_blocks if layer_exact_refine else 0),
                    exact_refine_topk=exact_refine_topk,
                    act_refine_frac=(act_refine_frac if layer_act_refine else 0.0),
                    act_refine_max_blocks=(act_refine_max_blocks if layer_act_refine else 0),
                    act_refine_topk=act_refine_topk,
                    X_samples=X,
                    act_refine_match_raw=act_refine_match_raw,
                    act_refine_quant=refine_act_quant,
                    act_refine_bits=refine_act_bits,
                    act_refine_block_size=refine_act_block_size,
            )
            skipped_oom = (W_out is W and nf_est > 30_000_000)
            layer_block_scale_refine = (
                block_scale_refine
                and _role_enabled(nm, block_scale_refine_roles)
            )
            block_scale_stats = None
            if layer_block_scale_refine and (not skipped_oom) and (not fast_moe):
                W_out, blk_sc, block_scale_stats = _block_scale_refine(
                    W_before, W_out, X, blk_sc,
                    passes=block_scale_refine_passes,
                    clip=block_scale_refine_clip,
                )
            layer_row_scale_refine = (
                row_scale_refine
                and _role_enabled(nm, row_scale_refine_roles)
            )
            row_scale_stats = None
            if layer_row_scale_refine and (not skipped_oom) and (not fast_moe):
                W_out, blk_sc, row_scale_stats = _row_scale_refine(
                    W_before, W_out, X, blk_sc,
                    clip=row_scale_refine_clip,
                )
            if skipped_oom:
                n_oom_skipped += 1
            else:
                diff = W_before - W_out.float()
                n_changed = (diff.abs() > 1e-12).sum().item()
                frob_err = diff.pow(2).sum().item()
                n_elem = W.numel()
                diag = {
                    "name": nm, "n_changed": n_changed, "n_elem": n_elem,
                    "frob_err": frob_err,
                    "hess_damp": float(layer_hess_damp),
                    "shape": tuple(W.shape),
                }
                if block_scale_stats is not None:
                    diag["block_scale_refine"] = block_scale_stats
                if row_scale_stats is not None:
                    diag["row_scale_refine"] = row_scale_stats
                layer_diag.append(diag)
            if blk_sc is not None:
                psro_block_scales[f"{nm}.weight"] = blk_sc.cpu()
            del W_before
            if H is not None:
                del H
            _layer_set_dense(
                model, nm, W_out, blk_scale_combined=blk_sc,
                quarter=quarter, keep_shift_add=keep,
            )
            del W_out
            if W.device.type == "cuda":
                with torch.cuda.device(W.device):
                    torch.cuda.empty_cache()

            if (hess_refresh or hess_refresh_intra) and block_groups_struct is not None:
                # Skip intra-refresh when the just-pruned layer is a MoE expert
                # — refresh requires a full forward through 512 experts which
                # bloats prune time ~10× with negligible quality gain (each
                # expert sees a different slice of routed tokens).
                is_moe_expert = ".experts." in nm
                blk_key = "__other__"
                parts = nm.split(".")
                for i, p in enumerate(parts):
                    if p.isdigit():
                        blk_key = ".".join(parts[:i + 1])
                        break
                block_layers = block_groups_struct[blk_key]
                idx = block_layers.index(nm) if nm in block_layers else -1

                to_refresh = []
                if (hess_refresh_intra and idx >= 0 and idx + 1 < len(block_layers)
                        and not (hess_refresh_intra_skip_moe and is_moe_expert)):
                    cur_role = _layer_role(nm)
                    next_role = _layer_role(block_layers[idx + 1])
                    role_allowed = (hess_refresh_intra_roles is None
                                    or next_role in hess_refresh_intra_roles)
                    if (cur_role != next_role and next_role != "other"
                            and role_allowed):
                        for j in range(idx + 1, len(block_layers)):
                            if _layer_role(block_layers[j]) != next_role:
                                break
                            to_refresh.append(block_layers[j])

                if hess_refresh and idx >= 0 and nm == block_layers[-1]:
                    found = False
                    for bk in block_keys_struct:
                        if bk == blk_key:
                            found = True
                            continue
                        if found:
                            to_refresh.extend(block_groups_struct[bk])

                if moe_fast_experts and to_refresh:
                    to_refresh = [rnm for rnm in to_refresh
                                  if not _is_moe_expert_linear(rnm)]
                if to_refresh:
                    refreshed = _collect_block_hessian(
                        model, tok, to_refresh,
                        quick_test=quick_test,
                        max_chunks=nc_refresh_struct,
                        ctx_size=hess_ctx_size,
                        calib_source=calib_source,
                        routing_aware_moe=(routing_aware_moe
                                           and not moe_fast_experts),
                        input_max_samples=(
                            act_refine_samples if input_sample_enabled else 0
                        ),
                        hess_act_quant=hess_act_quant,
                        hess_act_bits=hess_act_bits,
                        hess_act_block_size=hess_act_block_size,
                        prefer_prequant_samples=(
                            act_refine_match_raw
                            and input_sample_enabled
                        ),
                    )
                    for rnm in to_refresh:
                        if refreshed.has(rnm):
                            hessians[rnm] = refreshed.get(rnm)
                        if input_sample_enabled and refreshed.has_samples(rnm):
                            sample = refreshed.get_samples(rnm)
                            act_samples[rnm] = (
                                sample if act_refine_match_raw
                                else _maybe_quantize_refine_samples(
                                    sample,
                                    act_quant=refine_act_quant,
                                    bits=refine_act_bits,
                                    block_size=refine_act_block_size,
                                )
                            )
                    del refreshed
                    flush_gpu_memory()
        if n_router_skipped:
            print(f"  Skipped {n_router_skipped} MoE router layer(s) from structural pruning")
        if n_oom_skipped:
            print(f"  Skipped {n_oom_skipped} oversized layer(s) (nf > 30M) — left at quant baseline")

        if layer_diag:
            total_err = sum(d["frob_err"] for d in layer_diag)
            total_changed = sum(d["n_changed"] for d in layer_diag)
            sorted_diag = sorted(layer_diag, key=lambda d: d["frob_err"], reverse=True)
            print(f"\n  ── Per-layer structural damage (top 20) ──")
            print(f"  {'Layer':<45} {'Shape':>14} {'Changed':>10} {'FrobErr':>12} {'%Total':>7}")
            for d in sorted_diag[:20]:
                short_nm = d["name"].replace("model.layers.", "L")
                pct = d["frob_err"] / total_err * 100 if total_err > 0 else 0
                print(f"  {short_nm:<45} {str(d['shape']):>14} {d['n_changed']:>10} "
                      f"{d['frob_err']:>12.4f} {pct:>6.2f}%")
            by_type = {}
            for d in layer_diag:
                lt = d["name"].rsplit(".", 1)[-1]
                if lt not in by_type:
                    by_type[lt] = {"err": 0, "changed": 0, "count": 0}
                by_type[lt]["err"] += d["frob_err"]
                by_type[lt]["changed"] += d["n_changed"]
                by_type[lt]["count"] += 1
            print(f"\n  ── Summary by layer type ──")
            print(f"  {'Type':<18} {'Count':>6} {'Changed':>12} {'FrobErr':>14} {'%Total':>7}")
            for lt, v in sorted(by_type.items(), key=lambda x: x[1]["err"], reverse=True):
                pct = v["err"] / total_err * 100 if total_err > 0 else 0
                print(f"  {lt:<18} {v['count']:>6} {v['changed']:>12} {v['err']:>14.4f} {pct:>6.2f}%")
            print(f"  {'TOTAL':<18} {len(layer_diag):>6} {total_changed:>12} {total_err:>14.4f}")

        # MoE packed expert tensors: enforce structural 1:Q on each expert slice.
        # The packed tensor is iterated per-expert and treated as a 2D linear
        # weight along the in_f (last) axis. Routers are NOT enforced (already
        # filtered out by role classification).
        try:
            hidden_for_moe = int(model.config.hidden_size)
        except AttributeError:
            hidden_for_moe = None
        moe_n_processed = 0
        moe_n_experts_total = 0
        moe_hessian_processed = 0
        moe_weight_scale_overrides = {}
        if skip_moe_packed_prune:
            print("  [Skip prune] MoE packed expert tensors stay as source NVFP4")
        elif hidden_for_moe is not None:
            moe_targets = list(_iter_moe_packed_targets(model, hidden_for_moe))
            moe_to_enforce = [(fn, p, attr_name, parent, role, hax) for (fn, parent, attr_name, p, role, hax) in moe_targets
                              if role in ("consumer", "producer")]
            try:
                moe_chunk = int(os.environ.get("SMS_MOE_EXPERT_CHUNK", "16"))
            except ValueError:
                moe_chunk = 16
            moe_chunk = max(1, moe_chunk)
            for fn, param, attr_name, parent, role, hax in tqdm(moe_to_enforce, desc="  MoE experts"):
                if param.dim() != 3:
                    continue
                n_experts = param.shape[0]
                if param.shape[-1] % BLOCK_SIZE != 0:
                    continue
                expert_container_name = fn.rsplit(".", 1)[0]
                use_expert_hessian = (
                    qwen_expert_hessian is not None
                    and qwen_expert_hessian.has_module(expert_container_name)
                )
                expert_step = 1 if use_expert_hessian else moe_chunk
                for start in range(0, n_experts, expert_step):
                    end = min(start + expert_step, n_experts)
                    W_e = param.data[start:end]
                    flat_shape = W_e.shape
                    W_2d = W_e.reshape(-1, flat_shape[-1])
                    if W_2d.shape[-1] % BLOCK_SIZE != 0:
                        continue
                    H_expert = None
                    if use_expert_hessian:
                        H_expert = qwen_expert_hessian.get_blocks(
                            expert_container_name, start, role
                        ).to(W_2d.device)
                    moe_packed_psro = os.environ.get("SMS_MOE_PACKED_PSRO") == "1"
                    try:
                        moe_packed_scr_passes = int(os.environ.get("SMS_MOE_PACKED_SCR_PASSES", "0"))
                    except ValueError:
                        moe_packed_scr_passes = 0
                    moe_packed_hoss = os.environ.get("SMS_MOE_PACKED_HOSS", "0") == "1"
                    moe_packed_psro_hoss = os.environ.get(
                        "SMS_MOE_PACKED_PSRO_HOSS",
                        "1" if moe_packed_hoss else "0",
                    ) == "1"
                    try:
                        moe_packed_hoss_points = int(os.environ.get("SMS_MOE_PACKED_HOSS_POINTS", str(hoss_points)))
                    except ValueError:
                        moe_packed_hoss_points = hoss_points
                    moe_packed_scr = moe_packed_psro and moe_packed_scr_passes > 0
                    expert_hess_damp = (
                        hess_damp_mlp if hess_damp_mlp is not None else hess_damp
                    )
                    with torch.cuda.device(W_2d.device) if W_2d.device.type == "cuda" else nullcontext():
                        W_out, blk_sc = enforce_quarter_structured(
                            W_2d,
                            max_per_quarter=keep,
                            quarter=quarter,
                            H_blocks=H_expert,
                            structured_hoss=(
                                structured_hoss if use_expert_hessian
                                else moe_packed_hoss
                            ),
                            use_psro=(
                                use_psro if use_expert_hessian
                                else use_psro and moe_packed_psro
                            ),
                            n_swap=structural_swap_passes,
                            hoss_points=(
                                hoss_points if use_expert_hessian
                                else moe_packed_hoss_points
                            ),
                            psro_hoss=(
                                psro_hoss if use_expert_hessian
                                else moe_packed_psro_hoss
                            ),
                            recode_cost_mode=recode_cost_mode,
                            shift_refine=(
                                shift_refine if use_expert_hessian else moe_packed_scr
                            ),
                            mul_refine=(
                                mul_refine if use_expert_hessian else moe_packed_scr
                            ),
                            scr_passes=(
                                scr_passes if use_expert_hessian
                                else moe_packed_scr_passes
                            ),
                            hess_damp=(expert_hess_damp if use_expert_hessian else 0.0),
                            use_fullh_psro=(use_fullh_psro and use_expert_hessian),
                            fullh_refine=(fullh_refine and use_expert_hessian),
                            use_fp8_scale_aware=(
                                use_fp8_scale_aware
                                and (use_expert_hessian or moe_packed_psro)
                            ),
                            structural_search=structural_search,
                        )
                        param.data[start:end].copy_(W_out.reshape(flat_shape))
                    if use_expert_hessian and blk_sc is not None:
                        checkpoint_prefix = fn.rsplit(".", 1)[0]
                        if attr_name == "gate_up_proj":
                            middle = blk_sc.shape[0] // 2
                            gate_scale, gate_scale2 = _quantize_scale_to_fp8(
                                blk_sc[:middle]
                            )
                            up_scale, up_scale2 = _quantize_scale_to_fp8(
                                blk_sc[middle:]
                            )
                            moe_weight_scale_overrides[
                                f"{checkpoint_prefix}.{start}.gate_proj.weight"
                            ] = (gate_scale.cpu(), gate_scale2.cpu())
                            moe_weight_scale_overrides[
                                f"{checkpoint_prefix}.{start}.up_proj.weight"
                            ] = (up_scale.cpu(), up_scale2.cpu())
                        elif attr_name == "down_proj":
                            down_scale, down_scale2 = _quantize_scale_to_fp8(blk_sc)
                            moe_weight_scale_overrides[
                                f"{checkpoint_prefix}.{start}.down_proj.weight"
                            ] = (down_scale.cpu(), down_scale2.cpu())
                        moe_hessian_processed += 1
                    del W_out, blk_sc, W_2d, W_e
                    if H_expert is not None:
                        del H_expert
                    moe_n_experts_total += end - start
                moe_n_processed += 1
                if param.device.type == "cuda":
                    with torch.cuda.device(param.device):
                        torch.cuda.empty_cache()
            if moe_n_processed:
                print(f"  Enforced structured 1:{quarter} on {moe_n_processed} MoE packed tensors "
                      f"({moe_n_experts_total} expert slices)")
            if moe_hessian_processed:
                model._sms_fused_moe_weight_scales = moe_weight_scale_overrides
                print(f"  [routing-aware] applied expert Hessian/HOSS to "
                      f"{moe_hessian_processed} fused expert slices")

        fa = FP4V.to(get_model_input_device(model))
        fc = FP4C.to(fa.device)
        for nm in tqdm(lns, desc="  Verify structured"):
            W = _layer_dense_weight(model, nm)  # transient if NVFP4Packed
            if W.device.type == "meta":
                continue
            dev = W.device
            out_f, in_f = W.shape
            ng = in_f // BLOCK_SIZE
            nu = ng * BLOCK_SIZE
            if ng == 0:
                continue
            with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
                flat = W[:, :nu].float().reshape(-1, BLOCK_SIZE)
                sc = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
                mg = flat.abs() / sc * 6
                idx, _ = qn_chunked(mg, FP4V.to(dev))
                cats = (FP4C.to(dev)[idx.long()] == 2).reshape(-1, BLOCK_SIZE)
                shift_add_parts = [
                    cats[:, qs:min(qs + quarter, BLOCK_SIZE)].sum(-1)
                    for qs in range(0, BLOCK_SIZE, quarter)
                ]
                shift_add_q = torch.stack(shift_add_parts, dim=-1)
                lk = keep
                if lm_head_free and ("lm_head" in nm or "embed_out" in nm):
                    lk = quarter
                if _is_router(nm):
                    lk = quarter
                n_ok += (shift_add_q <= lk).sum().item()
                n_total += shift_add_q.numel()
                del flat, sc, mg, idx, shift_add_q
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        dt = time.time() - t0
        totals = _aggregate_layer_categories(model, lns)
        shift_pct = compute_shift_pct(totals)
        shift_add_pct = (totals.get("shift_add", totals.get("mul", 0))
                         / max(totals["total"], 1) * 100)
        energy_pct = compute_energy_pct(totals)
        tag = build_enforced_tag(
            max_m1=max_m1,
            quant_method=quant_method,
            structured=structured,
            lm_head_free=lm_head_free,
        )
        calib_dataset = (
            "wikitext-2-raw-v1" if calib_source == "wikitext" else calib_source
        )
        intra_roles_meta = (
            sorted(hess_refresh_intra_roles)
            if hess_refresh_intra_roles is not None else None
        )
        meta = {
            "model": model_name,
            "stage": "pruning",
            "method": "structured_enforce_packed_runtime",
            "quant_method": quant_method,
            "source_variant": source_tag,
            "source_checkpoint": source_dir,
            "source_storage": quant_meta.get("storage", "dense") if quant_meta else "dense",
            "prune_space": resolved_prune_space,
            "calibration_dataset": calib_dataset,
            "calib_source": calib_source,
            "structured": structured,
            "max_shift_add": max_m1,
            "lm_head_free": lm_head_free,
            "structured_hoss": structured_hoss,
            "channel_perm": channel_perm,
            "use_psro": use_psro,
            "use_fullh_psro": use_fullh_psro,
            "fullh_refine": fullh_refine,
            "hoss_points": hoss_points,
            "recode_cost_mode": recode_cost_mode,
            "structural_swap_passes": structural_swap_passes,
            "recode_trace_path": recode_trace_path,
            **_sms_runtime_config(),
            "structural_search": structural_search,
            "structural_search_roles": (
                sorted(structural_search_roles)
                if structural_search_roles else None
            ),
            "code_refine": code_refine,
            "code_refine_passes": code_refine_passes,
            "code_refine_roles": (
                sorted(code_refine_roles)
                if code_refine_roles else None
            ),
            "psro_hoss": psro_hoss,
            "psro_hoss_layers": psro_hoss_layers,
            "shift_refine": shift_refine,
            "shift_add_refine": mul_refine,
            "scr_passes": scr_passes,
            "hess_damp": hess_damp,
            "hess_damp_attn": hess_damp_attn,
            "hess_damp_mlp": hess_damp_mlp,
            "hess_damp_lm_head": hess_damp_lm_head,
            "hess_damp_auto": hess_damp_auto,
            "hess_refresh": hess_refresh,
            "hess_refresh_chunks": hess_refresh_chunks,
            "hess_refresh_intra": hess_refresh_intra,
            "hess_refresh_intra_roles": intra_roles_meta,
            "hess_refresh_intra_skip_moe": hess_refresh_intra_skip_moe,
            "hess_ctx_size": hess_ctx_size,
            "hess_max_chunks": hess_max_chunks,
            "hess_act_quant": hess_act_quant,
            "hess_act_bits": hess_act_bits,
            "hess_act_block_size": hess_act_block_size,
            "refine_act_quant": refine_act_quant,
            "refine_act_bits": refine_act_bits,
            "refine_act_block_size": refine_act_block_size,
            "act_refine_match_raw": act_refine_match_raw,
            "routing_aware_moe": routing_aware_moe,
            "qwen_fused_moe_hessian": bool(
                qwen_expert_hessian is not None
                and qwen_expert_hessian.module_count
            ),
            "qwen_fused_moe_modules": (
                qwen_expert_hessian.module_count
                if qwen_expert_hessian is not None else 0
            ),
            "qwen_fused_moe_experts_observed": (
                qwen_expert_hessian.observed_expert_count()
                if qwen_expert_hessian is not None else 0
            ),
            "qwen_fused_moe_slices_corrected": moe_hessian_processed,
            "moe_parallel": moe_parallel,
            "native_pruner": native_pruner,
            "moe_fast_experts": moe_fast_experts,
            "skip_moe_packed_prune": skip_moe_packed_prune,
            "moe_packed_hoss": os.environ.get("SMS_MOE_PACKED_HOSS", "0") == "1",
            "moe_packed_psro": os.environ.get("SMS_MOE_PACKED_PSRO", "0") == "1",
            "moe_packed_psro_hoss": os.environ.get("SMS_MOE_PACKED_PSRO_HOSS"),
            "moe_packed_scr_passes": os.environ.get("SMS_MOE_PACKED_SCR_PASSES"),
            "moe_packed_hoss_points": os.environ.get("SMS_MOE_PACKED_HOSS_POINTS"),
            "moe_fast_hoss": os.environ.get("SMS_MOE_FAST_HOSS", "0") == "1",
            "moe_fast_psro_hoss": os.environ.get("SMS_MOE_FAST_PSRO_HOSS"),
            "moe_fast_scr_passes": os.environ.get("SMS_MOE_FAST_SCR_PASSES"),
            "moe_fast_hoss_points": os.environ.get("SMS_MOE_FAST_HOSS_POINTS"),
            "act_refine_frac": act_refine_frac,
            "act_refine_max_blocks": act_refine_max_blocks,
            "act_refine_topk": act_refine_topk,
            "act_refine_samples": act_refine_samples,
            "row_scale_refine": row_scale_refine,
            "row_scale_refine_clip": row_scale_refine_clip,
            "row_scale_refine_roles": (
                sorted(row_scale_refine_roles)
                if row_scale_refine_roles else None
            ),
            "block_scale_refine": block_scale_refine,
            "block_scale_refine_passes": block_scale_refine_passes,
            "block_scale_refine_clip": block_scale_refine_clip,
            "block_scale_refine_roles": (
                sorted(block_scale_refine_roles)
                if block_scale_refine_roles else None
            ),
            "fp8_scale_aware": use_fp8_scale_aware,
            "categories": totals,
            "category_semantics": {
                "skip": "zero",
                "shift": "0.5/1/2/4 shift-compatible",
                "shift_add": "1.5/3/6 shift+add",
            },
            "shift_pct": round(shift_pct, 2),
            "shift_compatible_pct": round(shift_pct, 2),
            "shift_add_pct": round(shift_add_pct, 2),
            "energy_pct": round(energy_pct, 2),
            "self_consistent_pct": round((n_ok / max(n_total, 1)) * 100, 4),
            "time": round(dt),
        }
        if recode_trace_path and recode_trace_records is not None:
            trace_dir = os.path.dirname(recode_trace_path)
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
            with open(recode_trace_path, "w", encoding="utf-8") as f:
                json.dump({
                    "metadata": {
                        "model": model_name,
                        "structured": structured,
                        "max_shift_add": max_m1,
                        "calib_source": calib_source,
                        "hess_ctx_size": hess_ctx_size,
                        "hess_max_chunks": hess_max_chunks,
                        "recode_cost_mode": recode_cost_mode,
                        "structural_swap_passes": structural_swap_passes,
                        "structured_hoss": structured_hoss,
                        "hoss_points": hoss_points,
                        "use_psro": use_psro,
                        "shift_refine": shift_refine,
                        "shift_add_refine": mul_refine,
                    },
                    "layers": recode_trace_records,
                }, f, indent=2)
        if native_pruner:
            # Walk model: NVFP4PackedLinear modules export packed format
            # directly (codes + FP8 scale + FP32 scale_2); plain nn.Linear
            # (BF16-source from selective quant) saved as-is. No CPU bf16
            # shadow.
            print("  [Native] exporting packed state dict directly from "
                  "NVFP4PackedLinear modules (no BF16 shadow)")
            sd = _model_export_packed_state_dict(
                model,
                enforce_1q=bool(structured),
                quarter=quarter,
                keep_shift_add=keep,
            )
            free_model(model)
            flush_gpu_memory()
            # Save without re-packing (weights already packed in-place).
            packed_count = sum(
                1
                for k, v in sd.items()
                if (
                    k.endswith(".weight")
                    and torch.is_tensor(v)
                    and v.dtype == torch.uint8
                    and packed_weight_scale_key(k) in sd
                )
            )
            meta.update({
                "storage": PACKED_STORAGE,
                "block_size": BLOCK_SIZE,
                "scale_dtype": str(FP8_SCALE_DTYPE).replace("torch.", ""),
                "scale2_dtype": "float32",
                "packed_weight_count": packed_count,
            })
            save_state_dict(sd, output_dir, tag, meta, pack_weights=[],
                            block_scales={})
            del sd
            flush_gpu_memory()
            return meta, totals

        sd = model.state_dict()
        free_model(model)
        flush_gpu_memory()
        save_state_dict(sd, output_dir, tag, meta, pack_weights=linear_weight_keys(lns),
                        block_scales=psro_block_scales, enforce_1q=True,
                        quarter=quarter, keep_shift_add=keep)
        del sd
        flush_gpu_memory()
        return meta, totals

    ctx, _ = load_calib_and_eval_texts(quick_test)
    dev = get_model_input_device(model)
    _init_ctx = min(hess_ctx_size, len(ctx)) if hess_ctx_size else 500
    ce = tok("\n\n".join(ctx[:_init_ctx]), return_tensors="pt",
             truncation=True, max_length=128 * 256)
    calib_ids = ce.input_ids.to(dev)
    nc = min(128, calib_ids.shape[1] // 2048)

    print(f"  Calibrating block Hessian ({nc} chunks)...")
    hess_col = BlockHessianCollector(model, lns)
    for i in tqdm(range(nc), desc="  Calibration"):
        with torch.no_grad():
            model(calib_ids[:, i*2048:(i+1)*2048])
    hess_col.remove()
    hess_col.finalize()
    del calib_ids, ce
    flush_gpu_memory()
    print(f"  Collected {len(hess_col.h_blocks)} block Hessians (16x16)")
    tag = build_pruned_tag(
        sr,
        max_m1=max_m1,
        lm_head_free=lm_head_free,
        quant_method=quant_method,
        prune_space=resolved_prune_space,
    )

    sensitivities = {}
    med_sens = 1.0
    print("  Estimating layer sensitivities...")
    for nm in lns:
        if hess_col.has(nm):
            W_src = gm(model, nm).weight.data
            if W_src.device.type == 'meta':
                continue
            H_blk = hess_col.get(nm)
            hd = H_blk.diagonal(dim1=-2, dim2=-1).reshape(-1)
            sensitivities[nm] = estimate_layer_sensitivity(W_src, hd.to(W_src.device))
            del H_blk, hd
            flush_gpu_memory()
    sens_vals = [v for v in sensitivities.values() if v > 0]
    med_sens = sorted(sens_vals)[len(sens_vals) // 2] if sens_vals else 1.0

    layer_srs = {}
    for nm, s_val in sensitivities.items():
        ratio = s_val / (med_sens + 1e-12)
        layer_srs[nm] = max(0.3, min(0.90, sr - 0.05 * (ratio - 1.0)))

    tc = {"skip": 0, "shift": 0, "shift_add": 0, "mul": 0, "total": 0}
    total_model_params = sum(gm(model, nm).weight.numel() for nm in lns
                             if gm(model, nm).weight.device.type != 'meta')
    remaining_shift_budget = round(total_model_params * sr)
    remaining_params = total_model_params

    if hess_refresh:
        block_groups = {}
        for nm in lns:
            parts = nm.split(".")
            blk_key = None
            for i, p in enumerate(parts):
                if p.isdigit():
                    blk_key = ".".join(parts[:i + 1])
                    break
            if blk_key is None:
                blk_key = "__other__"
            block_groups.setdefault(blk_key, []).append(nm)
        block_keys = list(block_groups.keys())
        ctx_cl, _ = load_calib_and_eval_texts(quick_test)
        ce_cl = tok("\n\n".join(ctx_cl[:500]), return_tensors="pt",
                    truncation=True, max_length=128 * 256)
        calib_ids_cl = ce_cl.input_ids.to(dev)
        default_hess_chunks = max(8, nc // 4)
        nc_refresh = (hess_refresh_chunks if hess_refresh_chunks is not None
                      else default_hess_chunks)
        nc_refresh = min(nc_refresh, calib_ids_cl.shape[1] // 2048)
        print(f"  SPBHR: {len(block_keys)} blocks, refreshing Hessians with {nc_refresh} chunks per boundary")

    for nm in tqdm(lns, desc=f"  Pruning sr={sr}"):
        w_dev = gm(model, nm).weight.device
        W_orig = gm(model, nm).weight.data.clone()
        if hess_col.has(nm):
            H_blk = hess_col.get(nm).to(w_dev)
        else:
            ng = W_orig.shape[-1] // BLOCK_SIZE
            H_blk = torch.eye(BLOCK_SIZE, device=w_dev).unsqueeze(0).expand(max(ng, 1), -1, -1)

        if use_adaptive_sr and remaining_params > 0:
            l_sr = max(0.3, min(0.90, remaining_shift_budget / remaining_params))
        else:
            l_sr = sr

        W_target = W_orig.float()
        W_pruned, cats = prune_layer(W_target, H_blk, sr=l_sr, ablation=ablation)

        W_final = W_pruned.float()
        banned = ablation.get("banned_codes") if ablation else None
        layer_max_m1 = max_m1
        if lm_head_free and ("lm_head" in nm or "embed_out" in nm):
            layer_max_m1 = None
        W_final, cats = enforce_constraints(
            W_final, sr=l_sr, banned_codes=banned, max_m1=layer_max_m1)
        W_final = _project_runtime_weight(W_final, bs=BLOCK_SIZE, ste=False)

        gm(model, nm).weight.data.copy_(W_final.to(W_orig.dtype))
        for k_cat in tc:
            tc[k_cat] += cats[k_cat]
        remaining_shift_budget -= (cats['skip'] + cats['shift'])
        remaining_params -= cats['total']

        if hess_refresh:
            blk_key = "__other__"
            parts = nm.split(".")
            for i, p in enumerate(parts):
                if p.isdigit():
                    blk_key = ".".join(parts[:i + 1])
                    break
            if nm == block_groups[blk_key][-1]:
                remaining_lns = []
                found = False
                for bk in block_keys:
                    if bk == blk_key:
                        found = True
                        continue
                    if found:
                        remaining_lns.extend(block_groups[bk])
                if remaining_lns:
                    new_hess = BlockHessianCollector(model, remaining_lns)
                    for ci in range(nc_refresh):
                        with torch.no_grad():
                            model(calib_ids_cl[:, ci * 2048:(ci + 1) * 2048])
                    new_hess.remove()
                    new_hess.finalize()
                    for rnm in remaining_lns:
                        if new_hess.has(rnm):
                            hess_col.h_blocks[rnm] = new_hess.h_blocks[rnm]
                            hess_col.counts[rnm] = new_hess.counts[rnm]
                    del new_hess

    if hess_refresh:
        del calib_ids_cl, ce_cl
    flush_gpu_memory()

    dt = time.time() - t0
    shift_pct = compute_shift_pct(tc)
    energy_pct = compute_energy_pct(tc)
    shift_add_pct = (tc.get("shift_add", tc.get("mul", 0)) / max(tc["total"], 1) * 100)
    print(f"\n  Result: shift={shift_pct:.1f}%  shift+add={shift_add_pct:.1f}%  Energy={energy_pct:.1f}%  ({dt:.0f}s)")

    calib_dataset = (
        "wikitext-2-raw-v1" if calib_source == "wikitext" else calib_source
    )
    intra_roles_meta = (
        sorted(hess_refresh_intra_roles)
        if hess_refresh_intra_roles is not None else None
    )
    meta = {
        "model": model_name,
        "stage": "pruning",
        "method": "v12_pruner_packed_runtime",
        "quant_method": quant_method,
        "source_variant": source_tag,
        "source_checkpoint": source_dir,
        "source_storage": quant_meta.get("storage", "dense") if quant_meta else "dense",
        "prune_space": resolved_prune_space,
        "calibration_dataset": calib_dataset,
        "calib_source": calib_source,
        "sr": sr,
        "hess_refresh": hess_refresh,
        "hess_refresh_chunks": hess_refresh_chunks,
        "hess_refresh_intra": hess_refresh_intra,
        "hess_refresh_intra_roles": intra_roles_meta,
        "hess_refresh_intra_skip_moe": hess_refresh_intra_skip_moe,
        "hess_ctx_size": hess_ctx_size,
        "hess_max_chunks": hess_max_chunks,
        "use_fullh_psro": use_fullh_psro,
        "fullh_refine": fullh_refine,
        "code_refine": code_refine,
        "code_refine_passes": code_refine_passes,
        "code_refine_roles": (
            sorted(code_refine_roles)
            if code_refine_roles else None
        ),
        "hoss_points": hoss_points,
        **_sms_runtime_config(),
        "structural_search": structural_search,
        "structural_search_roles": (
            sorted(structural_search_roles)
            if structural_search_roles else None
        ),
        "exact_refine_frac": exact_refine_frac,
        "exact_refine_max_blocks": exact_refine_max_blocks,
        "exact_refine_topk": exact_refine_topk,
        "act_refine_frac": act_refine_frac,
        "act_refine_max_blocks": act_refine_max_blocks,
        "act_refine_topk": act_refine_topk,
        "act_refine_samples": act_refine_samples,
        "row_scale_refine": row_scale_refine,
        "row_scale_refine_clip": row_scale_refine_clip,
        "row_scale_refine_roles": (
            sorted(row_scale_refine_roles)
            if row_scale_refine_roles else None
        ),
        "block_scale_refine": block_scale_refine,
        "block_scale_refine_passes": block_scale_refine_passes,
        "block_scale_refine_clip": block_scale_refine_clip,
        "block_scale_refine_roles": (
            sorted(block_scale_refine_roles)
            if block_scale_refine_roles else None
        ),
        "routing_aware_moe": routing_aware_moe,
        "moe_parallel": moe_parallel,
        "native_pruner": native_pruner,
        "moe_fast_experts": moe_fast_experts,
        "skip_moe_packed_prune": skip_moe_packed_prune,
        "moe_packed_hoss": os.environ.get("SMS_MOE_PACKED_HOSS", "0") == "1",
        "moe_packed_psro": os.environ.get("SMS_MOE_PACKED_PSRO", "0") == "1",
        "moe_packed_psro_hoss": os.environ.get("SMS_MOE_PACKED_PSRO_HOSS"),
        "moe_packed_scr_passes": os.environ.get("SMS_MOE_PACKED_SCR_PASSES"),
        "moe_packed_hoss_points": os.environ.get("SMS_MOE_PACKED_HOSS_POINTS"),
        "moe_fast_hoss": os.environ.get("SMS_MOE_FAST_HOSS", "0") == "1",
        "moe_fast_psro_hoss": os.environ.get("SMS_MOE_FAST_PSRO_HOSS"),
        "moe_fast_scr_passes": os.environ.get("SMS_MOE_FAST_SCR_PASSES"),
        "moe_fast_hoss_points": os.environ.get("SMS_MOE_FAST_HOSS_POINTS"),
        "skip_prune_regex": skip_prune_regex,
        "skip_prune_layers": skip_prune_lns,
        "fp8_scale_aware": use_fp8_scale_aware,
        "categories": {k: v for k, v in tc.items() if k != "mul"},
        "category_semantics": {
            "skip": "zero",
            "shift": "0.5/1/2/4 shift-compatible",
            "shift_add": "1.5/3/6 shift+add",
        },
        "shift_pct": round(shift_pct, 2),
        "shift_compatible_pct": round(shift_pct, 2),
        "shift_add_pct": round(shift_add_pct, 2),
        "energy_pct": round(energy_pct, 2),
        "time": round(dt),
    }
    sd = model.state_dict()
    free_model(model)
    flush_gpu_memory()

    save_state_dict(sd, output_dir, tag, meta, pack_weights=linear_weight_keys(lns))
    del sd
    flush_gpu_memory()
    return meta, tc


def main():
    parser = argparse.ArgumentParser(
        description="Prune a packed NVFP4 checkpoint and save a packed NVFP4 checkpoint",
    )
    parser.add_argument("--model", type=str, required=True, help="HF model name/path")
    parser.add_argument("--source_checkpoint", type=str, required=True,
                        help="Packed checkpoint dir, shard, or metadata.json")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--sr", type=float, default=0.70)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--no_adaptive_sr", action="store_true")
    parser.add_argument("--quant_method", type=str, default="omniquant")
    parser.add_argument("--omniquant_iters", type=int, default=200)
    parser.add_argument("--gptq_group_size", type=int, default=128)
    parser.add_argument("--max_shift_add", dest="max_m1", type=int, default=None,
                        help="Per-16-code block SHIFT+ADD budget; use with --structured for 1:Q runs")
    parser.add_argument("--lm_head_free", action="store_true")
    parser.add_argument("--structured", type=str, default=None,
                        help="Structured SHIFT+ADD pattern, e.g. 1:4. 0.5 counts as SHIFT.")
    parser.add_argument("--prune_space", type=str, default="runtime", choices=["auto", "runtime"])
    parser.add_argument("--no_struct_hoss", action="store_true",
                        help="Disable structure-aware HOSS scale search (use absmax baseline)")
    parser.add_argument("--no_channel_perm", action="store_true",
                        help="Disable Hessian-guided channel permutation (down_proj)")
    parser.add_argument("--no_psro", action="store_true",
                        help="Disable PSRO (Post-Structural Scale Re-optimization). "
                             "PSRO is ON by default for structured pruning.")
    parser.add_argument("--psro_hoss", action="store_true",
                        help="PSRO-aware HOSS: use projection ratio R as the HOSS "
                             "scale scoring metric instead of MSE.")
    parser.add_argument("--psro_hoss_layers", type=str, default="all",
                        choices=["all", "attn", "mlp"],
                        help="Apply PSRO-HOSS only to specific layer types.")
    parser.add_argument("--shift_refine", action="store_true",
                        help="SCR (Shift-Code Refinement): coordinate-descent over "
                             "non-SHIFT+ADD positions maximizing projection ratio R.")
    parser.add_argument("--shift_add_refine", action="store_true",
                        help="SACR (SHIFT+ADD-Code Refinement): coordinate-descent over "
                             "SHIFT+ADD positions {1.5,3,6}/6 maximizing projection "
                             "ratio R. Preserves 1:Q constraint.")
    parser.add_argument("--scr_passes", type=int, default=10,
                        help="Max SCR/SACR coordinate-descent passes (default 10).")
    parser.add_argument("--hess_damp", type=float, default=0.0,
                        help="Hessian dampening fraction (Tikhonov): hp += damp * hp.mean().")
    parser.add_argument("--hess_damp_attn", type=float, default=None,
                        help="Override hess_damp for attention layers only.")
    parser.add_argument("--hess_damp_mlp", type=float, default=None,
                        help="Override hess_damp for MLP layers only.")
    parser.add_argument("--hess_damp_lm_head", type=float, default=None,
                        help="Override hess_damp for lm_head/embed_out only. "
                             "Useful because lm_head has very different H statistics "
                             "(tied vocabulary projection).")
    parser.add_argument("--hess_damp_auto", action="store_true",
                        help="Select per-layer Hessian damping at runtime from "
                             "the Hessian diagonal spread. Uses the larger of "
                             "the auto value and any manual layer override.")
    parser.add_argument("--hoss_points", type=int, default=12,
                        help="Number of HOSS multiplier grid points (default: 12).")
    parser.add_argument("--recode_cost_mode", type=str, default="diagonal",
                        choices=["diagonal", "magnitude", "uniform"],
                        help="Greedy structural demotion cost. 'diagonal' is "
                             "the SMS Hessian score, 'magnitude' drops H for "
                             "the naive magnitude ablation, and 'uniform' "
                             "keeps only legality/order effects.")
    parser.add_argument("--structural_swap_passes", type=int, default=15,
                        help="Max passes for the budget-preserving structural "
                             "swap search. Use 0 for Step-1-only ablations.")
    parser.add_argument("--recode_trace_path", type=str, default=None,
                        help="Write per-layer demoted-vs-kept "
                             "H_ii*delta^2 recoding score summaries to JSON.")
    fp8_reround_group = parser.add_mutually_exclusive_group()
    fp8_reround_group.add_argument(
        "--fp8_final_reround",
        dest="fp8_final_reround",
        action="store_true",
        default=None,
        help="Round final combined scales back to the deployable FP8 scale grid.",
    )
    fp8_reround_group.add_argument(
        "--no_fp8_final_reround",
        dest="fp8_final_reround",
        action="store_false",
        help="Disable final FP8-grid rerounding even if SMS_FP8_FINAL_REROUND is set.",
    )
    parser.add_argument(
        "--hoss_max_mult",
        type=float,
        default=None,
        help="Extend the HOSS scale multiplier grid up to this value. "
             "Default uses SMS_HOSS_MAX_MULT or 1.0.",
    )
    parser.add_argument(
        "--hoss_extra_step",
        type=float,
        default=None,
        help="Step size for HOSS multipliers above 1.0. "
             "Default uses SMS_HOSS_EXTRA_STEP or 0.05.",
    )
    parser.add_argument("--hess_refresh", action="store_true",
                        help="SPBHR (Sequential Per-Block Hessian Refresh): at each "
                             "transformer-block boundary, re-collect block Hessians "
                             "for downstream layers using real activations from the "
                             "already-pruned upstream blocks.")
    parser.add_argument("--hess_refresh_chunks", type=int, default=None,
                        help="Number of 2048-token chunks per block-boundary Hessian "
                             "refresh (default: 16 for structured, max(8, initial/4) for v12).")
    parser.add_argument("--hess_refresh_intra", action="store_true",
                        help="Intra-block SPBHR: additionally refresh next "
                             "role-group Hessian within the same block.")
    parser.add_argument("--hess_refresh_intra_roles", type=str, default=None,
                        help="Comma-separated list of role-groups to refresh in "
                             "intra-block SPBHR (subset of {qkv,o,gu,d}; "
                             "projection aliases q/k/v/gate/up/down are accepted).")
    parser.add_argument("--hess_refresh_intra_skip_moe", action="store_true",
                        help="Skip intra-block Hessian refresh after pruning "
                             "MoE expert layers (refresh forward through 512 "
                             "experts is ~10× the cost with negligible gain).")
    parser.add_argument("--routing_aware_moe", action="store_true",
                        help="Weight per-expert Hessian by router gate² so each "
                             "expert's H reflects its real routed-token "
                             "distribution. Supports Nemotron-H expert "
                             "linears and fused Qwen MoE tensors; fused Qwen "
                             "collection remains active with "
                             "--moe_fast_experts.")
    parser.add_argument("--moe_parallel", action="store_true",
                        help="Prune MoE expert layers in parallel via per-GPU "
                             "thread pool. Independent across experts within a "
                             "MoE block; ~4× speedup on 4 GPUs. Implies "
                             "--hess_refresh_intra_skip_moe (refresh would "
                             "serialize the batch).")
    parser.add_argument("--moe_fast_experts", action="store_true",
                        help="Use Hessian-free fast structured enforcement for "
                             "routed MoE expert linears while keeping Hessian "
                             "guidance for non-expert/shared layers. When "
                             "combined with --routing_aware_moe, fused Qwen "
                             "experts use their dedicated router-Hessian path.")
    parser.add_argument("--skip_moe_packed_prune", action="store_true",
                        help="Leave packed MoE expert tensors untouched while "
                             "pruning regular NVFP4 linear modules.")
    parser.add_argument("--skip_prune_regex", type=str, default=None,
                        help="Regex over module names to leave untouched in "
                             "the source checkpoint while pruning other "
                             "eligible NVFP4 linears. Default off.")
    parser.add_argument("--native_pruner", action="store_true",
                        help="Keep weights in packed NVFP4 throughout the prune "
                             "(NVFP4PackedLinear modules); dense BF16 only "
                             "materialized as a transient inside each forward / "
                             "per-layer optimization. Drops persistent GPU "
                             "memory by ~3× so 120B fits a single B200. Forward "
                             "is bit-equivalent to BF16-dequant + F.linear (no "
                             "FP4 activation quant). Recommended with "
                             "--no_channel_perm.")
    parser.add_argument("--hess_ctx_size", type=int, default=500,
                        help="Calibration paragraphs for Hessian context.")
    parser.add_argument("--hess_max_chunks", type=int, default=64,
                        help="Cap on 2048-token chunks used for Hessian "
                             "collection (internal; default 64 ≈ 131K tokens).")
    parser.add_argument("--no_fullh_psro", action="store_true",
                        help="Disable Full-H PSRO scale; fall back to the "
                             "diagonal-H approximation s* = Σhwr / Σhr² "
                             "instead of the exact block quadratic "
                             "s* = rᵀHw / rᵀHr (default ON when H is "
                             "available).")
    parser.add_argument("--fullh_refine", action="store_true",
                        help="Use the exact full-block Hessian objective for "
                             "SCR/SACR coordinate refinement when Full-H PSRO "
                             "is available. Default keeps the historical "
                             "diagonal-H refinement path.")
    parser.add_argument("--code_refine", action="store_true",
                        help="After SCR/SACR, greedily re-optimize each FP4 "
                             "codepoint over the full codebook while preserving "
                             "the 1:N structural count, then re-solve PSRO "
                             "scale after each pass.")
    parser.add_argument("--code_refine_passes", type=int, default=1,
                        help="Number of full-codebook greedy refinement passes "
                             "when --code_refine is enabled.")
    parser.add_argument("--code_refine_roles", type=str, default=None,
                        help="Comma-separated projection roles to run "
                             "--code_refine on. Roles: q,k,v,o,gate,up,down. "
                             "Default applies to every pruned non-MoE-fast "
                             "linear layer.")
    parser.add_argument("--structural_search", type=str, default="swap",
                        choices=["swap", "lane_diag", "lane_fullh", "lane_fullh_wide"],
                        help="Search used after the fast 1:N collapse. "
                             "'swap' is the historical collapsed-M1 swap path; "
                             "'lane_diag' directly re-evaluates the single "
                             "SHIFT+ADD lane per group with diagonal-H PSRO, "
                             "including originally SHIFT-only lanes; "
                             "'lane_fullh' uses the same compact lane search "
                             "with the full block-Hessian PSRO objective; "
                             "'lane_fullh_wide' additionally opens top-2 "
                             "SHIFT-compatible choices for non-M1 lanes.")
    parser.add_argument("--structural_search_roles", type=str, default=None,
                        help="Comma-separated projection roles that receive "
                             "the selected structural_search. Other roles use "
                             "the historical swap path. Roles: q,k,v,o,gate,"
                             "up,down. Default applies to all layers.")
    parser.add_argument("--exact_refine_frac", type=float, default=0.0,
                        help="Refine this fraction of highest-error blocks per "
                             "layer with reduced exact 2^16 code/scale search "
                             "(default off).")
    parser.add_argument("--exact_refine_max_blocks", type=int, default=0,
                        help="Cap high-error blocks per layer for reduced exact "
                             "refinement (default 0/off).")
    parser.add_argument("--exact_refine_topk", type=int, default=2,
                        help="Candidate count per position for exact refine. "
                             "Only 2 is currently implemented.")
    parser.add_argument("--exact_refine_roles", type=str, default=None,
                        help="Comma-separated projection roles that receive "
                             "exact refine. Roles: q,k,v,o,gate,up,down. "
                             "Default applies to all eligible layers.")
    parser.add_argument("--act_refine_frac", type=float, default=0.0,
                        help="Refine this fraction of highest-error blocks per "
                             "layer using sampled activation reconstruction "
                             "residuals (default off).")
    parser.add_argument("--act_refine_max_blocks", type=int, default=0,
                        help="Cap high-error blocks per layer for activation "
                             "residual refinement (default 0/off).")
    parser.add_argument("--act_refine_topk", type=int, default=2,
                        help="Candidate count per position for activation "
                             "refine. Only 2 is currently implemented.")
    parser.add_argument("--act_refine_samples", type=int, default=512,
                        help="Raw input activation rows retained per layer for "
                             "activation residual refinement.")
    parser.add_argument("--act_refine_roles", type=str, default=None,
                        help="Comma-separated projection roles that receive "
                             "activation residual refine. Roles: q,k,v,o,gate,"
                             "up,down. Default applies to all eligible layers.")
    parser.add_argument("--hess_act_quant", type=str, default=None,
                        choices=[None, "none", "bfp", "mxint"],
                        help="Quantize Linear inputs during Hessian/statistics "
                             "collection. Use bfp or mxint to make SMS "
                             "recoding activation-quantization aware.")
    parser.add_argument("--hess_act_bits", type=int, default=4,
                        help="Activation BFP bits used by --hess_act_quant bfp.")
    parser.add_argument("--hess_act_block_size", type=int, default=16,
                        help="Activation BFP block size used by "
                             "--hess_act_quant bfp.")
    parser.add_argument("--refine_act_quant", type=str, default=None,
                        choices=[None, "none", "bfp", "mxint", "fp8_e4m3"],
                        help="Quantize only the retained activation samples "
                             "used by act/row/block refinement. Hessian "
                             "placement remains unaffected.")
    parser.add_argument("--refine_act_bits", type=int, default=8,
                        help="Activation BFP bits used by "
                             "--refine_act_quant bfp.")
    parser.add_argument("--refine_act_block_size", type=int, default=16,
                        help="Activation BFP block size used by "
                             "--refine_act_quant bfp.")
    parser.add_argument("--act_refine_match_raw", action="store_true",
                        help="For activation residual refinement, score "
                             "candidate outputs as Q(X)W_hat against raw "
                             "XW_ref. This lets the checkpoint absorb part "
                             "of BFP activation quantization error without a "
                             "runtime outlier path.")
    parser.add_argument("--row_scale_refine", action="store_true",
                        help="Closed-form per-output-row scale correction using "
                             "the retained activation samples. Preserves the "
                             "1:N FP4 code assignment and uses "
                             "--act_refine_samples as the sample cap.")
    parser.add_argument("--row_scale_refine_clip", type=float, default=0.25,
                        help="Relative per-row scale clamp for "
                             "--row_scale_refine.")
    parser.add_argument("--row_scale_refine_roles", type=str, default=None,
                        help="Comma-separated projection roles that receive "
                             "row scale refine. Roles: q,k,v,o,gate,up,down. "
                             "Default applies to all eligible layers.")
    parser.add_argument("--block_scale_refine", action="store_true",
                        help="Coordinate-descent per-block scale correction "
                             "using retained activation samples. FP4 codes and "
                             "the 1:N assignment are fixed.")
    parser.add_argument("--block_scale_refine_passes", type=int, default=1,
                        help="Coordinate-descent passes for "
                             "--block_scale_refine.")
    parser.add_argument("--block_scale_refine_clip", type=float, default=0.25,
                        help="Relative per-block scale clamp for "
                             "--block_scale_refine. Use a negative value for "
                             "unclamped updates.")
    parser.add_argument("--block_scale_refine_roles", type=str, default=None,
                        help="Comma-separated projection roles that receive "
                             "block scale refine. Roles: q,k,v,o,gate,up,down. "
                             "Default applies to all eligible layers.")
    parser.add_argument("--calib_source", type=str, default="wikitext",
                        choices=CALIB_SOURCE_CHOICES,
                        help="Calibration corpus for Hessian collection "
                             "(default wikitext). 'c4' = allenai/c4 en train "
                             "stream, 'mixed' = 50/50 interleave, "
                             "'external_mix' is a non-Wiki/C4 mix of small "
                             "public text datasets.")
    parser.add_argument("--fp8_scale_aware", action="store_true",
                        help="Round PSRO scale to FP8 e4m3 grid before the "
                             "SCR refinement so codes compensate for the "
                             "save-time scale rounding. Strict mathematical "
                             "improvement (no free parameters).")
    parser.add_argument("--monitor_jsonl", type=str, default=None,
                        help="Write resource samples/events as JSONL.")
    parser.add_argument("--monitor_interval", type=float, default=None,
                        help="Resource monitor sample interval in seconds.")
    args = parser.parse_args()

    if args.fp8_final_reround is not None:
        os.environ["SMS_FP8_FINAL_REROUND"] = "1" if args.fp8_final_reround else "0"
    if args.hoss_max_mult is not None:
        os.environ["SMS_HOSS_MAX_MULT"] = str(args.hoss_max_mult)
    if args.hoss_extra_step is not None:
        os.environ["SMS_HOSS_EXTRA_STEP"] = str(args.hoss_extra_step)

    with resource_monitor(args.monitor_jsonl, label="pruner",
                          interval_s=args.monitor_interval) as mon:
        mon.sample("args", argv=vars(args), runtime_config=_sms_runtime_config())
        with mon.stage("prune_model"):
            prune_model(
                args.model,
                args.output_dir,
                sr=args.sr,
                device_map=args.device_map,
                quant_method=args.quant_method,
                omniquant_iters=args.omniquant_iters,
                gptq_group_size=args.gptq_group_size,
                quick_test=args.quick_test,
                use_adaptive_sr=not args.no_adaptive_sr,
                max_m1=args.max_m1,
                lm_head_free=args.lm_head_free,
                prune_space=args.prune_space,
                source_checkpoint=args.source_checkpoint,
                structured=args.structured,
                structured_hoss=not args.no_struct_hoss,
                channel_perm=not args.no_channel_perm,
                use_psro=(args.structured is not None and not args.no_psro),
                hoss_points=args.hoss_points,
                psro_hoss=args.psro_hoss,
                psro_hoss_layers=args.psro_hoss_layers,
                shift_refine=args.shift_refine,
                mul_refine=args.shift_add_refine,
                scr_passes=args.scr_passes,
                hess_damp=args.hess_damp,
                hess_damp_attn=args.hess_damp_attn,
                hess_damp_mlp=args.hess_damp_mlp,
                hess_damp_lm_head=args.hess_damp_lm_head,
                hess_damp_auto=args.hess_damp_auto,
                hess_refresh=args.hess_refresh,
                hess_refresh_chunks=args.hess_refresh_chunks,
                hess_refresh_intra=args.hess_refresh_intra,
                hess_refresh_intra_roles=_parse_role_set(
                    args.hess_refresh_intra_roles,
                    aliases={
                        "q": "qkv", "k": "qkv", "v": "qkv",
                        "gate": "gu", "up": "gu", "down": "d",
                    },
                ),
                hess_refresh_intra_skip_moe=args.hess_refresh_intra_skip_moe,
                hess_ctx_size=args.hess_ctx_size,
                hess_max_chunks=args.hess_max_chunks,
                use_fullh_psro=not args.no_fullh_psro,
                calib_source=args.calib_source,
                fullh_refine=args.fullh_refine,
                code_refine=args.code_refine,
                code_refine_passes=args.code_refine_passes,
                code_refine_roles=_parse_role_set(args.code_refine_roles),
                use_fp8_scale_aware=args.fp8_scale_aware,
                structural_search=args.structural_search,
                structural_search_roles=_parse_role_set(args.structural_search_roles),
                structural_swap_passes=args.structural_swap_passes,
                recode_cost_mode=args.recode_cost_mode,
                recode_trace_path=args.recode_trace_path,
                exact_refine_frac=args.exact_refine_frac,
                exact_refine_max_blocks=args.exact_refine_max_blocks,
                exact_refine_topk=args.exact_refine_topk,
                exact_refine_roles=_parse_role_set(args.exact_refine_roles),
                act_refine_frac=args.act_refine_frac,
                act_refine_max_blocks=args.act_refine_max_blocks,
                act_refine_topk=args.act_refine_topk,
                act_refine_samples=args.act_refine_samples,
                act_refine_roles=_parse_role_set(args.act_refine_roles),
                hess_act_quant=(None if args.hess_act_quant == "none" else args.hess_act_quant),
                hess_act_bits=args.hess_act_bits,
                hess_act_block_size=args.hess_act_block_size,
                refine_act_quant=(
                    None if args.refine_act_quant == "none"
                    else args.refine_act_quant
                ),
                refine_act_bits=args.refine_act_bits,
                refine_act_block_size=args.refine_act_block_size,
                act_refine_match_raw=args.act_refine_match_raw,
                row_scale_refine=args.row_scale_refine,
                row_scale_refine_clip=args.row_scale_refine_clip,
                row_scale_refine_roles=_parse_role_set(args.row_scale_refine_roles),
                block_scale_refine=args.block_scale_refine,
                block_scale_refine_passes=args.block_scale_refine_passes,
                block_scale_refine_clip=args.block_scale_refine_clip,
                block_scale_refine_roles=_parse_role_set(args.block_scale_refine_roles),
                routing_aware_moe=args.routing_aware_moe,
                moe_parallel=args.moe_parallel,
                native_pruner=args.native_pruner,
                moe_fast_experts=args.moe_fast_experts,
                skip_prune_regex=args.skip_prune_regex,
                skip_moe_packed_prune=args.skip_moe_packed_prune,
            )


if __name__ == "__main__":
    main()
