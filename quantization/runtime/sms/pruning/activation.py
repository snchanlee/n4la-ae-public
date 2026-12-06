"""Deployment activation quantization for Hessian collection and refinement."""

import os

import torch
import torch.nn as nn

from .packed_weights import _is_linear_like_module
from .runtime_config import _env_str


def _bfp_scale_mode_for_hessian():
    """Deployment BFP scale grid used by pruner-side activation quantization."""
    return (
        _env_str("SMS_PRUNER_ACT_BFP_SCALE") or _env_str("SMS_ACT_BFP_SCALE") or "e8m0"
    ).lower()


def _bfp_scale_mult_for_hessian():
    try:
        val = float(
            _env_str("SMS_PRUNER_ACT_BFP_SCALE_MULT")
            or _env_str("SMS_ACT_BFP_SCALE_MULT")
            or "1.0"
        )
    except ValueError:
        return 1.0
    return val if val > 0 else 1.0


def _bfp_percentile_for_hessian():
    try:
        val = float(
            _env_str("SMS_PRUNER_ACT_BFP_PERCENTILE")
            or _env_str("SMS_ACT_BFP_PERCENTILE")
            or "100"
        )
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
            tail = tail[: -len(suffix)]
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
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        exp.to(raw_scale.dtype),
    )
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
    mant = (
        torch.floor((norm - 1.0) * float(levels))
        .clamp(0.0, float(levels - 1))
        .to(torch.int32)
    )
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


def _bfp_exmy_scale_for_hessian(
    blocks, raw_scale, qmax, *, exp_bits, mant_bits, rounding
):
    if rounding == "mse":
        radius = max(
            1,
            int(
                os.environ.get(
                    "SMS_PRUNER_ACT_BFP_MSE_RADIUS",
                    os.environ.get("SMS_ACT_BFP_EXMY_MSE_RADIUS", "2"),
                )
            ),
        )
        base_index = _exmy_floor_index_for_hessian(
            raw_scale,
            exp_bits=exp_bits,
            mant_bits=mant_bits,
        )
        offsets = torch.arange(
            -radius, radius + 2, device=blocks.device, dtype=torch.int32
        )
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
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp
    )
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
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp
    )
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
                xb,
                raw_scale,
                qmax,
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


def _register_hessian_activation_quant_hooks(
    model,
    layer_names,
    *,
    act_quant=None,
    bits=4,
    block_size=16,
    store_prequant_samples=False,
):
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


def _maybe_quantize_refine_samples(samples, *, act_quant=None, bits=8, block_size=16):
    """Optionally quantize retained activation samples for output refinements."""
    if samples is None or not act_quant or act_quant == "none":
        return samples
    if act_quant == "bfp":
        return _bfp_quantize_for_hessian(
            samples,
            bits=bits,
            block_size=block_size,
        )
    if act_quant == "mxint":
        return _mxint_quantize_for_hessian(
            samples,
            bits=bits,
            block_size=block_size,
        )
    if act_quant == "fp8_e4m3":
        mx = torch.finfo(torch.float8_e4m3fn).max
        return samples.float().clamp(-mx, mx).to(torch.float8_e4m3fn).to(samples.dtype)
    raise ValueError(f"Unsupported refine activation quant: {act_quant}")
