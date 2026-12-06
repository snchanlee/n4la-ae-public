"""Activation-format numerical primitives; preserved rounding and scale rules."""

import math

import torch

from ..bfp_triton import quant_bfp_e8m0_triton as _bfp_e8m0_quantize_triton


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
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _bfp_exm0_quantize(
    x,
    bits=8,
    block_size=16,
    *,
    exp_min=-127,
    exp_max=127,
    scale_mult=1.0,
    percentile=100.0,
):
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
    raw_scale = (
        _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0**sim_exp_min)
        / max_int
    )
    exp = torch.ceil(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    scale = torch.pow(torch.tensor(2.0, device=blocks.device, dtype=blocks.dtype), exp)
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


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
        x,
        bits=bits,
        block_size=block_size,
        exp_min=-127,
        exp_max=127,
        scale_mult=scale_mult,
        percentile=percentile,
    )


def _bfp_e12m0_quantize(x, bits=8, block_size=16, *, scale_mult=1.0, percentile=100.0):
    """BFP with one E12M0-style power-of-two scale per block."""
    return _bfp_exm0_quantize(
        x,
        bits=bits,
        block_size=block_size,
        exp_min=-2047,
        exp_max=2047,
        scale_mult=scale_mult,
        percentile=percentile,
    )


def _exmy_grid_scale(raw_scale, *, exp_min, exp_max, mant_bits, rounding="ceil"):
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp
    )
    norm = (raw_scale / base).clamp(
        min=1.0,
        max=torch.nextafter(
            torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
            torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
        ),
    )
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
    mant = torch.where(carry, torch.zeros_like(mant), mant).clamp(
        0.0, mant_levels - 1.0
    )
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp
    )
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


def _bfp_exmy_quantize(
    x,
    bits=8,
    block_size=16,
    *,
    exp_bits=8,
    mant_bits=4,
    rounding="ceil",
    scale_mult=1.0,
    percentile=100.0,
    mse_radius=2,
):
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
    raw_scale = (
        _bfp_block_abs(blocks, percentile=percentile).clamp(
            min=2.0 ** max(exp_min, -126)
        )
        / max_int
    )
    if rounding == "mse":
        scale = _exmy_mse_scale(
            blocks,
            raw_scale,
            max_int,
            exp_bits=exp_bits,
            mant_bits=mant_bits,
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
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _e8m4_grid_scale(raw_scale, rounding="ceil"):
    return _exmy_grid_scale(
        raw_scale, exp_min=-127, exp_max=127, mant_bits=4, rounding=rounding
    )


def _e8m4_floor_index(raw_scale):
    exp = torch.floor(torch.log2(raw_scale)).clamp(-127, 127).to(torch.int32)
    base = torch.pow(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        exp.to(raw_scale.dtype),
    )
    norm = (raw_scale / base).clamp(
        min=1.0,
        max=torch.nextafter(
            torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
            torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
        ),
    )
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


def _bfp_e8m4_quantize(
    x,
    bits=8,
    block_size=16,
    rounding="ceil",
    *,
    scale_mult=1.0,
    percentile=100.0,
    mse_radius=2,
):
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
    raw_scale = (
        _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0**-127) / max_int
    )
    if rounding == "mse":
        scale = _bfp_e8m4_mse_scale(blocks, raw_scale, max_int, mse_radius=mse_radius)
    else:
        scale = _e8m4_grid_scale(raw_scale, rounding=rounding)

    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


def _bfp_e6m2_quantize(
    x, bits=8, block_size=16, rounding="ceil", *, scale_mult=1.0, percentile=100.0
):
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
    raw_scale = (
        _bfp_block_abs(blocks, percentile=percentile).clamp(min=2.0**-31) / max_int
    )
    scale = _exmy_grid_scale(
        raw_scale, exp_min=-31, exp_max=31, mant_bits=2, rounding=rounding
    )
    scale = _bfp_apply_scale_mult(scale, scale_mult=scale_mult)
    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(-1)
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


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


_FP4_BOUNDARIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


_FP4_CODEBOOK = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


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
    return dq[: dq.numel() - pad if pad else dq.numel()].reshape(orig).to(x.dtype)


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
