"""Compose activation quantizers and hooks from explicit user settings."""

from .formats import (
    _bfp_e6m2_quantize,
    _bfp_e8m0_quantize,
    _bfp_e8m4_quantize,
    _bfp_e12m0_quantize,
    _bfp_exmy_quantize,
    _bfp_quantize,
    _fp4_pertensor_quantize,
    _fp8_e4m3_sat_quantize,
    _mxint_quantize,
    _normalize_bfp_scale_mode,
    _normalize_percentile,
    _normalize_positive_float,
    _nvfp4_quantize,
    _parse_exmy_scale_mode,
)
from .hooks import _ActivationCompensatedQuantHook, _ActivationQuantHook
from .smoothing import _build_smooth_scales


def build_act_quant_hook(
    model,
    act_quant="bf16",
    act_bits=8,
    act_block_size=16,
    *,
    act_bfp_scale="float32",
    act_bfp_scale_mult=1.0,
    act_bfp_percentile=100.0,
    act_bfp_mse_radius=2,
    act_skip_lm_head=False,
    act_skip_attention=False,
    act_skip_nonlinear=False,
    act_skip_mlp=False,
):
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


def _act_quant_fn(
    act_quant="bf16",
    act_bits=8,
    act_block_size=16,
    *,
    act_bfp_scale="float32",
    act_bfp_scale_mult=1.0,
    act_bfp_percentile=100.0,
    act_bfp_mse_radius=2,
):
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
                x,
                bits=bits,
                block_size=block_size,
                rounding="ceil",
                scale_mult=scale_mult,
                percentile=percentile,
            )
        elif scale_mode == "e8m4_nearest":
            quant = lambda x, bits=8, block_size=16: _bfp_e8m4_quantize(
                x,
                bits=bits,
                block_size=block_size,
                rounding="nearest",
                scale_mult=scale_mult,
                percentile=percentile,
            )
        elif scale_mode == "e8m4_mse":
            quant = lambda x, bits=8, block_size=16: _bfp_e8m4_quantize(
                x,
                bits=bits,
                block_size=block_size,
                rounding="mse",
                scale_mult=scale_mult,
                percentile=percentile,
                mse_radius=mse_radius,
            )
        elif scale_mode in {"e6m2", "e6m2_ceil"}:
            quant = lambda x, bits=8, block_size=16: _bfp_e6m2_quantize(
                x,
                bits=bits,
                block_size=block_size,
                rounding="ceil",
                scale_mult=scale_mult,
                percentile=percentile,
            )
        elif scale_mode == "e6m2_nearest":
            quant = lambda x, bits=8, block_size=16: _bfp_e6m2_quantize(
                x,
                bits=bits,
                block_size=block_size,
                rounding="nearest",
                scale_mult=scale_mult,
                percentile=percentile,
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
        return lambda x, b=act_bits, bs=act_block_size, q=quant: q(
            x, bits=b, block_size=bs
        )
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


def build_activation_compensated_quant_hook(
    model,
    tokenizer,
    calib_texts,
    *,
    act_quant="bfp",
    act_bits=4,
    act_block_size=16,
    act_bfp_scale="float32",
    act_bfp_scale_mult=1.0,
    act_bfp_percentile=100.0,
    act_bfp_mse_radius=2,
    alpha=1.0,
    min_scale=1.0,
    max_scale=1.0e4,
    max_chunks=8,
    ctx_size=256,
    power2=True,
    skip_lm_head=True,
    scale_mode="smoothquant",
    scale_block_size=16,
    scale_block_reduce="geomean",
    scale_beta=1.0,
    outlier_per_block=0,
    outlier_block_size=16,
    outlier_format="bf16",
    outlier_dynamic=False,
):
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
    return (
        _ActivationCompensatedQuantHook(
            model,
            module_scales,
            quant_fn,
            module_outlier_masks=module_outlier_masks,
            outlier_fn=outlier_fn,
            dynamic_outlier_per_block=(
                outlier_per_block if bool(outlier_dynamic) else 0
            ),
            dynamic_outlier_block_size=outlier_block_size,
        ),
        stats,
    )
