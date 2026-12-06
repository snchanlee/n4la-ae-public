"""Packed NVFP4 code/scale helpers."""

import math

import torch

from .fp4 import BLOCK_SIZE, FP4V, FP4C, qn_chunked


NVFP4_CODEBOOK = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)
FP8_SCALE_DTYPE = torch.float8_e4m3fn
PACKED_STORAGE = "nvfp4_packed"


def _fp8_dtypes():
    dtypes = [torch.float8_e4m3fn]
    if hasattr(torch, "float8_e5m2"):
        dtypes.append(torch.float8_e5m2)
    return tuple(dtypes)


FP8_WEIGHT_DTYPES = _fp8_dtypes()


def packed_weight_scale_key(weight_key):
    return weight_key.replace(".weight", ".weight_scale")


def packed_weight_scale2_key(weight_key):
    return weight_key.replace(".weight", ".weight_scale_2")


def linear_weight_keys(layer_names):
    return [f"{name}.weight" for name in layer_names]


def is_packed_meta(meta):
    return bool(meta and meta.get("storage") == PACKED_STORAGE)


def _require_packable_weight(weight, bs=BLOCK_SIZE):
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D linear weight, got shape={tuple(weight.shape)}")
    if weight.shape[1] % bs != 0:
        raise ValueError(
            f"NVFP4 packing requires in_features multiple of {bs}, got {tuple(weight.shape)}"
        )


def _quantize_scale_to_fp8(scale):
    scale = scale.detach().float()
    if scale.numel() == 0:
        scale2 = torch.tensor(1.0, dtype=torch.float32, device=scale.device)
        return scale.to(FP8_SCALE_DTYPE), scale2

    max_scale = float(scale.abs().max())
    if not math.isfinite(max_scale) or max_scale <= 0:
        scale2 = torch.tensor(1.0, dtype=torch.float32, device=scale.device)
        return torch.zeros_like(scale, dtype=FP8_SCALE_DTYPE), scale2

    max_fp8 = float(torch.finfo(FP8_SCALE_DTYPE).max)
    scale2_value = max_scale / max_fp8
    if not math.isfinite(scale2_value) or scale2_value <= 0:
        scale2_value = 1.0

    scale2 = torch.tensor(scale2_value, dtype=torch.float32, device=scale.device)
    scale_fp8 = (scale / scale2).clamp(min=0, max=max_fp8).to(FP8_SCALE_DTYPE)
    return scale_fp8, scale2


def pack_fp4_weight(weight, bs=BLOCK_SIZE, block_scale=None,
                    enforce_1q=False, quarter=4, keep_shift_add=1):
    """Pack a quantized/dequantized NVFP4 linear weight into code+scale tensors.

    When ``block_scale`` is provided (shape ``[out_features, n_blocks]``), it is
    used directly instead of deriving the scale from ``absmax / 6``.  This
    preserves the PSRO-optimal scale through the pack→unpack roundtrip,
    avoiding code inflation in blocks whose max FP4 code is < 6.

    ``enforce_1q`` is only for structurally pruned checkpoints. Baseline
    quantization and evaluator FP4 simulation must not silently apply 1:Q.
    """
    _require_packable_weight(weight, bs=bs)

    w = weight.detach().float()
    out_features, in_features = w.shape
    n_blocks = in_features // bs
    blocks = w.reshape(out_features, n_blocks, bs)

    if block_scale is not None:
        scale = block_scale.detach().float().to(w.device)
        if scale.shape != (out_features, n_blocks):
            raise ValueError(
                f"block_scale shape {tuple(scale.shape)} != expected {(out_features, n_blocks)}"
            )
        scale = scale.clamp(min=1e-12)
    else:
        absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = absmax.squeeze(-1) / 6.0

    normalized = blocks / scale.unsqueeze(-1)
    mag = normalized.abs().reshape(-1, bs)
    idx, _ = qn_chunked(mag, FP4V.to(normalized.device))
    idx = idx.reshape(out_features, in_features).to(torch.uint8)

    # ── Strict 1:Q post-pack fix-up ──
    # `enforce_quarter_structured` produces a bf16 W that satisfies 1:Q under
    # the pruner's scale, but absmax/PSRO-rescale rounding here can move a
    # SHIFT-intended value over the SHIFT↔SHIFT+ADD boundary, breaking 1:Q at
    # the code level. Detect any quarter with >1 SHIFT+ADD code and demote the
    # smallest-magnitude SHIFT+ADD to its nearest SHIFT-compatible code.
    # Idempotent at most quarter-keep iterations.
    if enforce_1q and in_features % quarter == 0:
        # FP4V index -> category: 0=zero, 1=shift, 2=shift+add.
        # 0.5 is SHIFT, not a constrained 1:Q code.
        _fp4c = FP4C.to(idx.device)
        # FP4V index → demoted SHIFT index (nearest power-of-2):
        # idx 0 (0)   → 0 (zero stays)
        # idx 1 (0.5) → 1 (shift stays)
        # idx 2 (1)   → 2 (shift stays)
        # idx 3 (1.5) → 2 (1.0)
        # idx 4 (2)   → 4 (shift stays)
        # idx 5 (3)   → 4 (2.0)
        # idx 6 (4)   → 6 (shift stays)
        # idx 7 (6)   → 6 (4.0)
        _demote = torch.tensor([0, 1, 2, 2, 4, 4, 6, 6],
                                dtype=torch.uint8, device=idx.device)
        _fp4v = FP4V.to(idx.device)
        n_q = in_features // quarter
        idx_b = idx.reshape(out_features, n_q, quarter)  # (out, n_q, Q)
        for _ in range(quarter - keep_shift_add):
            cat = _fp4c[idx_b.long()]                       # (out, n_q, Q)
            shift_add_mask = (cat == 2)                     # (out, n_q, Q)
            shift_add_count = shift_add_mask.sum(-1)        # (out, n_q)
            viol = shift_add_count > keep_shift_add         # (out, n_q)
            if not viol.any():
                break
            mag_v = _fp4v[idx_b.long()]                     # (out, n_q, Q)
            mag_v = torch.where(shift_add_mask, mag_v,
                                 torch.full_like(mag_v, float('inf')))
            # smallest-magnitude SHIFT+ADD position per quarter
            min_pos = mag_v.argmin(dim=-1, keepdim=True)    # (out, n_q, 1)
            new_idx = _demote[idx_b.gather(-1, min_pos).long().squeeze(-1)]
            new_idx = new_idx.unsqueeze(-1)                 # (out, n_q, 1)
            # only update violating quarters at min_pos
            update = torch.zeros_like(idx_b, dtype=torch.bool)
            update.scatter_(-1, min_pos, viol.unsqueeze(-1))
            idx_b = torch.where(update,
                                 new_idx.expand_as(idx_b), idx_b)
        idx = idx_b.reshape(out_features, in_features).to(torch.uint8)

    signs = w < 0
    codes = idx.clone()
    codes = torch.where((codes == 0), torch.zeros_like(codes), codes)
    codes = torch.where(signs & (codes > 0), codes + 8, codes)

    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()

    scale_fp8, scale2 = _quantize_scale_to_fp8(scale)
    return packed, scale_fp8.contiguous(), scale2.contiguous()


def dequantize_packed_fp4_weight(packed, weight_scale, weight_scale_2, dtype=torch.bfloat16,
                                 bs=BLOCK_SIZE):
    """Dequantize a packed NVFP4 linear weight tensor."""
    if packed.dim() != 2:
        raise ValueError(f"Expected packed 2D weight, got shape={tuple(packed.shape)}")

    dev = packed.device
    out_features, packed_in = packed.shape

    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    codes = torch.empty((out_features, packed_in * 2), device=dev, dtype=torch.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi

    values = NVFP4_CODEBOOK.to(dev)[codes.long()]
    n_blocks = codes.shape[1] // bs
    scale = weight_scale.float()
    scale2 = weight_scale_2.float()
    if scale.dim() != 2 or scale.shape != (out_features, n_blocks):
        raise ValueError(
            f"Expected weight_scale shape {(out_features, n_blocks)}, got {tuple(scale.shape)}"
        )
    scale = scale * scale2
    dequant = values.reshape(out_features, n_blocks, bs) * scale.unsqueeze(-1)
    return dequant.reshape(out_features, n_blocks * bs).to(dtype)


def is_scaled_fp8_weight_tensor(value):
    return torch.is_tensor(value) and value.dtype in FP8_WEIGHT_DTYPES


def dequantize_scaled_fp8_weight(weight, weight_scale, dtype=torch.bfloat16):
    """Dequantize dense FP8 weights stored with a scalar/global scale.

    Some upstream NVIDIA NVFP4 checkpoints mix two encodings:
      * packed NVFP4: uint8 codes + FP8 block scales + FP32 scale_2
      * dense FP8: full-shape FP8 weight + FP32 scalar weight_scale

    The latter must be multiplied by its scalar scale before use. Treating the
    FP8 tensor as a normal dense weight silently loads the wrong magnitude and
    destroys perplexity on models that use this mixed format.
    """
    if not is_scaled_fp8_weight_tensor(weight):
        raise ValueError(f"Expected FP8 weight tensor, got dtype={getattr(weight, 'dtype', None)}")
    scale = weight_scale.float()
    dense = weight.float()
    if scale.dim() == 0 or scale.numel() == 1:
        return (dense * scale.reshape(())).to(dtype)
    try:
        return (dense * scale).to(dtype)
    except RuntimeError as exc:
        raise ValueError(
            f"FP8 weight_scale shape {tuple(scale.shape)} is not broadcastable "
            f"to weight shape {tuple(weight.shape)}"
        ) from exc


def dequantize_packed_state_dict(state_dict, dtype=torch.bfloat16, bs=BLOCK_SIZE):
    """Replace packed NVFP4 tensors in a state dict with dense dequantized weights."""
    out = {}
    skip = set()

    for key, value in state_dict.items():
        if key in skip:
            continue

        scale_key = packed_weight_scale_key(key)
        scale2_key = packed_weight_scale2_key(key)
        if key.endswith(".weight") and value.dtype == torch.uint8 and scale_key in state_dict:
            scale = state_dict[scale_key]
            scale2 = state_dict.get(
                scale2_key,
                torch.tensor(1.0, dtype=torch.float32, device=value.device),
            )
            out[key] = dequantize_packed_fp4_weight(
                value,
                scale,
                scale2,
                dtype=dtype,
                bs=bs,
            )
            skip.add(scale_key)
            if scale2_key in state_dict:
                skip.add(scale2_key)
            continue

        if key.endswith(".weight") and is_scaled_fp8_weight_tensor(value) and scale_key in state_dict:
            out[key] = dequantize_scaled_fp8_weight(
                value,
                state_dict[scale_key],
                dtype=dtype,
            )
            skip.add(scale_key)
            continue

        if key.endswith(".weight_scale") or key.endswith(".weight_scale_2"):
            base_key = key.replace(".weight_scale_2", ".weight").replace(".weight_scale", ".weight")
            if (
                base_key in state_dict
                and (
                    state_dict[base_key].dtype == torch.uint8
                    or is_scaled_fp8_weight_tensor(state_dict[base_key])
                )
            ):
                continue

        out[key] = value

    return out


def state_dict_has_packed_weights(state_dict):
    for key, value in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if value.dtype == torch.uint8 and packed_weight_scale_key(key) in state_dict:
            return True
        if is_scaled_fp8_weight_tensor(value) and packed_weight_scale_key(key) in state_dict:
            return True
    return False
