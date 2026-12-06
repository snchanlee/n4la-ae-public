"""Original BFP8/CT NVFP4 accuracy-emulation numerical primitives.

Bodies retained from the archived accuracy backend; no native A4 kernel.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _qdq(X, Y, N: tl.constexpr, BLOCKS: tl.constexpr):
    group = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    offsets = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + offsets, offsets < N, 0).to(tl.float32)
    # PyTorch tensor/scalar division uses multiplication by the FP32 reciprocal.
    scale = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-30) * (1.0 / 127.0)
    ratio = tl.div_rn(x, scale[:, None])
    q = tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;",
        constraints="=f,f",
        args=[ratio],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    y = tl.minimum(tl.maximum(q, -127.0), 127.0) * scale[:, None]
    tl.store(Y + offsets, y, offsets < N)


def bfp8_reference(x):
    if x.shape[-1] % 16:
        raise ValueError("Linear input dimension must be divisible by 16")
    blocks = x.float().reshape(-1, 16)
    scale = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127
    return (
        ((blocks / scale).round().clamp(-127, 127) * scale).reshape(x.shape).to(x.dtype)
    )


def bfp8_qdq(x):
    if x.shape[-1] % 16 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 input with groups of 16: {x.shape}, {x.dtype}")
    x = x.contiguous()
    y = torch.empty_like(x)
    if x.numel():
        _qdq[(triton.cdiv(x.numel(), 16 * 64),)](x, y, x.numel(), 64)
    return y


def unpack_weight(packed, scales, global_scale):
    """Decode CT NVFP4 with a multiplicative (already inverted) global scale."""
    codebook = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    # Bound temporary storage even for the widest down projection.
    out = torch.empty(
        (packed.shape[0], packed.shape[1] * 2),
        device=packed.device,
        dtype=torch.bfloat16,
    )
    for start in range(0, packed.shape[0], 256):
        p = packed[start : start + 256]
        codes = torch.stack((p & 15, p >> 4), -1).reshape(p.shape[0], -1)
        values = codebook[codes.long()].reshape(p.shape[0], -1, 16)
        scale = scales[start : start + 256].float() * global_scale.float()
        out[start : start + 256] = (values * scale[..., None]).reshape(p.shape[0], -1)
    return out


def decode_ct_nvfp4(packed, block_scale, raw_global_scale):
    """Decode raw CT storage; invert its divisor exactly once before unpacking."""
    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("Expected raw CT uint8 packed matrix")
    if packed.shape[1] * 2 % 16 or block_scale.shape != (
        packed.shape[0],
        packed.shape[1] * 2 // 16,
    ):
        raise ValueError("Unexpected CT block-scale/packed layout")
    raw = raw_global_scale.detach().float()
    if not raw.numel() or not torch.isfinite(raw).all() or not (raw > 0).all():
        raise ValueError("Invalid CT global scale divisor")
    if torch.unique(raw).numel() != 1:
        raise ValueError(
            "Unequal fused global scales: refusing inaccurate dequantization"
        )
    return unpack_weight(packed, block_scale, 1.0 / raw.max())
