from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _quant_bfp_e8m0_kernel(
    input_ptr,
    output_ptr,
    numel,
    block_size: tl.constexpr,
    max_integer: tl.constexpr,
):
    block_id = tl.program_id(0)
    lane = tl.arange(0, block_size)
    offsets = block_id * block_size + lane
    valid = offsets < numel
    values = tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32)

    absmax = tl.max(tl.where(valid, tl.abs(values), 0.0), axis=0)
    absmax = tl.maximum(absmax, 2.0**-126)
    exponent = tl.ceil(tl.log2(absmax / max_integer))
    exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
    scale = tl.exp2(exponent)
    quantized = libdevice.rint(values / scale)
    quantized = tl.minimum(tl.maximum(quantized, -max_integer), max_integer)
    tl.store(output_ptr + offsets, quantized * scale, mask=valid)


@torch.no_grad()
def quant_bfp_e8m0_triton(
    tensor_value: torch.Tensor,
    *,
    bits: int,
    block_size: int,
) -> torch.Tensor:
    if not tensor_value.is_cuda:
        raise ValueError("The fused BFP E8M0 path requires a CUDA tensor")
    if bits != 8 or block_size != 16:
        raise ValueError(
            f"The fused BFP E8M0 path requires bits=8 and block_size=16, got {bits=} {block_size=}"
        )
    if tensor_value.numel() == 0:
        return tensor_value

    contiguous = tensor_value.contiguous()
    output = torch.empty_like(contiguous)
    with torch.cuda.device(contiguous.device):
        _quant_bfp_e8m0_kernel[(triton.cdiv(contiguous.numel(), block_size),)](
            contiguous,
            output,
            contiguous.numel(),
            block_size,
            (1 << (bits - 1)) - 1,
        )
    return output.reshape(tensor_value.shape)
