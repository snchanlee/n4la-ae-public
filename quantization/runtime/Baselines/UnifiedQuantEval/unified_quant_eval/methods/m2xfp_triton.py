from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@dataclass(frozen=True, slots=True)
class M2XFPActivationError(ValueError):
    detail: str

    def __str__(self) -> str:
        return self.detail


@triton.jit
def _fp4_index(x):
    return (
        (x > 0.25).to(tl.int32)
        + (x >= 0.75).to(tl.int32)
        + (x > 1.25).to(tl.int32)
        + (x >= 1.75).to(tl.int32)
        + (x > 2.5).to(tl.int32)
        + (x >= 3.5).to(tl.int32)
        + (x > 5.0).to(tl.int32)
    )


@triton.jit
def _fp4_value(index):
    value = tl.where(index == 0, 0.0, 0.5)
    value = tl.where(index == 2, 1.0, value)
    value = tl.where(index == 3, 1.5, value)
    value = tl.where(index == 4, 2.0, value)
    value = tl.where(index == 5, 3.0, value)
    value = tl.where(index == 6, 4.0, value)
    return tl.where(index == 7, 6.0, value)


@triton.jit
def _fp6_index(x):
    low = libdevice.rint(x * 8.0).to(tl.int32)
    low = tl.minimum(tl.maximum(low, 0), 7)
    mid_low = 8 + libdevice.rint((x - 1.0) * 8.0).to(tl.int32)
    mid_low = tl.minimum(tl.maximum(mid_low, 8), 15)
    mid_high = 16 + libdevice.rint((x - 2.0) * 4.0).to(tl.int32)
    mid_high = tl.minimum(tl.maximum(mid_high, 16), 23)
    high = 24 + libdevice.rint((x - 4.0) * 2.0).to(tl.int32)
    high = tl.minimum(tl.maximum(high, 24), 31)
    return tl.where(
        x < 0.9375,
        low,
        tl.where(x < 1.9375, mid_low, tl.where(x < 3.875, mid_high, high)),
    )


@triton.jit
def _fp6_value(index):
    low = index.to(tl.float32) * 0.125
    mid_low = 1.0 + (index - 8).to(tl.float32) * 0.125
    mid_high = 2.0 + (index - 16).to(tl.float32) * 0.25
    high = 4.0 + (index - 24).to(tl.float32) * 0.5
    return tl.where(
        index < 8,
        low,
        tl.where(index < 16, mid_low, tl.where(index < 24, mid_high, high)),
    )


@triton.jit
def _quant_mxem_kernel(
    input_ptr,
    output_ptr,
    numel,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel
    flat_values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    values = tl.reshape(flat_values, (block_size // 32, 32))
    max_value = tl.maximum(tl.max(tl.abs(values), axis=1), 1.0e-8)
    scale = tl.exp2(tl.floor(tl.log2(max_value)) - 2.0)

    normalized = tl.abs(values) / scale[:, None]
    fp4_index = _fp4_index(normalized)
    fp4 = _fp4_value(fp4_index)

    fp6_index = _fp6_index(normalized)
    fp6_index = tl.maximum(fp6_index, fp4_index * 4 - 1)
    fp6_index = tl.minimum(fp6_index, fp4_index * 4 + 2)
    fp6_index = tl.minimum(tl.maximum(fp6_index, 0), 31)
    fp6 = _fp6_value(fp6_index)

    fp4_subgroups = tl.reshape(fp4, (block_size // 8, 8))
    fp6_subgroups = tl.reshape(fp6, (block_size // 8, 8))
    outlier_lane = tl.argmax(fp4_subgroups, axis=1, tie_break_left=True)
    lanes = tl.reshape(tl.arange(0, block_size) % 8, (block_size // 8, 8))
    quantized_subgroups = tl.where(lanes == outlier_lane[:, None], fp6_subgroups, fp4_subgroups)
    quantized = tl.reshape(quantized_subgroups, (block_size // 32, 32))
    sign = tl.where(values > 0.0, 1.0, tl.where(values < 0.0, -1.0, 0.0))
    result = tl.reshape(quantized * scale[:, None] * sign, (block_size,))
    tl.store(output_ptr + offsets, result, mask=mask)


@torch.no_grad()
def quant_mxem_triton(tensor_value: torch.Tensor, group_size: int) -> torch.Tensor:
    if not tensor_value.is_cuda:
        raise M2XFPActivationError("The fused M2XFP MXEM path requires a CUDA tensor")
    if group_size != 32:
        raise M2XFPActivationError(
            f"The fused M2XFP MXEM path requires group_size=32, got {group_size}"
        )
    if tensor_value.shape[-1] % group_size != 0:
        raise M2XFPActivationError(
            f"last dimension {tensor_value.shape[-1]} is not divisible by group_size={group_size}"
        )

    input_contiguous = tensor_value.contiguous()
    output = torch.empty_like(input_contiguous)
    block_size = 256
    grid = (triton.cdiv(input_contiguous.numel(), block_size),)
    _quant_mxem_kernel[grid](
        input_contiguous,
        output,
        input_contiguous.numel(),
        block_size,
        num_warps=8,
    )
    return output.reshape(tensor_value.shape)
