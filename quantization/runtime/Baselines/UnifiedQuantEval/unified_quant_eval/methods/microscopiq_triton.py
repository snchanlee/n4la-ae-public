from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quant_mxint_kernel(
    input_ptr,
    output_ptr,
    columns: tl.constexpr,
    block_size: tl.constexpr,
    bits: tl.constexpr,
):
    block_id = tl.program_id(0)
    blocks_per_row = tl.cdiv(columns, block_size)
    row = block_id // blocks_per_row
    block_in_row = block_id % blocks_per_row
    lane = tl.arange(0, block_size)
    column = block_in_row * block_size + lane
    offsets = row * columns + column
    valid = column < columns

    values = tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    absmax = tl.max(tl.where(valid, tl.abs(values), 0.0), axis=0)
    absmax = tl.where(absmax == 0.0, 2.0**-126, absmax)
    shared_exp = tl.floor(tl.log2(absmax))
    shared_exp = tl.maximum(shared_exp, -127.0)
    shared_exp = tl.where(shared_exp > 127.0, float("nan"), shared_exp)
    scale = tl.exp2(shared_exp)

    integer_scale: tl.constexpr = 1 << (bits - 2)
    max_integer: tl.constexpr = (1 << (bits - 1)) - 1
    normalized = (values / (scale + 1.0e-6)).to(tl.bfloat16).to(tl.float32)
    sign = tl.where(normalized > 0.0, 1.0, tl.where(normalized < 0.0, -1.0, 0.0))
    rounding_input = (tl.abs(normalized) * integer_scale + 0.5).to(tl.bfloat16)
    rounded = sign * tl.floor(rounding_input.to(tl.float32))
    rounded = tl.maximum(tl.minimum(rounded, max_integer), -max_integer)
    quantized = rounded * scale / integer_scale
    tl.store(output_ptr + offsets, quantized, mask=valid)


@torch.no_grad()
def quant_mxint_triton(tensor_value: torch.Tensor, *, bits: int, block_size: int) -> torch.Tensor:
    if not tensor_value.is_cuda:
        raise ValueError("The fused MicroScopiQ MX-INT path requires a CUDA tensor")
    if bits not in (4, 8):
        raise ValueError(f"The fused MicroScopiQ MX-INT path requires 4 or 8 bits, got {bits}")
    if tensor_value.ndim < 1:
        raise ValueError("The fused MicroScopiQ MX-INT path requires at least one dimension")

    input_contiguous = tensor_value.contiguous()
    columns = input_contiguous.shape[-1]
    rows = input_contiguous.numel() // columns
    blocks_per_row = triton.cdiv(columns, block_size)
    output = torch.empty_like(input_contiguous)
    _quant_mxint_kernel[(rows * blocks_per_row,)](
        input_contiguous,
        output,
        columns,
        block_size,
        bits,
    )
    return output.reshape(tensor_value.shape)
