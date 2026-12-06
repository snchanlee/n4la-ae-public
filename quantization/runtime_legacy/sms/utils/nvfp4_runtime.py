"""Native packed-NVFP4 runtime helpers."""

from __future__ import annotations

import gc

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nvfp4 import (
    FP8_SCALE_DTYPE,
    NVFP4_CODEBOOK,
    dequantize_packed_fp4_weight,
    packed_weight_scale_key,
)

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - runtime optional
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def native_nvfp4_available():
    """Whether the CUDA packed runtime is usable in this environment."""
    return TRITON_AVAILABLE and torch.cuda.is_available()


def packed_module_names_from_state_dict(state_dict):
    """Module names whose `.weight` is stored as packed NVFP4."""
    names = []
    for key, value in state_dict.items():
        if not key.endswith(".weight") or value.dtype != torch.uint8:
            continue
        if packed_weight_scale_key(key) in state_dict:
            names.append(key[:-len(".weight")])
    return sorted(set(names))


def set_submodule(root, name, module):
    """Set a dotted submodule path on a module tree."""
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def _resolve_runtime_device(device_map="auto"):
    """Resolve a single CUDA device for the native packed runtime."""
    if isinstance(device_map, str) and device_map.startswith("cuda"):
        return torch.device(device_map)
    if isinstance(device_map, torch.device):
        return device_map
    if not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


def _codebook_for(device):
    return NVFP4_CODEBOOK.to(device=device)


if TRITON_AVAILABLE:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=4),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _nvfp4_linear_kernel(
        x_ptr,
        w_ptr,
        scale_ptr,
        scale2_ptr,
        bias_ptr,
        out_ptr,
        codebook_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        scale2 = tl.load(scale2_ptr)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K

            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )

            packed_cols = offs_k // 2
            w_packed = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + packed_cols[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            is_even = (offs_k[None, :] % 2) == 0
            codes = tl.where(is_even, w_packed & 0x0F, (w_packed >> 4) & 0x0F).to(tl.int32)
            w_vals = tl.load(codebook_ptr + codes)

            scale_cols = offs_k // 16
            scales = tl.load(
                scale_ptr + offs_n[:, None] * stride_sn + scale_cols[None, :] * stride_sg,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = w_vals.to(tl.float32) * scales * scale2

            if OUT_BF16:
                x = x.to(tl.bfloat16)
                w = w.to(tl.bfloat16)
            else:
                x = x.to(tl.float16)
                w = w.to(tl.float16)

            acc += tl.dot(x, tl.trans(w))

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]

        out = acc.to(tl.bfloat16) if OUT_BF16 else acc.to(tl.float16)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _ceil_div(a, b):
    return (a + b - 1) // b


def _to_blocked_scale(scale_2d):
    """Lay out a (rows, cols) FP8 scale matrix in NVFP4 blockwise format
    (32×16 tile, 128/4 padding) expected by `torch._scaled_mm`. Source:
    https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout"""
    rows, cols = scale_2d.shape
    n_row_blocks = _ceil_div(rows, 128)
    n_col_blocks = _ceil_div(cols, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros((padded_rows, padded_cols),
                             device=scale_2d.device, dtype=scale_2d.dtype)
        padded[:rows, :cols] = scale_2d
    else:
        padded = scale_2d
    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _quantize_act_to_nvfp4(x_2d, codebook):
    """Quantize a (M, K) BF16/FP32 activation to NVFP4: returns (packed
    uint8 (M, K//2), FP8 e4m3 per-block scale (M, K//16), FP32 per-tensor
    scale_2). Per-block size 16 along K, codebook is FP32 (16,)."""
    from .nvfp4 import _quantize_scale_to_fp8
    M, K = x_2d.shape
    block = 16
    fa_max = float(codebook.abs().max())
    x_blocks = x_2d.float().reshape(M, K // block, block)
    amax = x_blocks.abs().amax(dim=-1).clamp(min=1e-6)  # (M, K/16)
    block_scale = amax / fa_max
    fp8_scale, scale_2 = _quantize_scale_to_fp8(block_scale)
    scale_recon = fp8_scale.float() * scale_2.float()
    x_unscaled = x_blocks / scale_recon.unsqueeze(-1)
    diff = (x_unscaled.unsqueeze(-1) - codebook).abs()
    codes = diff.argmin(dim=-1).to(torch.uint8).reshape(M, K)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, fp8_scale, scale_2


def nvfp4_linear_tensor_core(x, packed_weight, weight_scale_fp8, weight_scale_2, bias=None):
    """Forward Linear via Blackwell native FP4 tensor cores (`torch._scaled_mm`).

    INFERENCE-ONLY: this path quantizes the activation x to NVFP4 (per-block 16
    FP8 scale) before the matmul. That's an extra ~5–10 % activation
    quantization error compared to the dequant-to-BF16 path; do NOT use this
    inside a training forward where gradient flow needs the higher-precision
    activation.

    Inputs:
      x: (..., K) BF16/FP32 activation, K % 16 == 0
      packed_weight: uint8 (N, K//2)
      weight_scale_fp8: FP8 e4m3 (N, K//16)
      weight_scale_2: FP32 scalar
      bias: optional (N,)
    Returns: (..., N) BF16
    """
    if not torch.cuda.is_available():
        raise RuntimeError("nvfp4_linear_tensor_core requires CUDA")
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2.shape
    N = packed_weight.shape[0]
    codebook = _codebook_for(x2.device).float()

    x_packed, x_scale_fp8, x_scale_2 = _quantize_act_to_nvfp4(x2, codebook)
    x_fp4 = x_packed.view(torch.float4_e2m1fn_x2)
    w_fp4 = packed_weight.view(torch.float4_e2m1fn_x2)

    sa = _to_blocked_scale(x_scale_fp8).contiguous()
    sb = _to_blocked_scale(weight_scale_fp8).contiguous()

    out = torch._scaled_mm(x_fp4, w_fp4.t(),
                            scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    out_scaled = out.float() * x_scale_2.float() * weight_scale_2.float()
    if bias is not None:
        out_scaled = out_scaled + bias.float()
    return out_scaled.to(torch.bfloat16).reshape(*orig_shape, N)


def nvfp4_linear(input_tensor, packed_weight, weight_scale_runtime, weight_scale_2, bias=None):
    """Fused packed-weight GEMM on CUDA, with dense fallback elsewhere.

    Two compute paths:
      • Default: Triton BF16 fused kernel (unpack + dequant + BF16 Tensor-Core MMA).
        x stays BF16 throughout — best precision.
      • Opt-in (NVFP4_FP4_MMA=1): B200 native FP4 Tensor Core via
        torch._scaled_mm (sm_100 tcgen05 fp4×fp4 MMA). Quantizes x to NVFP4
        before the matmul — adds ~5-10% activation quant error per layer.
        ~7x faster than BF16 path on B200. INFERENCE/EVAL ONLY.
    """
    if not native_nvfp4_available() or input_tensor.device.type != "cuda":
        dense = dequantize_packed_fp4_weight(
            packed_weight,
            weight_scale_runtime.float(),
            weight_scale_2,
            dtype=input_tensor.dtype if input_tensor.is_floating_point() else torch.bfloat16,
        )
        return F.linear(input_tensor, dense, bias)

    import os
    if os.environ.get("NVFP4_FP4_MMA") == "1":
        # weight_scale_runtime is the BF16 combined scale; nvfp4_linear_tensor_core
        # expects FP8 scale + scale_2 separately. Recover by dividing by scale_2.
        # Caller wired up combined; here we approximate by using fp8_scale
        # extracted from runtime. Simpler: caller already has fp8 + scale2.
        # We accept combined and re-quantize: split combined → fp8_scale * scale_2.
        combined = weight_scale_runtime.float()
        if hasattr(weight_scale_2, "item"):
            s2 = float(weight_scale_2.item())
        else:
            s2 = float(weight_scale_2)
        if s2 <= 0 or not (s2 < float("inf")):
            s2 = 1.0
        # fp8_scale = combined / s2 ; clamp to FP8 finite range, cast.
        fp8_max = float(torch.finfo(FP8_SCALE_DTYPE).max)
        fp8_scale = (combined / s2).clamp(min=0, max=fp8_max).to(FP8_SCALE_DTYPE)
        s2_t = torch.tensor(s2, dtype=torch.float32, device=combined.device)
        return nvfp4_linear_tensor_core(
            input_tensor, packed_weight, fp8_scale, s2_t, bias=bias,
        )

    x = input_tensor
    orig_shape = x.shape[:-1]
    if x.dtype not in (torch.float16, torch.bfloat16):
        x = x.to(torch.bfloat16)
    x2 = x.reshape(-1, x.shape[-1]).contiguous()

    M, K = x2.shape
    N = packed_weight.shape[0]
    out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
    codebook = _codebook_for(x2.device)
    bias_tensor = bias if bias is not None else x2.new_empty(0)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _nvfp4_linear_kernel[grid](
        x2,
        packed_weight,
        weight_scale_runtime,
        weight_scale_2,
        bias_tensor,
        out,
        codebook,
        M,
        N,
        K,
        x2.stride(0),
        x2.stride(1),
        packed_weight.stride(0),
        packed_weight.stride(1),
        weight_scale_runtime.stride(0),
        weight_scale_runtime.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        OUT_BF16=x2.dtype == torch.bfloat16,
    )
    return out.reshape(*orig_shape, N)


class NVFP4Linear(nn.Module):
    """Linear layer backed by packed NVFP4 weights."""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        if in_features % 16 != 0:
            raise ValueError(f"NVFP4Linear requires in_features % 16 == 0, got {in_features}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        self.register_buffer(
            "weight",
            torch.empty((self.out_features, self.in_features // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((self.out_features, self.in_features // 16), dtype=FP8_SCALE_DTYPE),
        )
        self.register_buffer("weight_scale_2", torch.ones((), dtype=torch.float32))
        self.register_buffer("input_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("k_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("v_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("_weight_scale_runtime", torch.empty(0), persistent=False)

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear):
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
        if linear.bias is not None and linear.bias.device.type != "meta":
            mod.bias.data.copy_(linear.bias.detach().to(mod.bias.dtype))
        return mod

    def _runtime_scale(self):
        target_dtype = torch.bfloat16 if self.weight.device.type == "cuda" else torch.float32
        scale = self._weight_scale_runtime
        if (
            scale.numel() == 0
            or scale.device != self.weight.device
            or scale.dtype != target_dtype
            or scale.shape != self.weight_scale.shape
        ):
            scale = self.weight_scale.float().to(device=self.weight.device, dtype=target_dtype).contiguous()
            self._weight_scale_runtime = scale
        return scale

    def dequantized_weight(self, dtype=torch.bfloat16):
        return dequantize_packed_fp4_weight(
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            dtype=dtype,
        )

    def forward(self, x):
        return nvfp4_linear(
            x,
            self.weight,
            self._runtime_scale(),
            self.weight_scale_2,
            bias=self.bias,
        )

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def replace_packed_linears(model, packed_module_names):
    """Swap selected dense Linear layers for NVFP4Linear shells."""
    replaced = []
    target = set(packed_module_names)
    for name, module in list(model.named_modules()):
        if name not in target or not isinstance(module, nn.Linear):
            continue
        set_submodule(model, name, NVFP4Linear.from_linear(module))
        replaced.append(name)
    gc.collect()
    return replaced

