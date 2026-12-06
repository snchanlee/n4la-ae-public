"""Memory-efficient trainable NVFP4-packed linear layer.

Compared to the eager `PrunedLinear` (which stores `signed_vals` BF16 ≡
the dense weight as a non-persistent buffer), this module:

  * Stores only the uint8 packed codes (`packed_w`, shape (out_f, in_f//2))
    — that's *4× smaller* than BF16 dense weight per layer.
  * Decodes codes → BF16 dense weight only as a transient inside the
    forward / backward custom autograd Function. The transient is freed
    immediately after each linear's forward pass, and again after each
    linear's backward pass.
  * Trainable per-block scale (FP32) is the only parameter — same as
    `PrunedLinear`.
  * Optional FP8 straight-through-estimator on the trainable scale to
    align training with deployed FP8-grid scale.

Net memory effect for fine-tuning at scale:
  * 8B: signed_vals (≈15 GB) deleted, packed (≈4 GB) kept → −11 GB.
  * 70B: signed_vals (≈140 GB) deleted, packed (≈35 GB) kept → −105 GB.
  * 120B: signed_vals (≈240 GB) deleted, packed (≈60 GB) kept → −180 GB.

Quality is bit-equivalent to `PrunedLinear` because the same dense BF16
weight is briefly materialized for matmul/grad — only its lifetime
shrinks.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fp4 import BLOCK_SIZE
from .nvfp4 import NVFP4_CODEBOOK, _quantize_scale_to_fp8


def _unpack_nibbles(packed_w):
    """uint8 (out_f, in_f//2) → uint8 (out_f, in_f) where out[:, 0::2] = low,
    out[:, 1::2] = high. Matches the pack convention in nvfp4.py."""
    out_f, packed_in = packed_w.shape
    lo = packed_w & 0x0F
    hi = (packed_w >> 4) & 0x0F
    codes = torch.empty((out_f, packed_in * 2), dtype=torch.uint8,
                        device=packed_w.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    return codes


def _dequant_to_signed(packed_w, codebook):
    """Decode packed FP4 codes to signed BF16 values via codebook lookup.
    Output: BF16 (out_f, in_f). Caller must free promptly."""
    code_idx = _unpack_nibbles(packed_w)  # uint8 (out_f, in_f)
    return codebook[code_idx.long()]  # codebook dtype determines output


def _device_guard(tensor):
    if torch.is_tensor(tensor) and tensor.device.type == "cuda":
        return torch.cuda.device(tensor.device)
    return nullcontext()


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _dequant_kernel(
        packed_ptr, scale_ptr, cb_ptr, out_ptr,
        N, K,
        stride_pn, stride_pk,
        stride_sn, stride_sg,
        stride_on, stride_ok,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K

        packed_cols = offs_k // 2
        packed = tl.load(
            packed_ptr + offs_n[:, None] * stride_pn + packed_cols[None, :] * stride_pk,
            mask=mask_n[:, None] & mask_k[None, :], other=0,
        )
        is_even = (offs_k[None, :] % 2) == 0
        codes = tl.where(is_even, packed & 0x0F, (packed >> 4) & 0x0F).to(tl.int32)
        w_vals = tl.load(cb_ptr + codes)  # FP32

        scale_cols = offs_k // 16
        scales = tl.load(
            scale_ptr + offs_n[:, None] * stride_sn + scale_cols[None, :] * stride_sg,
            mask=mask_n[:, None] & mask_k[None, :], other=0.0,
        ).to(tl.float32)
        out = w_vals * scales
        if OUT_BF16:
            out = out.to(tl.bfloat16)
        else:
            out = out.to(tl.float16)
        tl.store(
            out_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok,
            out, mask=mask_n[:, None] & mask_k[None, :],
        )
    _TRITON_DEQUANT_OK = True
except Exception:
    _TRITON_DEQUANT_OK = False


def _materialize_dense(packed_w, scale_per_block, codebook_fp32, out_dtype):
    """Build the dense weight = signed_codes * scale_per_block_expanded.

    Default: single Triton kernel does unpack + codebook lookup + scale
    multiply + cast to BF16/FP16 in one launch. ~6x fewer kernel launches
    than the PyTorch eager 5-op chain (saves Python+launcher overhead).

    Set NVFP4_DEQUANT_EAGER=1 to force the legacy multi-op path (debug).

    packed_w: uint8 (out_f, in_f//2)
    scale_per_block: float (out_f, n_blocks)
    codebook_fp32: float32 (16,)
    Returns: weight (out_f, in_f) in `out_dtype`.
    """
    import os
    if (_TRITON_DEQUANT_OK and packed_w.is_cuda
            and os.environ.get("NVFP4_DEQUANT_EAGER") != "1"
            and out_dtype in (torch.bfloat16, torch.float16)):
        out_f, packed_in = packed_w.shape
        in_f = packed_in * 2
        out = torch.empty((out_f, in_f), dtype=out_dtype, device=packed_w.device)
        scale_fp32 = scale_per_block.float().contiguous()
        BLOCK_N = 32
        BLOCK_K = 64
        grid = ((out_f + BLOCK_N - 1) // BLOCK_N,
                (in_f  + BLOCK_K - 1) // BLOCK_K)
        _dequant_kernel[grid](
            packed_w, scale_fp32, codebook_fp32, out,
            out_f, in_f,
            packed_w.stride(0), packed_w.stride(1),
            scale_fp32.stride(0), scale_fp32.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            OUT_BF16=(out_dtype == torch.bfloat16),
            num_warps=4, num_stages=3,
        )
        return out

    # Fallback: PyTorch eager (5+ kernels).
    code_idx = _unpack_nibbles(packed_w)
    signed_fp32 = codebook_fp32[code_idx.long()]
    out_f, in_f = signed_fp32.shape
    bs = BLOCK_SIZE
    n_blocks = scale_per_block.shape[1]
    assert in_f == n_blocks * bs, f"in_f {in_f} != n_blocks*bs {n_blocks*bs}"
    sc_fp32 = scale_per_block.float()
    sc_exp = (sc_fp32.unsqueeze(-1).expand(out_f, n_blocks, bs)
              .reshape(out_f, in_f))
    W = signed_fp32 * sc_exp
    return W.to(out_dtype)


class _NVFP4LinearFn(torch.autograd.Function):
    """Custom autograd: packed-weight forward + scale-only backward.

    Forward: dequantize W transiently → F.linear(x, W) → free W.
    Backward:
        grad_x = grad_out @ W (re-materialize W transiently, free).
        grad_scale[i, b] = sum_{j in block b} signed_codes[i, j]
                           * (grad_out^T @ x)[i, j]
            (re-materialize signed_codes transiently, free).
    No `signed_vals` is ever stored persistently — only `packed_w` (uint8).
    """

    @staticmethod
    def forward(ctx, x, packed_w, scale_per_block, codebook_fp32, bias):
        with _device_guard(packed_w):
            # Default path: dense BF16 dequant + cuBLAS GEMM. Empirically
            # faster than the Triton fused path for FT — autotune overhead
            # at first call per (M,N,K) shape dominates at 5934-layer scale,
            # and cuBLAS BF16 GEMM is well-tuned. Set NVFP4_FUSED_FT=1 to
            # opt into the Triton fused kernel (only worthwhile for fixed
            # shapes / inference-style runs).
            import os
            if os.environ.get("NVFP4_FUSED_FT") == "1":
                try:
                    from .nvfp4_runtime import nvfp4_linear, native_nvfp4_available
                    use_fused = (
                        native_nvfp4_available()
                        and x.is_cuda
                        and x.shape[-1] % 16 == 0
                        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    )
                except Exception:
                    use_fused = False
            else:
                use_fused = False

            if use_fused:
                scale2_one = torch.ones((), dtype=torch.float32, device=x.device)
                with torch.no_grad():
                    out = nvfp4_linear(x, packed_w, scale_per_block, scale2_one, bias)
            else:
                W = _materialize_dense(packed_w, scale_per_block, codebook_fp32,
                                        out_dtype=x.dtype)
                with torch.no_grad():
                    out = F.linear(x, W, bias)
                del W

        # `x` is only needed for grad_scale. Frozen-scale paths still need
        # grad_x, but that only re-materializes W in backward, so avoid saving
        # per-expert activation slices for large frozen MoE experts.
        ctx.x_shape = tuple(x.shape)
        x_saved = x if scale_per_block.requires_grad else x.new_empty(0)
        ctx.save_for_backward(x_saved, packed_w, scale_per_block, codebook_fp32)
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, packed_w, scale_per_block, codebook_fp32 = ctx.saved_tensors
        with _device_guard(packed_w):
            out_f, packed_in = packed_w.shape
            in_f = packed_in * 2
            bs = BLOCK_SIZE
            n_blocks = in_f // bs
            need_grad_x = ctx.needs_input_grad[0]
            need_grad_scale = ctx.needs_input_grad[2]
            need_grad_bias = ctx.has_bias and ctx.needs_input_grad[4]

            grad_x = None
            grad_scale = None
            grad_bias = None
            if not (need_grad_x or need_grad_scale or need_grad_bias):
                return None, None, None, None, None

            if need_grad_x or need_grad_scale or need_grad_bias:
                grad_out_2d = grad_out.reshape(-1, out_f)
            if need_grad_x or need_grad_scale:
                x_2d = x.reshape(-1, in_f)

            # 1. grad_x = grad_out @ W. Materialize W → free.
            if need_grad_x:
                W = _materialize_dense(packed_w, scale_per_block, codebook_fp32,
                                        out_dtype=grad_out.dtype)
                grad_x_2d = grad_out_2d @ W  # (n, in_f)
                grad_x = grad_x_2d.reshape(*ctx.x_shape[:-1], in_f)
                del W

            # 2. grad_scale[i, b] = sum_{j in block b} signed_codes[i, j] *
            #    grad_W_dense[i, j].
            # Match reference autograd: grad_W_dense computed in BF16 matmul
            # (same dtype as the forward W); signed kept in FP32; mixed-
            # precision multiply promotes to FP32; sum in FP32.
            if need_grad_scale:
                grad_W_dense = grad_out_2d.t() @ x_2d  # (out_f, in_f) BF16
                code_idx = _unpack_nibbles(packed_w)
                signed_fp32 = codebook_fp32[code_idx.long()]  # FP32
                gW_blocked = grad_W_dense.reshape(out_f, n_blocks, bs).float()
                sv_blocked = signed_fp32.reshape(out_f, n_blocks, bs)
                grad_scale = (gW_blocked * sv_blocked).sum(dim=-1)  # FP32
                del grad_W_dense, signed_fp32, code_idx

            # 3. grad_bias.
            if need_grad_bias:
                grad_bias = grad_out.reshape(-1, out_f).sum(0)

        if grad_scale is not None:
            grad_scale = grad_scale.to(scale_per_block.dtype)
        return grad_x, None, grad_scale, None, grad_bias


class NVFP4PackedLinear(nn.Module):
    """Memory-lean trainable NVFP4-packed linear.

    Holds only:
      - `packed_w`: uint8 (out_f, in_f//2)
      - `scale`: FP32 trainable Parameter (out_f, n_blocks)
      - `weight_scale_2`: FP32 scalar buffer
      - `_codebook`: BF16 lookup buffer (16,)

    Optional FP8 STE on `scale` aligns training with deployed FP8 grid.
    """

    def __init__(self, packed_w, scale_fp8=None, scale2_fp32=None, bias=None,
                 dtype=torch.bfloat16, use_fp8_ste=False,
                 init_block_scale=None):
        super().__init__()
        out_f, packed_in = packed_w.shape
        in_f = packed_in * 2
        bs = BLOCK_SIZE
        n_blocks = in_f // bs

        self.register_buffer("packed_w", packed_w.contiguous(), persistent=False)
        if scale2_fp32 is None:
            scale2_fp32 = torch.tensor(1.0, device=packed_w.device,
                                       dtype=torch.float32)
        self.register_buffer("weight_scale_2", scale2_fp32.float().contiguous(),
                             persistent=False)
        # Keep codebook in FP32 for precision (matches dequantize_packed_fp4_weight).
        self.register_buffer("_codebook_fp32", NVFP4_CODEBOOK.float().contiguous(),
                             persistent=False)

        # Trainable per-block scale = FP8-rounded(scale_fp8 * scale2).  Large
        # packed-native loads may precompute this tensor and transfer ownership
        # here to avoid holding both FP8 source scales and FP32 parameters on GPU.
        if init_block_scale is None:
            if scale_fp8 is None:
                raise ValueError("scale_fp8 or init_block_scale is required")
            init_block_scale = scale_fp8.float() * scale2_fp32.float()
        init_block_scale = init_block_scale.detach().to(torch.float32)
        if not init_block_scale.is_contiguous():
            init_block_scale = init_block_scale.contiguous()
        self.scale = nn.Parameter(init_block_scale)
        self.bias = (None if bias is None else
                     nn.Parameter(bias.detach().clone(), requires_grad=False))
        self.out_f = out_f
        self.in_f = in_f
        self.bs = bs
        self.n_blocks = n_blocks
        self.dtype_fwd = dtype
        self.use_fp8_ste = use_fp8_ste

    def _scale_for_kernel(self):
        sc = self.scale.clamp(min=1e-6)
        if self.use_fp8_ste:
            sc_det = sc.detach()
            fp8, sc2 = _quantize_scale_to_fp8(sc_det)
            rounded = (fp8.float() * sc2.float()).reshape_as(sc)
            sc = sc + (rounded - sc).detach()
        return sc

    @property
    def weight(self):
        """Lightweight nn.Linear shim. Some models (e.g. NemotronH MoE)
        access `linear.weight.dtype` and `linear.weight.device` to route
        compute. Return a 0-element view that carries the right metadata;
        callers must not rely on its values."""
        return torch.empty(
            (0,), dtype=self.dtype_fwd, device=self.scale.device,
        )

    def forward(self, x):
        sc = self._scale_for_kernel()
        with _device_guard(self.packed_w):
            return _NVFP4LinearFn.apply(x, self.packed_w, sc,
                                        self._codebook_fp32, self.bias)

    def export_packed_state(self):
        """Return dict matching the on-disk packed format for save."""
        from .nvfp4 import (
            packed_weight_scale_key, packed_weight_scale2_key,
        )
        sc = self.scale.detach().float().clamp(min=1e-6)
        fp8, sc2 = _quantize_scale_to_fp8(sc)
        return {
            "weight": self.packed_w.cpu().contiguous(),
            "weight_scale_fp8": fp8.cpu().contiguous(),
            "weight_scale_2": sc2.cpu().contiguous(),
        }


def swap_linears_to_nvfp4_packed(model, raw_pruned, use_fp8_ste=False,
                                  dtype=torch.bfloat16):
    """Replace each Linear layer that has a packed entry in `raw_pruned`
    with an `NVFP4PackedLinear`. Returns the count of swaps."""
    from .nvfp4 import packed_weight_scale_key, packed_weight_scale2_key

    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        wkey = name + ".weight"
        if wkey not in raw_pruned: continue
        w = raw_pruned[wkey]
        if w.dtype != torch.uint8: continue
        skey = packed_weight_scale_key(wkey)
        s2key = packed_weight_scale2_key(wkey)
        if skey not in raw_pruned: continue

        scale_fp8 = raw_pruned[skey]
        scale2 = raw_pruned.get(s2key,
                                 torch.tensor(1.0, dtype=torch.float32))

        new_lin = NVFP4PackedLinear(
            packed_w=w.to(mod.weight.device),
            scale_fp8=scale_fp8.to(mod.weight.device),
            scale2_fp32=scale2.to(mod.weight.device),
            bias=mod.bias,
            dtype=dtype,
            use_fp8_ste=use_fp8_ste,
        ).to(mod.weight.device)

        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        setattr(parent, parts[-1], new_lin)
        n += 1
    return n
