"""Isolated vLLM accuracy emulation: existing NVFP4 weights, BFP8(g=16) inputs.

This implements this repository's BFP8 convention (FP32 absmax scale), NOT
E8M0 MXINT8, and is not an integer-kernel performance measurement. Importing
this module patches only the current process; checkpoint files are untouched.
"""
import torch
import triton
import triton.language as tl
from vllm.model_executor.kernels.linear.nvfp4.base import (
    NvFp4LinearKernel, NvFp4LinearLayerConfig,
)


@triton.jit
def _qdq(X, Y, N: tl.constexpr, BLOCKS: tl.constexpr):
    group = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    offsets = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + offsets, offsets < N, 0).to(tl.float32)
    # PyTorch tensor/scalar division uses multiplication by the FP32 reciprocal.
    scale = tl.maximum(tl.max(tl.abs(x), 1), 1.e-30) * (1. / 127.)
    ratio = tl.div_rn(x, scale[:, None])
    q = tl.inline_asm_elementwise("cvt.rni.f32.f32 $0, $1;", constraints="=f,f",
                                 args=[ratio], dtype=tl.float32, is_pure=True, pack=1)
    y = tl.minimum(tl.maximum(q, -127.), 127.) * scale[:, None]
    tl.store(Y + offsets, y, offsets < N)


def bfp8_reference(x):
    if x.shape[-1] % 16:
        raise ValueError("Linear input dimension must be divisible by 16")
    blocks = x.float().reshape(-1, 16)
    scale = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127
    return ((blocks / scale).round().clamp(-127, 127) * scale).reshape(x.shape).to(x.dtype)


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
    codebook = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6,
                             0, -.5, -1, -1.5, -2, -3, -4, -6],
                            device=packed.device, dtype=torch.float32)
    # Bound temporary storage even for the widest down projection.
    out = torch.empty((packed.shape[0], packed.shape[1] * 2),
                      device=packed.device, dtype=torch.bfloat16)
    for start in range(0, packed.shape[0], 256):
        p = packed[start:start + 256]
        codes = torch.stack((p & 15, p >> 4), -1).reshape(p.shape[0], -1)
        values = codebook[codes.long()].reshape(p.shape[0], -1, 16)
        scale = scales[start:start + 256].float() * global_scale.float()
        out[start:start + 256] = (values * scale[..., None]).reshape(p.shape[0], -1)
    return out


_LAYERS = []


class BFP8AccuracyKernel(NvFp4LinearKernel):
    @classmethod
    def is_supported(cls, compute_capability=None):
        return True, None

    @classmethod
    def can_implement(cls, config):
        return True, None

    def process_weights_after_loading(self, layer):
        dense = unpack_weight(layer.weight, layer.weight_scale, layer.weight_global_scale)
        layer.weight = torch.nn.Parameter(dense, requires_grad=False)
        _LAYERS.append(layer)

    def apply_weights(self, layer, x, bias=None):
        return torch.nn.functional.linear(bfp8_qdq(x), layer.weight, bias)


def install():
    import vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 as scheme
    if getattr(scheme, "_bfp8_accuracy_installed", False):
        return
    original_process = scheme.CompressedTensorsW4A4Fp4.process_weights_after_loading

    def checked_process(self, layer):
        if torch.unique(layer.weight_global_scale).numel() != 1:
            raise ValueError("Unequal fused weight scales: refusing inaccurate dequantization")
        original_process(self, layer)

    def factory(use_a16=False):
        if use_a16:
            raise ValueError("Unexpected A16 checkpoint in BFP8 experiment")
        return BFP8AccuracyKernel(NvFp4LinearLayerConfig())

    scheme.init_nvfp4_linear_kernel = factory
    scheme.CompressedTensorsW4A4Fp4.process_weights_after_loading = checked_process
    scheme._bfp8_accuracy_installed = True


class BFP8WorkerExtension:
    def bfp8_accuracy_report(self):
        expected = self.vllm_config.model_config.hf_config.num_hidden_layers * 4
        if len(_LAYERS) != expected or any(x.weight.dtype != torch.bfloat16 for x in _LAYERS):
            raise RuntimeError(f"Incomplete BFP8 replacement: {len(_LAYERS)} != {expected}")
        return {"linear_layers": len(_LAYERS), "expected_layers": expected,
                "activation": "signed BFP8, group=16, FP32 absmax/127 scale, ties-to-even",
                "weights": "original quantized NVFP4 values decoded to BF16",
                "linear_backend": "BFP8 Q/DQ + BF16 GEMM accuracy emulation",
                "attention_kv_lm_head": "BF16", "native_a4_linear": False}


install()
