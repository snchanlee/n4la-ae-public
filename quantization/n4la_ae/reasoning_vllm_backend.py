"""Isolated vLLM accuracy emulation: existing NVFP4 weights, BFP8(g=16) inputs.

This implements this repository's BFP8 convention (FP32 absmax scale), NOT
E8M0 MXINT8, and is not an integer-kernel performance measurement. Importing
this module patches only the current process; checkpoint files are untouched.
"""

import torch

from .reasoning_quant import (
    bfp8_qdq as bfp8_qdq,
)
from .reasoning_quant import (
    bfp8_reference as bfp8_reference,
)
from .reasoning_quant import (
    decode_ct_nvfp4,
)
from .reasoning_quant import (
    unpack_weight as unpack_weight,
)

try:
    from vllm.model_executor.kernels.linear.nvfp4.base import (
        NvFp4LinearKernel,
        NvFp4LinearLayerConfig,
    )
except ImportError:
    NvFp4LinearKernel = None
    NvFp4LinearLayerConfig = None

_LAYERS = []


class BFP8AccuracyKernel(
    NvFp4LinearKernel if NvFp4LinearKernel is not None else object
):
    @classmethod
    def is_supported(cls, compute_capability=None):
        return True, None

    @classmethod
    def can_implement(cls, config):
        return True, None

    def process_weights_after_loading(self, layer):
        dense = unpack_weight(
            layer.weight, layer.weight_scale, layer.weight_global_scale
        )
        layer.weight = torch.nn.Parameter(dense, requires_grad=False)
        _LAYERS.append(layer)

    def apply_weights(self, layer, x, bias=None):
        return torch.nn.functional.linear(bfp8_qdq(x), layer.weight, bias)


def install_legacy():
    import vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 as scheme

    if getattr(scheme, "_bfp8_accuracy_installed", False):
        return
    original_process = scheme.CompressedTensorsW4A4Fp4.process_weights_after_loading

    def checked_process(self, layer):
        if torch.unique(layer.weight_global_scale).numel() != 1:
            raise ValueError(
                "Unequal fused weight scales: refusing inaccurate dequantization"
            )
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
        if len(_LAYERS) != expected or any(
            x.weight.dtype != torch.bfloat16 for x in _LAYERS
        ):
            raise RuntimeError(
                f"Incomplete BFP8 replacement: {len(_LAYERS)} != {expected}"
            )
        return {
            "linear_layers": len(_LAYERS),
            "expected_layers": expected,
            "activation": "signed BFP8, group=16, FP32 absmax/127 scale, ties-to-even",
            "weights": "original quantized NVFP4 values decoded to BF16",
            "linear_backend": "BFP8 Q/DQ + BF16 GEMM accuracy emulation",
            "attention_kv_lm_head": "BF16",
            "native_a4_linear": False,
        }


def install_v018():
    """vLLM0.18 integration: raw CT tensors are decoded before native packing."""
    import vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 as scheme

    if getattr(scheme, "_bfp8_accuracy_installed", False):
        return
    cls = scheme.CompressedTensorsW4A4Fp4

    def initialize(self):
        # The native constructor only selects a native A4 backend and group16.
        # This accuracy implementation bypasses native A4/backend selection.
        self.backend = None
        self.group_size = 16

    def process(self, layer):
        dense = decode_ct_nvfp4(
            layer.weight_packed, layer.weight_scale, layer.weight_global_scale
        )
        layer.weight = torch.nn.Parameter(dense, requires_grad=False)
        del layer.weight_packed
        _LAYERS.append(layer)

    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(bfp8_qdq(x), layer.weight, bias)

    cls.__init__ = initialize
    cls.process_weights_after_loading = process
    cls.apply_weights = apply
    scheme._bfp8_accuracy_installed = True


def install():
    if NvFp4LinearKernel is not None:
        install_legacy()
    else:
        # Never apply this API-specific patch silently to arbitrary new releases.
        import importlib.metadata

        version = importlib.metadata.version("vllm")
        if version.split("+")[0] != "0.18.0":
            raise RuntimeError("Unsupported vLLM NVFP4 API: " + version)
        install_v018()


install()
