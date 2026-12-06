"""Selectable quantization backends."""

from .common import (
    QUANT_METHODS,
    build_enforced_tag,
    build_pruned_tag,
    build_quant_tag,
    find_quant_result,
    find_quantized_variant,
    is_quant_meta,
    list_quantized_variants,
)
def quantize_model_gptq(*args, **kwargs):
    from .gptq import quantize_model_gptq as backend
    return backend(*args, **kwargs)
def quantize_model_omniquant(*args, **kwargs):
    from .omniquant import quantize_model_omniquant as backend
    return backend(*args, **kwargs)
def quantize_model_rtn(*args, **kwargs):
    from .rtn import quantize_model_rtn as backend
    return backend(*args, **kwargs)


_BACKENDS = {
    "omniquant": quantize_model_omniquant,
    "gptq": quantize_model_gptq,
    "rtn": quantize_model_rtn,
}


def quantize_model(model_name, output_dir, quant_method="omniquant", **kwargs):
    """Dispatch to the selected quantization backend."""
    if quant_method not in _BACKENDS:
        raise ValueError(f"Unsupported quant_method: {quant_method}")
    return _BACKENDS[quant_method](model_name, output_dir, **kwargs)
