"""Packed-quantization entrypoints."""

import argparse

from .quantization import (
    QUANT_METHODS,
    build_quant_tag,
    find_quantized_variant,
    quantize_model as _quantize_model,
)


def quantize_model(model_name, output_dir, quant_method="omniquant", **kwargs):
    """Quantize a dense model and save only the packed NVFP4 checkpoint."""
    return _quantize_model(model_name, output_dir, quant_method=quant_method, **kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="Quantize a BF16 model and save a packed NVFP4 checkpoint",
    )
    parser.add_argument("--model", type=str, required=True, help="HF model name/path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--quant_method", type=str, default="omniquant", choices=QUANT_METHODS)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--omniquant_iters", type=int, default=200)
    parser.add_argument("--gptq_group_size", type=int, default=128)
    parser.add_argument("--gptq_damp_percent", type=float, default=0.01)
    parser.add_argument("--act_aware_quant", type=str, default=None,
                        choices=[None, "none", "bfp", "mxint"],
                        help="Optimize OmniQuant against runtime activation quantization.")
    parser.add_argument("--act_aware_bits", type=int, default=8)
    parser.add_argument("--act_aware_block_size", type=int, default=16)
    parser.add_argument("--act_aware_match_quantized_ref", action="store_true",
                        help="Match Q(X)W instead of raw XW. Default matches raw XW "
                             "so weights can absorb part of activation quantization error.")
    parser.add_argument("--sms_aware_structured", type=str, default=None,
                        help="Apply STE projection to an SMS structure such as 1:8 during OmniQuant.")
    parser.add_argument("--sms_aware_weight", type=float, default=1.0,
                        help="Weight of the SMS projection consistency penalty.")
    parser.add_argument("--smoothquant_alpha", type=float, default=None,
                        help="Use SmoothQuant-style activation scale^alpha LET init "
                             "instead of the AWQ grid-search init.")
    args = parser.parse_args()

    quantize_model(
        args.model,
        args.output_dir,
        device_map=args.device_map,
        quant_method=args.quant_method,
        quick_test=args.quick_test,
        omniquant_iters=args.omniquant_iters,
        gptq_group_size=args.gptq_group_size,
        gptq_damp_percent=args.gptq_damp_percent,
        act_aware_quant=(None if args.act_aware_quant == "none" else args.act_aware_quant),
        act_aware_bits=args.act_aware_bits,
        act_aware_block_size=args.act_aware_block_size,
        act_aware_match_raw=not args.act_aware_match_quantized_ref,
        sms_aware_structured=args.sms_aware_structured,
        sms_aware_weight=args.sms_aware_weight,
        smoothquant_alpha=args.smoothquant_alpha,
    )


__all__ = [
    "QUANT_METHODS",
    "build_quant_tag",
    "find_quantized_variant",
    "quantize_model",
]


if __name__ == "__main__":
    main()
