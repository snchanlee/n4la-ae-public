"""RTN NVFP4 backend."""

import time

from tqdm.auto import tqdm

from ..utils import gm, fp4_nearest, flush_gpu_memory
from .common import (
    build_quant_meta,
    build_quant_tag,
    collect_final_stats,
    finish_quantization,
    load_model_for_quant,
    maybe_reuse_quant,
    print_quant_banner,
)


def quantize_model_rtn(model_name, output_dir, device_map="auto", **_kwargs):
    """Quantize a model with plain RTN NVFP4."""
    tag = build_quant_tag("rtn")
    print_quant_banner("Stage 1: RTN NVFP4 Quantization", model_name)

    reused = maybe_reuse_quant(output_dir, tag)
    if reused is not None:
        return reused

    t0 = time.time()
    model, _tok, layer_names = load_model_for_quant(model_name, device_map)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  {nparams/1e9:.1f}B params, {len(layer_names)} linear layers")

    for name in tqdm(layer_names, desc="  RTN"):
        module = gm(model, name)
        W_q = fp4_nearest(module.weight.data)
        module.weight.data.copy_(W_q)
        del W_q
        flush_gpu_memory()

    duration = time.time() - t0
    totals = collect_final_stats(model, layer_names)
    meta = build_quant_meta(model_name, "rtn", totals, duration)
    print(f"\n  SHIFT={meta['shift_pct']:.1f}% Energy={meta['energy_pct']:.1f}% ({duration:.0f}s)")

    finish_quantization(model, output_dir, tag, meta, layer_names=layer_names)
    return meta, totals
