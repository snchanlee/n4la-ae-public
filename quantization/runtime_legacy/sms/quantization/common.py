"""Shared helpers for selectable quantization backends."""

import os
import time

import torch

from ..utils import (
    gm,
    get_linear_names,
    linear_weight_keys,
    is_packed_meta,
    count_fp4_categories,
    compute_shift_pct,
    compute_energy_pct,
    save_state_dict,
    load_model_and_tokenizer,
    load_calib_and_eval_texts,
    get_model_input_device,
    free_model,
    flush_gpu_memory,
    ActivationCollector,
    InputSampleCollector,
)


QUANT_METHODS = ("omniquant", "gptq", "rtn")


def build_quant_tag(quant_method="omniquant", omniquant_iters=200, gptq_group_size=128):
    """Canonical checkpoint tag for a quantization backend."""
    if quant_method == "omniquant":
        return f"omniquant_i{omniquant_iters}"
    if quant_method == "gptq":
        return f"gptq_g{gptq_group_size}"
    if quant_method == "rtn":
        return "rtn"
    raise ValueError(f"Unsupported quant_method: {quant_method}")


def quant_meta_method(quant_method):
    """Stable metadata method name."""
    return {
        "omniquant": "omniquant_nvfp4",
        "gptq": "gptq_nvfp4",
        "rtn": "rtn_nvfp4",
    }[quant_method]


def is_quant_meta(meta):
    """Whether metadata represents a quantization checkpoint."""
    if not meta:
        return False
    if meta.get("stage") == "quantization":
        return True
    return meta.get("method") in {
        "omniquant_nvfp4",
        "gptq_nvfp4",
        "rtn_nvfp4",
    }


def list_quantized_variants(output_dir):
    """Discover saved quantized checkpoints in an output directory."""
    found = []
    if not os.path.isdir(output_dir):
        return found

    for name in sorted(os.listdir(output_dir)):
        meta_path = os.path.join(output_dir, name, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        try:
            import json
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            continue

        if is_quant_meta(meta) or name.startswith("omniquant_i"):
            found.append((name, meta))
    return found


def find_quantized_variant(output_dir, quant_method="omniquant", omniquant_iters=200, gptq_group_size=128):
    """Resolve the quantized checkpoint tag for a given backend."""
    expected = build_quant_tag(
        quant_method=quant_method,
        omniquant_iters=omniquant_iters,
        gptq_group_size=gptq_group_size,
    )
    expected_meta = os.path.join(output_dir, expected, "metadata.json")
    if os.path.exists(expected_meta):
        return expected

    for name, meta in reversed(list_quantized_variants(output_dir)):
        if meta and meta.get("quant_method") == quant_method:
            return name
        if quant_method == "omniquant" and name.startswith("omniquant_i"):
            return name
    return None


def build_pruned_tag(sr, max_m1=None, lm_head_free=False,
                     quant_method="omniquant", prune_space=None):
    """Canonical pruning tag with quantization-backend disambiguation."""
    method_tag = "" if quant_method == "omniquant" else f"_{quant_method}"
    shift_add_tag = f"_m{max_m1}" if max_m1 else ""
    shift_add_tag += "f" if max_m1 and lm_head_free else ""
    ps_tag = ""
    if prune_space == "runtime":
        ps_tag = "_rt"
    elif prune_space == "scaled":
        ps_tag = "_sc"
    return f"pruned_sr{sr}{method_tag}{ps_tag}{shift_add_tag}"


def build_enforced_tag(max_m1, quant_method="omniquant",
                       structured=None, lm_head_free=False):
    """Canonical tag for post-quantization enforcement outputs."""
    tag = f"max{max_m1}_pruned"
    if quant_method != "omniquant":
        tag += f"_{quant_method}"
    if structured:
        tag += f"_s{structured.replace(':', 'of')}"
    if lm_head_free:
        tag += "f"
    return tag


def find_quant_result(results):
    """First quantized result entry from an evaluation result list."""
    for result in results or []:
        if result["variant"] != "original" and not result["variant"].startswith("pruned_sr"):
            return result
    return None


def print_quant_banner(title, model_name, extra_rows=None):
    """Shared stage banner."""
    short = model_name.split("/")[-1]
    rows = [("Model", short)]
    rows.extend(extra_rows or [])
    w = 50
    print(f"\n+{'─'*w}+")
    print(f"|{title:^{w}}|")
    print(f"+{'─'*w}+")
    for key, value in rows:
        print(f"|  {key:<12} {str(value):<34} |")
    print(f"+{'─'*w}+")


def collect_quant_calibration(model, tokenizer, layer_names, quick_test=False,
                              collect_activations=False, collect_samples=False,
                              n_texts=500, max_length=128 * 256,
                              max_chunks=128, max_samples=256):
    """Collect activation stats and/or input samples with one calibration pass."""
    ctx, _ = load_calib_and_eval_texts(quick_test)
    dev = get_model_input_device(model)

    if quick_test:
        n_texts = min(n_texts, 200)
        max_length = min(max_length, 64 * 256)
        max_chunks = min(max_chunks, 16)
        max_samples = min(max_samples, 64)

    act_col = ActivationCollector(model, layer_names) if collect_activations else None
    sample_col = InputSampleCollector(model, layer_names, max_samples=max_samples) if collect_samples else None

    encoded = tokenizer(
        "\n\n".join(ctx[:n_texts]),
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = encoded.input_ids.to(dev)
    n_chunks = min(max_chunks, input_ids.shape[1] // 2048)

    from tqdm.auto import tqdm
    for idx in tqdm(range(n_chunks), desc="  Calibration"):
        with torch.no_grad():
            model(input_ids[:, idx * 2048:(idx + 1) * 2048])

    if act_col:
        act_col.remove()
    if sample_col:
        sample_col.remove()

    del input_ids, encoded
    flush_gpu_memory()
    return act_col, sample_col


def finish_quantization(model, output_dir, tag, meta, layer_names=None):
    """Finalize counts, move weights to CPU, and save the packed checkpoint."""
    sd = model.state_dict()
    free_model(model)

    flush_gpu_memory()
    save_state_dict(sd, output_dir, tag, meta, pack_weights=linear_weight_keys(layer_names or ()))
    del sd

    flush_gpu_memory()


def collect_final_stats(model, layer_names):
    """Count final FP4 categories across all linear layers."""
    totals = {"skip": 0, "shift": 0, "shift_add": 0, "mul": 0, "total": 0}
    for name in layer_names:
        weight = gm(model, name).weight.data
        stats = count_fp4_categories(weight)
        for key in totals:
            totals[key] += stats[key]
    return totals


def build_quant_meta(model_name, quant_method, totals, duration, extra=None):
    """Shared metadata structure for quantized checkpoints."""
    shift_pct = compute_shift_pct(totals)
    shift_add_pct = (totals.get("shift_add", totals.get("mul", 0))
                     / max(totals["total"], 1) * 100)
    meta = {
        "model": model_name,
        "stage": "quantization",
        "quant_method": quant_method,
        "method": quant_meta_method(quant_method),
        "categories": totals,
        "category_semantics": {
            "skip": "zero",
            "shift": "0.5/1/2/4 shift-compatible",
            "mul": "deprecated alias for shift_add",
            "shift_add": "1.5/3/6 shift+add",
        },
        "shift_pct": round(shift_pct, 2),
        "shift_compatible_pct": round(shift_pct, 2),
        "shift_add_pct": round(shift_add_pct, 2),
        "energy_pct": round(compute_energy_pct(totals), 2),
        "time": round(duration),
    }
    if extra:
        meta.update(extra)
    return meta


def load_model_for_quant(model_name, device_map="auto"):
    """Convenience loader for quantization backends."""
    model, tok = load_model_and_tokenizer(model_name, device_map)
    layer_names = get_linear_names(model)
    return model, tok, layer_names


def maybe_reuse_quant(output_dir, tag, reuse_check=None):
    """Return cached metadata when an equivalent quantized checkpoint already exists."""
    meta_path = os.path.join(output_dir, tag, "metadata.json")
    if not os.path.exists(meta_path):
        return None

    import json
    with open(meta_path) as f:
        meta = json.load(f)

    if not is_packed_meta(meta):
        return None

    if reuse_check and not reuse_check(meta):
        return None

    print(f"  Found existing quantized result: {os.path.join(output_dir, tag)}/")
    print("  Reusing existing checkpoint. Skipping quantization.")
    return meta, meta.get("categories", {})
