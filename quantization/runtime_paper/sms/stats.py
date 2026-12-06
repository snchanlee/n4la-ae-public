"""
NVFP4 Weight Statistics Analyzer
================================
Deep analysis of quantized/pruned weights on the FP4 codebook:

1. Codebook distribution — per-code histogram (global & per-layer)
2. Microblock statistics — shift-compatible ratio per block of 16, homogeneity
3. Scale factor distribution — per-block absmax scales
4. Tensor-level statistics — per-tensor scale, sparsity, magnitude stats

Usage as module:
    from sms.stats import analyze_model_stats
    stats = analyze_model_stats(model, layer_names, device)

Usage as CLI:
    python -m sms.stats --model meta-llama/Llama-3.1-8B \
        --checkpoint_dir ./output/Llama-3.1-8B --variant pruned_sr0.8_p100_cl \
        --output stats_report.json
"""

import json, os, sys
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm

from .utils.fp4 import (
    FP4V, FP4C, FP4M, M0F, BLOCK_SIZE,
    gm, get_linear_names, qn_chunked,
)


def _quantize_to_codes(w_flat, bs, fa, device):
    """Quantize flat weight tensor to FP4 codes. Returns (idx, scales, blocks)."""
    n = w_flat.numel()
    p = (bs - n % bs) % bs
    if p:
        w_flat = nn.functional.pad(w_flat, (0, p))
    blocks = w_flat.reshape(-1, bs)
    scales = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    mg = blocks.abs() / scales * 6
    idx, _ = qn_chunked(mg, fa.to(device))
    return idx, scales, blocks, n, p


# ──────────────────────────────────────────────────────────────────
# 1. Codebook Distribution
# ──────────────────────────────────────────────────────────────────

def codebook_distribution(model, layer_names, device):
    """Per-code magnitude histogram, global and per-layer."""
    fa = FP4V.to(device)
    fc = FP4C.to(device)
    bs = BLOCK_SIZE
    n_codes = len(FP4V)
    code_vals = FP4V.tolist()
    cat_map = {0: "SKIP", 1: "SHIFT", 2: "SHIFT+ADD"}

    global_counts = np.zeros(n_codes, dtype=np.int64)
    per_layer = []

    for nm in tqdm(layer_names, desc="Codebook dist", leave=False):
        w = gm(model, nm).weight.data
        if w.device.type == "meta":
            continue
        idx, scales, blocks, n, p = _quantize_to_codes(
            w.detach().float().reshape(-1), bs, fa, w.device)
        counts = torch.zeros(n_codes, dtype=torch.long, device=w.device)
        idx_flat = idx.reshape(-1)[:n]
        for c in range(n_codes):
            counts[c] = (idx_flat == c).sum()
        counts_np = counts.cpu().numpy()
        global_counts += counts_np
        per_layer.append({
            "name": nm,
            "params": n,
            "counts": counts_np.tolist(),
            "fracs": (counts_np / n).tolist(),
        })
        del idx, scales, blocks
        torch.cuda.empty_cache()

    total = int(global_counts.sum())
    return {
        "code_values": code_vals,
        "code_categories": FP4C.tolist(),
        "cat_names": ["SKIP", "SHIFT", "SHIFT", "SHIFT+ADD",
                      "SHIFT", "SHIFT+ADD", "SHIFT", "SHIFT+ADD"],
        "global_counts": global_counts.tolist(),
        "global_fracs": (global_counts / total).tolist() if total > 0 else [0]*n_codes,
        "total_params": total,
        "shift_frac": float(sum(global_counts[i] for i in range(n_codes)
                                if FP4C[i] != 2) / total) if total > 0 else 0,
        "shift_add_frac": float(sum(global_counts[i] for i in range(n_codes)
                                    if FP4C[i] == 2) / total) if total > 0 else 0,
        "m0_frac": float(sum(global_counts[i] for i in range(n_codes)
                             if FP4C[i] != 2) / total) if total > 0 else 0,
        "m1_frac": float(sum(global_counts[i] for i in range(n_codes)
                             if FP4C[i] == 2) / total) if total > 0 else 0,
        "per_layer": per_layer,
    }


# ──────────────────────────────────────────────────────────────────
# 2. Microblock Statistics
# ──────────────────────────────────────────────────────────────────

def microblock_stats(model, layer_names, device):
    """Per-block (16 elements) shift-compatible ratio and distribution."""
    fa = FP4V.to(device)
    fc = FP4C.to(device)
    bs = BLOCK_SIZE

    # Histogram of shift-compatible count per block (0..16)
    m0_count_hist = np.zeros(bs + 1, dtype=np.int64)
    # Per-layer stats
    per_layer = []
    total_blocks = 0

    for nm in tqdm(layer_names, desc="Microblock stats", leave=False):
        w = gm(model, nm).weight.data
        if w.device.type == "meta":
            continue
        idx, scales, blocks, n, p = _quantize_to_codes(
            w.detach().float().reshape(-1), bs, fa, w.device)
        n_blocks = idx.shape[0]
        # Effective blocks (exclude padding in last block)
        n_full_blocks = n // bs
        n_remainder = n % bs

        cats = fc[idx.long()]  # [n_blocks, 16], 0=SKIP,1=SHIFT,2=SHIFT+ADD
        is_m0 = (cats != 2)  # shift-compatible = SKIP or SHIFT, including 0.5
        m0_per_block = is_m0.sum(1)  # [n_blocks], values 0..16

        # Histogram
        for v in range(bs + 1):
            m0_count_hist[v] += (m0_per_block[:n_full_blocks] == v).sum().item()
        total_blocks += n_full_blocks

        # Per-layer summary
        m0_ratio = m0_per_block[:n_full_blocks].float()
        all_m0 = (m0_ratio == bs).sum().item()  # fully shift-compatible blocks
        all_m1 = (m0_ratio == 0).sum().item()   # fully shift+add blocks

        per_layer.append({
            "name": nm,
            "n_blocks": n_full_blocks,
            "shift_ratio_mean": float(m0_ratio.mean().item() / bs),
            "shift_ratio_std": float(m0_ratio.std().item() / bs) if n_full_blocks > 1 else 0,
            "shift_ratio_min": float(m0_ratio.min().item() / bs),
            "shift_ratio_max": float(m0_ratio.max().item() / bs),
            "m0_ratio_mean": float(m0_ratio.mean().item() / bs),
            "m0_ratio_std": float(m0_ratio.std().item() / bs) if n_full_blocks > 1 else 0,
            "m0_ratio_min": float(m0_ratio.min().item() / bs),
            "m0_ratio_max": float(m0_ratio.max().item() / bs),
            "all_shift_blocks": all_m0,
            "all_shift_add_blocks": all_m1,
            "all_m0_blocks": all_m0,
            "all_m1_blocks": all_m1,
            "all_shift_frac": all_m0 / max(n_full_blocks, 1),
            "all_shift_add_frac": all_m1 / max(n_full_blocks, 1),
            "all_m0_frac": all_m0 / max(n_full_blocks, 1),
            "all_m1_frac": all_m1 / max(n_full_blocks, 1),
        })

        del idx, scales, blocks, cats, is_m0, m0_per_block
        torch.cuda.empty_cache()

    return {
        "block_size": bs,
        "total_blocks": int(total_blocks),
        "shift_count_histogram": m0_count_hist.tolist(),
        "shift_count_histogram_fracs": (m0_count_hist / max(total_blocks, 1)).tolist(),
        "m0_count_histogram": m0_count_hist.tolist(),
        "m0_count_histogram_fracs": (m0_count_hist / max(total_blocks, 1)).tolist(),
        "mean_shift_per_block": float(sum(v * m0_count_hist[v]
                                          for v in range(bs+1)) / max(total_blocks, 1)),
        "mean_m0_per_block": float(sum(v * m0_count_hist[v]
                                       for v in range(bs+1)) / max(total_blocks, 1)),
        "per_layer": per_layer,
    }


# ──────────────────────────────────────────────────────────────────
# 3. Scale Factor Distribution
# ──────────────────────────────────────────────────────────────────

def scale_factor_stats(model, layer_names, device):
    """Per-block absmax scale distribution."""
    bs = BLOCK_SIZE
    all_scales = []
    per_layer = []
    all_log_scales = []

    for nm in tqdm(layer_names, desc="Scale factors", leave=False):
        w = gm(model, nm).weight.data
        if w.device.type == "meta":
            continue
        w_flat = w.detach().float().reshape(-1)
        n = w_flat.numel()
        p = (bs - n % bs) % bs
        if p:
            w_flat = nn.functional.pad(w_flat, (0, p))
        blocks = w_flat.reshape(-1, bs)
        scales = blocks.abs().amax(1).clamp(min=1e-12)  # [n_blocks]
        s_np = scales.cpu().numpy()

        per_layer.append({
            "name": nm,
            "n_blocks": len(s_np),
            "scale_mean": float(np.mean(s_np)),
            "scale_std": float(np.std(s_np)),
            "scale_min": float(np.min(s_np)),
            "scale_max": float(np.max(s_np)),
            "scale_median": float(np.median(s_np)),
            "log2_scale_mean": float(np.mean(np.log2(s_np + 1e-15))),
            "log2_scale_std": float(np.std(np.log2(s_np + 1e-15))),
        })

        # Subsample for global histogram
        if len(s_np) > 10000:
            rng = np.random.default_rng(42)
            s_np = s_np[rng.choice(len(s_np), 10000, replace=False)]
        all_scales.extend(s_np.tolist())
        all_log_scales.extend(np.log2(s_np + 1e-15).tolist())

        del blocks, scales
        torch.cuda.empty_cache()

    all_s = np.array(all_scales)
    all_ls = np.array(all_log_scales)

    # Histogram bins (log2 scale)
    log2_bins = np.arange(-20, 5, 0.5)
    hist, edges = np.histogram(all_ls, bins=log2_bins)

    return {
        "block_size": bs,
        "total_blocks": len(all_scales),
        "global_scale_mean": float(np.mean(all_s)),
        "global_scale_std": float(np.std(all_s)),
        "global_scale_min": float(np.min(all_s)),
        "global_scale_max": float(np.max(all_s)),
        "global_scale_median": float(np.median(all_s)),
        "log2_histogram_bins": log2_bins.tolist(),
        "log2_histogram_counts": hist.tolist(),
        "per_layer": per_layer,
    }


# ──────────────────────────────────────────────────────────────────
# 4. Tensor-Level Statistics
# ──────────────────────────────────────────────────────────────────

def tensor_stats(model, layer_names, device):
    """Per-tensor (per-layer) scale, sparsity, magnitude stats."""
    fa = FP4V.to(device)
    fc = FP4C.to(device)
    bs = BLOCK_SIZE
    per_layer = []

    for nm in tqdm(layer_names, desc="Tensor stats", leave=False):
        w = gm(model, nm).weight.data
        if w.device.type == "meta":
            continue
        w_f = w.detach().float()
        n = w_f.numel()
        out_f, in_f = w_f.shape

        # Magnitude stats
        w_abs = w_f.abs()
        w_flat = w_abs.reshape(-1)

        # Tensor-level scale (max magnitude)
        tensor_scale = w_abs.max().item()

        # Per-output-channel scale
        ch_scales = w_abs.amax(1)  # [out_f]

        # Sparsity (exact zeros)
        n_zeros = (w_f == 0).sum().item()

        # FP4 code analysis
        idx, scales, blocks, n_q, p = _quantize_to_codes(
            w_f.reshape(-1), bs, fa, w.device)
        cats = fc[idx.reshape(-1)[:n_q].long()]
        shift_count = (cats != 2).sum().item()

        # Quantization error
        signs = blocks.sign()
        signs[signs == 0] = 1.0
        w_quant = (signs * fa.to(w.device)[idx.long()] / 6 * scales).reshape(-1)[:n_q]
        quant_error = (w_f.reshape(-1) - w_quant).pow(2).mean().item()
        snr = float(w_f.reshape(-1).pow(2).mean().item() / max(quant_error, 1e-20))

        per_layer.append({
            "name": nm,
            "shape": [out_f, in_f],
            "params": n,
            "dtype": str(w.dtype),
            # Magnitude
            "tensor_scale": tensor_scale,
            "mag_mean": float(w_flat.mean().item()),
            "mag_std": float(w_flat.std().item()),
            "mag_max": tensor_scale,
            "mag_median": float(w_flat.median().item()),
            # Channel scales
            "channel_scale_mean": float(ch_scales.mean().item()),
            "channel_scale_std": float(ch_scales.std().item()),
            "channel_scale_min": float(ch_scales.min().item()),
            "channel_scale_max": float(ch_scales.max().item()),
            # Sparsity
            "exact_zeros": n_zeros,
            "sparsity": n_zeros / n,
            # FP4 codes
            "shift_frac": shift_count / n_q,
            "shift_add_frac": 1 - shift_count / n_q,
            "m0_frac": shift_count / n_q,
            "m1_frac": 1 - shift_count / n_q,
            # Quality
            "quant_mse": quant_error,
            "quant_snr_db": float(10 * np.log10(snr)) if snr > 0 else -999,
        })

        del idx, scales, blocks, cats, w_quant, ch_scales
        torch.cuda.empty_cache()

    # Aggregate
    total_params = sum(l["params"] for l in per_layer)
    total_shift = sum(l["shift_frac"] * l["params"] for l in per_layer)
    tensor_scales = [l["tensor_scale"] for l in per_layer]

    return {
        "total_params": total_params,
        "global_shift_frac": total_shift / max(total_params, 1),
        "global_shift_add_frac": 1 - total_shift / max(total_params, 1),
        "global_m0_frac": total_shift / max(total_params, 1),
        "tensor_scale_mean": float(np.mean(tensor_scales)),
        "tensor_scale_std": float(np.std(tensor_scales)),
        "tensor_scale_min": float(np.min(tensor_scales)),
        "tensor_scale_max": float(np.max(tensor_scales)),
        "per_layer": per_layer,
    }


# ──────────────────────────────────────────────────────────────────
# Combined analysis
# ──────────────────────────────────────────────────────────────────

def analyze_model_stats(model, layer_names, device):
    """Run all four analyses. Returns a combined dict."""
    print("  [1/4] Codebook distribution...")
    cb = codebook_distribution(model, layer_names, device)
    print("  [2/4] Microblock statistics...")
    mb = microblock_stats(model, layer_names, device)
    print("  [3/4] Scale factor distribution...")
    sf = scale_factor_stats(model, layer_names, device)
    print("  [4/4] Tensor-level statistics...")
    ts = tensor_stats(model, layer_names, device)

    return {
        "codebook": cb,
        "microblock": mb,
        "scale_factors": sf,
        "tensor": ts,
    }


def print_summary(stats):
    """Print a compact human-readable summary."""
    cb = stats["codebook"]
    mb = stats["microblock"]
    sf = stats["scale_factors"]
    ts = stats["tensor"]

    W = 60
    print(f"\n+{'═'*W}+")
    print(f"|{'NVFP4 Weight Statistics':^{W}}|")
    print(f"+{'═'*W}+")

    # Codebook
    print(f"|{'─ Codebook Distribution '+'─'*36:>{W}}|")
    vals = cb["code_values"]
    cats = cb["code_categories"]
    fracs = cb["global_fracs"]
    cat_map = {0: "SKIP", 1: "SHIFT", 2: "SHIFT+ADD"}
    for i in range(len(vals)):
        cat_name = cat_map[cats[i]]
        bar = "█" * int(fracs[i] * 200)
        print(f"|  {vals[i]:4.1f} ({cat_name:5s}): {fracs[i]*100:5.1f}%  {bar:<25}|")
    print(f"|  shift: {cb['shift_frac']*100:.1f}%  shift+add: {cb['shift_add_frac']*100:.1f}%{' '*13}|")

    # Microblock
    print(f"|{'─ Microblock (BS=16) '+'─'*39:>{W}}|")
    print(f"|  Total blocks: {mb['total_blocks']:,}{' '*30}|")
    mean_m0 = mb['mean_shift_per_block']
    print(f"|  Mean shift/block: {mean_m0:.1f}/16 ({mean_m0/16*100:.1f}%){' '*17}|")
    hist = mb["m0_count_histogram"]
    all_m0 = hist[16] if len(hist) > 16 else 0
    all_m1 = hist[0] if len(hist) > 0 else 0
    t = mb["total_blocks"]
    print(f"|  All-shift blocks: {all_m0:,} ({all_m0/max(t,1)*100:.1f}%){' '*17}|")
    print(f"|  All-shift+add blocks: {all_m1:,} ({all_m1/max(t,1)*100:.1f}%){' '*13}|")

    # Scale factors
    print(f"|{'─ Block Scale Factors '+'─'*38:>{W}}|")
    print(f"|  Mean: {sf['global_scale_mean']:.4e}  Std: {sf['global_scale_std']:.4e}{' '*10}|")
    print(f"|  Min:  {sf['global_scale_min']:.4e}  Max: {sf['global_scale_max']:.4e}{' '*10}|")

    # Tensor
    print(f"|{'─ Tensor-Level '+'─'*44:>{W}}|")
    print(f"|  Tensor scale: mean={ts['tensor_scale_mean']:.4e} std={ts['tensor_scale_std']:.4e}|")
    snrs = [l["quant_snr_db"] for l in ts["per_layer"] if l["quant_snr_db"] > -900]
    if snrs:
        print(f"|  Quant SNR: mean={np.mean(snrs):.1f}dB min={np.min(snrs):.1f}dB{' '*14}|")

    print(f"+{'═'*W}+")


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="NVFP4 Weight Statistics Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Analyze original model
  python -m sms.stats --model meta-llama/Llama-3.1-8B

  # Analyze pruned variant
  python -m sms.stats --model meta-llama/Llama-3.1-8B \\
      --checkpoint_dir ./output/Llama-3.1-8B --variant pruned_sr0.8_p100_cl

  # Export JSON
  python -m sms.stats --model meta-llama/Llama-3.1-8B --output stats.json
""")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Directory containing variant checkpoints")
    parser.add_argument("--variant", type=str, default=None,
                        help="Variant name (e.g., omniquant_i200, pruned_sr0.8_p100_cl)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: print summary only)")
    args = parser.parse_args()

    from .utils import (
        load_model_and_tokenizer, load_state_dict, free_model,
    )

    import gc

    label = args.variant or "original"
    print(f"\n  Model:   {args.model}")
    print(f"  Variant: {label}")
    print(f"  Device:  {args.device}\n")

    model, tok = load_model_and_tokenizer(args.model, device_map={"": args.device})
    lns = get_linear_names(model)
    print(f"  {len(lns)} linear layers")

    if args.variant and args.checkpoint_dir:
        sd, meta = load_state_dict(args.checkpoint_dir, args.variant)
        if sd is None:
            print(f"  ERROR: variant '{args.variant}' not found in {args.checkpoint_dir}")
            sys.exit(1)
        model.load_state_dict(sd, strict=False)
        del sd; gc.collect(); torch.cuda.empty_cache()
        print(f"  Loaded: {meta}")

    stats = analyze_model_stats(model, lns, args.device)
    stats["model"] = args.model
    stats["variant"] = label

    print_summary(stats)

    if args.output:
        # Strip large per_layer data from sub-objects for cleaner output
        with open(args.output, "w") as f:
            json.dump(stats, f, indent=2, default=str)
        print(f"\n  Full stats → {args.output}")

    free_model(model)


if __name__ == "__main__":
    main()
