#!/usr/bin/env python
"""
Weight Distribution & FP4 Category Analysis
=============================================
Compares original BF16, quantized (OmniQuant), and pruned weight distributions.
Reports per-layer and global shift/shift+add ratios, category breakdowns, and
weight magnitude statistics.

Usage:
    # Compare all variants in an output dir
    python analyze.py --model meta-llama/Llama-3.1-8B --output_dir ./output

    # Compare specific variants
    python analyze.py --model meta-llama/Llama-3.1-8B --output_dir ./output \
        --variants original omniquant_i200 pruned_sr0.7_p100

    # Per-layer breakdown (top-K most/least shifted layers)
    python analyze.py --model meta-llama/Llama-3.1-8B --output_dir ./output --per_layer --topk 10

    # Export CSV
    python analyze.py --model meta-llama/Llama-3.1-8B --output_dir ./output --csv results.csv
"""

import argparse, gc, json, os, sys
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm

from .utils import (
    FP4V, FP4C, BLOCK_SIZE,
    get_linear_names, gm, qn_chunked,
    load_state_dict, load_model_and_tokenizer, free_model,
)


def analyze_weights(model, layer_names, label="", device=None):
    """Analyze weight distribution and FP4 categories for all linear layers."""
    fa = FP4V
    fc = FP4C
    bs = BLOCK_SIZE

    global_stats = {"skip": 0, "shift": 0, "shift_add": 0, "mul": 0, "total": 0}
    layer_stats = []

    mag_all = []

    for nm in tqdm(layer_names, desc=f"  Analyzing {label}", leave=False):
        w = gm(model, nm).weight.data
        if w.device.type == 'meta':
            continue

        n_elem = w.numel()
        out_f, in_f = w.shape

        # Weight magnitude stats
        w_flat = w.detach().float().reshape(-1)
        mag_stats = {
            "mean": w_flat.abs().mean().item(),
            "std": w_flat.std().item(),
            "max": w_flat.abs().max().item(),
            "sparsity": (w_flat == 0).sum().item() / n_elem * 100,
        }
        mag_all.append(w_flat.abs().cpu())

        # FP4 category analysis (what categories would these weights map to?)
        n = w_flat.numel()
        p = (bs - n % bs) % bs
        if p:
            w_flat = nn.functional.pad(w_flat, (0, p))
        blocks = w_flat.reshape(-1, bs)
        scales = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
        mg = blocks.abs() / scales * 6

        fa_dev = fa.to(w.device)
        fc_dev = fc.to(w.device)

        # Chunked to avoid OOM
        chunk = 8_000_000
        skip = shift = shift_add = 0
        flat_mg = mg.reshape(-1)
        for s in range(0, flat_mg.numel(), chunk):
            e = min(s + chunk, flat_mg.numel())
            idx = (flat_mg[s:e].unsqueeze(-1) - fa_dev).abs().argmin(-1)
            cats = fc_dev[idx.long()]
            skip += (cats == 0).sum().item()
            shift += (cats == 1).sum().item()
            shift_add += (cats == 2).sum().item()

        # Use only first n elements (remove padding)
        # Approximate: padding is tiny relative to total
        total = n
        ratio = n / (n + p) if p > 0 else 1.0
        skip = int(skip * ratio)
        shift = int(shift * ratio)
        shift_add = int(shift_add * ratio)

        shift_compatible = (skip + shift) / total * 100 if total > 0 else 0
        shift_pct = shift / total * 100 if total > 0 else 0
        skip_pct = skip / total * 100 if total > 0 else 0
        shift_add_pct = shift_add / total * 100 if total > 0 else 0

        layer_stats.append({
            "name": nm,
            "shape": f"{out_f}x{in_f}",
            "params": n_elem,
            "skip_pct": round(skip_pct, 2),
            "shift_pct": round(shift_pct, 2),
            "shift_compatible_pct": round(shift_compatible, 2),
            "shift_add_pct": round(shift_add_pct, 2),
            "mul_pct": round(shift_add_pct, 2),
            **{f"mag_{k}": round(v, 6) for k, v in mag_stats.items()},
        })

        global_stats["skip"] += skip
        global_stats["shift"] += shift
        global_stats["shift_add"] += shift_add
        global_stats["mul"] += shift_add
        global_stats["total"] += total

        del blocks, scales, mg, w_flat
        torch.cuda.empty_cache()

    t = global_stats["total"]
    global_summary = {
        "label": label,
        "total_params": t,
        "skip_pct": round(global_stats["skip"] / t * 100, 4) if t else 0,
        "shift_pct": round(global_stats["shift"] / t * 100, 4) if t else 0,
        "shift_compatible_pct": round((global_stats["skip"] + global_stats["shift"]) / t * 100, 4) if t else 0,
        "shift_add_pct": round(global_stats["shift_add"] / t * 100, 4) if t else 0,
        "mul_pct": round(global_stats["shift_add"] / t * 100, 4) if t else 0,
    }

    # Global magnitude histogram
    if mag_all:
        all_mag = torch.cat(mag_all)
        bins = [0, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, float('inf')]
        hist = []
        for i in range(len(bins) - 1):
            count = ((all_mag >= bins[i]) & (all_mag < bins[i+1])).sum().item()
            hist.append({"range": f"[{bins[i]}, {bins[i+1]})", "count": count,
                         "pct": round(count / len(all_mag) * 100, 2)})
        global_summary["magnitude_histogram"] = hist
        global_summary["mag_mean"] = round(all_mag.mean().item(), 6)
        global_summary["mag_std"] = round(all_mag.std().item(), 6)
        global_summary["mag_median"] = round(all_mag.median().item(), 6)
        del all_mag

    return global_summary, layer_stats


def print_comparison(summaries, per_layer_data=None, topk=10):
    """Print side-by-side comparison of variants."""
    W = 70
    print(f"\n+{'─'*W}+")
    print(f"|{'FP4 Category Distribution Comparison':^{W}}|")
    print(f"+{'═'*W}+")

    # Header
    labels = [s["label"] for s in summaries]
    header = f"|  {'':20}"
    for lb in labels:
        header += f" {lb:>14}"
    header += " " * (W - len(header) + 1) + "|"
    print(header)
    print(f"|  {'─'*66}  |")

    # Rows
    for key, name in [("shift_compatible_pct", "SHIFT-compatible"),
                      ("skip_pct", "  SKIP (=0)"),
                      ("shift_pct", "  SHIFT"),
                      ("shift_add_pct", "SHIFT+ADD"),
                      ("mag_mean", "Mag mean"),
                      ("mag_median", "Mag median"),
                      ("mag_std", "Mag std")]:
        row = f"|  {name:20}"
        for s in summaries:
            val = s.get(key, 0)
            if "pct" in key:
                row += f" {val:>13.2f}%"
            else:
                row += f" {val:>14.6f}"
        row += " " * (W - len(row) + 1) + "|"
        print(row)

    print(f"+{'─'*W}+")

    # Magnitude histogram (first variant only as reference)
    if summaries and "magnitude_histogram" in summaries[0]:
        print(f"\n  Magnitude distribution ({summaries[0]['label']}):")
        for h in summaries[0]["magnitude_histogram"]:
            bar = "#" * min(int(h["pct"]), 50)
            print(f"    {h['range']:<20} {h['pct']:>6.1f}%  {bar}")

    # Per-layer breakdown
    if per_layer_data and topk > 0:
        for label, layers in per_layer_data.items():
            sorted_layers = sorted(layers, key=lambda x: x["shift_compatible_pct"], reverse=True)
            print(f"\n  Top-{topk} highest SHIFT-compatible layers ({label}):")
            print(f"    {'Layer':<45} {'Shape':>12} {'Shift%':>8} {'SKIP%':>7} {'SHIFT%':>8} {'S+A%':>7}")
            for l in sorted_layers[:topk]:
                print(f"    {l['name']:<45} {l['shape']:>12} {l['shift_compatible_pct']:>7.1f}% "
                      f"{l['skip_pct']:>6.1f}% {l['shift_pct']:>7.1f}% {l['shift_add_pct']:>6.1f}%")

            print(f"\n  Top-{topk} lowest SHIFT-compatible layers ({label}):")
            for l in sorted_layers[-topk:]:
                print(f"    {l['name']:<45} {l['shape']:>12} {l['shift_compatible_pct']:>7.1f}% "
                      f"{l['skip_pct']:>6.1f}% {l['shift_pct']:>7.1f}% {l['shift_add_pct']:>6.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Analyze weight distributions and FP4 categories")
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model name or path")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Output directory with quantized/pruned weights")
    parser.add_argument("--variants", nargs="*", default=None,
                        help="Variants to analyze (default: all found in output_dir)")
    parser.add_argument("--per_layer", action="store_true",
                        help="Show per-layer breakdown")
    parser.add_argument("--topk", type=int, default=10,
                        help="Number of top/bottom layers to show (default: 10)")
    parser.add_argument("--csv", type=str, default=None,
                        help="Export per-layer stats to CSV")
    parser.add_argument("--json", type=str, default=None,
                        help="Export full analysis to JSON")
    args = parser.parse_args()

    short = args.model.split("/")[-1]
    run_dir = os.path.join(args.output_dir, short)

    # Discover variants
    if args.variants:
        variants = args.variants
    else:
        variants = ["original"]
        if os.path.isdir(run_dir):
            for d in sorted(os.listdir(run_dir)):
                meta_path = os.path.join(run_dir, d, "metadata.json")
                if os.path.exists(meta_path):
                    variants.append(d)

    print(f"\n  Model: {short}")
    print(f"  Variants: {', '.join(variants)}")
    print(f"  Output: {run_dir}")

    # Load model once
    model, tok = load_model_and_tokenizer(args.model)
    model.eval()
    lns = get_linear_names(model)
    print(f"  Linear layers: {len(lns)}")

    summaries = []
    per_layer_data = {}

    for v in variants:
        print(f"\n  --- {v} ---")

        if v != "original":
            sd, meta = load_state_dict(run_dir, v)
            if sd is None:
                print(f"    [SKIP] {v} not found")
                continue
            model.load_state_dict(sd, strict=False)
            del sd; gc.collect(); torch.cuda.empty_cache()

        summary, layers = analyze_weights(model, lns, label=v)
        summaries.append(summary)
        if args.per_layer:
            per_layer_data[v] = layers

    free_model(model)

    # Print comparison
    print_comparison(summaries,
                     per_layer_data if args.per_layer else None,
                     topk=args.topk)

    # Export CSV
    if args.csv and per_layer_data:
        import csv
        with open(args.csv, "w", newline="") as f:
            all_layers = []
            for variant, layers in per_layer_data.items():
                for l in layers:
                    l["variant"] = variant
                    all_layers.append(l)
            if all_layers:
                writer = csv.DictWriter(f, fieldnames=all_layers[0].keys())
                writer.writeheader()
                writer.writerows(all_layers)
        print(f"\n  CSV exported → {args.csv}")

    # Export JSON
    if args.json:
        export = {
            "model": args.model,
            "summaries": summaries,
        }
        if per_layer_data:
            export["per_layer"] = per_layer_data
        with open(args.json, "w") as f:
            json.dump(export, f, indent=2)
        print(f"  JSON exported → {args.json}")


if __name__ == "__main__":
    main()
