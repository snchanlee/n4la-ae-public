#!/usr/bin/env python3
"""Display observed GPU results from the artifact's validation records."""

import argparse
import csv
import json
from pathlib import Path

MODEL_GROUPS = {
    "Qwen": (
        ("qwen3_8b", "Qwen3-8B"),
        ("qwen36_35b_a3b", "Qwen3.6-35B-A3B"),
        ("qwen35_122b_a10b", "Qwen3.5-122B-A10B"),
    ),
    "Nemotron": (
        ("nemotron_nano_9b_v2", "Nano-9B-v2"),
        ("nemotron3_nano_30b_a3b", "3-Nano-30B-A3B"),
        ("nemotron3_super_120b_a12b", "3-Super-120B-A12B"),
    ),
}
METHODS = ("NVFP4", "SPR-1:4")
TASKS = ("MMLU", "GPQA-Diamond", "GSM8K", "AIME 2024", "MATH-500")


def load_observed(reference):
    with reference.open(newline="") as stream:
        return {
            (r["table"], r["model"], r["method"], r["task"], r["metric"]): float(
                r["observed"]
            )
            for r in csv.DictReader(stream)
        }


def quality_values(observed, models, method):
    return [
        f"{observed['I', model, method, '', metric]:.{places}f}"
        for model, _ in models
        for metric, places in (
            ("wiki_ppl", 4),
            ("c4_ppl", 4),
            ("avg_zero_shot_accuracy", 2),
        )
    ]


def reasoning_rows(observed):
    for task in TASKS:
        stats = {
            metric: value
            for (table, model, _, name, metric), value in observed.items()
            if table == "III"
            and model == "deepseek_r1_distill_qwen_32b"
            and name == task
        }
        scores = []
        for method in ("nvfp4", "spr14"):
            score = f"{stats[method + '_mean']:.3f}"
            sd = stats.get(method + "_sample_sd")
            if sd is not None:
                score += f" ± {sd:.3f}"
            scores.append(score)
        low = stats.get("ci95_lower_pp")
        ci = f"[{low:+.3f}, {stats['ci95_upper_pp']:+.3f}]" if low is not None else "—"
        yield (
            task,
            str(int(stats["responses_per_question"])),
            *scores,
            f"{stats['delta_pp']:+.3f}",
            ci,
        )


def print_reasoning(observed):
    print("\nTable III layout | DeepSeek-R1-Distill-Qwen-32B accuracy (%)")
    layout = "{:<14}  {:>2}  {:>16}  {:>16}  {:>9}  {:>17}"
    headers = ("Task", "R", "NVFP4", "SPR-1:4", "Δ (pp)", "95% CI (pp)")
    print(layout.format(*headers))
    print(layout.format(*("-" * len(label) for label in headers)))
    for row in reasoning_rows(observed):
        print(layout.format(*row))


def print_quality(observed):
    print("\nTable I layout | WikiText-2 / C4 PPL and mean zero-shot accuracy (%)")
    group = "  ".join(["{:>7}"] * 3)
    for family, models in MODEL_GROUPS.items():
        print(f"\n{family}")
        print((" " * 10 + " | ".join(f"{name:^25}" for _, name in models)).rstrip())
        layout = "{:<8}  " + " | ".join([group] * len(models))
        header = layout.format("Method", *("Wiki ↓", "C4 ↓", "Acc ↑") * len(models))
        print(header)
        print("-" * len(header))
        for method in METHODS:
            print(layout.format(method, *quality_values(observed, models, method)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="External paper comparison CSV")
    parser.add_argument("--receipt", type=Path, required=True, help="External validation receipt JSON")
    args = parser.parse_args()
    observed = load_observed(args.reference)
    quick = json.loads(args.receipt.read_text())[
        "quantization"
    ]["gpu_quick"]
    print("Recorded NVIDIA B200 results")
    print(
        "Quick Qwen3-8B NVFP4 (one window per corpus)  "
        f"Wiki {quick['wiki_ppl']:.4f}  C4 {quick['c4_ppl']:.4f}  "
        f"{quick['prepared_input_run_seconds']:.2f} s"
    )
    print_quality(observed)
    print_reasoning(observed)


if __name__ == "__main__":
    main()
