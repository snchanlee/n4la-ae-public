#!/usr/bin/env python3
"""Compare full artifact quality results against the selected Table I cells."""

import argparse
import csv
import json
import math
from pathlib import Path

METRICS = {
    "wiki_ppl": "wiki_ppl",
    "c4_ppl": "c4_ppl",
    "avg_zero_shot_accuracy": "avg_acc",
}
MODELS = {
    "qwen3-8b": "qwen3_8b",
    "qwen3.6-35b-a3b": "qwen36_35b_a3b",
    "qwen3.5-122b-a10b": "qwen35_122b_a10b",
    "nano9b": "nemotron_nano_9b_v2",
    "nemotron3-nano-30b-a3b": "nemotron3_nano_30b_a3b",
    "nemotron3-super-120b-a12b": "nemotron3_super_120b_a12b",
}
METHODS = {"nvfp4": "NVFP4", "spr": "SPR-1:4"}


def compare(summary, reference, require_all=False):
    with reference.open(newline="", encoding="utf-8") as stream:
        refs = {
            (r["model"], r["method"], r["metric"]): float(r["paper"])
            for r in csv.DictReader(stream)
            if r["table"] == "I"
        }
    results = []
    seen = set()
    for row in summary["results"]:
        if row["kind"] != "quality":
            continue
        if row["profile"] != "full" or row["accuracy_scope"] != "full":
            raise ValueError("Expected uncapped full PPL and AvgAcc results")
        pair = (row["model"], row["method"])
        if pair in seen:
            raise ValueError(f"Duplicate full quality result for {pair[0]} / {pair[1]}")
        seen.add(pair)
        for metric, key in METRICS.items():
            expected = refs[MODELS[row["model"]], METHODS[row["method"]], metric]
            observed = float(row[key])
            if not math.isfinite(observed) or observed <= 0:
                raise ValueError(f"Invalid {key} for {row['model']}")
            error = 100 * abs(observed - expected) / abs(expected)
            results.append(
                {
                    "model": row["model"],
                    "method": row["method"],
                    "metric": key,
                    "paper": expected,
                    "measured": observed,
                    "relative_error_pct": error,
                    "within_5pct": error <= 5,
                }
            )
    if not results:
        raise ValueError("No full quality results found")
    if require_all:
        missing = sorted(
            {(model, method) for model in MODELS for method in METHODS} - seen
        )
        if missing:
            labels = ", ".join(f"{model} / {method}" for model, method in missing)
            raise ValueError(f"Missing full quality results for {labels}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Full runner summary.json")
    parser.add_argument("--reference", type=Path, required=True, help="External paper comparison CSV")
    parser.add_argument(
        "--require-all", action="store_true", help="Require all 12 model/method pairs"
    )
    args = parser.parse_args()
    try:
        rows = compare(
            json.loads(args.summary.read_text()), args.reference, require_all=args.require_all
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"compared": len(rows), "results": rows}, indent=2))
    return 0 if all(row["within_5pct"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
