#!/usr/bin/env python3
"""Compute the paired GSM8K result and question-bootstrap interval on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import HERE, load_inputs, read, require, sha

SAMPLES = 20_000
SEED = 13_579


def load_scores(directory, variant, requests):
    completion = read(directory / "completion.json")
    supervision = read(directory / "supervision.json")
    require(
        completion["status"] == supervision["status"] == "complete"
        and completion["profile"] == "full"
        and completion["variant"] == variant
        and completion["requests"] == len(requests)
        and supervision["exit_code"] == 0
        and supervision["model_bytes_after_match"] is True,
        f"Expected a completed full {variant} run",
    )
    journal = directory / "responses.jsonl"
    require(
        sha(journal) == completion["responses_sha256"],
        "Response journal checksum differs",
    )
    scores = {}
    with journal.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["question_id"], row["repeat"]
            require(
                key in requests
                and key not in scores
                and row["variant"] == variant
                and row["identity"] == completion["plan_sha256"]
                and row["prompt_sha256"] == requests[key]
                and row["correct"] in (0, 1),
                f"Invalid {variant} response for {key}",
            )
            scores[key] = row["correct"]
    require(scores.keys() == requests.keys(), f"Incomplete {variant} response grid")
    ids = sorted({question for question, _ in requests})
    matrix = np.array(
        [[scores[q, repeat] for repeat in range(5)] for q in ids], dtype=float
    )
    require(
        matrix.sum(axis=0).tolist() == completion["repeat_correct"],
        f"Incorrect {variant} repeat counts",
    )
    return matrix


def compare(nvfp4, spr):
    delta = spr.mean(axis=1) - nvfp4.mean(axis=1)
    rng = np.random.default_rng(SEED)
    means = [
        delta[rng.integers(0, len(delta), size=(1000, len(delta)))].mean(axis=1)
        for _ in range(SAMPLES // 1000)
    ]
    return {
        "questions": len(delta),
        "repeats": nvfp4.shape[1],
        "nvfp4_accuracy_pct": float(nvfp4.mean() * 100),
        "spr_accuracy_pct": float(spr.mean() * 100),
        "spr_minus_nvfp4_pp": float(delta.mean() * 100),
        "paired_question_bootstrap_95ci_pp": (
            np.quantile(np.concatenate(means), [0.025, 0.975]) * 100
        ).tolist(),
        "nvfp4_repeat_sample_sd_pp": float(nvfp4.mean(axis=0).std(ddof=1) * 100),
        "spr_repeat_sample_sd_pp": float(spr.mean(axis=0).std(ddof=1) * 100),
        "bootstrap_samples": SAMPLES,
        "bootstrap_seed": SEED,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nvfp4", type=Path, required=True, help="Completed NVFP4 run directory"
    )
    parser.add_argument(
        "--spr", type=Path, required=True, help="Completed SPR-1:4 run directory"
    )
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    args = parser.parse_args()
    try:
        rows, _ = load_inputs(args.inputs)
        requests = {(r["question_id"], r["repeat"]): r["prompt_sha256"] for r in rows}
        result = compare(
            load_scores(args.nvfp4, "nvfp4", requests),
            load_scores(args.spr, "spr-1:4", requests),
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
