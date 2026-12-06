"""Frozen Table-III response requests and explicit model/checkpoint validation."""

from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict

from .common import read, require


def validate_model_directory(path, profile):
    require(path.is_dir(), "Reasoning model directory is missing: " + str(path))
    config = read(path / "config.json")
    for key, expected in profile["architecture"].items():
        require(
            config.get(key) == expected,
            f"Expected DeepSeek R1 Distill Qwen32B {key}={expected}, got {config.get(key)!r}",
        )
    return config


def checkpoint_format(path, variant, backend):
    require(path.is_dir(), "Checkpoint directory is missing: " + str(path))
    if backend == "vllm-bfp8":
        config_path = path / "config.json"
        require(
            config_path.is_file(),
            "vLLM requires a full HF/export checkpoint with config.json",
        )
        config = read(config_path)
        quant = config.get("quantization_config", {})
        require(
            quant.get("quant_method") == "compressed-tensors"
            and "nvfp4" in json.dumps(quant).lower(),
            "vllm-bfp8 requires an explicit compressed-tensors NVFP4 export; no BF16 fallback",
        )
        require(
            quant.get("kv_cache_scheme") is None,
            "vllm-bfp8 requires BF16 KV cache; quantized KV cache is unsupported",
        )
        ignored = quant.get("ignore")
        require(
            isinstance(ignored, list)
            and all(isinstance(name, str) for name in ignored)
            and "lm_head" in ignored,
            "vllm-bfp8 requires lm_head to remain excluded from NVFP4 quantization",
        )
        export_path = path / "spr_export.json"
        if variant == "spr-1:4":
            require(
                export_path.is_file(),
                "SPR vLLM export requires spr_export.json role provenance",
            )
            exported = read(export_path)
            require(
                exported.get("packed_weight_count") == 448
                and exported.get("replaced_tensor_count") == 1344
                and exported.get("aligned_fused_group_count") == 128
                and "s1of4" in str(exported.get("pruned", "")),
                "Expected the validated Qwen32B SPR1:4 fused export, not arbitrary NVFP4 weights",
            )
        else:
            require(
                not export_path.exists(),
                "An SPR export cannot be labeled as the NVFP4 reference",
            )
        return "compressed_tensors_nvfp4"
    metadata = read(path / "metadata.json") if (path / "metadata.json").exists() else {}
    if variant == "spr-1:4":
        require(
            metadata.get("stage") == "pruning" and metadata.get("structured") == "1:4",
            "Native SPR checkpoint metadata must identify pruning/1:4",
        )
    else:
        require(
            metadata.get("stage") != "pruning"
            and metadata.get("structured") in (None, False, "", "none"),
            "NVFP4 baseline must not be a pruned checkpoint",
        )
    headers = {}
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as stream:
            raw_size = stream.read(8)
            require(len(raw_size) == 8, "Invalid safetensors header")
            size = struct.unpack("<Q", raw_size)[0]
            require(0 < size <= 32 * 2**20, "Unexpected safetensors header length")
            headers.update(json.loads(stream.read(size)))
    packed = [
        k
        for k, v in headers.items()
        if k.endswith(".weight") and v.get("dtype") == "U8"
    ]
    require(
        packed
        and all(
            k[:-7] + ".weight_scale" in headers
            and k[:-7] + ".weight_scale_2" in headers
            for k in packed
        ),
        "Native backend requires NVIDIA U8 weight + weight_scale + weight_scale_2 tensors. "
        "For compressed-tensors exports select vllm-bfp8; incompatible storage is never silently replaced by BF16.",
    )
    return "nvidia_nvfp4_packed"


def read_requests(directory, tasks, profile, mode, limit, repeats):
    manifest_path = directory / "manifest.json"
    require(manifest_path.is_file(), "Frozen task manifest.json is required")
    manifest = read(manifest_path)
    require(manifest.get("schema_version") == 1, "Unsupported frozen task manifest")
    selected = []
    for task in tasks:
        spec = profile["tasks"][task]
        provenance = manifest.get("tasks", {}).get(task)
        require(isinstance(provenance, dict), "Missing task provenance: " + task)
        for key in ("dataset_revision", "split", "prompt_source", "scorer"):
            require(
                bool(provenance.get(key)), f"Missing {task} provenance field: {key}"
            )
        require(provenance["scorer"] == spec["scorer"], "Wrong task scorer: " + task)
        path = directory / (task + ".jsonl")
        rows = []
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                require(isinstance(row, dict), "Request must be a JSON object")
                row = dict(row, task=task)
                require(
                    isinstance(row.get("question_id"), (str, int))
                    and not isinstance(row["question_id"], bool),
                    "Request question_id must be a string/integer",
                )
                require(
                    isinstance(row.get("repeat"), int)
                    and not isinstance(row["repeat"], bool)
                    and row["repeat"] >= 0,
                    "Invalid repeat index",
                )
                require(
                    isinstance(row.get("prompt"), str) and bool(row["prompt"].strip()),
                    "Frozen rendered prompt is required",
                )
                require(
                    isinstance(row.get("gold"), (str, int)), "Gold answer is required"
                )
                require(
                    isinstance(row.get("seed"), int) and 0 <= row["seed"] < 2**32,
                    "Explicit request seed (uint32) is required",
                )
                if task == "mmlu":
                    require(
                        row.get("choices") == [" A", " B", " C", " D"]
                        and isinstance(row["gold"], str)
                        and row["gold"] in "ABCD"
                        and len(str(row["gold"])) == 1,
                        "MMLU requires official space-prefixed ABCD likelihood continuations",
                    )
                    require(
                        row["prompt"].endswith("Answer:")
                        and "<think>" not in row["prompt"],
                        "MMLU requires frozen no-chat completion prompts",
                    )
                if task == "gpqa_diamond":
                    require(
                        str(row["gold"]) in {"A", "B", "C", "D"},
                        "GPQA gold must be a native answer letter",
                    )
                if task in {"mmlu", "gsm8k"}:
                    require(
                        isinstance(row.get("fewshot_ids"), list)
                        and len(row["fewshot_ids"]) == 5,
                        "Five frozen exemplar identities are required: " + task,
                    )
                    require(
                        isinstance(row.get("fewshot_seed"), int),
                        "Frozen few-shot seed is required: " + task,
                    )
                if "prompt_hash" in row:
                    require(
                        row["prompt_hash"]
                        == hashlib.sha256(row["prompt"].encode()).hexdigest(),
                        "Frozen prompt hash differs",
                    )
                rows.append(row)
        require(rows, "Empty task input: " + task)
        by_question = defaultdict(set)
        for row in rows:
            key = str(row["question_id"])
            require(
                row["repeat"] not in by_question[key], "Duplicate question/repeat input"
            )
            by_question[key].add(row["repeat"])
        if mode == "full":
            expected_repeats = set(range(spec["repeats"]))
            require(
                len(by_question) == spec["questions"],
                f"Full {task} requires {spec['questions']} questions",
            )
            require(
                all(values == expected_repeats for values in by_question.values()),
                "Incomplete full repeat grid: " + task,
            )
            for question in by_question:
                requests = [r for r in rows if str(r["question_id"]) == question]
                if spec["mode"] == "sample":
                    require(
                        len({r["seed"] for r in requests}) == spec["repeats"],
                        "Sampled full repeats require distinct generation seeds",
                    )
                if task == "gsm8k":
                    require(
                        len({r["fewshot_seed"] for r in requests}) == spec["repeats"],
                        "GSM8K full repeats require varied exemplar seeds",
                    )
                    require(
                        len(
                            {
                                json.dumps(r["fewshot_ids"], sort_keys=True)
                                for r in requests
                            }
                        )
                        == spec["repeats"]
                        and len(
                            {
                                hashlib.sha256(r["prompt"].encode()).hexdigest()
                                for r in requests
                            }
                        )
                        == spec["repeats"],
                        "GSM8K full repeats require distinct exemplar selections and rendered prompts",
                    )
        else:
            question_ids = list(by_question)[:limit]
            rows = [
                row
                for row in rows
                if str(row["question_id"]) in question_ids and row["repeat"] < repeats
            ]
            require(rows, "Quick selection has no repeat-zero requests: " + task)
            for question in question_ids:
                require(
                    any(
                        str(r["question_id"]) == question and r["repeat"] == 0
                        for r in rows
                    ),
                    "Quick requests require repeat zero",
                )
        selected.extend(rows)
    return selected, manifest


def validate_paths(output, inputs):
    output = output.resolve()
    for path in inputs:
        path = path.resolve()
        require(
            output != path
            and not output.is_relative_to(path)
            and not path.is_relative_to(output),
            "Reasoning output overlaps input: " + str(path),
        )
    for name in (
        ".lock",
        "plan.json",
        "plan.json.tmp",
        "summary.json",
        "summary.json.tmp",
        "responses.jsonl",
        "completion.json",
        "completion.json.tmp",
    ):
        require(
            not (output / name).is_symlink(),
            "Reasoning bookkeeping cannot be a symlink",
        )
