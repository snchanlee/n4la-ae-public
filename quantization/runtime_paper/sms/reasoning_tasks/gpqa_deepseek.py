from __future__ import annotations

from collections.abc import Mapping
import hashlib
import random
import re
from typing import Final, TypeAlias

from datasets import Dataset

GPQA_DEEPSEEK_TASK: Final = "gpqa_diamond_deepseek_r1_v1"
GPQA_DEEPSEEK_INCLUDE_PATH: Final = "sms/reasoning_tasks/configs/gpqa_deepseek"
GpqaResultBatch: TypeAlias = list[str] | list[list[str]]

_ANSWER_PATTERN: Final = re.compile(
    r"(?:the\s+)?answer\s*(?:is|:)\s*\$?\(?([A-D])\)?",
    flags=re.IGNORECASE,
)


def _clean_choice(value: str | None) -> str:
    return " " if value is None else value.strip().replace(" [title]", ". ")


def _prepare_docs(dataset: Dataset) -> Dataset:
    def prepare(doc: Mapping[str, str | None]) -> dict[str, str]:
        choices = [
            (_clean_choice(doc["Incorrect Answer 1"]), False),
            (_clean_choice(doc["Incorrect Answer 2"]), False),
            (_clean_choice(doc["Incorrect Answer 3"]), False),
            (_clean_choice(doc["Correct Answer"]), True),
        ]
        question = str(doc["Question"])
        seed = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], "big")
        random.Random(seed).shuffle(choices)
        answer_index = next(index for index, (_, correct) in enumerate(choices) if correct)
        return {
            "choice1": choices[0][0],
            "choice2": choices[1][0],
            "choice3": choices[2][0],
            "choice4": choices[3][0],
            "answer": chr(65 + answer_index),
        }

    return dataset.map(prepare)


def process_gpqa_shard_0(dataset: Dataset) -> Dataset:
    return _prepare_docs(dataset).shard(num_shards=2, index=0, contiguous=True)


def process_gpqa_shard_1(dataset: Dataset) -> Dataset:
    return _prepare_docs(dataset).shard(num_shards=2, index=1, contiguous=True)


def _process_gpqa_expanded_shard(
    dataset: Dataset,
    original_shard: int,
    partition: int,
) -> Dataset:
    original = _prepare_docs(dataset).shard(
        num_shards=2,
        index=original_shard,
        contiguous=True,
    )
    first_size = len(original.shard(num_shards=2, index=0, contiguous=True))
    offset = 0 if partition == 0 else first_size
    selected = original.shard(num_shards=2, index=partition, contiguous=True)
    canonical_task = f"{GPQA_DEEPSEEK_TASK}_shard_{original_shard}"

    def add_seed_identity(
        doc: Mapping[str, str | None],
        index: int,
    ) -> dict[str, str | int]:
        return {
            **doc,
            "_qeams_seed_task": canonical_task,
            "_qeams_seed_doc_id": offset + index,
        }

    return selected.map(add_seed_identity, with_indices=True)


def process_gpqa_shard_0_part_0(dataset: Dataset) -> Dataset:
    return _process_gpqa_expanded_shard(dataset, 0, 0)


def process_gpqa_shard_0_part_1(dataset: Dataset) -> Dataset:
    return _process_gpqa_expanded_shard(dataset, 0, 1)


def process_gpqa_shard_1_part_0(dataset: Dataset) -> Dataset:
    return _process_gpqa_expanded_shard(dataset, 1, 0)


def process_gpqa_shard_1_part_1(dataset: Dataset) -> Dataset:
    return _process_gpqa_expanded_shard(dataset, 1, 1)


def process_gpqa_results(
    doc: Mapping[str, str | int | float],
    results: GpqaResultBatch,
) -> dict[str, float]:
    responses = results[0] if len(results) == 1 and type(results[0]) is list else results
    target = str(doc["answer"]).upper()
    matches = [_ANSWER_PATTERN.findall(response) for response in responses]
    scores = [int(bool(found) and found[-1].upper() == target) for found in matches]
    return {"exact_match": sum(scores) / len(scores) if scores else 0.0}
