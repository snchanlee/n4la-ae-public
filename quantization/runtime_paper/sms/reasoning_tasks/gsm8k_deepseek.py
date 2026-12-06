from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Final, TypeAlias

from .boxed import extract_boxed_answer

GSM8K_DEEPSEEK_TASK: Final = "gsm8k_deepseek_r1_hf_v1"
GSM8K_DEEPSEEK_INCLUDE_PATH: Final = "sms/reasoning_tasks/configs/gsm8k_deepseek"
GsmResultBatch: TypeAlias = list[str] | list[list[str]]


def _target_answer(text: str) -> str | None:
    match = re.search(r"####\s*([^\n]+)\s*$", text)
    return None if match is None else match.group(1).strip()


def _decimal(value: str | None) -> Decimal | None:
    if value is None:
        return None
    normalized = value.strip().replace(",", "").replace("$", "")
    normalized = normalized.removesuffix(".").strip()
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def process_gsm8k_boxed_results(
    doc: Mapping[str, str | int | float],
    results: GsmResultBatch,
) -> dict[str, float]:
    responses = results[0] if len(results) == 1 and type(results[0]) is list else results
    target = _decimal(_target_answer(str(doc["answer"])))
    scores = [int(_decimal(extract_boxed_answer(response)) == target) for response in responses]
    return {"exact_match": sum(scores) / len(scores) if scores else 0.0}
