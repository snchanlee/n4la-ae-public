from __future__ import annotations

from collections.abc import Mapping
from typing import Final, TypeAlias

from math_verify import parse, verify

MATH500_DEEPSEEK_TASK: Final = "math500_deepseek_r1_hf_v1"
MATH500_DEEPSEEK_INCLUDE_PATH: Final = (
    "sms/reasoning_tasks/configs/math500_deepseek"
)
MathResultBatch: TypeAlias = list[str] | list[list[str]]


def process_math500_results(
    doc: Mapping[str, str | int | float],
    results: MathResultBatch,
) -> dict[str, float]:
    responses = results[0] if len(results) == 1 and type(results[0]) is list else results
    gold = parse(str(doc["solution"]))
    scores = [int(verify(gold=gold, target=parse(response))) for response in responses]
    return {"math_verify": sum(scores) / len(scores) if scores else 0.0}
