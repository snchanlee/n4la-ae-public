from __future__ import annotations

from collections.abc import Mapping
from typing import Final, TypeAlias

from .boxed import extract_boxed_answer

AIME24_DEEPSEEK_TASK: Final = "aime24_deepseek_r1_hf_v1"
AIME24_DEEPSEEK_INCLUDE_PATH: Final = (
    "sms/reasoning_tasks/configs/aime24_deepseek"
)
AIME24_DEEPSEEK_PROMPT: Final = (
    "Question: {{Problem}}\n"
    "Reason step by step, then put only the final answer in \\boxed{}.\n"
    "Answer:"
)
AimeResultBatch: TypeAlias = list[str] | list[list[str]]

def extract_aime_boxed_answer(text: str) -> str | None:
    return extract_boxed_answer(text)


def _score_answer(answer: str | None, target: str) -> int:
    if answer is None:
        return 0
    if answer.isdecimal() and target.isdecimal():
        return int(int(answer) == int(target))
    return int(answer == target)


def process_aime24_boxed_results(
    doc: Mapping[str, str | int | float],
    results: AimeResultBatch,
) -> dict[str, float]:
    responses = results[0] if len(results) == 1 and type(results[0]) is list else results
    target_key = next(key for key in doc if key.lower() == "answer")
    target = str(doc[target_key]).strip()
    scores = [
        _score_answer(extract_aime_boxed_answer(response), target)
        for response in responses
    ]
    return {"exact_match": sum(scores) / len(scores) if scores else 0.0}
