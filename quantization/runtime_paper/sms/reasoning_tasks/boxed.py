from __future__ import annotations

import re


def _closing_brace(text: str, opening: int) -> int | None:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        if text[index] != "}":
            continue
        depth -= 1
        if depth == 0:
            return index
    return None


def _strip_outer_braces(value: str) -> str:
    normalized = value.strip()
    while normalized.startswith("{"):
        closing = _closing_brace(normalized, 0)
        if closing != len(normalized) - 1:
            break
        normalized = normalized[1:-1].strip()
    return normalized


def extract_boxed_answer(text: str) -> str | None:
    matches = tuple(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    content_start = matches[-1].end()
    closing = _closing_brace(text, content_start - 1)
    if closing is None:
        return None
    answer = _strip_outer_braces(text[content_start:closing])
    return answer or None
