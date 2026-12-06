"""Explicit response-level reasoning graders; no generated code is executed."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from functools import lru_cache


def last_boxed(text):
    """Find the final complete boxed answer, including nested LaTeX braces."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    for match in reversed(matches):
        depth = 1
        for index in range(match.end(), len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[match.end() : index]
    return None


def final_text(response, requires_think_end=True):
    if "</think>" in response:
        return response.rsplit("</think>", 1)[1]
    return None if requires_think_end else response


def flexible_number(text):
    # Mirrors the installed GSM8K flexible-extract regex/group selection.
    matches = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", text)
    if not matches:
        return None
    return next((value.strip() for value in matches[-1] if value), None)


def normalize_gsm(value):
    value = str(value).lower()
    for pattern in [",", r"\$", r"(?s).*#### ", r"\.$"]:
        value = re.sub(pattern, "", value)
    return value


@lru_cache(maxsize=2)
def lighteval_metric(task):
    from lighteval.metrics.dynamic_metrics import MultilingualExtractiveMatchMetric
    from lighteval.metrics.utils.extractive_match_utils import (
        ExprExtractionConfig,
        IndicesExtractionConfig,
        LatexExtractionConfig,
    )
    from lighteval.utils.language import Language

    targets = (
        [
            IndicesExtractionConfig(
                prefix_for_extraction="NativeLetters", try_extract_without_anchor=True
            )
        ]
        if task == "gpqa_diamond"
        else [ExprExtractionConfig(), LatexExtractionConfig()]
    )
    return MultilingualExtractiveMatchMetric(
        language=Language.ENGLISH,
        gold_extraction_target=targets,
        pred_extraction_target=targets,
        precision=6,
    )


def lighteval_score(task, text, gold):
    from lighteval.models.model_output import ModelResponse
    from lighteval.tasks.requests import Doc

    choices = list("ABCD") if task == "gpqa_diamond" else [str(gold)]
    index = choices.index(str(gold)) if task == "gpqa_diamond" else 0
    value = lighteval_metric(task).compute(
        Doc(query="", choices=choices, gold_index=index), ModelResponse(text=[text])
    )
    if value not in (0, 1):
        raise ValueError("Non-binary LightEval score")
    return int(value)


def score_response(task, response, gold, finish_reason, *, requires_think_end=None):
    """Primary archived graders; length-stopped output is always incorrect."""
    if finish_reason != "eos":
        return dict(correct=0, extracted=None, reason="unfinished")
    requires_think_end = (
        task == "aime24" if requires_think_end is None else requires_think_end
    )
    text = final_text(response, requires_think_end)
    if text is None:
        return dict(correct=0, extracted=None, reason="unclosed_thinking")
    if task == "gsm8k":
        answer = flexible_number(text)
        correct = answer is not None and normalize_gsm(answer) == normalize_gsm(gold)
    elif task == "gpqa_diamond":
        # The recovered GPQA scorer consumes the whole response, not an invented
        # answer-letter regex. Keep its NativeLetters LightEval configuration.
        answer = None
        correct = lighteval_score(task, response, gold)
    elif task == "aime24":
        answer = last_boxed(text)
        correct = lighteval_score(task, text, gold)
    elif task == "math500":
        from math_verify import parse, verify

        # Matches the recovered MATH scorer: final balanced box in whole output.
        answer = last_boxed(response)
        try:
            expected = parse(r"\boxed{" + str(gold) + "}")
            actual = parse(r"\boxed{" + answer + "}") if answer else []
            correct = bool(expected and actual and verify(expected, actual))
        except Exception:
            correct = False
    else:
        raise ValueError("Unknown generative reasoning task: " + task)
    return dict(correct=int(correct), extracted=answer, reason="scored")


def likelihood_score(scores, gold):
    if len(scores) != 4 or not all(math.isfinite(value) for value in scores):
        raise ValueError("MMLU requires four finite unnormalized log-likelihoods")
    predicted = "ABCD"[max(range(4), key=lambda index: scores[index])]
    return dict(correct=int(predicted == gold), extracted=predicted, reason="scored")


def summarize_rows(rows):
    """Micro-average responses and sample SD across repeat accuracies (not pass@R)."""
    groups = defaultdict(list)
    keys = set()
    for row in rows:
        key = row["variant"], row["task"], str(row["question_id"]), row["repeat"]
        if key in keys:
            raise ValueError("Duplicate response identity")
        keys.add(key)
        if row["correct"] not in (0, 1):
            raise ValueError("Response scores must be binary")
        groups[row["variant"], row["task"]].append(row)
    summaries = []
    for (variant, task), values in sorted(groups.items()):
        per_repeat = defaultdict(list)
        for row in values:
            per_repeat[row["repeat"]].append(row["correct"])
        repeat_scores = [
            100 * statistics.mean(scores) for _, scores in sorted(per_repeat.items())
        ]
        summaries.append(
            dict(
                variant=variant,
                task=task,
                questions=len({str(x["question_id"]) for x in values}),
                responses=len(values),
                repeats=len(per_repeat),
                accuracy_pct=100 * statistics.mean(x["correct"] for x in values),
                repeat_accuracy_pct=repeat_scores,
                repeat_sample_sd_pp=(
                    statistics.stdev(repeat_scores) if len(repeat_scores) > 1 else None
                ),
                unfinished=sum(x.get("finish_reason") != "eos" for x in values),
            )
        )
    return summaries
