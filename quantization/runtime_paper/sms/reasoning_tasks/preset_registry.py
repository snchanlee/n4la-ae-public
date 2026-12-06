from __future__ import annotations

from .accelerator import ACCELERATOR_REASONING_V1
from .deepseek import (
    DEEPSEEK_R1_GPQA_DIAMOND_V1,
    DEEPSEEK_R1_GPQA_GENERATIVE_EXPANDED_V1,
    DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1,
    DEEPSEEK_R1_HF_V1,
    DEEPSEEK_R1_HF_V2,
    DEEPSEEK_R1_MATH500_V1,
    DEEPSEEK_R1_MATH500_V2,
    DEEPSEEK_R1_MATH500_SHARDED_V1,
)
from .protocol import ReasoningConfigError, ReasoningPreset, ReasoningTaskSpec

REASONING_PRESETS: dict[str, ReasoningPreset] = {
    ACCELERATOR_REASONING_V1.name: ACCELERATOR_REASONING_V1,
    DEEPSEEK_R1_HF_V1.name: DEEPSEEK_R1_HF_V1,
    DEEPSEEK_R1_HF_V2.name: DEEPSEEK_R1_HF_V2,
    DEEPSEEK_R1_MATH500_V1.name: DEEPSEEK_R1_MATH500_V1,
    DEEPSEEK_R1_MATH500_V2.name: DEEPSEEK_R1_MATH500_V2,
    DEEPSEEK_R1_MATH500_SHARDED_V1.name: DEEPSEEK_R1_MATH500_SHARDED_V1,
    DEEPSEEK_R1_GPQA_DIAMOND_V1.name: DEEPSEEK_R1_GPQA_DIAMOND_V1,
    DEEPSEEK_R1_GPQA_GENERATIVE_EXPANDED_V1.name: (
        DEEPSEEK_R1_GPQA_GENERATIVE_EXPANDED_V1
    ),
    DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1.name: (
        DEEPSEEK_R1_GPQA_GENERATIVE_SHARDED_V1
    ),
}


def resolve_reasoning_preset(name: str | ReasoningPreset) -> ReasoningPreset:
    if isinstance(name, ReasoningPreset):
        return name
    try:
        return REASONING_PRESETS[name]
    except KeyError as exc:
        raise ReasoningConfigError(
            name,
            "preset",
            f"unknown; known={sorted(REASONING_PRESETS)}",
        ) from exc


def validate_reasoning_protocol(preset: ReasoningPreset) -> None:
    for spec in preset.tasks:
        if spec.task != "gsm8k_cot":
            continue
        if spec.max_gen_toks != 1024:
            raise ReasoningConfigError(
                spec.task,
                "max_gen_toks",
                "must be 1024 for the historical accelerator protocol",
            )
        stops = tuple(spec.stop_sequences or ())
        if "Q:" in stops:
            raise ReasoningConfigError(
                spec.task,
                "stop_sequences",
                "must exclude Q: because it appears in the 8-shot prompt",
            )
        required = {"</s>", "<|im_end|>"}
        if not required.issubset(stops):
            raise ReasoningConfigError(
                spec.task,
                "stop_sequences",
                "must include </s> and <|im_end|>",
            )


def select_task_specs(
    preset: ReasoningPreset,
    selected_tasks: tuple[str, ...] | None,
) -> tuple[ReasoningTaskSpec, ...]:
    selected = set(selected_tasks or ())
    known = {spec.task for spec in preset.tasks}
    unknown = selected - known
    if unknown:
        raise ReasoningConfigError(
            preset.name,
            "selected_tasks",
            f"unknown tasks {sorted(unknown)}",
        )
    return tuple(spec for spec in preset.tasks if not selected or spec.task in selected)
