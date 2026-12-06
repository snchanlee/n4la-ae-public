from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from .deepseek import (
    DEEPSEEK_R1_HF_V1,
    DEEPSEEK_R1_HF_V2,
    DEEPSEEK_R1_HUMANEVAL_32,
    HUMANEVAL_8_INSTRUCT,
    HUMANEVAL_32_SHARDS,
)
from .protocol import (
    LmEvalGenerationValue,
    ReasoningConfigError,
    ReasoningPreset,
    ReasoningTaskSpec,
)
from .runtime import TaskPayload

if TYPE_CHECKING:
    from lm_eval.tasks import TaskManager


def generation_kwargs(
    spec: ReasoningTaskSpec,
) -> dict[str, LmEvalGenerationValue] | None:
    if spec.generation_kwargs:
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in spec.generation_kwargs
        }
    if spec.max_gen_toks is None:
        return None
    kwargs: dict[str, LmEvalGenerationValue] = {
        "max_gen_toks": spec.max_gen_toks,
        "do_sample": False,
    }
    if spec.stop_sequences is not None:
        kwargs["until"] = list(spec.stop_sequences)
    return kwargs


def task_payload(spec: ReasoningTaskSpec) -> TaskPayload:
    if spec.eval_task is None:
        if spec.repeats != 1:
            raise ReasoningConfigError(
                spec.task,
                "repeats",
                "installed task repeat overrides require a matching native task",
            )
        return spec.task
    if not spec.include_paths:
        raise ReasoningConfigError(
            spec.task, "include_paths", "required by a project-owned task"
        )
    return spec.eval_task


def task_manager(spec: ReasoningTaskSpec) -> TaskManager | None:
    if not spec.include_paths:
        return None
    from lm_eval.tasks import TaskManager

    project_root = Path(__file__).resolve().parents[2]
    paths = tuple(project_root / path for path in spec.include_paths)
    missing = tuple(str(path) for path in paths if not path.is_dir())
    if missing:
        raise ReasoningConfigError(
            spec.task, "include_paths", f"directories not found: {missing}"
        )
    return TaskManager(include_path=list(paths))


def task_seed(base: int, preset: ReasoningPreset, spec: ReasoningTaskSpec) -> int:
    if not spec.seed_salt:
        return base
    namespace = preset.seed_namespace or preset.name
    payload = f"{base}:{namespace}:{spec.task}:{spec.seed_salt}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def uses_sampling(spec: ReasoningTaskSpec) -> bool:
    return dict(spec.generation_kwargs).get("do_sample") is True


def uses_request_local_sampling(spec: ReasoningTaskSpec) -> bool:
    return uses_sampling(spec) and spec.sampling_replay == "request_local"


def allows_unsafe_humaneval(
    preset: ReasoningPreset,
    spec: ReasoningTaskSpec,
) -> bool:
    canonical = preset is DEEPSEEK_R1_HF_V1 or preset is DEEPSEEK_R1_HF_V2
    sharded = preset is DEEPSEEK_R1_HUMANEVAL_32 and spec in HUMANEVAL_32_SHARDS
    return (canonical and spec is HUMANEVAL_8_INSTRUCT) or sharded
