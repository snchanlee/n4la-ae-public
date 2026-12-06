from __future__ import annotations

from numbers import Real
from typing import TypedDict

from .protocol import GenerationKwargs, ReasoningTaskSpec
from .runtime import EvaluationResult, MetricSet


class SerializedTaskSpec(TypedDict, total=False):
    task: str
    num_fewshot: int
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    protocol: str
    max_gen_toks: int | None
    stop_sequences: tuple[str, ...] | None
    generation_kwargs: GenerationKwargs
    repeats: int
    model_max_length: int
    eval_task: str
    apply_chat_template: bool
    fewshot_as_multiturn: bool
    include_paths: tuple[str, ...]
    seed_salt: str
    sampling_replay: str
    effective_seed: int


class CompleteSerializedTaskSpec(TypedDict):
    task: str
    num_fewshot: int
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    protocol: str
    max_gen_toks: int | None
    stop_sequences: tuple[str, ...] | None
    generation_kwargs: GenerationKwargs
    repeats: int
    model_max_length: int | None
    eval_task: str | None
    apply_chat_template: bool | None
    fewshot_as_multiturn: bool | None
    include_paths: tuple[str, ...]
    seed_salt: str
    sampling_replay: str
    effective_seed: int


class ReasoningTaskResult(TypedDict):
    num_fewshot: int
    protocol: str
    primary_metric: str
    score: float | None
    secondary_scores: dict[str, float]
    metrics: dict[str, float]
    generation_recovery_events: int


class ReasoningRunResult(TypedDict):
    preset: str
    apply_chat_template: bool
    base_seed: int
    seed_namespace: str
    effective_task_seeds: dict[str, int]
    tasks: dict[str, ReasoningTaskResult]
    task_specs: list[CompleteSerializedTaskSpec]
    selected_tasks: list[str]
    notes: list[str]


def _numeric_metrics(metrics: MetricSet) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, Real) and not isinstance(value, bool)
    }


def extract_task_metrics(result: EvaluationResult, task: str) -> dict[str, float]:
    groups = result.get("groups")
    if groups is not None and task in groups:
        return _numeric_metrics(groups[task])
    results = result.get("results")
    if results is not None and task in results:
        return _numeric_metrics(results[task])
    return {}


def serialize_spec(
    spec: ReasoningTaskSpec,
    *,
    effective_seed: int | None = None,
) -> SerializedTaskSpec:
    data: SerializedTaskSpec = {
        "task": spec.task,
        "num_fewshot": spec.num_fewshot,
        "primary_metric": spec.primary_metric,
        "secondary_metrics": spec.secondary_metrics,
        "protocol": spec.protocol,
        "max_gen_toks": spec.max_gen_toks,
        "stop_sequences": spec.stop_sequences,
    }
    if spec.generation_kwargs:
        data["generation_kwargs"] = spec.generation_kwargs
    if spec.repeats != 1:
        data["repeats"] = spec.repeats
    if spec.model_max_length is not None:
        data["model_max_length"] = spec.model_max_length
    if spec.eval_task is not None:
        data["eval_task"] = spec.eval_task
    if spec.apply_chat_template is not None:
        data["apply_chat_template"] = spec.apply_chat_template
    if spec.fewshot_as_multiturn is not None:
        data["fewshot_as_multiturn"] = spec.fewshot_as_multiturn
    if spec.include_paths:
        data["include_paths"] = spec.include_paths
    if spec.seed_salt:
        data["seed_salt"] = spec.seed_salt
    if spec.sampling_replay != "request_local":
        data["sampling_replay"] = spec.sampling_replay
    if effective_seed is not None:
        data["effective_seed"] = effective_seed
    return data


def serialize_complete_spec(
    spec: ReasoningTaskSpec,
    *,
    effective_seed: int,
) -> CompleteSerializedTaskSpec:
    return {
        "task": spec.task,
        "num_fewshot": spec.num_fewshot,
        "primary_metric": spec.primary_metric,
        "secondary_metrics": spec.secondary_metrics,
        "protocol": spec.protocol,
        "max_gen_toks": spec.max_gen_toks,
        "stop_sequences": spec.stop_sequences,
        "generation_kwargs": spec.generation_kwargs,
        "repeats": spec.repeats,
        "model_max_length": spec.model_max_length,
        "eval_task": spec.eval_task,
        "apply_chat_template": spec.apply_chat_template,
        "fewshot_as_multiturn": spec.fewshot_as_multiturn,
        "include_paths": spec.include_paths,
        "seed_salt": spec.seed_salt,
        "sampling_replay": spec.sampling_replay,
        "effective_seed": effective_seed,
    }
