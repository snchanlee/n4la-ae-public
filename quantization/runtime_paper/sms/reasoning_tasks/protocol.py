from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

GenerationSetting: TypeAlias = str | int | float | bool | tuple[str, ...]
LmEvalGenerationValue: TypeAlias = str | int | float | bool | list[str]
GenerationKwargs: TypeAlias = tuple[tuple[str, GenerationSetting], ...]
ALLOWED_GENERATION_KEYS: Final = frozenset(
    {"max_gen_toks", "do_sample", "temperature", "top_p", "top_k", "until"}
)


@dataclass(frozen=True, slots=True)
class ReasoningConfigError(ValueError):
    task: str
    field: str
    detail: str

    def __str__(self) -> str:
        return f"{self.task} {self.field}: {self.detail}"


def _require_int(task: str, field: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ReasoningConfigError(task, field, f"must be an integer >= {minimum}")


def _require_text(task: str, field: str, value: str) -> None:
    if type(value) is not str or not value:
        raise ReasoningConfigError(task, field, "must be a non-empty string")


def _require_text_tuple(task: str, field: str, value: tuple[str, ...]) -> None:
    if type(value) is not tuple or any(type(item) is not str or not item for item in value):
        raise ReasoningConfigError(task, field, "must be a tuple of non-empty strings")


def _require_number(
    task: str,
    field: str,
    value: GenerationSetting,
    *,
    minimum: float,
    maximum: float | None = None,
) -> None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ReasoningConfigError(task, field, "must be a finite integer or float")
    numeric = float(value)
    if numeric < minimum or (maximum is not None and numeric > maximum):
        interval = f"[{minimum:g}, {maximum:g}]" if maximum is not None else f">= {minimum:g}"
        raise ReasoningConfigError(task, field, f"must be in {interval}")


def _validate_generation(task: str, kwargs: GenerationKwargs) -> None:
    if type(kwargs) is not tuple:
        raise ReasoningConfigError(task, "generation_kwargs", "must be a tuple")
    seen: set[str] = set()
    for entry in kwargs:
        if type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not str:
            raise ReasoningConfigError(
                task,
                "generation_kwargs",
                "entries must be (string, value) pairs",
            )
        key, value = entry
        if key not in ALLOWED_GENERATION_KEYS:
            raise ReasoningConfigError(task, key, "unsupported generation setting")
        if key in seen:
            raise ReasoningConfigError(task, key, "duplicate generation setting")
        seen.add(key)
        if key == "max_gen_toks":
            _require_int(task, key, value, 1)
        if key == "do_sample" and type(value) is not bool:
            raise ReasoningConfigError(task, key, "must be a boolean")
        if key == "temperature":
            _require_number(task, key, value, minimum=0.0)
        if key == "top_p":
            _require_number(task, key, value, minimum=0.0, maximum=1.0)
        if key == "top_k":
            _require_int(task, key, value, 0)
        if key == "until":
            valid = (
                type(value) is tuple
                and bool(value)
                and all(type(stop) is str and bool(stop) for stop in value)
            )
            if not valid:
                raise ReasoningConfigError(
                    task, key, "must be a non-empty tuple of non-empty strings"
                )
    settings = dict(kwargs)
    temperature = settings.get("temperature")
    do_sample = settings.get("do_sample")
    if temperature == 0 and do_sample is not False:
        raise ReasoningConfigError(
            task,
            "temperature",
            "must be greater than 0 unless do_sample is false",
        )


@dataclass(frozen=True, slots=True)
class ReasoningTaskSpec:
    task: str
    num_fewshot: int
    primary_metric: str
    secondary_metrics: tuple[str, ...] = ()
    protocol: str = ""
    max_gen_toks: int | None = None
    stop_sequences: tuple[str, ...] | None = None
    generation_kwargs: GenerationKwargs = ()
    repeats: int = 1
    model_max_length: int | None = None
    eval_task: str | None = None
    apply_chat_template: bool | None = None
    fewshot_as_multiturn: bool | None = None
    include_paths: tuple[str, ...] = ()
    seed_salt: str = ""
    sampling_replay: Literal["request_local", "batch_global"] = "request_local"

    def __post_init__(self) -> None:
        _require_text(str(self.task), "task", self.task)
        _require_text(self.task, "primary_metric", self.primary_metric)
        _require_text_tuple(self.task, "secondary_metrics", self.secondary_metrics)
        if type(self.protocol) is not str:
            raise ReasoningConfigError(self.task, "protocol", "must be a string")
        if self.eval_task is not None:
            _require_text(self.task, "eval_task", self.eval_task)
        if type(self.seed_salt) is not str:
            raise ReasoningConfigError(self.task, "seed_salt", "must be a string")
        _require_int(self.task, "num_fewshot", self.num_fewshot, 0)
        _require_int(self.task, "repeats", self.repeats, 1)
        if self.max_gen_toks is not None:
            _require_int(self.task, "max_gen_toks", self.max_gen_toks, 1)
        if self.model_max_length is not None:
            _require_int(self.task, "model_max_length", self.model_max_length, 1)
        if self.apply_chat_template is not None and type(self.apply_chat_template) is not bool:
            raise ReasoningConfigError(
                self.task, "apply_chat_template", "must be a boolean or None"
            )
        if (
            self.fewshot_as_multiturn is not None
            and type(self.fewshot_as_multiturn) is not bool
        ):
            raise ReasoningConfigError(
                self.task, "fewshot_as_multiturn", "must be a boolean or None"
            )
        _require_text_tuple(self.task, "include_paths", self.include_paths)
        if len(set(self.include_paths)) != len(self.include_paths):
            raise ReasoningConfigError(
                self.task, "include_paths", "must not contain duplicates"
            )
        if self.stop_sequences is not None and (
            type(self.stop_sequences) is not tuple
            or not self.stop_sequences
            or any(type(stop) is not str or not stop for stop in self.stop_sequences)
        ):
            raise ReasoningConfigError(
                self.task,
                "stop_sequences",
                "must be a non-empty tuple of non-empty strings",
            )
        _validate_generation(self.task, self.generation_kwargs)
        if (
            self.sampling_replay == "batch_global"
            and dict(self.generation_kwargs).get("do_sample") is not True
        ):
            raise ReasoningConfigError(
                self.task,
                "sampling_replay",
                "batch_global requires do_sample=true",
            )
        generation_limit = dict(self.generation_kwargs).get("max_gen_toks")
        if self.max_gen_toks is not None and generation_limit is not None:
            raise ReasoningConfigError(
                self.task,
                "max_gen_toks",
                "must not be set in both legacy and generation settings",
            )
        effective_limit = self.max_gen_toks or generation_limit
        if (
            self.model_max_length is not None
            and type(effective_limit) is int
            and effective_limit >= self.model_max_length
        ):
            raise ReasoningConfigError(
                self.task,
                "model_max_length",
                "must exceed max_gen_toks",
            )


@dataclass(frozen=True, slots=True)
class ReasoningPreset:
    name: str
    tasks: tuple[ReasoningTaskSpec, ...]
    random_seed: int = 42
    apply_chat_template: bool = False
    seed_namespace: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(str(self.name), "name", self.name)
        _require_int(self.name, "random_seed", self.random_seed, 0)
        if type(self.tasks) is not tuple or not self.tasks:
            raise ReasoningConfigError(self.name, "tasks", "must be a non-empty tuple")
        if any(type(spec) is not ReasoningTaskSpec for spec in self.tasks):
            raise ReasoningConfigError(
                self.name, "tasks", "must contain only ReasoningTaskSpec values"
            )
        task_names = tuple(spec.task for spec in self.tasks)
        if len(set(task_names)) != len(task_names):
            raise ReasoningConfigError(self.name, "tasks", "task names must be unique")
        if type(self.apply_chat_template) is not bool:
            raise ReasoningConfigError(
                self.name, "apply_chat_template", "must be a boolean"
            )
        if self.seed_namespace is not None:
            _require_text(self.name, "seed_namespace", self.seed_namespace)
        _require_text_tuple(self.name, "notes", self.notes)
