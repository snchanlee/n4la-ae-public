from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    Unpack,
    runtime_checkable,
)

from .protocol import LmEvalGenerationValue, ReasoningConfigError, ReasoningTaskSpec

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance
    from lm_eval.api.model import CacheHook
    from lm_eval.tasks import TaskManager

MetricValue: TypeAlias = str | Real | bool | None
MetricSet: TypeAlias = Mapping[str, MetricValue]
TaskPayload: TypeAlias = str


class EvaluationResult(TypedDict, total=False):
    results: Mapping[str, MetricSet]
    groups: Mapping[str, MetricSet]


class EvaluationModel(Protocol):
    def set_cache_hook(self, cache_hook: CacheHook) -> None: ...

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    @property
    def device(self) -> DeviceValue: ...

    @property
    def tokenizer_name(self) -> str: ...

    def apply_chat_template(
        self,
        chat_history: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str: ...

    def chat_template(self, chat_template: bool | str = False) -> str | None: ...

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]: ...

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]: ...

    def generate_until(self, requests: list[Instance]) -> list[str]: ...


class DeviceValue(Protocol):
    def __str__(self) -> str: ...


@runtime_checkable
class HasDevice(Protocol):
    @property
    def device(self) -> DeviceValue: ...


class EvaluationArguments(TypedDict):
    model: EvaluationModel
    tasks: list[TaskPayload]
    num_fewshot: int
    batch_size: str | int
    device: str | None
    limit: float | int | None
    log_samples: bool
    apply_chat_template: bool
    fewshot_as_multiturn: NotRequired[bool]
    random_seed: int
    numpy_random_seed: int
    torch_random_seed: int
    fewshot_random_seed: int
    gen_kwargs: NotRequired[dict[str, LmEvalGenerationValue]]
    confirm_run_unsafe_code: NotRequired[bool]
    task_manager: NotRequired[TaskManager]
    use_cache: NotRequired[str]


class SimpleEvaluate(Protocol):
    def __call__(
        self,
        **kwargs: Unpack[EvaluationArguments],
    ) -> EvaluationResult | None: ...


@dataclass(frozen=True, slots=True)
class ReasoningEvaluationError(RuntimeError):
    task: str
    detail: str

    def __str__(self) -> str:
        return f"{self.task}: {self.detail}"


@dataclass(frozen=True, slots=True)
class TaskModelPool:
    by_task: Mapping[str, EvaluationModel]

    def for_task(self, spec: ReasoningTaskSpec) -> EvaluationModel:
        try:
            return self.by_task[spec.task]
        except KeyError as exc:
            raise ReasoningConfigError(
                spec.task,
                "task",
                "no HFLM wrapper for task",
            ) from exc


def model_for_task(
    source: EvaluationModel | TaskModelPool,
    spec: ReasoningTaskSpec,
) -> EvaluationModel:
    if isinstance(source, TaskModelPool):
        return source.for_task(spec)
    return source


def model_device(model: EvaluationModel) -> str | None:
    return str(model.device) if isinstance(model, HasDevice) else None
