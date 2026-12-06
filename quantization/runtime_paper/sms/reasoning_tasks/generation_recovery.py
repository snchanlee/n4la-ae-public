from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Final

import torch
from lm_eval.models.huggingface import HFLM
from transformers import StoppingCriteria

from .runtime import EvaluationModel

DEFAULT_PREFIX_CHECKPOINT_INTERVAL: Final = 128


class GenerationRecoveryConfigError(ValueError):
    __slots__ = ()


class GenerationRecoveryExhaustedError(torch.OutOfMemoryError):
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class GenerationRngState:
    cpu: torch.Tensor
    cuda: tuple[torch.Tensor, ...]

    @classmethod
    def capture(cls) -> GenerationRngState:
        cuda = tuple(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else ()
        return cls(cpu=torch.random.get_rng_state(), cuda=cuda)

    def restore(self) -> None:
        torch.random.set_rng_state(self.cpu)
        if self.cuda:
            torch.cuda.set_rng_state_all(list(self.cuda))


class GenerationPrefixCheckpoint(StoppingCriteria):
    def __init__(self, initial_length: int, interval: int) -> None:
        if initial_length < 1 or interval < 1:
            raise GenerationRecoveryConfigError(
                "initial length and checkpoint interval must be positive"
            )
        self._initial_length = initial_length
        self._interval = interval
        self._next_generated_length = interval
        self._latest: torch.Tensor | None = None
        self._initial_rng_state = GenerationRngState.capture()
        self._latest_rng_state: GenerationRngState | None = None

    @property
    def latest(self) -> torch.Tensor | None:
        return self._latest

    def restore_latest_rng_state(self) -> None:
        state = self._latest_rng_state or self._initial_rng_state
        state.restore()

    def __call__(
        self,
        input_ids: torch.LongTensor,
        _scores: torch.FloatTensor | None,
        **_kwargs,
    ) -> torch.BoolTensor:
        generated_length = input_ids.shape[1] - self._initial_length
        if generated_length >= self._next_generated_length:
            self._latest = input_ids.detach().to(device="cpu", copy=True)
            self._latest_rng_state = GenerationRngState.capture()
            self._next_generated_length = (
                generated_length // self._interval + 1
            ) * self._interval
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class PrefixRecoveringHFLM(HFLM):
    prefix_checkpoint_interval = DEFAULT_PREFIX_CHECKPOINT_INTERVAL
    prefix_recovery_events = 0

    def _model_generate(
        self,
        context: torch.Tensor,
        max_length: int,
        stop: list[str],
        **generation_kwargs,
    ) -> torch.Tensor:
        generation_kwargs["temperature"] = generation_kwargs.get("temperature", 0.0)
        do_sample = generation_kwargs.get("do_sample")
        temperature = generation_kwargs.get("temperature")
        if temperature == 0.0 and do_sample is None:
            generation_kwargs["do_sample"] = False
            do_sample = False
        if do_sample is False and temperature == 0.0:
            generation_kwargs.pop("temperature", None)

        from .generation_recovery_runtime import generate_with_recovery

        return generate_with_recovery(
            self,
            context,
            max_length,
            stop,
            generation_kwargs,
        )


def install_prefix_recovery(adapter: HFLM) -> HFLM:
    adapter.prefix_checkpoint_interval = DEFAULT_PREFIX_CHECKPOINT_INTERVAL
    adapter.prefix_recovery_events = 0
    adapter._model_generate = MethodType(PrefixRecoveringHFLM._model_generate, adapter)
    return adapter


def recovery_event_count(model: EvaluationModel) -> int:
    candidate: EvaluationModel | None = model
    visited: set[int] = set()
    while candidate is not None and id(candidate) not in visited:
        visited.add(id(candidate))
        value = getattr(candidate, "prefix_recovery_events", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        candidate = getattr(candidate, "_delegate", None)
    return 0
