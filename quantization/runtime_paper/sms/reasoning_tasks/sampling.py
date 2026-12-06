from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

import torch
from lm_eval.api.instance import Instance
from lm_eval.api.model import CacheHook, LM

from .runtime import DeviceValue, EvaluationModel, ReasoningEvaluationError


@dataclass(frozen=True, slots=True)
class SamplingSeedPlan:
    protocol_seed: int
    protocol: str
    task: str

    def for_request(self, request: Instance, repeat_index: int) -> int:
        if request.doc_id is None:
            raise ReasoningEvaluationError(self.task, "sampled request has no doc_id")
        request_task = request.doc.get("_qeams_seed_task", request.task_name or self.task)
        request_doc_id = request.doc.get("_qeams_seed_doc_id", request.doc_id)
        if not isinstance(request_task, str):
            raise ReasoningEvaluationError(self.task, "canonical seed task must be a string")
        if not isinstance(request_doc_id, int):
            raise ReasoningEvaluationError(self.task, "canonical seed doc id must be an integer")
        payload = (
            f"{self.protocol_seed}:{self.protocol}:{self.task}:"
            f"{request_task}:{request_doc_id}:{request.idx}:{repeat_index}"
        ).encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class StatelessSamplingModel(LM):
    def __init__(self, delegate: EvaluationModel, seeds: SamplingSeedPlan) -> None:
        super().__init__()
        if delegate.world_size != 1:
            raise ReasoningEvaluationError(
                seeds.task,
                "stateless sampling requires the single-process evaluator",
            )
        self._delegate = delegate
        self._seeds = seeds

    def set_cache_hook(self, cache_hook: CacheHook) -> None:
        super().set_cache_hook(cache_hook)
        self._delegate.set_cache_hook(cache_hook)

    @property
    def rank(self) -> int:
        return self._delegate.rank

    @property
    def world_size(self) -> int:
        return self._delegate.world_size

    @property
    def device(self) -> DeviceValue:
        return self._delegate.device

    @property
    def tokenizer_name(self) -> str:
        return self._delegate.tokenizer_name

    def apply_chat_template(
        self,
        chat_history: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        return self._delegate.apply_chat_template(
            chat_history,
            add_generation_prompt=add_generation_prompt,
        )

    def chat_template(self, chat_template: bool | str = False) -> str | None:
        return self._delegate.chat_template(chat_template)

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        return self._delegate.loglikelihood(requests)

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]:
        return self._delegate.loglikelihood_rolling(requests)

    def generate_until(self, requests: list[Instance]) -> list[str]:
        occurrence: defaultdict[tuple[str, int, int], int] = defaultdict(int)
        outputs: list[str] = []
        cuda_devices = self._cuda_devices()
        for request in requests:
            if request.doc_id is None:
                raise ReasoningEvaluationError(
                    self._seeds.task, "sampled request has no doc_id"
                )
            identity = (
                request.task_name or self._seeds.task,
                request.doc_id,
                request.idx,
            )
            resumed_repeat = getattr(request, "_qeams_repeat_index", None)
            if resumed_repeat is None:
                repeat_index = occurrence[identity]
            elif isinstance(resumed_repeat, int) and resumed_repeat >= 0:
                repeat_index = resumed_repeat
            else:
                raise ReasoningEvaluationError(
                    self._seeds.task, "invalid resumed repeat index"
                )
            occurrence[identity] = max(occurrence[identity], repeat_index + 1)
            seed = self._seeds.for_request(request, repeat_index)
            with torch.random.fork_rng(devices=cuda_devices):
                torch.random.default_generator.manual_seed(seed)
                for device_index in cuda_devices:
                    torch.cuda.default_generators[device_index].manual_seed(seed)
                response = self._delegate.generate_until([request])
            if len(response) != 1:
                raise ReasoningEvaluationError(
                    self._seeds.task,
                    f"sampled micro-batch returned {len(response)} responses",
                )
            outputs.append(response[0])
        return outputs

    def _cuda_devices(self) -> list[int]:
        device = torch.device(str(self._delegate.device))
        if device.type != "cuda":
            return []
        return [device.index if device.index is not None else torch.cuda.current_device()]
