from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lm_eval.models.huggingface import HFLM
from lm_eval.models.utils import (
    handle_stop_sequences,
    normalize_gen_kwargs,
    postprocess_generated_text,
)
from tqdm import tqdm
from transformers import ContinuousBatchingConfig
from transformers.generation.continuous_batching.utils import WorkloadHints

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance


@dataclass(frozen=True, slots=True)
class ContinuousBatchingOptions:
    block_size: int = 256
    max_memory_percent: float = 0.9
    max_batch_tokens: int | None = None
    use_async_batching: bool = False
    use_cuda_graph: bool = False
    warmup: bool = True

    def to_transformers_config(self) -> ContinuousBatchingConfig:
        return ContinuousBatchingConfig(
            block_size=self.block_size,
            max_memory_percent=self.max_memory_percent,
            max_batch_tokens=self.max_batch_tokens,
            use_async_batching=self.use_async_batching,
            use_cuda_graph=self.use_cuda_graph,
        )


class ContinuousGenerationError(RuntimeError):
    pass


class ContinuousHFLM(HFLM):
    """HFLM generation adapter backed by Transformers' refilling scheduler."""

    def __init__(
        self,
        *args,
        continuous_batching_options: ContinuousBatchingOptions,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.continuous_batching_options = continuous_batching_options

    def generate_until(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[str]:
        if self.backend != "causal":
            raise ContinuousGenerationError(
                "continuous generation currently supports causal models only"
            )
        if not requests:
            return []

        grouped = self._group_requests(requests)
        responses: list[str | None] = [None] * len(requests)
        for group in grouped.values():
            self._generate_group(group, responses, disable_tqdm=disable_tqdm)

        missing = [index for index, response in enumerate(responses) if response is None]
        if missing:
            raise ContinuousGenerationError(f"missing responses at indices {missing}")
        return [response for response in responses if response is not None]

    @staticmethod
    def _group_requests(
        requests: list[Instance],
    ) -> dict[str, list[tuple[int, Instance]]]:
        grouped: dict[str, list[tuple[int, Instance]]] = {}
        for index, request in enumerate(requests):
            _, gen_kwargs = request.args
            key = json.dumps(gen_kwargs, sort_keys=True, separators=(",", ":"))
            grouped.setdefault(key, []).append((index, request))
        return grouped

    def _generate_group(
        self,
        group: list[tuple[int, Instance]],
        responses: list[str | None],
        *,
        disable_tqdm: bool,
    ) -> None:
        first_context, first_gen_kwargs = group[0][1].args
        del first_context
        kwargs = normalize_gen_kwargs(first_gen_kwargs, self.max_gen_toks)
        eos_text = self.tok_decode(self.eot_token_id, skip_special_tokens=False)
        until = handle_stop_sequences(kwargs.pop("until", None), eos=eos_text)
        max_gen_toks = kwargs.pop("max_gen_toks")
        if "max_length" in kwargs:
            raise ContinuousGenerationError(
                "use max_gen_toks instead of max_length with continuous batching"
            )
        max_ctx_len = self.max_length - max_gen_toks
        if max_ctx_len <= 0:
            raise ContinuousGenerationError(
                f"max_gen_toks={max_gen_toks} must be below max_length={self.max_length}"
            )

        contexts = [request.args[0] for _, request in group]
        inputs = [
            self.tok_encode(context, left_truncate_len=max_ctx_len)
            for context in contexts
        ]
        generation_config = copy.deepcopy(self.model.generation_config)
        unused = generation_config.update(**kwargs)
        if unused:
            raise ContinuousGenerationError(
                f"unsupported generation options: {sorted(unused)}"
            )
        generation_config.max_new_tokens = max_gen_toks
        generation_config.eos_token_id = self._scheduler_eos_ids(until)

        manager_context = self.model.continuous_batching_context_manager(
            generation_config=generation_config,
            continuous_batching_config=(
                self.continuous_batching_options.to_transformers_config()
            ),
            block=True,
            timeout=5,
            persistent_manager=False,
            warmup=self.continuous_batching_options.warmup,
            workload_hints=WorkloadHints(
                max_prompt_length=max(len(input_ids) for input_ids in inputs),
                max_generated_length=max_gen_toks,
            ),
        )
        pending = {f"req_{index}" for index in range(len(group))}
        progress = tqdm(
            total=len(group),
            disable=disable_tqdm or self.rank != 0,
            desc="Continuous generate_until",
            unit="request",
        )
        with manager_context as manager, progress:
            manager.add_requests(inputs=inputs, max_new_tokens=max_gen_toks)
            while pending:
                output = manager.get_result(timeout=1)
                if output is None:
                    if not manager.is_running():
                        break
                    continue
                if not output.is_finished():
                    continue
                request_id = output.request_id
                if request_id not in pending:
                    raise ContinuousGenerationError(
                        f"scheduler returned unexpected request {request_id}"
                    )
                if output.error is not None:
                    raise ContinuousGenerationError(
                        f"{request_id} failed during continuous generation: "
                        f"{output.error}"
                    )
                local_index = int(request_id.removeprefix("req_"))
                output_index, request = group[local_index]
                text = self._decode_output(output.generated_tokens, until)
                responses[output_index] = text
                self.cache_hook.add_partial("generate_until", request.args, text)
                pending.remove(request_id)
                progress.update(1)
        if pending:
            raise ContinuousGenerationError(
                "continuous scheduler returned no result for "
                + ", ".join(sorted(pending))
            )

    def _scheduler_eos_ids(self, until: list[str]) -> list[int]:
        configured = self.model.generation_config.eos_token_id
        if configured is None:
            eos_ids: list[int] = []
        elif isinstance(configured, int):
            eos_ids = [configured]
        else:
            eos_ids = list(configured)
        if self.eot_token_id not in eos_ids:
            eos_ids.append(self.eot_token_id)
        for stop in until:
            encoded = self.tok_encode(stop, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in eos_ids:
                eos_ids.append(encoded[0])
        return eos_ids

    def _decode_output(self, generated_tokens: list[int], until: list[str]) -> str:
        tokens = generated_tokens
        if isinstance(self.think_end_token, int):
            positions = [
                index
                for index, token in enumerate(tokens)
                if token == self.think_end_token
            ]
            if positions:
                tokens = tokens[positions[-1] + 1 :]
        text = self.tok_decode(tokens)
        if isinstance(self.think_end_token, int):
            text = text.lstrip()
        return postprocess_generated_text(
            generation=text,
            stop=until,
            think_end_token=(
                self.think_end_token
                if isinstance(self.think_end_token, str)
                else None
            ),
        )
