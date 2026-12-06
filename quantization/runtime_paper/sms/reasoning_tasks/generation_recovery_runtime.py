from __future__ import annotations

import gc
import logging

import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.models.utils_hf import stop_sequences_criteria
from transformers import StoppingCriteriaList

from .generation_recovery import (
    GenerationPrefixCheckpoint,
    GenerationRecoveryExhaustedError,
)
from .generation_recovery_tensors import (
    GenerationOptions,
    index_options,
    merge_active,
    options_for_context,
    pad_and_concat,
    slice_options,
    unfinished_indices,
)

_LOGGER = logging.getLogger(__name__)


def generate_with_recovery(
    adapter: HFLM,
    context: torch.Tensor,
    max_length: int,
    stop: list[str],
    generation_kwargs: GenerationOptions,
) -> torch.Tensor:
    original_context_length = context.shape[1]
    criteria = stop_sequences_criteria(
        adapter.tokenizer,
        stop,
        context.shape[1],
        context.shape[0],
    )
    checkpoint = GenerationPrefixCheckpoint(
        context.shape[1],
        adapter.prefix_checkpoint_interval,
    )
    criteria.append(checkpoint)
    try:
        return _generate(adapter, context, max_length, criteria, generation_kwargs)
    except torch.OutOfMemoryError:
        recovered = checkpoint.latest
        if recovered is None:
            if context.shape[0] == 1:
                raise
            recovered = context.detach().to(device="cpu", copy=True)
    generated_tokens = recovered.shape[1] - original_context_length
    recovered_batch_size = recovered.shape[0]
    del context
    _release_cuda()
    checkpoint.restore_latest_rng_state()
    adapter.prefix_recovery_events += 1
    _LOGGER.warning(
        "generation OOM recovery split started at %d of %d tokens for batch %d",
        generated_tokens,
        max_length - original_context_length,
        recovered_batch_size,
    )
    return _recover_halves(
        adapter,
        recovered,
        original_context_length,
        max_length,
        stop,
        generation_kwargs,
    )


def _generate(
    adapter: HFLM,
    context: torch.Tensor,
    max_length: int,
    criteria: StoppingCriteriaList,
    generation_kwargs: GenerationOptions,
) -> torch.Tensor:
    options = options_for_context(generation_kwargs, context)
    with torch.autocast(
        device_type=adapter.device.type,
        dtype=adapter.mixed_precision_dtype,
        enabled=adapter.mixed_precision_dtype is not None,
    ):
        return adapter.model.generate(
            input_ids=context,
            max_length=max_length,
            stopping_criteria=criteria,
            pad_token_id=adapter.tokenizer.pad_token_id,
            use_cache=True,
            **options,
        )


def _recover_halves(
    adapter: HFLM,
    prefix: torch.Tensor,
    original_context_length: int,
    max_length: int,
    stop: list[str],
    generation_kwargs: GenerationOptions,
) -> torch.Tensor:
    if prefix.shape[0] == 1:
        return _generate_or_split(
            adapter,
            prefix,
            original_context_length,
            max_length,
            stop,
            generation_kwargs,
        )
    middle = prefix.shape[0] // 2
    left = _generate_or_split(
        adapter,
        prefix[:middle],
        original_context_length,
        max_length,
        stop,
        slice_options(generation_kwargs, 0, middle, prefix.shape[0]),
    )
    right = _generate_or_split(
        adapter,
        prefix[middle:],
        original_context_length,
        max_length,
        stop,
        slice_options(generation_kwargs, middle, prefix.shape[0], prefix.shape[0]),
    )
    return pad_and_concat(adapter, (left, right))


def _generate_or_split(
    adapter: HFLM,
    prefix: torch.Tensor,
    original_context_length: int,
    max_length: int,
    stop: list[str],
    generation_kwargs: GenerationOptions,
) -> torch.Tensor:
    if prefix.shape[1] >= max_length:
        return prefix[:, :max_length].to(device="cpu", copy=True)
    unfinished = unfinished_indices(adapter, prefix, original_context_length, stop)
    if len(unfinished) != prefix.shape[0]:
        if not unfinished:
            return prefix.to(device="cpu", copy=True)
        active = prefix[unfinished]
        active_options = index_options(generation_kwargs, unfinished, prefix.shape[0])
        recovered = _generate_or_split(
            adapter,
            active,
            original_context_length,
            max_length,
            stop,
            active_options,
        )
        return merge_active(adapter, prefix, recovered, unfinished)
    device_prefix = prefix.to(adapter.device)
    criteria = stop_sequences_criteria(
        adapter.tokenizer,
        stop,
        original_context_length,
        device_prefix.shape[0],
    )
    checkpoint = GenerationPrefixCheckpoint(
        device_prefix.shape[1],
        adapter.prefix_checkpoint_interval,
    )
    criteria.append(checkpoint)
    next_prefix: torch.Tensor | None = None
    try:
        generated = _generate(
            adapter,
            device_prefix,
            max_length,
            criteria,
            generation_kwargs,
        )
        return generated.detach().to(device="cpu", copy=True)
    except torch.OutOfMemoryError:
        next_prefix = checkpoint.latest
        if next_prefix is None:
            next_prefix = prefix.to(device="cpu", copy=True)
    del device_prefix
    _release_cuda()
    checkpoint.restore_latest_rng_state()
    if next_prefix.shape[0] == 1:
        raise GenerationRecoveryExhaustedError(
            "CUDA out of memory after generation recovery reached batch size one"
        )
    return _recover_halves(
        adapter,
        next_prefix,
        original_context_length,
        max_length,
        stop,
        generation_kwargs,
    )


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
