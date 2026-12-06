from __future__ import annotations

from typing import TypeAlias

import torch
from lm_eval.models.huggingface import HFLM

GenerationOptions: TypeAlias = dict[str, object]


def options_for_context(
    generation_kwargs: GenerationOptions,
    context: torch.Tensor,
) -> GenerationOptions:
    options = dict(generation_kwargs)
    attention_mask = options.get("attention_mask")
    if not isinstance(attention_mask, torch.Tensor):
        return options
    attention_mask = attention_mask.to(context.device)
    missing = context.shape[1] - attention_mask.shape[1]
    if missing > 0:
        extension = torch.ones(
            (attention_mask.shape[0], missing),
            dtype=attention_mask.dtype,
            device=context.device,
        )
        attention_mask = torch.cat((attention_mask, extension), dim=1)
    options["attention_mask"] = attention_mask
    return options


def slice_options(
    options: GenerationOptions,
    start: int,
    stop: int,
    batch_size: int,
) -> GenerationOptions:
    return {
        key: value[start:stop]
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size
        else value
        for key, value in options.items()
    }


def index_options(
    options: GenerationOptions,
    indices: list[int],
    batch_size: int,
) -> GenerationOptions:
    return {
        key: value[indices]
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size
        else value
        for key, value in options.items()
    }


def unfinished_indices(
    adapter: HFLM,
    prefix: torch.Tensor,
    original_context_length: int,
    stop: list[str],
) -> list[int]:
    return [
        row_index
        for row_index, row in enumerate(prefix)
        if not any(
            sequence
            in adapter.tok_decode(
                row[original_context_length:].tolist(),
                skip_special_tokens=False,
            )
            for sequence in stop
            if sequence
        )
    ]


def merge_active(
    adapter: HFLM,
    prefix: torch.Tensor,
    active: torch.Tensor,
    indices: list[int],
) -> torch.Tensor:
    width = max(prefix.shape[1], active.shape[1])
    merged = _padded(adapter, prefix, width)
    merged[indices] = _padded(adapter, active, width)
    return merged


def pad_and_concat(adapter: HFLM, tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    width = max(tensor.shape[1] for tensor in tensors)
    return torch.cat(tuple(_padded(adapter, tensor, width) for tensor in tensors), dim=0)


def _padded(adapter: HFLM, tensor: torch.Tensor, width: int) -> torch.Tensor:
    result = torch.full(
        (tensor.shape[0], width),
        adapter.tokenizer.pad_token_id,
        dtype=tensor.dtype,
        device="cpu",
    )
    result[:, : tensor.shape[1]] = tensor.to(device="cpu")
    return result
