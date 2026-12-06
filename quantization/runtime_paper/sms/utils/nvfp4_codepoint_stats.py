"""Exact codepoint statistics for packed NVFP4 checkpoints."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Final

import torch
from safetensors import safe_open


CODEPOINT_MAGNITUDES: Final[tuple[float, ...]] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
)
TRANSFORMER_LAYER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\.)layers\.(\d+)(?:\.|$)"
)


@dataclass(frozen=True, slots=True)
class PackedTensor:
    key: str
    shard: Path
    elements: int


@dataclass(frozen=True, slots=True)
class CodepointDistribution:
    counts: tuple[int, ...]
    packed_tensor_count: int

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def percentages(self) -> tuple[float, ...]:
        return tuple(100.0 * count / self.total for count in self.counts)


@dataclass(frozen=True, slots=True)
class LayerCodepointDistribution:
    layer_index: int
    counts: tuple[int, ...]
    subgroup4_counts: tuple[int, ...] | None

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def percentages(self) -> tuple[float, ...]:
        return tuple(100.0 * count / self.total for count in self.counts)

    @property
    def shift_only_percentage(self) -> float:
        shift_only_indices = (0, 1, 2, 4, 6)
        return 100.0 * sum(self.counts[index] for index in shift_only_indices) / self.total


def byte_histogram_to_magnitude_counts(histogram: torch.Tensor) -> torch.Tensor:
    """Reduce a 256-bin packed-byte histogram to eight unsigned magnitudes."""
    if histogram.shape != (256,):
        raise ValueError(f"expected 256 bins, received {tuple(histogram.shape)}")
    byte_values = torch.arange(256, dtype=torch.int64, device=histogram.device)
    low_magnitudes = byte_values & 0x07
    high_magnitudes = (byte_values >> 4) & 0x07
    counts = torch.zeros(8, dtype=torch.int64, device=histogram.device)
    counts.scatter_add_(0, low_magnitudes, histogram)
    counts.scatter_add_(0, high_magnitudes, histogram)
    return counts


def transformer_layer_index(key: str) -> int:
    """Extract the transformer block index from a packed weight key."""
    match = TRANSFORMER_LAYER_PATTERN.search(key)
    if match is None:
        raise ValueError(f"weight key does not identify a transformer layer: {key}")
    return int(match.group(1))


def subgroup4_shift_only_histogram(packed: torch.Tensor) -> torch.Tensor:
    """Count 4-lane groups by the number of shift-only FP4 codepoints."""
    if packed.numel() % 2 != 0:
        raise ValueError("packed FP4 payload must contain an even number of bytes")
    byte_values = torch.arange(256, dtype=torch.int64, device=packed.device)
    low_magnitudes = byte_values & 0x07
    high_magnitudes = (byte_values >> 4) & 0x07
    shift_only_lookup = (
        _is_shift_only(low_magnitudes).to(torch.int64)
        + _is_shift_only(high_magnitudes).to(torch.int64)
    )
    byte_pairs = packed.reshape(-1, 2).to(torch.int64)
    shift_only_per_group = shift_only_lookup[byte_pairs].sum(dim=1)
    return torch.bincount(shift_only_per_group, minlength=5)


def _is_shift_only(magnitudes: torch.Tensor) -> torch.Tensor:
    return (
        (magnitudes == 0)
        | (magnitudes == 1)
        | (magnitudes == 2)
        | (magnitudes == 4)
        | (magnitudes == 6)
    )


def index_packed_weights(checkpoint_dir: Path) -> tuple[PackedTensor, ...]:
    """Index U8 weight tensors with a corresponding NVFP4 block scale."""
    tensor_metadata: dict[str, tuple[Path, str, tuple[int, ...]]] = {}
    for shard in sorted(checkpoint_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor_slice = handle.get_slice(key)
                tensor_metadata[key] = (
                    shard,
                    tensor_slice.get_dtype(),
                    tuple(tensor_slice.get_shape()),
                )

    packed: list[PackedTensor] = []
    for key, (shard, dtype, shape) in tensor_metadata.items():
        scale_key = f"{key[:-len('.weight')]}.weight_scale"
        if (
            key.endswith(".weight")
            and dtype == "U8"
            and scale_key in tensor_metadata
        ):
            packed.append(
                PackedTensor(
                    key=key,
                    shard=shard,
                    elements=int(torch.tensor(shape, dtype=torch.int64).prod().item()),
                )
            )
    return tuple(sorted(packed, key=lambda item: (item.shard.name, item.key)))


def collect_codepoint_distribution(
    checkpoint_dir: Path,
    device: torch.device,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> CodepointDistribution:
    """Count packed NVFP4 magnitudes while bounding host and device memory."""
    packed_tensors = index_packed_weights(checkpoint_dir)
    tensors_by_shard: dict[Path, list[PackedTensor]] = defaultdict(list)
    for tensor in packed_tensors:
        tensors_by_shard[tensor.shard].append(tensor)

    byte_histogram = torch.zeros(256, dtype=torch.int64)
    for shard, entries in sorted(tensors_by_shard.items()):
        pending: list[torch.Tensor] = []
        pending_bytes = 0
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for entry in entries:
                tensor = handle.get_tensor(entry.key).reshape(-1)
                pending.append(tensor)
                pending_bytes += tensor.numel()
                if pending_bytes >= chunk_bytes:
                    byte_histogram += _count_byte_chunk(pending, device)
                    pending.clear()
                    pending_bytes = 0
            if pending:
                byte_histogram += _count_byte_chunk(pending, device)

    magnitude_counts = byte_histogram_to_magnitude_counts(byte_histogram)
    return CodepointDistribution(
        counts=tuple(int(value) for value in magnitude_counts.tolist()),
        packed_tensor_count=len(packed_tensors),
    )


def collect_layer_distributions(
    checkpoint_dir: Path,
    device: torch.device,
    include_subgroup4: bool = False,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> tuple[LayerCodepointDistribution, ...]:
    """Count codepoints per transformer block in one checkpoint scan."""
    packed_tensors = index_packed_weights(checkpoint_dir)
    tensors_by_shard: dict[Path, list[PackedTensor]] = defaultdict(list)
    for tensor in packed_tensors:
        tensors_by_shard[tensor.shard].append(tensor)

    byte_histograms: dict[int, torch.Tensor] = defaultdict(
        lambda: torch.zeros(256, dtype=torch.int64)
    )
    subgroup_histograms: dict[int, torch.Tensor] = defaultdict(
        lambda: torch.zeros(5, dtype=torch.int64)
    )
    for shard, entries in sorted(tensors_by_shard.items()):
        pending: list[torch.Tensor] = []
        pending_bytes = 0
        pending_layer: int | None = None
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for entry in entries:
                layer_index = transformer_layer_index(entry.key)
                if pending and layer_index != pending_layer:
                    _flush_layer_chunk(
                        pending,
                        pending_layer,
                        device,
                        byte_histograms,
                        subgroup_histograms,
                        include_subgroup4,
                    )
                    pending.clear()
                    pending_bytes = 0
                pending_layer = layer_index
                tensor = handle.get_tensor(entry.key).reshape(-1)
                pending.append(tensor)
                pending_bytes += tensor.numel()
                if pending_bytes >= chunk_bytes:
                    _flush_layer_chunk(
                        pending,
                        pending_layer,
                        device,
                        byte_histograms,
                        subgroup_histograms,
                        include_subgroup4,
                    )
                    pending.clear()
                    pending_bytes = 0
            if pending:
                _flush_layer_chunk(
                    pending,
                    pending_layer,
                    device,
                    byte_histograms,
                    subgroup_histograms,
                    include_subgroup4,
                )

    results: list[LayerCodepointDistribution] = []
    for layer_index, byte_histogram in sorted(byte_histograms.items()):
        counts = byte_histogram_to_magnitude_counts(byte_histogram)
        subgroup_counts = (
            tuple(int(value) for value in subgroup_histograms[layer_index].tolist())
            if include_subgroup4
            else None
        )
        results.append(
            LayerCodepointDistribution(
                layer_index=layer_index,
                counts=tuple(int(value) for value in counts.tolist()),
                subgroup4_counts=subgroup_counts,
            )
        )
    return tuple(results)


def _flush_layer_chunk(
    tensors: list[torch.Tensor],
    layer_index: int | None,
    device: torch.device,
    byte_histograms: dict[int, torch.Tensor],
    subgroup_histograms: dict[int, torch.Tensor],
    include_subgroup4: bool,
) -> None:
    if layer_index is None:
        raise ValueError("cannot flush a layer chunk without a layer index")
    packed = torch.cat(tensors).to(device=device)
    byte_histograms[layer_index] += torch.bincount(
        packed.to(torch.int64),
        minlength=256,
    ).cpu()
    if include_subgroup4:
        subgroup_histograms[layer_index] += subgroup4_shift_only_histogram(
            packed
        ).cpu()


def _count_byte_chunk(
    tensors: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    packed = torch.cat(tensors).to(device=device)
    histogram = torch.bincount(packed.to(torch.int64), minlength=256)
    return histogram.cpu()
