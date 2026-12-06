from __future__ import annotations

from datasets import Dataset


def shard_0(dataset: Dataset) -> Dataset:
    return dataset.shard(num_shards=2, index=0, contiguous=True)


def shard_1(dataset: Dataset) -> Dataset:
    return dataset.shard(num_shards=2, index=1, contiguous=True)
