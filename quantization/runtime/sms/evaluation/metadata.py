"""Checkpoint metadata query and inspection without model evaluation."""

from ..utils import (
    list_checkpoint_tensor_keys,
    list_checkpoint_weight_keys,
    read_checkpoint_metadata,
    resolve_checkpoint_dir,
)


def _metadata_lookup(meta, dotted_key):
    value = meta
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(dotted_key)
        value = value[part]
    return value


def query_checkpoint_metadata(checkpoint_path, query):
    """Query checkpoint metadata by key or key=value."""
    meta = read_checkpoint_metadata(checkpoint_path) or {}
    if "=" in query:
        key, expected = query.split("=", 1)
        actual = _metadata_lookup(meta, key)
        return {
            "query": query,
            "key": key,
            "expected": expected,
            "actual": actual,
            "match": str(actual) == expected,
        }
    key = query
    return {
        "query": query,
        "key": key,
        "value": _metadata_lookup(meta, key),
    }


def inspect_checkpoint(
    checkpoint_path,
    show_metadata=False,
    list_weights=False,
    list_tensors=False,
    queries=None,
):
    """Return inspection data for a saved checkpoint."""
    checkpoint_dir = resolve_checkpoint_dir(checkpoint_path)
    payload = {"checkpoint": checkpoint_dir}

    if show_metadata:
        payload["metadata"] = read_checkpoint_metadata(checkpoint_dir) or {}
    if list_weights:
        payload["weights"] = list_checkpoint_weight_keys(checkpoint_dir)
    if list_tensors:
        payload["tensors"] = list_checkpoint_tensor_keys(
            checkpoint_dir, include_auxiliary=True
        )
    if queries:
        payload["queries"] = [
            query_checkpoint_metadata(checkpoint_dir, query) for query in queries
        ]
    return payload
