"""Shape/traffic contracts for the common tiled FP8 attention engine.

FP8 applies to Q/K/V; softmax statistics and partial outputs are FP32.
Scratch is borrowed from the common L2 during the sequential attention op.
"""


def prefill_read_tokens(length, query_tile=64):
    """K/V prefix loaded once per causal query block, including diagonal."""
    full, tail = divmod(length, query_tile)
    return query_tile * full * (full + 1) // 2 + (length if tail else 0)


def decode_pairs(context, steps):
    # New K/V from current QKV projection is used directly by attention,
    # then stored. It participates in compute but is not read back from HBM.
    old = context * steps + steps * (steps - 1) // 2
    return {
        "hbm_read_pairs": old,
        "compute_pairs": old + steps,
        "kv_write_tokens": steps,
    }


def scratch_bytes(head_dim, replicas=32, tile=64, slots=2, operand_bytes=2):
    q = tile * head_dim * operand_bytes
    kv = 2 * tile * head_dim * operand_bytes
    score = tile * tile * 4
    output = tile * head_dim * 4
    stats = tile * 2 * 4
    return replicas * (slots * (q + kv) + score + output + stats)
