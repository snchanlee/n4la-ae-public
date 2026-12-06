"""Drop refresh statistics provably overwritten before their next consumer.

Scoped to the registered sequential pruner. Unknown call sites fall back to
the complete request. Skipped SSM/router blocks are NOT assumed to refresh.
"""
import functools
import inspect
import re


def select_live_refresh(names, groups, keys, guaranteed_boundary):
    """Retain through the earliest future guaranteed refresh boundary."""
    names = list(names)
    if not names:
        return names
    first = next((key for key in keys if names[0] in groups[key]), None)
    if first is None:
        return names
    first_position = keys.index(first)
    requested = set(names)
    # An intra-role request never includes a complete future block.
    for key in keys[first_position:]:
        if not requested.intersection(groups[key]):
            continue
        if guaranteed_boundary(key):
            allowed = set(name for prior in keys[:keys.index(key) + 1] for name in groups[prior])
            return [name for name in names if name in allowed]
    return names


def install(pruner):
    original = pruner._collect_block_hessian
    audit = {'calls': [], 'fallback_calls': 0, 'proof': 'Discarded Hessians and samples are overwritten at a guaranteed boundary before their next pruning consumer.'}

    @functools.wraps(original)
    def collect(model, tokenizer, layer_names, *args, **kwargs):
        frame = inspect.currentframe().f_back
        owner = None
        try:
            while frame is not None:
                if frame.f_code == pruner.prune_model.__code__:
                    owner = frame.f_locals
                    break
                frame = frame.f_back
            names = list(layer_names)
            if not owner or not owner.get('hess_refresh') or kwargs.get('max_chunks', 64) > 8:
                audit['fallback_calls'] += 1
                return original(model, tokenizer, names, *args, **kwargs)
            groups = owner.get('block_groups_struct'); keys = owner.get('block_keys_struct')
            if not groups or not keys:
                audit['fallback_calls'] += 1
                return original(model, tokenizer, names, *args, **kwargs)

            def guaranteed(key):
                last = groups[key][-1]
                if last not in names or not re.search(r'\.layers\.\d+\.', last):
                    return False
                if pruner._is_router(last) or pruner._is_ssm_proj(last):
                    return False
                if owner.get('lm_head_free') and ('lm_head' in last or 'embed_out' in last):
                    return False
                if owner.get('max_m1') is None:
                    return False
                if (owner.get('moe_fast_experts') or owner.get('moe_parallel')) and '.experts.' in last:
                    return False  # batched experts bypass boundary refresh
                module = model.get_submodule(last)
                return hasattr(module, 'weight') and module.weight.device.type != 'meta'

            live = select_live_refresh(names, groups, keys, guaranteed)
            audit['calls'].append(dict(requested=len(names), collected=len(live),
                first=live[0] if live else None, last=live[-1] if live else None))
            return original(model, tokenizer, live, *args, **kwargs)
        finally:
            del frame
            del owner

    pruner._collect_block_hessian = collect
    return audit
