"""Opt-in execution-only candidates. No recipe/production changes on import."""
from contextlib import contextmanager
import re
import time
import inspect


class _HessianPrefixComplete(Exception):
    pass


def install_nemo_hessian_replay(pruner, max_cached_chunks=8, family='nemo'):
    """Replay only unchanged Nemo prefixes during sequential Hessian refresh.

    No KV cache, dropout, calibration quantization, or fused initial expert
    collectors are allowed. Cache entries are invalidated at and after EVERY
    packed/dense writeback. Target blocks always execute and keep their hooks.
    CPU snapshots are keyed by exact token IDs, never just chunk positions.
    """
    import torch
    original_collect = pruner._collect_block_hessian
    original_set = pruner._layer_set_dense
    signature = inspect.signature(original_collect)
    cache = {}
    audit = {'calls': [], 'writes': 0, 'invalidations': 0, 'candidate_only': True}

    def writeback(model, name, *args, **kwargs):
        match = re.match(r'(.+?\.layers\.(\d+))(?:\.|$)', name)
        # Conservative invalidation for an unrecognized write.
        index = int(match.group(2)) if match else 0
        for entries in cache.values():
            for cached_index in list(entries):
                if cached_index >= index:
                    del entries[cached_index]
                    audit['invalidations'] += 1
        audit['writes'] += 1
        return original_set(model, name, *args, **kwargs)

    def collect(model, tok, layer_names, *args, **kwargs):
        bound = signature.bind(model, tok, layer_names, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        names = list(layer_names)
        matches = [re.match(r'(.+?\.layers\.(\d+))(?:\.|$)', name) for name in names]
        # Keep initial all-model collection exact and untouched; replay is a
        # refresh-only optimization. Cache stays small and pruning starts fresh.
        if (values.get('max_chunks', 64) > max_cached_chunks or not names or not all(matches)
                or values.get('hess_act_quant') is not None
                or values.get('routing_aware_fused_moe')):
            return original_collect(model, tok, layer_names, *args, **kwargs)
        assert not model.training
        if family == 'nemo':
            # HF local snapshots use a revision-based namespace. The caller
            # verifies pinned NVIDIA source bytes before this replay guard.
            assert type(model).__module__.startswith('transformers_modules.')
            assert type(model).__name__ == 'NemotronHForCausalLM'
            expected_block = 'NemotronHBlock'
        elif family == 'qwen35_moe':
            assert type(model).__name__.startswith('Qwen3_5Moe')
            expected_block = 'Qwen3_5MoeDecoderLayer'
        else:
            raise ValueError(family)
        indices = [int(m.group(2)) for m in matches]
        first, last = min(indices), max(indices)
        prefix = matches[0].group(1).rsplit('.', 1)[0]
        layers = model.get_submodule(prefix)
        assert all(type(layer).__name__ == expected_block for layer in layers)
        entry = {'first_target': first, 'last_target': last, 'replayed_boundaries': [],
                 'actual_block_calls': 0, 'stopped_forwards': 0}
        context = {}
        restores = []
        model_forward = model.forward
        had_instance_forward = 'forward' in model.__dict__

        def forward(input_ids, *forward_args, **forward_kwargs):
            assert not forward_args and not forward_kwargs.get('past_key_values')
            key = tuple(input_ids.detach().cpu().reshape(-1).tolist())
            entries = cache.setdefault(key, {})
            candidates = [i for i in entries if i < first]
            boundary = max(candidates, default=-1)
            context.update(entries=entries, boundary=boundary)
            entry['replayed_boundaries'].append(boundary)
            try:
                return model_forward(input_ids, **forward_kwargs)
            except _HessianPrefixComplete:
                return None

        for index, layer in enumerate(layers):
            original_forward = layer.forward
            had_forward = 'forward' in layer.__dict__
            restores.append((layer, original_forward, had_forward))

            def layer_forward(hidden_states, *layer_args, fn=original_forward, block=index, **layer_kwargs):
                assert not layer_args
                past = layer_kwargs.get('past_key_values')
                if family == 'nemo':
                    assert past is None
                elif past is not None:
                    # Qwen creates a fresh DynamicCache inside each call even
                    # when the caller supplies no past. Keep its native math,
                    # but reject reuse of ANY target layer's recurrent/KV state.
                    if model.config.layer_types[block] == 'linear_attention':
                        assert not past.has_previous_state(block)
                    else:
                        assert past.layers[block].get_seq_length() == 0
                boundary = context['boundary']
                if block < boundary:
                    return hidden_states
                if block == boundary:
                    saved = context['entries'][block]
                    assert saved.shape == hidden_states.shape and saved.dtype == hidden_states.dtype
                    return saved.to(device=hidden_states.device)
                result = fn(hidden_states, **layer_kwargs)
                assert torch.is_tensor(result), 'Unsupported block-output/cache layout.'
                entry['actual_block_calls'] += 1
                context['entries'][block] = result.detach().to('cpu', copy=True)
                if block == last:
                    entry['stopped_forwards'] += 1
                    raise _HessianPrefixComplete()
                return result

            layer.forward = layer_forward
        model.forward = forward
        started = time.monotonic()
        try:
            return original_collect(model, tok, layer_names, *args, **kwargs)
        finally:
            for layer, previous, had_forward in restores:
                if had_forward:
                    layer.forward = previous
                else:
                    del layer.forward
            if had_instance_forward:
                model.forward = model_forward
            else:
                del model.forward
            entry['seconds'] = time.monotonic() - started
            entry['cached_cpu_bytes'] = sum(t.numel() * t.element_size() for entries in cache.values() for t in entries.values())
            audit['calls'].append(entry)

    pruner._collect_block_hessian = collect
    pruner._layer_set_dense = writeback
    return audit


class CalibrationTokenizerCache:
    """Exact memoization of repeated calibration encodings, not sample caching."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.cache = {}
        self.audit = {'hits': 0, 'misses': 0, 'encoding_seconds': 0.}

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, text, *args, **kwargs):
        import copy
        import hashlib
        import json
        if not isinstance(text, str) or args:
            return self.tokenizer(text, *args, **kwargs)
        try:
            options = json.dumps(kwargs, sort_keys=True)
        except TypeError:
            return self.tokenizer(text, *args, **kwargs)
        key = (hashlib.sha256(text.encode()).digest(), options)
        if key not in self.cache:
            started = time.monotonic()
            self.cache[key] = self.tokenizer(text, **kwargs)
            self.audit['encoding_seconds'] += time.monotonic() - started
            self.audit['misses'] += 1
        else:
            self.audit['hits'] += 1
        return copy.deepcopy(self.cache[key])


def install_hessian_prefix_stop(pruner):
    """Skip suffix blocks only after the last requested block has completed.

    Collectors observe the unchanged prefix; no target pre-hook or block is
    skipped. Scope is a single synchronous collector call on an eval model.
    Initial fused-MoE collection keeps all blocks. Cleanup always restores the
    original forward and removes our hook, including on unrelated exceptions.
    """
    original = pruner._collect_block_hessian
    audit = {'calls': [], 'candidate_only': True}

    def collect(model, tok, layer_names, *args, **kwargs):
        if model.training:
            raise RuntimeError('Prefix stop requires eval mode; dropout RNG must not change.')
        names = list(layer_names)
        matches = [re.match(r'(.+?\.layers\.(\d+))(?:\.|$)', name) for name in names]
        if not names or not all(matches) or kwargs.get('routing_aware_fused_moe'):
            return original(model, tok, names, *args, **kwargs)
        latest = max(matches, key=lambda m: int(m.group(2)))
        block_name = latest.group(1)
        block = model.get_submodule(block_name)
        model_forward = model.forward
        had_instance_forward = 'forward' in model.__dict__
        entry = {'last_block': block_name, 'target_layers': names, 'stopped_forwards': 0}

        def stop(module, inputs, output):
            entry['stopped_forwards'] += 1
            raise _HessianPrefixComplete()

        def forward(*forward_args, **forward_kwargs):
            try:
                return model_forward(*forward_args, **forward_kwargs)
            except _HessianPrefixComplete:
                return None  # Collector never consumes the model's logits.

        handle = block.register_forward_hook(stop)
        model.forward = forward
        started = time.monotonic()
        try:
            return original(model, tok, names, *args, **kwargs)
        finally:
            if had_instance_forward:
                model.forward = model_forward
            else:
                del model.forward
            handle.remove()
            entry['seconds'] = time.monotonic() - started
            audit['calls'].append(entry)

    pruner._collect_block_hessian = collect
    return audit


@contextmanager
def fp4_triton_candidate():
    """Activate already-present nearest-code kernel, without changing globals permanently."""
    import os
    before = {key: os.environ.get(key) for key in ['SMS_FP4_BUCKETIZE', 'SMS_FP4_TRITON']}
    os.environ['SMS_FP4_BUCKETIZE'] = '0'
    os.environ['SMS_FP4_TRITON'] = '1'
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
