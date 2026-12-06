"""Isolated NVIDIA model loader candidate, not enabled in primary evaluation."""
from contextlib import contextmanager
import copy
import types


def fused_moe(self, hidden_states, topk_indices, topk_weights):
    return self.experts(hidden_states, topk_indices, topk_weights)


def source_ordered_grouped(self, hidden_states, topk_index, topk_weights):
    """Grouped projections, original NVIDIA float32 expert-order reduction."""
    import torch
    from transformers.integrations.moe import _grouped_linear
    assert not self.has_gate and not self.has_bias
    tokens, width = hidden_states.shape
    top_k = topk_index.shape[-1]
    ids = topk_index.reshape(-1)
    sorted_ids, permutation = torch.sort(ids, stable=True)
    selected = hidden_states[permutation // top_k]
    counts = torch.histc(sorted_ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    projected = _grouped_linear(selected, self.up_proj, offsets, is_transposed=False)
    projected = self.act_fn(projected)
    projected = _grouped_linear(projected, self.down_proj, offsets, is_transposed=False)
    weighted = projected * topk_weights.reshape(-1)[permutation, None]
    unsorted = torch.empty_like(weighted)
    unsorted[permutation] = weighted
    routed = unsorted.view(tokens, top_k, width)
    # Stock NVIDIA loops expert IDs in ascending order, accumulating FP32.
    # The generic grouped backend instead sums in routing-slot order.
    expert_order = torch.argsort(topk_index, dim=-1)
    token_index = torch.arange(tokens, device=hidden_states.device)
    result = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    for rank in range(top_k):
        result.add_(routed[token_index, expert_order[:, rank]])
    return result.to(hidden_states.dtype)


def install_meta_experts(model, dtype, expert_backend='eager'):
    import torch
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHExperts
    assert expert_backend in ('eager', 'grouped_mm', 'source_ordered_grouped')
    records = []
    for name, module in list(model.named_modules()):
        if type(module).__name__ != 'NemotronHMoE':
            continue
        assert isinstance(module.experts, torch.nn.ModuleList)
        assert not module.config.mlp_bias, 'Bias-bearing experts need a different bridge'
        assert all(p.is_meta for p in module.experts.parameters()), 'Never discard loaded weights'
        old_parameters = sum(p.numel() for p in module.experts.parameters())
        expert_count = len(module.experts)
        expert_config = copy.copy(module.config)
        expert_config._experts_implementation = 'eager' if expert_backend == 'source_ordered_grouped' else expert_backend
        fused = NemotronHExperts(expert_config).to(dtype=dtype)
        assert all(p.is_meta for p in fused.parameters())
        assert sum(p.numel() for p in fused.parameters()) == old_parameters
        assert fused.num_experts == expert_count
        if expert_backend == 'source_ordered_grouped':
            fused.forward = types.MethodType(source_ordered_grouped, fused)
        module.experts = fused
        module.moe = types.MethodType(fused_moe, module)
        records.append(dict(module=name, experts=expert_count, parameters=old_parameters,
                            storage_dtype=str(dtype), expert_backend=expert_backend,
                            replacement_stage='meta_before_checkpoint_load'))
    assert records
    return records


@contextmanager
def nvidia_remote_dense_loader(model_name, *, fuse_experts=False, expert_backend='eager'):
    from sms.utils import nvfp4_fast_load as loader
    original_config, original_model = loader.AutoConfig, loader.AutoModelForCausalLM
    audit = dict(model_name=model_name, nvidia_remote_model=True, fused_experts=[])

    class ConfigProxy:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            assert name == model_name
            return original_config.from_pretrained(name, *args, **{**kwargs, 'trust_remote_code': True})

    class ModelProxy:
        @staticmethod
        def from_config(config, *args, **kwargs):
            assert type(config).__name__ == 'NemotronHConfig' and type(config).__module__.startswith('transformers_modules.')
            model = original_model.from_config(config, *args, **kwargs)
            assert type(model).__name__ == 'NemotronHForCausalLM' and type(model).__module__.startswith('transformers_modules.')
            audit['model_class'] = type(model).__module__ + '.' + type(model).__name__
            if fuse_experts:
                dtype = kwargs.get('torch_dtype', kwargs.get('dtype'))
                assert dtype is not None
                audit['fused_experts'] = install_meta_experts(model, dtype, expert_backend)
                assert len(audit['fused_experts']) == 40
            return model

    loader.AutoConfig, loader.AutoModelForCausalLM = ConfigProxy, ModelProxy
    try:
        yield audit
    finally:
        loader.AutoConfig, loader.AutoModelForCausalLM = original_config, original_model
