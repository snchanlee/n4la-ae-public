from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from inspect import signature
from itertools import chain
from types import MethodType
from typing import Protocol

import torch
import torch.nn as nn


class _SequenceCache(Protocol):
    def get_seq_length(self) -> int: ...


def _repair_legacy_cache(cache: _SequenceCache, config) -> None:
    if not hasattr(cache, "conv_kernel_size"):
        cache.conv_kernel_size = config.conv_kernel
    if not hasattr(cache, "ssm_state_size"):
        cache.ssm_state_size = config.ssm_state_size

    conv_states = getattr(cache, "conv_states", None)
    ssm_states = getattr(cache, "ssm_states", None)
    if not isinstance(conv_states, list) or not isinstance(ssm_states, list):
        return

    key_cache = getattr(cache, "key_cache", None)
    if isinstance(key_cache, list):
        def get_seq_length(self, _layer_idx: int = 0) -> int:
            return max(
                (state.shape[-2] for state in self.key_cache if state.ndim >= 3),
                default=0,
            )

        cache.get_seq_length = MethodType(get_seq_length, cache)

    intermediate_size = config.mamba_num_heads * config.mamba_head_dim
    conv_width = intermediate_size + 2 * config.n_groups * config.ssm_state_size
    for layer_idx, layer_type in enumerate(config.hybrid_override_pattern):
        if layer_type != "M":
            continue
        conv_state = conv_states[layer_idx]
        expected_conv_shape = (
            conv_state.shape[0],
            conv_width,
            config.conv_kernel,
        )
        if conv_state.shape != expected_conv_shape:
            conv_states[layer_idx] = conv_state.new_zeros(expected_conv_shape)

        ssm_state = ssm_states[layer_idx]
        expected_ssm_shape = (
            ssm_state.shape[0],
            config.mamba_num_heads,
            config.mamba_head_dim,
            config.ssm_state_size,
        )
        if ssm_state.shape != expected_ssm_shape:
            ssm_states[layer_idx] = ssm_state.new_zeros(expected_ssm_shape)

    def update_conv_state(
        self,
        layer_idx: int,
        new_conv_state: torch.Tensor,
        cache_init: bool = False,
    ) -> torch.Tensor:
        target = self.conv_states[layer_idx]
        if cache_init:
            updated = new_conv_state.to(target.device)
        else:
            updated = target.roll(shifts=-1, dims=-1)
            updated[:, :, -1] = new_conv_state[:, 0, :].to(target.device)
        self.conv_states[layer_idx] = updated
        return updated

    def update_ssm_state(
        self,
        layer_idx: int,
        new_ssm_state: torch.Tensor,
    ) -> torch.Tensor:
        target = self.ssm_states[layer_idx]
        updated = new_ssm_state.to(target.device)
        self.ssm_states[layer_idx] = updated
        return updated

    cache.update_conv_state = MethodType(update_conv_state, cache)
    cache.update_ssm_state = MethodType(update_ssm_state, cache)


def _module_device(module: nn.Module) -> torch.device | None:
    for value in chain(module.parameters(), module.buffers()):
        return value.device
    return None


def _place_cache_on_layer_devices(cache: _SequenceCache, model: nn.Module) -> None:
    decoder = getattr(model, "model", None)
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, (nn.ModuleList, list, tuple)):
        return

    for layer_idx, layer in enumerate(layers):
        device = _module_device(layer)
        if device is None:
            continue
        for state_name in ("conv_states", "ssm_states", "key_cache", "value_cache"):
            states = getattr(cache, state_name, None)
            if isinstance(states, dict) and layer_idx in states:
                if states[layer_idx].device != device:
                    states[layer_idx] = states[layer_idx].to(device)
            elif isinstance(states, list) and layer_idx < len(states):
                if states[layer_idx].device != device:
                    states[layer_idx] = states[layer_idx].to(device)


def _active_expert_moe(
    self,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    output = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    for expert_idx in torch.unique(topk_indices).tolist():
        token_indices, weight_indices = torch.where(topk_indices == expert_idx)
        expert_weights = topk_weights[token_indices, weight_indices]
        expert_output = self.experts[expert_idx](hidden_states[token_indices])
        output.index_add_(
            0,
            token_indices,
            expert_output * expert_weights.unsqueeze(-1),
        )
    return output.type(hidden_states.dtype)


def _pack_grouped_experts(module: nn.Module) -> bool:
    if hasattr(module, "_sms_packed_up_weight"):
        return True
    experts = getattr(module, "experts", None)
    if not isinstance(experts, nn.ModuleList) or not experts:
        return False
    if not all(hasattr(expert, "up_proj") and hasattr(expert, "down_proj") for expert in experts):
        return False
    up_weights = [expert.up_proj.weight for expert in experts]
    down_weights = [expert.down_proj.weight for expert in experts]
    if any(weight.dtype != torch.bfloat16 or not weight.is_cuda for weight in up_weights + down_weights):
        return False
    if any(expert.up_proj.bias is not None or expert.down_proj.bias is not None for expert in experts):
        return False

    required_bytes = sum(
        weight.numel() * weight.element_size()
        for weight in (*up_weights, *down_weights)
    )
    device = up_weights[0].device
    free_bytes, _ = torch.cuda.mem_get_info(device)
    reusable_bytes = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if required_bytes + (1 << 30) > free_bytes + reusable_bytes:
        return False

    packed_up = torch.stack(up_weights)
    packed_down = torch.stack(down_weights)
    module.register_buffer("_sms_packed_up_weight", packed_up, persistent=False)
    module.register_buffer("_sms_packed_down_weight", packed_down, persistent=False)
    for expert_idx, expert in enumerate(experts):
        expert.up_proj.weight = nn.Parameter(packed_up[expert_idx], requires_grad=False)
        expert.down_proj.weight = nn.Parameter(packed_down[expert_idx], requires_grad=False)
    return True


def _apply_linear_pre_hooks(module: nn.Module, values: torch.Tensor) -> torch.Tensor:
    inputs = (values,)
    for hook_id, hook in module._forward_pre_hooks.items():
        if hook_id in module._forward_pre_hooks_with_kwargs:
            raise RuntimeError("Nemotron grouped MoE does not support with_kwargs pre-hooks")
        updated = hook(module, inputs)
        if updated is not None:
            inputs = updated if isinstance(updated, tuple) else (updated,)
    return inputs[0]


def _apply_grouped_linear_pre_hooks(
    modules: Sequence[nn.Module],
    values: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    if not any(module._forward_pre_hooks for module in modules):
        return values
    hook_sets = [tuple(module._forward_pre_hooks.values()) for module in modules]
    if all(len(hooks) == 1 for hooks in hook_sets):
        grouped_key = getattr(hook_sets[0][0], "_sms_grouped_handler_key", None)
        if grouped_key is not None and all(
            getattr(hooks[0], "_sms_grouped_handler_key", None) == grouped_key
            for hooks in hook_sets[1:]
        ):
            return hook_sets[0][0]._sms_grouped_handler(list(modules), values, counts)
        shared_key = getattr(hook_sets[0][0], "_sms_grouped_key", None)
        if shared_key is not None and all(
            getattr(hooks[0], "_sms_grouped_key", None) == shared_key
            for hooks in hook_sets[1:]
        ):
            return _apply_linear_pre_hooks(modules[0], values)
    output = values.clone()
    start = 0
    for module, count in zip(modules, counts.tolist(), strict=True):
        end = start + count
        if count:
            output[start:end] = _apply_linear_pre_hooks(module, values[start:end])
        start = end
    return output


def _apply_grouped_module_activation(
    modules: Sequence[nn.Module],
    values: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    keys = [getattr(module, "_sms_grouped_activation_key", None) for module in modules]
    if keys[0] is not None and all(key == keys[0] for key in keys[1:]):
        return modules[0].quant_config.activation(values)
    if not any(hasattr(module, "quant_config") for module in modules):
        return values

    output = values.clone()
    start = 0
    for module, count in zip(modules, counts.tolist(), strict=True):
        end = start + count
        quant_config = getattr(module, "quant_config", None)
        if count and quant_config is not None:
            output[start:end] = quant_config.activation(values[start:end])
        start = end
    return output


def _grouped_expert_moe(
    self,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_experts = len(self.experts)
    top_k = topk_indices.shape[-1]
    flat_experts = topk_indices.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    token_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    token_indices = token_indices.repeat_interleave(top_k)[order]
    sorted_inputs = hidden_states[token_indices]
    counts = torch.bincount(flat_experts, minlength=num_experts)
    offsets = counts.cumsum(0).to(torch.int32)

    up_modules = [expert.up_proj for expert in self.experts]
    sorted_inputs = _apply_grouped_linear_pre_hooks(up_modules, sorted_inputs, counts)
    sorted_inputs = _apply_grouped_module_activation(up_modules, sorted_inputs, counts)
    intermediate = torch._grouped_mm(
        sorted_inputs,
        self._sms_packed_up_weight.transpose(1, 2),
        offsets,
    )
    intermediate = self.experts[0].act_fn(intermediate)

    down_modules = [expert.down_proj for expert in self.experts]
    intermediate = _apply_grouped_linear_pre_hooks(down_modules, intermediate, counts)
    intermediate = _apply_grouped_module_activation(down_modules, intermediate, counts)
    expert_output = torch._grouped_mm(
        intermediate,
        self._sms_packed_down_weight.transpose(1, 2),
        offsets,
    )
    sorted_weights = topk_weights.reshape(-1)[order]
    output = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    output.index_add_(0, token_indices, expert_output * sorted_weights.unsqueeze(-1))
    return output.type(hidden_states.dtype)


def _dynamic_grouped_expert_moe(
    self,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_experts = len(self.experts)
    top_k = topk_indices.shape[-1]
    flat_experts = topk_indices.reshape(-1)
    counts = torch.bincount(flat_experts, minlength=num_experts)
    active_indices = torch.nonzero(counts, as_tuple=False).flatten().tolist()
    active_experts = [self.experts[index] for index in active_indices]
    active_counts = counts[active_indices]

    up_bytes = sum(
        expert.up_proj.weight.numel() * expert.up_proj.weight.element_size()
        for expert in active_experts
    )
    down_bytes = sum(
        expert.down_proj.weight.numel() * expert.down_proj.weight.element_size()
        for expert in active_experts
    )
    free_bytes, _ = torch.cuda.mem_get_info(hidden_states.device)
    if max(up_bytes, down_bytes) + (1 << 30) > free_bytes:
        return _active_expert_moe(self, hidden_states, topk_indices, topk_weights)

    order = torch.argsort(flat_experts, stable=True)
    token_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    token_indices = token_indices.repeat_interleave(top_k)[order]
    sorted_inputs = hidden_states[token_indices]
    offsets = active_counts.cumsum(0).to(torch.int32)

    up_modules = [expert.up_proj for expert in active_experts]
    sorted_inputs = _apply_grouped_linear_pre_hooks(up_modules, sorted_inputs, active_counts)
    sorted_inputs = _apply_grouped_module_activation(up_modules, sorted_inputs, active_counts)
    up_weights = torch.stack([module.weight for module in up_modules])
    intermediate = torch._grouped_mm(sorted_inputs, up_weights.transpose(1, 2), offsets)
    del up_weights
    intermediate = active_experts[0].act_fn(intermediate)

    down_modules = [expert.down_proj for expert in active_experts]
    intermediate = _apply_grouped_linear_pre_hooks(down_modules, intermediate, active_counts)
    intermediate = _apply_grouped_module_activation(down_modules, intermediate, active_counts)
    down_weights = torch.stack([module.weight for module in down_modules])
    expert_output = torch._grouped_mm(intermediate, down_weights.transpose(1, 2), offsets)
    del down_weights

    sorted_weights = topk_weights.reshape(-1)[order]
    output = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    output.index_add_(0, token_indices, expert_output * sorted_weights.unsqueeze(-1))
    return output.type(hidden_states.dtype)


def _packed_active_expert_moe(
    self,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_experts = len(self.experts)
    top_k = topk_indices.shape[-1]
    flat_experts = topk_indices.reshape(-1)
    counts = torch.bincount(flat_experts, minlength=num_experts)
    active_indices = torch.nonzero(counts, as_tuple=False).flatten().tolist()
    active_counts = counts[active_indices]
    active_experts = [self.experts[index] for index in active_indices]

    order = torch.argsort(flat_experts, stable=True)
    token_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    token_indices = token_indices.repeat_interleave(top_k)[order]
    sorted_inputs = hidden_states[token_indices]
    up_modules = [expert.up_proj for expert in active_experts]
    sorted_inputs = _apply_grouped_linear_pre_hooks(up_modules, sorted_inputs, active_counts)
    sorted_inputs = _apply_grouped_module_activation(up_modules, sorted_inputs, active_counts)

    intermediate_size = self._sms_packed_up_weight.shape[1]
    intermediate = hidden_states.new_empty(sorted_inputs.shape[0], intermediate_size)
    start = 0
    for expert_idx, count in zip(active_indices, active_counts.tolist(), strict=True):
        end = start + count
        projected = torch.nn.functional.linear(
            sorted_inputs[start:end],
            self._sms_packed_up_weight[expert_idx],
        )
        intermediate[start:end] = self.experts[expert_idx].act_fn(projected)
        start = end

    down_modules = [expert.down_proj for expert in active_experts]
    intermediate = _apply_grouped_linear_pre_hooks(down_modules, intermediate, active_counts)
    intermediate = _apply_grouped_module_activation(down_modules, intermediate, active_counts)
    expert_output = torch.empty_like(sorted_inputs)
    start = 0
    for expert_idx, count in zip(active_indices, active_counts.tolist(), strict=True):
        end = start + count
        expert_output[start:end] = torch.nn.functional.linear(
            intermediate[start:end],
            self._sms_packed_down_weight[expert_idx],
        )
        start = end

    sorted_weights = topk_weights.reshape(-1)[order]
    output = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    output.index_add_(0, token_indices, expert_output * sorted_weights.unsqueeze(-1))
    return output.type(hidden_states.dtype)


def _supports_dynamic_grouped_experts(module: nn.Module) -> bool:
    experts = getattr(module, "experts", None)
    if not isinstance(experts, nn.ModuleList) or not experts:
        return False
    return all(
        hasattr(expert, "up_proj")
        and hasattr(expert, "down_proj")
        and expert.up_proj.weight.dtype == torch.bfloat16
        and expert.down_proj.weight.dtype == torch.bfloat16
        and expert.up_proj.weight.is_cuda
        and expert.down_proj.weight.is_cuda
        and expert.up_proj.bias is None
        and expert.down_proj.bias is None
        for expert in experts
    )


@contextmanager
def nemotron_generation_compat(model: torch.nn.Module) -> Iterator[None]:
    if "NemotronH" not in type(model).__name__:
        yield
        return
    if type(model).__module__.startswith("transformers.models.nemotron_h"):
        yield
        return

    original_prepare = model.prepare_inputs_for_generation
    original_cache_prepare = model._prepare_cache_for_generation
    had_instance_prepare = "prepare_inputs_for_generation" in vars(model)
    had_instance_cache_prepare = "_prepare_cache_for_generation" in vars(model)
    modern_cache_key = "past_key_values" in signature(model.forward).parameters
    patched_moe = []
    patched_masks = []
    for module in model.modules():
        update_mask = getattr(module, "_update_causal_mask", None)
        if type(module).__name__ == "NemotronHModel" and update_mask is not None:
            had_instance_mask = "_update_causal_mask" in vars(module)
            patched_masks.append((module, update_mask, had_instance_mask))

            def update_causal_mask(
                _self,
                attention_mask: torch.Tensor | None,
                input_tensor: torch.Tensor,
                cache_position: torch.Tensor | None,
                _original=update_mask,
            ):
                device = input_tensor.device
                local_attention_mask = (
                    attention_mask.to(device)
                    if attention_mask is not None and attention_mask.device != device
                    else attention_mask
                )
                local_cache_position = (
                    cache_position.to(device)
                    if cache_position is not None and cache_position.device != device
                    else cache_position
                )
                return _original(local_attention_mask, input_tensor, local_cache_position)

            module._update_causal_mask = MethodType(update_causal_mask, module)

        experts = getattr(module, "experts", None)
        if (
            type(module).__name__.lower() != "nemotronhmoe"
            or not hasattr(module, "moe")
            or not isinstance(experts, nn.ModuleList)
        ):
            continue
        patched_moe.append((module, module.moe, "moe" in vars(module)))
        if _supports_dynamic_grouped_experts(module):
            replacement = (
                _packed_active_expert_moe
                if _pack_grouped_experts(module)
                else _dynamic_grouped_expert_moe
            )
        else:
            replacement = _active_expert_moe
        module.moe = MethodType(replacement, module)

    def prepare_inputs(
        _self,
        input_ids: torch.Tensor,
        past_key_values: _SequenceCache | None = None,
        cache_params: _SequenceCache | None = None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ):
        cache = cache_params if cache_params is not None else past_key_values
        if cache_position is None:
            past_length = cache.get_seq_length() if cache is not None else 0
            sequence_length = max(input_ids.shape[1] - past_length, 1)
            cache_position = torch.arange(
                past_length,
                past_length + sequence_length,
                device=input_ids.device,
            )

        prepared = original_prepare(
            input_ids,
            past_key_values=cache,
            cache_position=cache_position,
            **kwargs,
        )
        cache = prepared.get("past_key_values")
        _repair_legacy_cache(cache, model.config)
        _place_cache_on_layer_devices(cache, model)
        if not modern_cache_key:
            prepared.pop("past_key_values")
            prepared["cache_params"] = cache
        return prepared

    def preserve_model_cache(_self, *_args, **_kwargs) -> None:
        return None

    model.prepare_inputs_for_generation = MethodType(prepare_inputs, model)
    model._prepare_cache_for_generation = MethodType(preserve_model_cache, model)
    try:
        yield
    finally:
        for module, original_mask, had_instance_mask in patched_masks:
            if had_instance_mask:
                module._update_causal_mask = original_mask
            else:
                delattr(module, "_update_causal_mask")
        for module, original_moe, had_instance_moe in patched_moe:
            if had_instance_moe:
                module.moe = original_moe
            else:
                delattr(module, "moe")
        if had_instance_prepare:
            model.prepare_inputs_for_generation = original_prepare
        else:
            delattr(model, "prepare_inputs_for_generation")
        if had_instance_cache_prepare:
            model._prepare_cache_for_generation = original_cache_prepare
        else:
            delattr(model, "_prepare_cache_for_generation")
