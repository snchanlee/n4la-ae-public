from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle


ExpertRole = Literal["consumer", "producer"]


@dataclass(slots=True)
class _ExpertStats:
    gate_up_sum: torch.Tensor
    down_sum: torch.Tensor
    route_weight_sum: torch.Tensor


def _is_qwen_fused_experts(module: nn.Module) -> bool:
    name = type(module).__name__
    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    return (
        name.startswith("Qwen")
        and name.endswith("Experts")
        and isinstance(gate_up, nn.Parameter)
        and isinstance(down, nn.Parameter)
        and gate_up.ndim == 3
        and down.ndim == 3
    )


class QwenFusedExpertDiagonalCollector:
    def __init__(self, model: nn.Module, block_size: int = 16) -> None:
        self.block_size = block_size
        self._stats: dict[str, _ExpertStats] = {}
        self._hooks: list[RemovableHandle] = []
        for name, module in model.named_modules():
            if _is_qwen_fused_experts(module):
                self._hooks.append(
                    module.register_forward_pre_hook(self._make_hook(name))
                )

    @property
    def module_count(self) -> int:
        return max(len(self._hooks), len(self._stats))

    def _make_hook(
        self, name: str
    ) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], None]:
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            hidden_states, top_k_index, top_k_weights = inputs
            gate_up = module.gate_up_proj
            down = module.down_proj
            num_experts = int(gate_up.shape[0])
            stats = self._stats.get(name)
            if stats is None:
                stats = _ExpertStats(
                    gate_up_sum=torch.zeros(
                        num_experts,
                        gate_up.shape[-1],
                        device=gate_up.device,
                        dtype=torch.float32,
                    ),
                    down_sum=torch.zeros(
                        num_experts,
                        down.shape[-1],
                        device=down.device,
                        dtype=torch.float32,
                    ),
                    route_weight_sum=torch.zeros(
                        num_experts,
                        device=gate_up.device,
                        dtype=torch.float32,
                    ),
                )
                self._stats[name] = stats

            token_count, top_k = top_k_index.shape
            token_index = torch.arange(
                token_count, device=top_k_index.device
            ).repeat_interleave(top_k)
            expert_index = top_k_index.reshape(-1).long()
            route_weight = top_k_weights.reshape(-1).float()
            for selected_expert in torch.unique(expert_index).tolist():
                route_mask = expert_index == selected_expert
                routed = hidden_states[token_index[route_mask]]
                weight_sq = route_weight[route_mask].square()
                stats.gate_up_sum[selected_expert].add_(
                    (routed.float().square() * weight_sq[:, None]).sum(0)
                )
                gate, up = nn.functional.linear(
                    routed, gate_up[selected_expert]
                ).chunk(2, dim=-1)
                intermediate = module.act_fn(gate) * up
                stats.down_sum[selected_expert].add_(
                    (intermediate.float().square() * weight_sq[:, None]).sum(0)
                )
                stats.route_weight_sum[selected_expert].add_(weight_sq.sum())

        return hook

    def remove(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def has(self, name: str, expert_index: int) -> bool:
        stats = self._stats.get(name)
        return (
            stats is not None
            and 0 <= expert_index < stats.route_weight_sum.numel()
            and bool(stats.route_weight_sum[expert_index] > 0)
        )

    def has_module(self, name: str) -> bool:
        return name in self._stats

    def observed_expert_count(self) -> int:
        return sum(
            int((stats.route_weight_sum > 0).sum().item())
            for stats in self._stats.values()
        )

    def get_diagonal(
        self, name: str, expert_index: int, role: ExpertRole
    ) -> torch.Tensor:
        stats = self._stats[name]
        source = stats.gate_up_sum if role == "consumer" else stats.down_sum
        count = stats.route_weight_sum[expert_index]
        if count > 0:
            return source[expert_index].float() / count

        observed = stats.route_weight_sum > 0
        normalized = source[observed].float() / stats.route_weight_sum[observed, None]
        return normalized.mean(0)

    def get_blocks(
        self, name: str, expert_index: int, role: ExpertRole
    ) -> torch.Tensor:
        diagonal = self.get_diagonal(name, expert_index, role)
        groups = diagonal.numel() // self.block_size
        blocked = diagonal[: groups * self.block_size].reshape(
            groups, self.block_size
        )
        damped = blocked + 0.01 * blocked.mean(1, keepdim=True).clamp(min=1e-8)
        return torch.diag_embed(damped)
