from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from sms.rounding import (
    RTLFullSimConfig,
    RTL_POSTSCALE_SCALE_MODES,
    quantize_postscale_output,
)

_MX_BLOCK_FUNCS = None


@dataclass
class MicroPartialAlignConfig:
    enabled: bool = False
    partial_bits: int = 16
    partial_block_size: int = 16
    partial_scale: str = "e8m0"
    input_chunk_size: int = 0
    split_outlier: bool = True
    recon_switch_proxy: bool = False
    recon_switch_levels: int = 1
    obuf_proxy: bool = False
    accum_reround_proxy: bool = False
    pe_accum_proxy: bool = False
    pe_accum_group_size: int = 8

    def as_dict(self) -> dict:
        data = asdict(self)
        data["mode"] = "microscopiq_partial_align_proxy"
        data["note"] = (
            "Eval-time proxy for MicroScopiQ: split each quantized fake-dequant "
            "weight chunk into inlier/outlier domains, align/round each partial "
            "before accumulation, then optionally let --rtl_full_sim quantize "
            "the final Linear output. This follows the hardware-facing "
            "partial-alignment path more closely than output-only postscale "
            "simulation, but it is not bit-exact RTL because the "
            "original MicroScopiQ run stores fake-dequant weights rather than "
            "packed integer codes and scale metadata. Experimental ReCoN "
            "switch and OBUF re-rounding flags are not part of the main "
            "RTL/paper-aligned comparison unless explicitly requested. "
            "When pe_accum_proxy is enabled, matmul partials are accumulated "
            "in K-axis PE groups and each group update is re-aligned to model "
            "the fixed-width PE-to-PE accumulation path."
        )
        return data


def _micro_cfg_value(config: Any, key: str, default):
    return getattr(config, key, default)


def _mx_outlier_funcs():
    global _MX_BLOCK_FUNCS
    if _MX_BLOCK_FUNCS is not None:
        return _MX_BLOCK_FUNCS
    try:
        from mx.mx_ops import _reshape_to_blocks
    except ModuleNotFoundError:
        from .methods.microscopiq import _install_paths

        _install_paths()
        from mx.mx_ops import _reshape_to_blocks

    _MX_BLOCK_FUNCS = (_reshape_to_blocks,)
    return _MX_BLOCK_FUNCS


def _stddev_outlier_mask(x: torch.Tensor, std_dev: float, axes: list[int]) -> torch.Tensor:
    mean = torch.mean(x, dim=axes, keepdim=True)
    std = torch.std(x, dim=axes, keepdim=True, unbiased=False)
    lower = mean - std_dev * std
    upper = mean + std_dev * std
    return (x < lower) | (x > upper)


def _undo_blocks_no_warning(
    x: torch.Tensor,
    padded_shape,
    orig_shape,
    axes: list[int],
) -> torch.Tensor:
    x = x.view(padded_shape)
    if list(padded_shape) != list(orig_shape):
        slices = tuple(slice(0, int(dim)) for dim in orig_shape)
        x = x[slices]
    for axis in reversed(axes):
        x = torch.squeeze(x, dim=axis + 1)
    return x


def _outlier_mask(weight: torch.Tensor, micro_config: Any) -> torch.Tensor:
    """Recompute MicroScopiQ's outlier split on the current fake-dequant chunk."""
    if weight.numel() == 0:
        return torch.zeros_like(weight, dtype=torch.bool)

    (_reshape_to_blocks,) = _mx_outlier_funcs()

    axes = tuple(int(x) for x in _micro_cfg_value(micro_config, "axes", (0,)))
    block_size = int(_micro_cfg_value(micro_config, "block_size", 16))
    std_dev = float(_micro_cfg_value(micro_config, "std_dev", 2.0))

    work = weight.float()
    axes_list = [x + work.ndim if x < 0 else x for x in axes]
    if block_size > 0:
        blocked, used_axes, orig_shape, padded_shape = _reshape_to_blocks(
            work,
            axes_list,
            block_size,
        )
        mask = _stddev_outlier_mask(blocked, std_dev, used_axes)
        mask = _undo_blocks_no_warning(mask, padded_shape, orig_shape, used_axes)
    else:
        mask = _stddev_outlier_mask(work, std_dev, axes_list)
    return mask.to(dtype=torch.bool, device=weight.device)


def _partial_align(partial: torch.Tensor, cfg: MicroPartialAlignConfig) -> torch.Tensor:
    rtl_cfg = RTLFullSimConfig(
        enabled=True,
        postscale_quant="bfp",
        postscale_bits=cfg.partial_bits,
        postscale_block_size=cfg.partial_block_size,
        postscale_scale=cfg.partial_scale,
    )
    return quantize_postscale_output(partial, rtl_cfg)


def _reround_stages(
    partial: torch.Tensor,
    cfg: MicroPartialAlignConfig,
    stages: int,
) -> torch.Tensor:
    out = partial
    for _ in range(max(0, int(stages))):
        out = _partial_align(out, cfg)
    return out


def _merge_recon_partials(
    base: torch.Tensor,
    correction: torch.Tensor,
    cfg: MicroPartialAlignConfig,
) -> torch.Tensor:
    merged = base + correction
    if cfg.recon_switch_proxy:
        merged = _reround_stages(merged, cfg, cfg.recon_switch_levels)
    return merged


def _matmul_partial(
    x_chunk: torch.Tensor,
    w_chunk: torch.Tensor,
    cfg: MicroPartialAlignConfig,
) -> torch.Tensor:
    if not cfg.pe_accum_proxy:
        return _partial_align(x_chunk @ w_chunk.T, cfg).float()

    group = max(1, int(cfg.pe_accum_group_size))
    partial = None
    for start in range(0, x_chunk.shape[1], group):
        end = min(start + group, x_chunk.shape[1])
        step = x_chunk[:, start:end] @ w_chunk[:, start:end].T
        if partial is None:
            partial = step
        else:
            partial = partial + step
        partial = _partial_align(partial, cfg).float()
    if partial is None:
        partial = torch.zeros(
            (x_chunk.shape[0], w_chunk.shape[0]),
            device=x_chunk.device,
            dtype=torch.float32,
        )
    return partial.float()


@torch.no_grad()
def partial_align_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: MicroPartialAlignConfig,
    micro_config: Any,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not cfg.enabled or x.shape[-1] != weight.shape[1] or weight.ndim != 2:
        out = torch.nn.functional.linear(x, weight, bias)
        return out if output_dtype is None else out.to(output_dtype)

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).float()
    w = weight.detach().float()
    chunk_size = int(cfg.input_chunk_size) if cfg.input_chunk_size else int(
        _micro_cfg_value(micro_config, "activation_block_size", 128)
    )
    chunk_size = max(1, chunk_size)

    acc = torch.zeros(
        (x_2d.shape[0], w.shape[0]),
        device=x_2d.device,
        dtype=torch.float32,
    )
    for start in range(0, w.shape[1], chunk_size):
        end = min(start + chunk_size, w.shape[1])
        x_chunk = x_2d[:, start:end]
        w_chunk = w[:, start:end].to(device=x_chunk.device)
        chunk_partial = None
        if cfg.split_outlier:
            mask = _outlier_mask(w_chunk, micro_config)
            if mask.logical_not().any():
                inlier = w_chunk.masked_fill(mask, 0.0)
                chunk_partial = _matmul_partial(x_chunk, inlier, cfg)
            if mask.any():
                outlier = w_chunk.masked_fill(~mask, 0.0)
                outlier_partial = _matmul_partial(x_chunk, outlier, cfg)
                if chunk_partial is None:
                    chunk_partial = outlier_partial
                else:
                    chunk_partial = _merge_recon_partials(
                        chunk_partial,
                        outlier_partial,
                        cfg,
                    ).float()
        else:
            chunk_partial = _matmul_partial(x_chunk, w_chunk, cfg)

        if chunk_partial is None:
            continue
        if cfg.obuf_proxy:
            chunk_partial = _partial_align(chunk_partial, cfg).float()
        acc.add_(chunk_partial)
        if cfg.accum_reround_proxy:
            acc = _partial_align(acc, cfg).float()

    if bias is not None:
        acc.add_(bias.detach().to(device=acc.device, dtype=acc.dtype))

    out = acc.reshape(*orig_shape[:-1], w.shape[0])
    if output_dtype is None:
        output_dtype = x.dtype
    return out.to(output_dtype)


class MicroPartialAlignHooks:
    def __init__(self, model: nn.Module, cfg: MicroPartialAlignConfig, micro_config: Any):
        self.model = model
        self.cfg = cfg
        self.micro_config = micro_config
        self._hooks = []
        self._packed_modules: list[tuple[nn.Module, Any, Any]] = []
        self.num_hooks = 0
        self.num_packed_expert_modules = 0

    def install(self) -> "MicroPartialAlignHooks":
        if not self.cfg.enabled:
            return self

        for name, module in self.model.named_modules():
            if self._is_standard_micro_linear(name, module):
                self._hooks.append(module.register_forward_hook(self._make_hook()))
            if self._is_packed_expert_module(module):
                prev_cfg = getattr(module, "_micro_partial_align_config", None)
                prev_micro = getattr(module, "_micro_partial_align_micro_config", None)
                self._packed_modules.append((module, prev_cfg, prev_micro))
                module._micro_partial_align_config = self.cfg
                module._micro_partial_align_micro_config = self.micro_config
        self.num_hooks = len(self._hooks)
        self.num_packed_expert_modules = len(self._packed_modules)
        return self

    def _is_standard_micro_linear(self, name: str, module: nn.Module) -> bool:
        if name == "lm_head" or name.endswith(".lm_head"):
            return False
        return (
            isinstance(module, nn.Linear)
            and torch.is_tensor(getattr(module, "weight", None))
            and getattr(module, "_micro_activation_pre_hooked", False)
        )

    @staticmethod
    def _is_packed_expert_module(module: nn.Module) -> bool:
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        return (
            torch.is_tensor(gate_up)
            and torch.is_tensor(down)
            and gate_up.ndim == 3
            and down.ndim == 3
            and getattr(module, "_micro_packed_forward_hooked", False)
        )

    def _make_hook(self):
        cfg = self.cfg
        micro_config = self.micro_config

        def hook(module: nn.Module, inputs, output):
            if not inputs or not torch.is_tensor(inputs[0]):
                return output
            x = inputs[0]
            weight = getattr(module, "weight", None)
            if not torch.is_tensor(weight):
                return output
            bias = getattr(module, "bias", None)
            if not torch.is_tensor(bias):
                bias = None
            output_dtype = output.dtype if torch.is_tensor(output) else x.dtype
            return partial_align_linear(
                x,
                weight,
                bias,
                cfg,
                micro_config,
                output_dtype=output_dtype,
            )

        return hook

    def remove(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self.num_hooks = 0
        for module, prev_cfg, prev_micro in self._packed_modules:
            if prev_cfg is None and hasattr(module, "_micro_partial_align_config"):
                delattr(module, "_micro_partial_align_config")
            else:
                module._micro_partial_align_config = prev_cfg
            if prev_micro is None and hasattr(module, "_micro_partial_align_micro_config"):
                delattr(module, "_micro_partial_align_micro_config")
            else:
                module._micro_partial_align_micro_config = prev_micro
        self._packed_modules.clear()
        self.num_packed_expert_modules = 0

    def stats(self) -> dict:
        data = self.cfg.as_dict()
        data["num_standard_linear_hooks"] = int(self.num_hooks)
        data["num_packed_expert_modules"] = int(self.num_packed_expert_modules)
        return data


def install_microscopiq_partial_align(
    model: nn.Module,
    cfg: MicroPartialAlignConfig,
    micro_config: Any,
) -> MicroPartialAlignHooks | None:
    if not cfg.enabled:
        return None
    return MicroPartialAlignHooks(model, cfg, micro_config).install()


__all__ = [
    "MicroPartialAlignConfig",
    "RTL_POSTSCALE_SCALE_MODES",
    "install_microscopiq_partial_align",
    "partial_align_linear",
]
