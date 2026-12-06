from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import sys
import time
from types import MethodType

import torch
import torch.nn as nn

from ..modeling import linear_scope_summary, transformer_plan
from ..paths import M2XFP_ROOT, require_external_source


@dataclass
class M2XFPConfig:
    w_bit: int = 4
    w_mode: str = "mxes"
    a_bit: int = 4
    a_mode: str = "mxem"
    group_size: int = 32
    activation_backend: str = "torch"


@dataclass
class NVM2XFPConfig:
    w_bit: int = 4
    w_mode: str = "mxes"
    a_bit: int = 4
    a_mode: str = "mxem"
    group_size: int = 16
    scale_format: str = "e4m3_scale2"


def _framework_get_blocks(model):
    return transformer_plan(model).layers


def _linear_row_chunk_size() -> int:
    raw = os.environ.get("M2XFP_LINEAR_ROW_CHUNK_SIZE", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


@torch.no_grad()
def _quantize_weight_row_chunks(weight: torch.Tensor, qcfg, row_chunk_size: int, label: str = "") -> torch.Tensor:
    if row_chunk_size <= 0 or weight.ndim < 2 or weight.shape[0] <= row_chunk_size:
        return qcfg.weight(weight)

    quantized = torch.empty_like(weight)
    sync_each_chunk = os.environ.get("M2XFP_CUDA_SYNC_EACH_CHUNK", "0") == "1"
    empty_cache_each_chunk = os.environ.get("M2XFP_EMPTY_CACHE_EACH_CHUNK", "1") != "0"
    for start in range(0, weight.shape[0], row_chunk_size):
        end = min(start + row_chunk_size, weight.shape[0])
        chunk = weight[start:end].contiguous()
        try:
            quantized[start:end].copy_(qcfg.weight(chunk).to(dtype=weight.dtype))
            if sync_each_chunk and weight.device.type == "cuda":
                torch.cuda.synchronize(weight.device)
        except Exception as exc:
            where = f" label={label}" if label else ""
            print(
                f"[m2xfp] failed while quantizing rows {start}:{end} "
                f"shape={tuple(weight.shape)} device={weight.device}{where}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            raise
        del chunk
        if empty_cache_each_chunk and weight.device.type == "cuda":
            torch.cuda.empty_cache()
    return quantized


class QuantLinear(nn.Module):
    """M2XFP QuantLinear with optional row-chunked weight quantization.

    Row chunking preserves M2XFP weight math because the external quantizer
    groups only along the input-channel dimension; rows are independent.
    """

    def __init__(self, linear: nn.Linear, quant_config, row_chunk_size: int, label: str = ""):
        super().__init__()
        self.quant_config = quant_config
        self._sms_grouped_activation_key = ("m2xfp", id(quant_config))
        self.register_buffer(
            "weight",
            _quantize_weight_row_chunks(linear.weight.data, quant_config, row_chunk_size, label),
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_contiguous():
            x = x.contiguous()
        x_q = self.quant_config.activation(x)
        out = x_q @ self.weight.T
        bias = getattr(self, "bias", None)
        if bias is not None:
            out = out + bias
        return out


def _set_activation_backend(qcfg, config: M2XFPConfig) -> None:
    if config.activation_backend == "torch":
        return
    if config.activation_backend != "triton":
        raise ValueError(f"Unknown M2XFP activation backend: {config.activation_backend}")
    if config.a_bit != 4 or config.a_mode != "mxem" or config.group_size != 32:
        raise ValueError(
            "The Triton M2XFP activation backend requires A4 mxem with group_size=32"
        )
    from .m2xfp_triton import quant_mxem_triton

    qcfg.a_unit.quant_func = quant_mxem_triton


@torch.no_grad()
def _make_quant_linear(model: nn.Module, qcfg, row_chunk_size: int) -> None:
    from mxq.quantize.pre_quant import get_blocks, get_named_linears
    from mxq.utils.module import set_op_by_name
    from tqdm import tqdm
    import gc

    layers = get_blocks(model)
    for i in tqdm(range(len(layers)), desc=" make quant linear..."):
        layer = layers[i]
        named_linears = get_named_linears(layer)
        for name, module in named_linears.items():
            label = f"layer={i} linear={name}"
            if os.environ.get("M2XFP_DEBUG_LAYER", "0") == "1":
                print(
                    f"[m2xfp] quantizing {label} shape={tuple(module.weight.shape)} "
                    f"device={module.weight.device} row_chunk={row_chunk_size}",
                    file=sys.stderr,
                    flush=True,
                )
            q_linear = QuantLinear(module, qcfg, row_chunk_size, label)
            q_linear.to(next(layer.parameters()).device)
            set_op_by_name(layer, name, q_linear)
            del module
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()


def _qwen_packed_experts_module(layer: nn.Module) -> nn.Module | None:
    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None)
    if experts is None:
        return None
    if not (hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")):
        return None
    gate_up = getattr(experts, "gate_up_proj")
    down = getattr(experts, "down_proj")
    if not (torch.is_tensor(gate_up) and torch.is_tensor(down)):
        return None
    if gate_up.ndim != 3 or down.ndim != 3:
        return None
    return experts


def _qwen_packed_expert_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    quant_config = self._m2xfp_activation_quant_config
    top_k = top_k_index.shape[-1]
    flat_experts = top_k_index.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    token_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    token_idx = token_idx.repeat_interleave(top_k)[order]
    counts = torch.bincount(flat_experts, minlength=self.num_experts)
    offsets = counts.cumsum(0).to(torch.int32)

    gate_input = quant_config.activation(hidden_states[token_idx])
    gate_up = torch._grouped_mm(
        gate_input,
        self.gate_up_proj.transpose(1, 2),
        offsets,
    )
    gate, up = gate_up.chunk(2, dim=-1)
    down_input = quant_config.activation(self.act_fn(gate) * up)
    down_out = torch._grouped_mm(
        down_input,
        self.down_proj.transpose(1, 2),
        offsets,
    )
    sorted_weights = top_k_weights.reshape(-1)[order]
    output = torch.zeros_like(hidden_states)
    output.index_add_(
        0,
        token_idx,
        down_out * sorted_weights.unsqueeze(-1),
    )
    return output


def _ensure_qwen_packed_expert_forward(experts: nn.Module, quant_config) -> int:
    if not getattr(experts, "_m2xfp_packed_forward_hooked", False):
        experts._m2xfp_original_forward = experts.forward
        experts.forward = MethodType(_qwen_packed_expert_forward, experts)
        experts._m2xfp_packed_forward_hooked = True
        installed = 1
    else:
        installed = 0
    experts._m2xfp_activation_quant_config = quant_config
    return installed


def _grid_values(exp_bit: int, man_bit: int) -> list[float]:
    values = []
    min_to_zero = True
    subnormal = True
    bias = 0
    for exp in range(2**exp_bit):
        for man in range(2**man_bit):
            if min_to_zero:
                values.append(0.0)
                min_to_zero = False
            elif subnormal:
                values.append((2 ** (exp - bias)) * (man * 2 ** (-man_bit)))
            else:
                values.append((2 ** (exp - 1 - bias)) * (1 + man * 2 ** (-man_bit)))
        subnormal = False
    return values


def _quantize_to_grid(x: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    levels = levels.to(device=x.device, dtype=x.dtype)
    boundaries = (levels[:-1] + levels[1:]) / 2.0
    odd_boundaries = boundaries[1::2]
    if odd_boundaries.numel() > 0:
        x = x + 0.0000005 * torch.isin(x, odd_boundaries).to(x.dtype)
    indices = torch.bucketize(x, boundaries)
    indices.clamp_(0, len(levels) - 1)
    return levels[indices], indices


def _cast_to_fp4(x: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(x)
    x_abs = torch.abs(x)
    levels = torch.tensor(_grid_values(2, 1), device=x.device, dtype=x.dtype)
    fp4, _ = _quantize_to_grid(x_abs, levels)
    return fp4 * sign


def _cast_to_fp4_em(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sign = torch.sign(x)
    x_abs = torch.abs(x)
    fp4_levels = torch.tensor(_grid_values(2, 1), device=x.device, dtype=x.dtype)
    fp6_levels = torch.tensor(_grid_values(2, 3), device=x.device, dtype=x.dtype)
    fp4, fp4_index = _quantize_to_grid(x_abs, fp4_levels)
    _, fp6_index = _quantize_to_grid(x_abs, fp6_levels)
    fp6_index.clamp_(min=fp4_index * 4 - 1, max=fp4_index * 4 + 2)
    fp6 = fp6_levels[fp6_index]
    return fp4 * sign, fp6 * sign


def _round_base_scale_e4m3_scale2(scale: torch.Tensor) -> torch.Tensor:
    from sms.utils.nvfp4 import _quantize_scale_to_fp8

    scale_fp8, scale2 = _quantize_scale_to_fp8(scale.clamp(min=0))
    return (scale_fp8.float() * scale2.float()).to(device=scale.device, dtype=scale.dtype)


@torch.no_grad()
def _get_quant_mxes_nvscale(tensor_value: torch.Tensor, group_size: int) -> torch.Tensor:
    sub_group_size = 8
    if group_size % sub_group_size != 0:
        raise ValueError(f"NV-M2XFP mxes requires group_size multiple of 8, got {group_size}")

    org_shape = tensor_value.shape
    org_dtype = tensor_value.dtype
    x = tensor_value.contiguous().float()

    if group_size > 0:
        if org_shape[-1] % group_size != 0:
            raise ValueError(f"last dim {org_shape[-1]} is not divisible by group_size={group_size}")
        x = x.reshape(-1, group_size)

    max_val = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    exp = torch.floor(torch.log2(max_val)) - torch.floor(
        torch.log2(torch.tensor(6.0, device=x.device, dtype=x.dtype))
    )

    x_sub = x.reshape(-1, sub_group_size)
    sub_groups_per_group = group_size // sub_group_size
    ratios = torch.tensor([1.0, 1.25, 1.5, 1.75], dtype=x.dtype, device=x.device)
    bias_mse = {}
    bias_range = range(-1, 2)
    for bias in bias_range:
        base_scale = torch.pow(2, exp + bias)
        base_scale = _round_base_scale_e4m3_scale2(base_scale)
        scales = base_scale.expand(-1, sub_groups_per_group).reshape(-1, 1)
        cand_scales = scales.unsqueeze(2) * ratios.view(1, 1, -1)
        cand_qval = _cast_to_fp4(x_sub.unsqueeze(2) / cand_scales) * cand_scales
        mse_per_ratio = (cand_qval - x_sub.unsqueeze(2)).pow(2).mean(dim=1)
        best_ratio_idx = mse_per_ratio.argmin(dim=1)
        row_idx = torch.arange(x_sub.size(0), device=x.device)
        best_dqval = cand_qval[row_idx, :, best_ratio_idx]
        quant_mse_per_subgrp = mse_per_ratio[row_idx, best_ratio_idx]
        tensor_deq = best_dqval.reshape(-1, group_size)
        quant_mse_sum = quant_mse_per_subgrp.view(-1, sub_groups_per_group).mean(
            dim=1, keepdim=True
        )
        bias_mse[bias] = (tensor_deq, quant_mse_sum)

    all_mse = torch.cat([bias_mse[b][1] for b in bias_range], dim=1)
    best_bias_idx = all_mse.argmin(dim=1)
    all_deq = torch.stack([bias_mse[b][0] for b in bias_range], dim=0)
    all_deq = all_deq.view(len(bias_range), -1, group_size)
    idx_expanded = best_bias_idx.view(1, -1, 1).expand(1, -1, group_size)
    final_deq = torch.gather(all_deq, dim=0, index=idx_expanded).squeeze(0)
    return final_deq.reshape(org_shape).to(org_dtype)


@torch.no_grad()
def _get_quant_mxem_nvscale(tensor_value: torch.Tensor, group_size: int) -> torch.Tensor:
    sub_group_size = 8
    if group_size % sub_group_size != 0:
        raise ValueError(f"NV-M2XFP mxem requires group_size multiple of 8, got {group_size}")

    org_shape = tensor_value.shape
    org_dtype = tensor_value.dtype
    x = tensor_value.contiguous().float()

    if group_size > 0:
        if org_shape[-1] % group_size != 0:
            raise ValueError(f"last dim {org_shape[-1]} is not divisible by group_size={group_size}")
        x = x.reshape(-1, group_size)

    max_val = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    exp = torch.floor(torch.log2(max_val)) - torch.floor(
        torch.log2(torch.tensor(6.0, device=x.device, dtype=x.dtype))
    )
    scales = _round_base_scale_e4m3_scale2(torch.pow(2, exp))
    fp4, fp6 = _cast_to_fp4_em(x / scales)

    tmp = fp4.reshape(-1, sub_group_size)
    outlier_mask = torch.zeros_like(tmp, dtype=x.dtype, device=x.device)
    _, indices = torch.topk(tmp.abs(), 1)
    outlier_mask.scatter_(1, indices, 1)
    outlier_group_mask = outlier_mask.reshape(-1, group_size)
    tensor_quant = (fp4 * (1 - outlier_group_mask) + fp6 * outlier_group_mask) * scales
    return tensor_quant.reshape(org_shape).to(org_dtype)


@torch.no_grad()
def _get_quant_mxfp_nvscale(tensor_value: torch.Tensor, group_size: int) -> torch.Tensor:
    org_shape = tensor_value.shape
    org_dtype = tensor_value.dtype
    x = tensor_value.contiguous().float()
    if group_size > 0:
        if org_shape[-1] % group_size != 0:
            raise ValueError(f"last dim {org_shape[-1]} is not divisible by group_size={group_size}")
        x = x.reshape(-1, group_size)
    max_val = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    exp = torch.floor(torch.log2(max_val)) - torch.floor(
        torch.log2(torch.tensor(6.0, device=x.device, dtype=x.dtype))
    )
    scales = _round_base_scale_e4m3_scale2(torch.pow(2, exp))
    tensor_quant = _cast_to_fp4(x / scales) * scales
    return tensor_quant.reshape(org_shape).to(org_dtype)


class NVM2XFPQuantConfig:
    def __init__(self, config: NVM2XFPConfig):
        self.config = config
        self.group_size = int(config.group_size)

    def _quant(self, x: torch.Tensor, bit: int, mode: str) -> torch.Tensor:
        if bit == 16:
            return x
        if bit != 4:
            raise NotImplementedError(f"NV-M2XFP only supports bit=4/16, got {bit}")
        if mode == "mxes":
            return _get_quant_mxes_nvscale(x, self.group_size)
        if mode == "mxem":
            return _get_quant_mxem_nvscale(x, self.group_size)
        if mode == "mxfp":
            return _get_quant_mxfp_nvscale(x, self.group_size)
        raise ValueError(f"Unknown NV-M2XFP mode: {mode}")

    def weight(self, weight: torch.Tensor) -> torch.Tensor:
        return self._quant(weight, self.config.w_bit, self.config.w_mode)

    def activation(self, activation: torch.Tensor) -> torch.Tensor:
        return self._quant(activation, self.config.a_bit, self.config.a_mode)


@torch.no_grad()
def _quantize_qwen_packed_experts(model: torch.nn.Module, qcfg) -> dict:
    plan = transformer_plan(model)
    packed_tensors = []
    num_elements = 0
    num_activation_wrappers = 0
    raw_chunk = os.environ.get("M2XFP_PACKED_EXPERT_CHUNK_SIZE", "1")
    try:
        chunk_size = max(1, int(raw_chunk))
    except ValueError:
        chunk_size = 1
    for layer_idx, layer in enumerate(plan.layers):
        experts = _qwen_packed_experts_module(layer)
        if experts is None:
            continue
        attrs = []
        for attr in ("gate_up_proj", "down_proj"):
            tensor = getattr(experts, attr)
            for start in range(0, tensor.shape[0], chunk_size):
                end = min(start + chunk_size, tensor.shape[0])
                quantized = qcfg.weight(tensor.data[start:end]).to(dtype=tensor.dtype)
                tensor.data[start:end].copy_(quantized)
                del quantized
                if tensor.device.type == "cuda":
                    torch.cuda.empty_cache()
            attrs.append(attr)
            packed_tensors.append(f"layers.{layer_idx}.mlp.experts.{attr}")
            num_elements += tensor.numel()
        experts._m2xfp_packed_quantized = True
        experts._m2xfp_packed_tensor_attrs = tuple(attrs)
        num_activation_wrappers += _ensure_qwen_packed_expert_forward(experts, qcfg)
    return {
        "num_packed_expert_tensors": len(packed_tensors),
        "num_packed_expert_elements": int(num_elements),
        "packed_expert_chunk_size": int(chunk_size),
        "packed_expert_tensors": packed_tensors[:128],
        "num_packed_activation_wrappers": num_activation_wrappers,
    }


def apply_m2xfp(model: torch.nn.Module, config: M2XFPConfig) -> dict:
    """Apply M2XFP using the external quantization functions unchanged."""
    root = require_external_source(M2XFP_ROOT, "M2XFP")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import mxq.quantize.pre_quant as pre_quant
    from mxq.quantize.quant_func import QuantConfig
    from mxq.quantize.quantizer import make_quant_linear

    old_get_blocks = pre_quant.get_blocks
    pre_quant.get_blocks = _framework_get_blocks
    t0 = time.time()
    try:
        qcfg = QuantConfig(
            w_bit=config.w_bit,
            w_mode=config.w_mode,
            a_bit=config.a_bit,
            a_mode=config.a_mode,
            group_size=config.group_size,
        )
        _set_activation_backend(qcfg, config)
        row_chunk_size = _linear_row_chunk_size()
        if row_chunk_size > 0:
            _make_quant_linear(model, qcfg, row_chunk_size)
        else:
            make_quant_linear(model, qcfg)
        packed = _quantize_qwen_packed_experts(model, qcfg)
    finally:
        pre_quant.get_blocks = old_get_blocks

    return {
        "method": "m2xfp",
        "method_label": f"M2XFP_W{config.w_bit}A{config.a_bit}_{config.w_mode}_{config.a_mode}_g{config.group_size}",
        "quant_time_sec": round(time.time() - t0, 1),
        "config": asdict(config),
        "linear_row_chunk_size": int(row_chunk_size),
        "module_scope": linear_scope_summary(model),
        **packed,
        "packed_expert_note": (
            "Qwen MoE packed experts stored as 3D gate_up/down Parameters are "
            "quantized with the same external M2XFP QuantConfig.weight() path "
            "used for ordinary Linear weights; the algorithm itself is unchanged."
        ),
        "algorithm_note": "External M2XFP quant functions are used unchanged; only transformer block discovery is framework-owned.",
    }


def apply_nv_m2xfp(model: torch.nn.Module, config: NVM2XFPConfig) -> dict:
    """Apply an NVFP4-scale variant of M2XFP while preserving mxes/mxem metadata logic."""
    root = require_external_source(M2XFP_ROOT, "M2XFP")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import mxq.quantize.pre_quant as pre_quant
    from mxq.quantize.quantizer import make_quant_linear

    old_get_blocks = pre_quant.get_blocks
    pre_quant.get_blocks = _framework_get_blocks
    t0 = time.time()
    try:
        qcfg = NVM2XFPQuantConfig(config)
        row_chunk_size = _linear_row_chunk_size()
        if row_chunk_size > 0:
            _make_quant_linear(model, qcfg, row_chunk_size)
        else:
            make_quant_linear(model, qcfg)
        packed = _quantize_qwen_packed_experts(model, qcfg)
    finally:
        pre_quant.get_blocks = old_get_blocks

    return {
        "method": "nv_m2xfp",
        "method_label": (
            f"NV-M2XFP_W{config.w_bit}A{config.a_bit}_"
            f"{config.w_mode}_{config.a_mode}_g{config.group_size}_{config.scale_format}"
        ),
        "quant_time_sec": round(time.time() - t0, 1),
        "config": asdict(config),
        "linear_row_chunk_size": int(row_chunk_size),
        "module_scope": linear_scope_summary(model),
        **packed,
        "packed_expert_note": (
            "Qwen MoE packed experts stored as 3D gate_up/down Parameters are "
            "quantized with the NV-M2XFP wrapper using the same mxes/mxem "
            "metadata structure as M2XFP, with group_size=16 and an E4M3+scale2 "
            "base scale round-trip."
        ),
        "algorithm_note": (
            "NV-M2XFP preserves M2XFP mxes/mxem metadata decisions "
            "(subgroup scale ratio for mxes and one mantissa-enhanced lane per "
            "subgroup for mxem) but replaces the power-of-two base scale with "
            "an NVFP4-style E4M3 block scale plus tensor-level scale2 and uses "
            "group_size=16."
        ),
    }
