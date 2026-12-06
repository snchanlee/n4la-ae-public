from __future__ import annotations

from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import inspect
import json
import multiprocessing
import os
import random
import sys
import time
from types import MethodType, ModuleType
from typing import Any

import torch
import torch.nn as nn

from ..modeling import (
    input_embedding_module,
    linear_scope_summary,
    maybe_module,
    move_if_module,
    restore_if_module,
    transformer_plan,
)
from ..paths import MICROSCOPIQ_ROOT, require_external_source


@dataclass
class MicroScopiQConfig:
    dataset: str = "pile"
    nsamples: int = 256
    seqlen: int = 2048
    percdamp: float = 0.01
    groupsize: int = -1
    act_order: bool = False
    static_groups: bool = False
    true_sequential: bool = True
    inlier_scale_bits: int = 8
    outlier_scale_bits: int = 8
    inlier_elem_format: str = "int4"
    outlier_elem_format: str = "int8"
    shared_exp_method: str = "max"
    std_dev: float = 2.0
    axes: tuple[int, ...] = (0,)
    block_size: int = 16
    round: str = "nearest"
    flush_fp32_subnorms: bool = False
    custom_cuda: bool = False
    activation_quant: bool = True
    activation_scale_bits: int = 8
    activation_elem_format: str = "int4"
    activation_outlier_elem_format: str = "int4"
    activation_block_size: int = 128
    activation_axes: tuple[int, ...] = (-1,)
    activation_backend: str = "torch"
    activation_to_weight_smooth: bool = True
    activation_smooth_alpha: float = 1.0
    activation_smooth_min_scale: float = 1.0
    activation_smooth_max_scale: float = 1.0e4
    activation_smooth_eps: float = 1.0e-5


def _install_paths() -> None:
    # MicroScopiQ's llm/gptq.py imports project-local modules as top-level
    # packages, e.g. `from utils.quant import *`. Keep the repo root ahead of
    # any third-party `utils` package that may already be imported.
    root = require_external_source(MICROSCOPIQ_ROOT, "MicroScopiQ")
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    paths = [
        str(root),
        str(root / "llm"),
        str(root / "number_system"),
    ]
    sys.path[:] = [path for path in sys.path if path not in paths]
    sys.path[:0] = paths
    utils_pkg = ModuleType("utils")
    utils_pkg.__path__ = [str(root / "utils")]
    sys.modules["utils"] = utils_pkg


_CONTROL_LINEAR_MARKERS = (
    "shared_expert_gate",
    "router",
    "routing",
    "gate_score",
    "gate_logits",
    "moe_gate",
    "topk",
)


def _is_control_linear(name: str) -> bool:
    lowered = name.lower()
    if lowered == "gate_proj" or lowered.endswith(".gate_proj"):
        return False
    if lowered == "gate" or lowered.endswith(".gate"):
        return True
    return any(marker in lowered for marker in _CONTROL_LINEAR_MARKERS)


def _quantizable_layers(full: dict[str, nn.Module]) -> dict[str, nn.Module]:
    return {name: module for name, module in full.items() if not _is_control_linear(name)}


def _add_group(groups: list[list[str]], seen: set[str], full: dict[str, nn.Module], names: list[str | None]) -> None:
    present = [name for name in names if name in full and name not in seen]
    if present:
        groups.append(present)
        seen.update(present)


def _add_projection_family_groups(groups: list[list[str]], seen: set[str], full: dict[str, nn.Module]) -> None:
    families: dict[str, dict[str, str]] = {}
    for name in full:
        for suffix in ("gate_proj", "up_proj", "down_proj"):
            token = "." + suffix
            if name == suffix:
                prefix = ""
            elif name.endswith(token):
                prefix = name[: -len(token)]
            else:
                continue
            families.setdefault(prefix, {})[suffix] = name

    routed_prefixes = _add_routed_expert_family_groups(groups, seen, full, families)
    for prefix in sorted(families):
        if prefix in routed_prefixes:
            continue
        parts = families[prefix]
        _add_group(groups, seen, full, [parts.get("up_proj"), parts.get("gate_proj")])
        _add_group(groups, seen, full, [parts.get("down_proj")])


def _moe_expert_group_size() -> int:
    raw = os.environ.get("MICRO_MOE_EXPERT_GROUP_SIZE", "16")
    try:
        return max(1, int(raw))
    except ValueError:
        return 16


def _nemotron_direct_moe_enabled() -> bool:
    return os.environ.get("MICRO_NEMO_DIRECT_MOE", "").strip().lower() in {"1", "true", "yes", "on"}


def _packed_process_parallel_enabled() -> bool:
    return os.environ.get("MICRO_PACKED_PROCESS_PARALLEL", "").strip().lower() in {"1", "true", "yes", "on"}


def _is_nemotron_routed_expert_linear_name(name: str) -> bool:
    return ".experts." in name and (name.endswith(".up_proj") or name.endswith(".down_proj"))


def _parallel_devices(default: torch.device) -> list[torch.device]:
    raw = os.environ.get("MICRO_PARALLEL_DEVICES", "").strip()
    if not raw or default.type != "cuda" or not torch.cuda.is_available():
        return [default]
    if raw.lower() == "all":
        devices = [torch.device(f"cuda:{idx}") for idx in range(torch.cuda.device_count())]
    else:
        devices = []
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if item.startswith("cuda:"):
                devices.append(torch.device(item))
            else:
                devices.append(torch.device(f"cuda:{int(item)}"))
    if not devices:
        return [default]
    try:
        slots = max(1, int(os.environ.get("MICRO_PARALLEL_SLOTS_PER_DEVICE", "1")))
    except ValueError:
        slots = 1
    return [device for _ in range(slots) for device in devices]


def _gptq_device(gptq) -> torch.device:
    return torch.device(getattr(gptq, "dev", gptq.layer.weight.device))


def _gptq_add_batch(gptq, inp: torch.Tensor, out: torch.Tensor | None = None) -> None:
    dev = _gptq_device(gptq)
    if inp.device != dev:
        inp = inp.to(dev, non_blocking=True)
    gptq.add_batch(inp, out)


def _run_fasterquant(name: str, gptq, config: MicroScopiQConfig) -> dict[str, int | str]:
    print(name, flush=True)
    print("Quantizing ...", flush=True)
    dev = _gptq_device(gptq)
    ctx = torch.cuda.device(dev) if dev.type == "cuda" else nullcontext()
    with ctx:
        gptq.fasterquant(
            percdamp=config.percdamp,
            groupsize=config.groupsize,
            actorder=config.act_order,
            static_groups=config.static_groups,
        )
    return {
        "layer": name,
        "num_outliers": int(getattr(gptq, "num_outliers", 0)),
        "num_pruned_for_outlier_storage": int(getattr(gptq, "num_pruned_for_outlier_storage", 0)),
        "num_outlier_blocks": int(getattr(gptq, "num_outlier_blocks", 0)),
        "num_outlier_blocks_total": int(getattr(gptq, "num_outlier_blocks_total", 0)),
        "max_outliers_per_block": int(getattr(gptq, "max_outliers_per_block", 0)),
    }


def _run_fasterquant_many(items: list[tuple[str, Any]], config: MicroScopiQConfig) -> list[tuple[str, dict[str, int | str]]]:
    if len(items) <= 1:
        return [(name, _run_fasterquant(name, gptq, config)) for name, gptq in items]
    for dev in dict.fromkeys(_gptq_device(gptq) for _name, gptq in items):
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                factor = torch.linalg.cholesky(torch.eye(1, device=dev))
                torch.cholesky_inverse(factor)
                torch.linalg.cholesky(factor, upper=True)
    raw_workers = os.environ.get("MICRO_PARALLEL_MAX_WORKERS", "").strip()
    if raw_workers:
        try:
            max_workers = min(len(items), max(1, int(raw_workers)))
        except ValueError:
            max_workers = min(len(items), max(1, len({_gptq_device(gptq) for _name, gptq in items})))
    else:
        max_workers = min(len(items), max(1, len({_gptq_device(gptq) for _name, gptq in items})))
    results: list[tuple[str, dict[str, int | str]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_fasterquant, name, gptq, config): name for name, gptq in items}
        for future in as_completed(futures):
            name = futures[future]
            results.append((name, future.result()))
    return results


def _run_fasterquant_process_task(
    name: str,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    nsamples: int,
    config: MicroScopiQConfig,
    device_index: int,
) -> tuple[str, torch.Tensor, dict[str, int | str]]:
    _install_paths()
    from gptq import GPTQ
    from utils.quant import MXQuantizer

    dev = torch.device(f"cuda:{device_index}")
    with torch.cuda.device(dev):
        module = _temporary_linear_from_weight(weight.to(dev))
        gptq = GPTQ(module)
        gptq.H = hessian.to(dev)
        gptq.nsamples = nsamples
        gptq.quantizer = MXQuantizer()
        _configure_quantizer(gptq.quantizer, config)
        stats = _run_fasterquant(name, gptq, config)
        quantized = gptq.layer.weight.detach().cpu()
        gptq.free()
    return name, quantized, stats


def _run_fasterquant_process_many(
    items: list[tuple[str, Any]],
    config: MicroScopiQConfig,
    devices: list[torch.device],
) -> list[tuple[str, torch.Tensor, dict[str, int | str]]]:
    unique_devices = list(dict.fromkeys(devices))
    context = multiprocessing.get_context("spawn")
    pools = [ProcessPoolExecutor(max_workers=1, mp_context=context) for _device in unique_devices]
    results: list[tuple[str, torch.Tensor, dict[str, int | str]]] = []
    try:
        for start in range(0, len(items), len(unique_devices)):
            wave = items[start : start + len(unique_devices)]
            futures = []
            for slot, (name, gptq) in enumerate(wave):
                dev = unique_devices[slot]
                weight = gptq.layer.weight.detach().cpu()
                hessian = gptq.H.detach().cpu()
                nsamples = int(gptq.nsamples)
                gptq.free()
                futures.append(
                    pools[slot].submit(
                        _run_fasterquant_process_task,
                        name,
                        weight,
                        hessian,
                        nsamples,
                        config,
                        int(dev.index or 0),
                    )
                )
            results.extend(future.result() for future in futures)
    finally:
        for pool in pools:
            pool.shutdown(wait=True, cancel_futures=True)
    return results


def _routed_expert_prefix(prefix: str) -> tuple[str, int] | None:
    marker = ".experts."
    if marker not in prefix:
        return None
    head, rest = prefix.split(marker, 1)
    expert_id, sep, tail = rest.partition(".")
    if not expert_id.isdigit():
        return None
    family_key = f"{head}{marker.rstrip('.')}"
    if sep:
        family_key = f"{family_key}.{tail}"
    return family_key, int(expert_id)


def _add_routed_expert_family_groups(
    groups: list[list[str]],
    seen: set[str],
    full: dict[str, nn.Module],
    families: dict[str, dict[str, str]],
) -> set[str]:
    routed: dict[str, list[tuple[int, str, dict[str, str]]]] = {}
    for prefix, parts in families.items():
        parsed = _routed_expert_prefix(prefix)
        if parsed is None:
            continue
        family_key, expert_id = parsed
        routed.setdefault(family_key, []).append((expert_id, prefix, parts))

    chunk_size = _moe_expert_group_size()
    routed_prefixes: set[str] = set()
    for family_key in sorted(routed):
        entries = sorted(routed[family_key])
        routed_prefixes.update(prefix for _expert_id, prefix, _parts in entries)
        for start in range(0, len(entries), chunk_size):
            chunk = entries[start : start + chunk_size]
            # Experts are independent inside an MoE layer. Chunking preserves
            # the original per-linear GPTQ/MX math but avoids replaying the
            # same layer once per expert projection.
            up_gate_names: list[str | None] = []
            down_names: list[str | None] = []
            for _expert_id, _prefix, parts in chunk:
                up_gate_names.extend([parts.get("up_proj"), parts.get("gate_proj")])
                down_names.append(parts.get("down_proj"))
            _add_group(groups, seen, full, up_gate_names)
            _add_group(groups, seen, full, down_names)
    return routed_prefixes


def _true_sequential_groups(full: dict[str, nn.Module]) -> list[list[str]]:
    ordered_groups = [
        ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"],
        ["linear_attn.out_proj"],
        ["mixer.in_proj_qkv", "mixer.in_proj_z", "mixer.in_proj_b", "mixer.in_proj_a"],
        ["mixer.in_proj"],
        ["mixer.out_proj"],
        ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
        ["self_attn.o_proj"],
        ["attention.k_proj", "attention.v_proj", "attention.q_proj"],
        ["attention.o_proj"],
        ["mixer.k_proj", "mixer.v_proj", "mixer.q_proj"],
        ["mixer.o_proj"],
        ["mlp.up_proj", "mlp.gate_proj"],
        ["mlp.down_proj"],
    ]
    groups = []
    seen = set()
    for names in ordered_groups:
        _add_group(groups, seen, full, names)
    _add_projection_family_groups(groups, seen, full)
    for name in full:
        if name not in seen:
            groups.append([name])
    return groups


def _filter_kwargs(fn, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _detach_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value):
            out[key] = value.detach()
        elif isinstance(value, tuple):
            out[key] = tuple(x.detach() if torch.is_tensor(x) else x for x in value)
        else:
            out[key] = value
    return out


def _load_pg19_fineweb_cache() -> list[str]:
    cache_path = os.environ.get(
        "SMS_PG19_FINEWEB_CACHE",
        "output/dataset_cache/pg19_fineweb_1to1_4000x6000.jsonl",
    )
    if not os.path.exists(cache_path):
        alt = "output/final_pg19_fineweb_20260522/dataset_cache/pg19_fineweb_1to1_4000x6000.jsonl"
        if os.path.exists(alt):
            cache_path = alt
    texts: list[str] = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = json.loads(line).get("text", "")
            if text.strip():
                texts.append(text)
    if not texts:
        raise RuntimeError(f"No PG19/FineWeb calibration text loaded from {cache_path}")
    return texts


def _get_pg19_fineweb_loader(nsamples: int, seed: int, seqlen: int, model_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    trainenc = tokenizer("\n\n".join(_load_pg19_fineweb_cache()), return_tensors="pt")
    if trainenc.input_ids.shape[1] <= seqlen:
        raise RuntimeError(
            f"PG19/FineWeb calibration stream is too short: "
            f"{trainenc.input_ids.shape[1]} tokens <= seqlen {seqlen}"
        )

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        start = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        inp = trainenc.input_ids[:, start : start + seqlen]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    return trainloader, TokenizerWrapper(trainenc.input_ids)


def _move_tensors_to(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_tensors_to(x, device) for x in value)
    if isinstance(value, list):
        return [_move_tensors_to(x, device) for x in value]
    if isinstance(value, dict):
        return {k: _move_tensors_to(v, device) for k, v in value.items()}
    return value


def _has_multi_cuda_device_map(model: nn.Module) -> bool:
    device_map = getattr(model, "hf_device_map", None)
    if not isinstance(device_map, dict):
        return False
    cuda_devs = set()
    for dev in device_map.values():
        if isinstance(dev, int):
            cuda_devs.add(f"cuda:{dev}")
        elif isinstance(dev, str) and dev.startswith("cuda"):
            cuda_devs.add(dev)
    return len(cuda_devs) > 1


def _remove_accelerate_hooks(module: nn.Module) -> None:
    """Detach accelerate placement hooks before local layer quantization.

    MicroScopiQ processes one transformer layer at a time on a local worker
    device. If an HF `device_map=auto` hook remains on that layer, accelerate
    can still move residual tensors according to the original model-parallel
    map after the layer has been moved locally, causing norm/router device
    mismatches. This is a placement fix only; quantization math is unchanged.
    """
    try:
        from accelerate.hooks import remove_hook_from_module
    except Exception:
        return
    remove_hook_from_module(module, recurse=True)


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, part)
    leaf = parts[-1]
    if leaf.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def _module_device(module: nn.Module) -> torch.device:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if tensor.device.type != "meta":
            return tensor.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _activation_mx_specs(config: MicroScopiQConfig) -> dict:
    _install_paths()
    from mx.specs import finalize_mx_specs

    return finalize_mx_specs(
        {
            "scale_bits": config.activation_scale_bits,
            "a_elem_format": config.activation_elem_format,
            "w_elem_format": None,
            "block_size": config.activation_block_size,
            "shared_exp_method": config.shared_exp_method,
            "mx_flush_fp32_subnorms": config.flush_fp32_subnorms,
            "custom_cuda": config.custom_cuda,
            "quantize_backprop": False,
            "round": config.round,
        }
    )


def _view_input_channel_scale(scale: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    shape = [1] * x.ndim
    shape[-1] = scale.numel()
    return scale.to(device=x.device, dtype=x.dtype).view(*shape)


def _quantize_activation_2d(
    x_2d: torch.Tensor,
    config: MicroScopiQConfig,
    mx_specs: dict,
) -> torch.Tensor:
    if config.activation_outlier_elem_format != config.activation_elem_format:
        from mx.mx_ops import quantize_mx_outlier_op

        return quantize_mx_outlier_op(
            x_2d,
            mx_specs,
            inlier_elem_format=config.activation_elem_format,
            outlier_elem_format=config.activation_outlier_elem_format,
            block_size=config.activation_block_size,
            axes=list(config.activation_axes),
            round=config.round,
        )

    if config.activation_backend == "triton":
        if config.activation_elem_format not in {"int4", "int8"}:
            raise ValueError("The MicroScopiQ Triton backend supports only MX-INT4 and MX-INT8")
        if config.activation_axes != (-1,) or config.round != "nearest":
            raise ValueError("The MicroScopiQ Triton backend requires axes=(-1,) and nearest rounding")
        from .microscopiq_triton import quant_mxint_triton

        bits = 4 if config.activation_elem_format == "int4" else 8
        return quant_mxint_triton(x_2d, bits=bits, block_size=config.activation_block_size)

    from mx.mx_ops import quantize_mx_op

    return quantize_mx_op(
        x_2d,
        mx_specs,
        elem_format=config.activation_elem_format,
        block_size=config.activation_block_size,
        axes=list(config.activation_axes),
        round=config.round,
    )


def _make_activation_pre_hook(config: MicroScopiQConfig):
    mx_specs = _activation_mx_specs(config)

    def grouped_handler(
        modules: list[nn.Module],
        values: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        scales = []
        for module in modules:
            scale = getattr(module, "_micro_activation_smooth_scale", None)
            if torch.is_tensor(scale) and scale.numel() == values.shape[-1]:
                scales.append(scale.to(device=values.device, dtype=values.dtype))
            else:
                scales.append(torch.ones(values.shape[-1], device=values.device, dtype=values.dtype))
        stacked_scales = torch.stack(scales)
        expert_indices = torch.repeat_interleave(
            torch.arange(len(modules), device=values.device),
            counts,
            output_size=values.shape[0],
        )
        scaled = values / stacked_scales[expert_indices]
        if not config.activation_quant:
            return scaled
        return _quantize_activation_2d(scaled, config, mx_specs)

    def hook(module: nn.Module, inputs):
        if not inputs:
            return inputs
        x = inputs[0]
        if not torch.is_tensor(x):
            return inputs
        scale = getattr(module, "_micro_activation_smooth_scale", None)
        if torch.is_tensor(scale) and x.shape[-1] == scale.numel():
            x = x / _view_input_channel_scale(scale, x)
        if config.activation_quant:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1]) if x.ndim > 2 else x
            x_q = _quantize_activation_2d(x_2d, config, mx_specs)
            x = x_q.reshape(orig_shape) if x.ndim > 2 else x_q
        return (x, *inputs[1:])

    hook._sms_grouped_handler_key = ("microscopiq", id(config))
    hook._sms_grouped_handler = grouped_handler
    return hook


def _quantize_activation_tensor(x: torch.Tensor, config: MicroScopiQConfig, mx_specs: dict) -> torch.Tensor:
    if not config.activation_quant:
        return x
    orig_dtype = x.dtype
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]) if x.ndim > 2 else x
    x_q = _quantize_activation_2d(x_2d, config, mx_specs)
    if x_q.dtype != orig_dtype:
        x_q = x_q.to(orig_dtype)
    return x_q.reshape(orig_shape) if x.ndim > 2 else x_q


def _prepare_micro_linear_input(
    module: nn.Module,
    x: torch.Tensor,
    config: MicroScopiQConfig,
    mx_specs: dict,
) -> torch.Tensor:
    scale = getattr(module, "_micro_activation_smooth_scale", None)
    if torch.is_tensor(scale) and x.shape[-1] == scale.numel():
        x = x / _view_input_channel_scale(scale, x)
    return _quantize_activation_tensor(x, config, mx_specs)


def _ensure_activation_pre_hook(module: nn.Module, config: MicroScopiQConfig) -> int:
    if getattr(module, "_micro_activation_pre_hooked", False):
        return 0
    module.register_forward_pre_hook(_make_activation_pre_hook(config))
    module._micro_activation_pre_hooked = True
    return 1


def _set_smooth_scale(module: nn.Module, scale: torch.Tensor) -> None:
    scale = scale.detach().to(device=module.weight.device, dtype=torch.float32)
    if "_micro_activation_smooth_scale" in module._buffers:
        module._buffers["_micro_activation_smooth_scale"] = scale
    else:
        module.register_buffer("_micro_activation_smooth_scale", scale, persistent=False)


def _compute_smooth_scale(module: nn.Module, act_absmax: torch.Tensor, config: MicroScopiQConfig) -> torch.Tensor:
    eps = config.activation_smooth_eps
    act = act_absmax.detach().float().clamp(min=eps)
    if module.weight.ndim != 2:
        return torch.ones_like(act)
    weight_absmax = module.weight.detach().abs().float().amax(dim=0).clamp(min=eps)
    alpha = config.activation_smooth_alpha
    scale = act.pow(alpha) / weight_absmax.pow(1.0 - alpha)
    scale = scale.clamp(min=config.activation_smooth_min_scale, max=config.activation_smooth_max_scale)
    return scale


def _apply_activation_to_weight_smooth(
    module: nn.Module,
    act_absmax: torch.Tensor,
    config: MicroScopiQConfig,
) -> torch.Tensor:
    scale = _compute_smooth_scale(module, act_absmax, config).to(module.weight.device)
    module.weight.data.mul_(scale.to(dtype=module.weight.dtype).view(1, -1))
    _set_smooth_scale(module, scale)
    return scale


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
    final_hidden_states = torch.zeros_like(hidden_states)
    config = getattr(self, "_micro_packed_activation_config", None)
    mx_specs = getattr(self, "_micro_packed_activation_mx_specs", None)
    gate_collectors = getattr(self, "_micro_gate_up_collectors", None)
    down_collectors = getattr(self, "_micro_down_collectors", None)
    partial_align_cfg = getattr(self, "_micro_partial_align_config", None)
    partial_align_micro_cfg = getattr(self, "_micro_partial_align_micro_config", config)

    if (
        gate_collectors is None
        and down_collectors is None
        and not getattr(partial_align_cfg, "enabled", False)
    ):
        top_k = top_k_index.shape[-1]
        flat_experts = top_k_index.reshape(-1)
        order = torch.argsort(flat_experts, stable=True)
        token_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        token_idx = token_idx.repeat_interleave(top_k)[order]
        sorted_inputs = hidden_states[token_idx]
        counts = torch.bincount(flat_experts, minlength=self.num_experts)
        offsets = counts.cumsum(0).to(torch.int32)

        gate_input = sorted_inputs
        if config is not None and mx_specs is not None:
            gate_input = _quantize_activation_tensor(gate_input, config, mx_specs)
        gate_up = torch._grouped_mm(
            gate_input,
            self.gate_up_proj.transpose(1, 2),
            offsets,
        )
        gate, up = gate_up.chunk(2, dim=-1)
        down_input = self.act_fn(gate) * up
        if config is not None and mx_specs is not None:
            down_input = _quantize_activation_tensor(down_input, config, mx_specs)
        down_out = torch._grouped_mm(
            down_input,
            self.down_proj.transpose(1, 2),
            offsets,
        )
        sorted_weights = top_k_weights.reshape(-1)[order]
        final_hidden_states.index_add_(
            0,
            token_idx,
            down_out * sorted_weights.unsqueeze(-1),
        )
        return final_hidden_states

    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx_tensor in expert_hit:
        expert_idx = int(expert_idx_tensor[0].item())
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate_input = current_state
        if config is not None and mx_specs is not None:
            gate_input = _quantize_activation_tensor(gate_input, config, mx_specs)
        if getattr(partial_align_cfg, "enabled", False):
            from ..micro_partial_align import partial_align_linear

            gate_up = partial_align_linear(
                gate_input,
                self.gate_up_proj[expert_idx],
                None,
                partial_align_cfg,
                partial_align_micro_cfg,
                output_dtype=gate_input.dtype,
            )
        else:
            gate_up = nn.functional.linear(gate_input, self.gate_up_proj[expert_idx])
        if gate_collectors is not None and expert_idx in gate_collectors:
            _gptq_add_batch(gate_collectors[expert_idx], gate_input.detach())

        gate, up = gate_up.chunk(2, dim=-1)
        current_hidden_states = self.act_fn(gate) * up
        down_input = current_hidden_states
        if config is not None and mx_specs is not None:
            down_input = _quantize_activation_tensor(down_input, config, mx_specs)
        if getattr(partial_align_cfg, "enabled", False):
            from ..micro_partial_align import partial_align_linear

            down_out = partial_align_linear(
                down_input,
                self.down_proj[expert_idx],
                None,
                partial_align_cfg,
                partial_align_micro_cfg,
                output_dtype=down_input.dtype,
            )
        else:
            down_out = nn.functional.linear(down_input, self.down_proj[expert_idx])
        if down_collectors is not None and expert_idx in down_collectors:
            _gptq_add_batch(down_collectors[expert_idx], down_input.detach())

        down_out = down_out * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, down_out.to(final_hidden_states.dtype))

    return final_hidden_states


def _ensure_qwen_packed_expert_forward(experts: nn.Module, config: MicroScopiQConfig) -> int:
    if not getattr(experts, "_micro_packed_forward_hooked", False):
        experts._micro_original_forward = experts.forward
        experts.forward = MethodType(_qwen_packed_expert_forward, experts)
        experts._micro_packed_forward_hooked = True
        installed = 1
    else:
        installed = 0
    experts._micro_packed_activation_config = config
    experts._micro_packed_activation_mx_specs = _activation_mx_specs(config)
    if not hasattr(experts, "_micro_gate_up_collectors"):
        experts._micro_gate_up_collectors = None
    if not hasattr(experts, "_micro_down_collectors"):
        experts._micro_down_collectors = None
    return installed


def _temporary_linear_from_weight(weight: torch.Tensor) -> nn.Linear:
    rows, cols = weight.shape
    module = nn.Linear(cols, rows, bias=False, device=weight.device, dtype=weight.dtype)
    module.weight.data.copy_(weight.detach())
    module.requires_grad_(False)
    return module


def _nemotron_moe_module(layer: nn.Module) -> nn.Module | None:
    if getattr(layer, "block_type", None) != "moe":
        return None
    mixer = getattr(layer, "mixer", None)
    experts = getattr(mixer, "experts", None)
    if mixer is None or experts is None:
        return None
    if not isinstance(experts, nn.ModuleList):
        return None
    if not experts:
        return None
    first = experts[0]
    if not (hasattr(first, "up_proj") and hasattr(first, "down_proj")):
        return None
    return mixer


def _nemotron_moe_routed_inputs(
    layer: nn.Module,
    hidden: torch.Tensor,
    plan,
    captured_kwargs: dict,
) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    target_device = hidden.device
    for tensor in list(layer.parameters(recurse=True)) + list(layer.buffers(recurse=True)):
        if tensor.device.type != "meta":
            target_device = tensor.device
            break
    if hidden.device != target_device:
        hidden = hidden.to(target_device)
    kwargs = {key: _move_tensors_to(value, target_device) for key, value in dict(captured_kwargs).items()}
    kwargs = _filter_kwargs(layer.forward, kwargs)
    # Nemotron-H MoE blocks apply block RMSNorm before routing.  The direct
    # collector mirrors that path and then stops before expert computation.
    normed = layer.norm(hidden.to(dtype=layer.norm.weight.dtype))
    mixer = layer.mixer
    topk_indices, _topk_weights = mixer.gate(normed)
    flat = normed.view(-1, normed.shape[-1])
    flat = mixer.fc1_latent_proj(flat)
    return mixer, flat, topk_indices


def _expert_input_for_index(
    flat_hidden: torch.Tensor,
    topk_indices: torch.Tensor,
    expert_idx: int,
    num_experts: int,
) -> torch.Tensor:
    expert_mask = torch.nn.functional.one_hot(topk_indices, num_classes=num_experts)
    expert_mask = expert_mask.permute(2, 0, 1)
    token_indices, _weight_indices = torch.where(expert_mask[expert_idx])
    if token_indices.numel() == 0:
        return torch.zeros(
            (1, flat_hidden.shape[-1]),
            device=flat_hidden.device,
            dtype=flat_hidden.dtype,
        )
    return flat_hidden[token_indices]


def _expert_inputs_for_range(
    flat_hidden: torch.Tensor,
    topk_indices: torch.Tensor,
    expert_range: range,
) -> dict[int, torch.Tensor]:
    """Route token rows to a contiguous expert chunk without per-expert one-hot tensors."""
    rows: dict[int, torch.Tensor] = {}
    start = expert_range.start
    end = expert_range.stop
    flat_topk = topk_indices.reshape(-1).to(device=flat_hidden.device, dtype=torch.long)
    topk_width = max(1, flat_topk.numel() // max(1, flat_hidden.shape[0]))
    token_ids = torch.arange(flat_hidden.shape[0], device=flat_hidden.device).repeat_interleave(topk_width)
    mask = (flat_topk >= start) & (flat_topk < end)
    if mask.any():
        selected_experts = flat_topk[mask]
        selected_tokens = token_ids[mask]
        order = torch.argsort(selected_experts)
        selected_experts = selected_experts[order]
        selected_tokens = selected_tokens[order]
        unique_experts, counts = torch.unique_consecutive(selected_experts, return_counts=True)
        offset = 0
        for expert_tensor, count_tensor in zip(unique_experts.tolist(), counts.tolist()):
            tokens = selected_tokens[offset : offset + count_tensor]
            rows[int(expert_tensor)] = flat_hidden.index_select(0, tokens)
            offset += count_tensor
    for expert_idx in expert_range:
        if expert_idx not in rows:
            rows[expert_idx] = torch.zeros(
                (1, flat_hidden.shape[-1]),
                device=flat_hidden.device,
                dtype=flat_hidden.dtype,
            )
    return rows


def _update_absmax_(target: torch.Tensor, x: torch.Tensor) -> None:
    if x.numel() == 0:
        return
    flat = x.reshape(-1, x.shape[-1]).detach().abs().float().amax(dim=0)
    target.copy_(torch.maximum(target.to(flat.device), flat))


@torch.no_grad()
def _quantize_nemotron_moe_experts_direct(
    layer: nn.Module,
    layer_idx: int,
    inps: torch.Tensor,
    plan,
    captured_kwargs: dict,
    config: MicroScopiQConfig,
    GPTQ,
    MXQuantizer,
) -> dict[str, Any]:
    mixer = _nemotron_moe_module(layer)
    if mixer is None:
        return {"num_quantizers": 0, "outlier_stats": [], "skipped": []}

    experts: nn.ModuleList = mixer.experts
    num_experts = len(experts)
    chunk_size = min(_moe_expert_group_size(), num_experts)
    mx_specs = _activation_mx_specs(config)
    outlier_stats: list[dict[str, int | str]] = []
    skipped: list[str] = []
    num_quantizers = 0
    num_activation_pre_hooks = 0

    def collect_raw_inputs(expert_range: range) -> dict[int, list[torch.Tensor]]:
        rows = {expert_idx: [] for expert_idx in expert_range}
        for sample_idx in range(config.nsamples):
            mixer_obj, flat_hidden, topk_indices = _nemotron_moe_routed_inputs(
                layer,
                inps[sample_idx].unsqueeze(0),
                plan,
                captured_kwargs,
            )
            routed = _expert_inputs_for_range(flat_hidden, topk_indices, expert_range)
            for expert_idx, routed_input in routed.items():
                rows[expert_idx].append(routed_input.detach())
        return rows

    for start in range(0, num_experts, chunk_size):
        end = min(start + chunk_size, num_experts)
        expert_range = range(start, end)
        print(
            f"layers.{layer_idx}.mixer.experts.{start}:{end}.direct_moe chunk_size={chunk_size}",
            flush=True,
        )

        # Up projection: collect raw routed latent inputs, fit SmoothQuant
        # scales, then accumulate the same post-prehook activation Hessian GPTQ
        # would see through the generic hook path.
        up_inputs = collect_raw_inputs(expert_range)
        for expert_idx in expert_range:
            module = experts[expert_idx].up_proj
            if config.activation_to_weight_smooth:
                act_max = torch.zeros(module.weight.shape[1], device=module.weight.device, dtype=torch.float32)
                for x in up_inputs[expert_idx]:
                    _update_absmax_(act_max, x.to(module.weight.device))
                _apply_activation_to_weight_smooth(module, act_max, config)
            if config.activation_quant or config.activation_to_weight_smooth:
                num_activation_pre_hooks += _ensure_activation_pre_hook(module, config)

        up_gptq: dict[int, Any] = {}
        up_modules: dict[int, nn.Module] = {}
        for expert_idx in expert_range:
            module = experts[expert_idx].up_proj
            gptq = GPTQ(module)
            gptq.quantizer = MXQuantizer()
            _configure_quantizer(gptq.quantizer, config)
            for x in up_inputs[expert_idx]:
                x_pre = _prepare_micro_linear_input(module, x.to(module.weight.device), config, mx_specs)
                _gptq_add_batch(gptq, x_pre.detach())
            up_gptq[expert_idx] = gptq
            up_modules[expert_idx] = module

        runnable = [
            (f"layers.{layer_idx}.mixer.experts.{expert_idx}.up_proj", up_gptq[expert_idx])
            for expert_idx in expert_range
            if getattr(up_gptq[expert_idx], "nsamples", 0) > 0
        ]
        for full_name, stats in _run_fasterquant_many(runnable, config):
            expert_idx = int(full_name.split(".experts.", 1)[1].split(".", 1)[0])
            outlier_stats.append(stats)
            num_quantizers += 1
            up_gptq[expert_idx].free()
        for expert_idx, gptq in up_gptq.items():
            if getattr(gptq, "H", None) is not None:
                skipped.append(f"layers.{layer_idx}.mixer.experts.{expert_idx}.up_proj")
                gptq.free()

        # Down projection: after up weights are quantized, recompute routed
        # expert hidden states directly and repeat the same scale/Hessian path.
        down_inputs: dict[int, list[torch.Tensor]] = {expert_idx: [] for expert_idx in expert_range}
        for sample_idx in range(config.nsamples):
            mixer_obj, flat_hidden, topk_indices = _nemotron_moe_routed_inputs(
                layer,
                inps[sample_idx].unsqueeze(0),
                plan,
                captured_kwargs,
            )
            routed = _expert_inputs_for_range(flat_hidden, topk_indices, expert_range)
            for expert_idx, raw in routed.items():
                expert = mixer_obj.experts[expert_idx]
                raw = raw.to(expert.up_proj.weight.device)
                down_inputs[expert_idx].append(expert.act_fn(expert.up_proj(raw)).detach())

        for expert_idx in expert_range:
            module = experts[expert_idx].down_proj
            if config.activation_to_weight_smooth:
                act_max = torch.zeros(module.weight.shape[1], device=module.weight.device, dtype=torch.float32)
                for x in down_inputs[expert_idx]:
                    _update_absmax_(act_max, x.to(module.weight.device))
                _apply_activation_to_weight_smooth(module, act_max, config)
            if config.activation_quant or config.activation_to_weight_smooth:
                num_activation_pre_hooks += _ensure_activation_pre_hook(module, config)

        down_gptq: dict[int, Any] = {}
        down_modules: dict[int, nn.Module] = {}
        for expert_idx in expert_range:
            module = experts[expert_idx].down_proj
            gptq = GPTQ(module)
            gptq.quantizer = MXQuantizer()
            _configure_quantizer(gptq.quantizer, config)
            for x in down_inputs[expert_idx]:
                x_pre = _prepare_micro_linear_input(module, x.to(module.weight.device), config, mx_specs)
                _gptq_add_batch(gptq, x_pre.detach())
            down_gptq[expert_idx] = gptq
            down_modules[expert_idx] = module

        runnable = [
            (f"layers.{layer_idx}.mixer.experts.{expert_idx}.down_proj", down_gptq[expert_idx])
            for expert_idx in expert_range
            if getattr(down_gptq[expert_idx], "nsamples", 0) > 0
        ]
        for full_name, stats in _run_fasterquant_many(runnable, config):
            expert_idx = int(full_name.split(".experts.", 1)[1].split(".", 1)[0])
            outlier_stats.append(stats)
            num_quantizers += 1
            down_gptq[expert_idx].free()
        for expert_idx, gptq in down_gptq.items():
            if getattr(gptq, "H", None) is not None:
                skipped.append(f"layers.{layer_idx}.mixer.experts.{expert_idx}.down_proj")
                gptq.free()

    return {
        "num_quantizers": num_quantizers,
        "num_activation_wrappers": num_activation_pre_hooks,
        "outlier_stats": outlier_stats,
        "skipped": skipped,
        "chunk_size": chunk_size,
    }


@torch.no_grad()
def _quantize_qwen_packed_experts(
    layer: nn.Module,
    layer_idx: int,
    inps: torch.Tensor,
    plan,
    captured_kwargs: dict,
    config: MicroScopiQConfig,
    GPTQ,
    MXQuantizer,
) -> dict[str, Any]:
    experts = _qwen_packed_experts_module(layer)
    if experts is None:
        return {
            "num_quantizers": 0,
            "num_activation_wrappers": 0,
            "outlier_stats": [],
            "skipped": [],
        }

    num_activation_wrappers = _ensure_qwen_packed_expert_forward(experts, config)
    num_experts = int(getattr(experts, "num_experts", experts.gate_up_proj.shape[0]))
    chunk_size = _moe_expert_group_size()
    parallel_devices = _parallel_devices(param_device := next(
        (torch.device(t.device) for t in (experts.gate_up_proj, experts.down_proj) if torch.is_tensor(t)),
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    ))
    outlier_stats: list[dict[str, int | str]] = []
    skipped: list[str] = []
    num_quantizers = 0

    for proj_name, collector_attr in (
        ("gate_up_proj", "_micro_gate_up_collectors"),
        ("down_proj", "_micro_down_collectors"),
    ):
        param = getattr(experts, proj_name)
        other_attr = "_micro_down_collectors" if collector_attr == "_micro_gate_up_collectors" else "_micro_gate_up_collectors"
        for start in range(0, num_experts, chunk_size):
            end = min(start + chunk_size, num_experts)
            collectors = {}
            for expert_idx in range(start, end):
                qdev = parallel_devices[(expert_idx - start) % len(parallel_devices)]
                module = _temporary_linear_from_weight(param[expert_idx].detach().to(qdev))
                gptq = GPTQ(module)
                gptq.quantizer = MXQuantizer()
                _configure_quantizer(gptq.quantizer, config)
                collectors[expert_idx] = gptq

            setattr(experts, collector_attr, collectors)
            setattr(experts, other_attr, None)
            for sample_idx in range(config.nsamples):
                _call_layer(layer, inps[sample_idx].unsqueeze(0), plan, captured_kwargs)
            setattr(experts, collector_attr, None)

            runnable: list[tuple[str, Any]] = []
            runnable_experts: dict[str, int] = {}
            for expert_idx, gptq in collectors.items():
                name = f"layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}"
                if getattr(gptq, "nsamples", 0) <= 0:
                    skipped.append(name)
                    gptq.free()
                    continue
                runnable.append((name, gptq))
                runnable_experts[name] = expert_idx

            if _packed_process_parallel_enabled() and len(set(parallel_devices)) > 1:
                process_results = _run_fasterquant_process_many(runnable, config, parallel_devices)
                for name, quantized, stats in process_results:
                    expert_idx = runnable_experts[name]
                    param.data[expert_idx].copy_(quantized.to(device=param.device, dtype=param.dtype))
                    outlier_stats.append(stats)
                    num_quantizers += 1
            else:
                for name, stats in _run_fasterquant_many(runnable, config):
                    expert_idx = runnable_experts[name]
                    gptq = collectors[expert_idx]
                    param.data[expert_idx].copy_(gptq.layer.weight.data.to(device=param.device, dtype=param.dtype))
                    outlier_stats.append(stats)
                    num_quantizers += 1
                    gptq.free()
            experts._micro_packed_quantized = True
            experts._micro_packed_tensor_attrs = ("gate_up_proj", "down_proj")

    return {
        "num_quantizers": num_quantizers,
        "num_activation_wrappers": num_activation_wrappers,
        "outlier_stats": outlier_stats,
        "skipped": skipped,
    }


@torch.no_grad()
def _collect_subset_activation_max(
    layer: nn.Module,
    subset: dict[str, nn.Module],
    inps: torch.Tensor,
    plan,
    captured_kwargs: dict,
    nsamples: int,
) -> dict[str, torch.Tensor]:
    act_max = {
        name: torch.zeros(module.weight.shape[1], device=module.weight.device, dtype=torch.float32)
        for name, module in subset.items()
        if module.weight.ndim == 2
    }
    handles = []

    def add_hook(layer_name):
        def hook(_, inp, _out):
            if layer_name not in act_max or not inp or not torch.is_tensor(inp[0]):
                return
            x = inp[0].detach()
            if x.shape[-1] != act_max[layer_name].numel():
                return
            flat = x.reshape(-1, x.shape[-1]).abs().float().amax(dim=0)
            act_max[layer_name] = torch.maximum(act_max[layer_name].to(flat.device), flat)

        return hook

    for name, module in subset.items():
        if name in act_max:
            handles.append(module.register_forward_hook(add_hook(name)))
    try:
        for sample_idx in range(nsamples):
            _call_layer(layer, inps[sample_idx].unsqueeze(0), plan, captured_kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return act_max


class _Catcher(nn.Module):
    def __init__(self, module, inps, cache):
        super().__init__()
        self.module = module
        self.inps = inps
        self.cache = cache

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            module = self._modules.get("module")
            if module is not None and hasattr(module, name):
                return getattr(module, name)
            raise

    def forward(self, inp, **kwargs):
        self.inps[self.cache["i"]] = inp.detach()
        self.cache["i"] += 1
        self.cache["kwargs"] = _detach_kwargs(kwargs)
        raise ValueError


def _call_layer(layer, hidden, plan, captured_kwargs):
    target_device = hidden.device
    for tensor in list(layer.parameters(recurse=True)) + list(layer.buffers(recurse=True)):
        if tensor.device.type != "meta":
            target_device = tensor.device
            break
    if hidden.device != target_device:
        hidden = hidden.to(target_device)
    kwargs = dict(captured_kwargs)
    kwargs = {key: _move_tensors_to(value, target_device) for key, value in kwargs.items()}
    if plan.kind == "nemotron_h":
        block_type = getattr(layer, "block_type", "")
        kwargs = {}
        if block_type == "attention":
            # Nemotron attention implementations are causal when mask is None.
            kwargs["attention_mask"] = None
        elif block_type == "mamba":
            kwargs["attention_mask"] = None
        else:
            kwargs["attention_mask"] = None
    kwargs = _filter_kwargs(layer.forward, kwargs)
    out = layer(hidden, **kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


def _move_preface(model, plan, dev):
    moved = []
    emb = input_embedding_module(model, plan)
    mods = [emb, maybe_module(plan.base, "norm"), maybe_module(plan.base, "norm_f")]
    if not _has_multi_cuda_device_map(model):
        mods.append(maybe_module(plan.base, "rotary_emb"))
    for mod in mods:
        if mod is not None:
            move_if_module(mod, dev)
            moved.append(mod)
    return moved


@torch.no_grad()
def _collect_first_layer_inputs(model, plan, dataloader, dev, nsamples: int, seqlen: int):
    dtype = next(iter(model.parameters())).dtype
    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(model.config, "text_config", None), "hidden_size", None)
    if hidden_size is None:
        raise ValueError("Cannot infer hidden_size for MicroScopiQ calibration")

    inps = torch.zeros((nsamples, seqlen, hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0, "kwargs": {}}
    moved = _move_preface(model, plan, dev)
    plan.layers[0] = plan.layers[0].to(dev)
    plan.layers[0] = _Catcher(plan.layers[0], inps, cache)
    try:
        for batch in dataloader:
            if cache["i"] >= nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    finally:
        plan.layers[0] = plan.layers[0].module
        plan.layers[0] = plan.layers[0].cpu()
        for mod in moved:
            restore_if_module(mod)
        torch.cuda.empty_cache()
    if cache["i"] != nsamples:
        raise RuntimeError(f"Collected {cache['i']} calibration samples, expected {nsamples}")
    return inps, cache["kwargs"]


def _configure_quantizer(quantizer, config: MicroScopiQConfig):
    quantizer.configure(
        inlier_scale_bits=config.inlier_scale_bits,
        outlier_scale_bits=config.outlier_scale_bits,
        inlier_elem_format=config.inlier_elem_format,
        outlier_elem_format=config.outlier_elem_format,
        shared_exp_method=config.shared_exp_method,
        std_dev=config.std_dev,
        axes=list(config.axes),
        block_size=config.block_size,
        round=config.round,
        flush_fp32_subnorms=config.flush_fp32_subnorms,
        custom_cuda=config.custom_cuda,
    )


@torch.no_grad()
def apply_microscopiq(model: torch.nn.Module, model_id: str, config: MicroScopiQConfig, *, device: str = "cuda:0", seed: int = 0) -> dict:
    """Apply MicroScopiQ GPTQ/MX while keeping the original quant math intact."""
    _install_paths()
    from gptq import GPTQ
    from utils.modelutils import find_layers
    from utils.quant import MXQuantizer
    import utils.data_utils as data_utils

    dev = torch.device(device)
    plan = transformer_plan(model)
    model.seqlen = config.seqlen
    model.config.use_cache = False
    data_utils.token_auth_kwargs_data = {}
    if config.dataset in {"pg19_fineweb", "pgfw"}:
        dataloader, _ = _get_pg19_fineweb_loader(
            nsamples=config.nsamples,
            seed=seed,
            seqlen=config.seqlen,
            model_id=model_id,
        )
    else:
        dataloader, _ = data_utils.get_loaders(
            config.dataset,
            nsamples=config.nsamples,
            seed=seed,
            model=model_id,
            seqlen=config.seqlen,
        )

    t0 = time.time()
    inps, captured_kwargs = _collect_first_layer_inputs(
        model,
        plan,
        dataloader,
        dev,
        config.nsamples,
        config.seqlen,
    )
    outs = torch.zeros_like(inps)
    quantizers = {}
    skipped_control_linears: list[str] = []
    outlier_stats: list[dict[str, int | str]] = []
    smooth_stats: list[dict[str, float | str]] = []
    num_activation_pre_hooks = 0
    num_packed_expert_quantizers = 0
    num_packed_activation_wrappers = 0
    packed_expert_skipped: list[str] = []
    num_nemotron_direct_quantizers = 0
    num_nemotron_direct_activation_wrappers = 0
    nemotron_direct_skipped: list[str] = []
    nemotron_direct_chunks: list[dict[str, int]] = []
    parallel_devices = _parallel_devices(dev)
    use_nemotron_direct_moe = _nemotron_direct_moe_enabled() and plan.kind == "nemotron_h"

    for layer_idx, layer in enumerate(plan.layers):
        _remove_accelerate_hooks(layer)
        layer = layer.to(dev)
        full_raw = find_layers(layer)
        skipped_control_linears.extend(
            f"layers.{layer_idx}.{name}" for name in full_raw if _is_control_linear(name)
        )
        full = _quantizable_layers(full_raw)
        direct_moe_layer = (
            use_nemotron_direct_moe
            and getattr(layer, "block_type", None) == "moe"
            and _nemotron_moe_module(layer) is not None
        )
        if direct_moe_layer:
            full = {
                name: module
                for name, module in full.items()
                if not _is_nemotron_routed_expert_linear_name(name)
            }
        sequential = _true_sequential_groups(full) if config.true_sequential else [list(full.keys())]
        for names in sequential:
            subset = {name: full[name] for name in names}
            act_max = {}
            if config.activation_to_weight_smooth:
                act_max = _collect_subset_activation_max(
                    layer,
                    subset,
                    inps,
                    plan,
                    captured_kwargs,
                    config.nsamples,
                )
            for name, module in subset.items():
                if config.activation_to_weight_smooth and name in act_max:
                    scale = _apply_activation_to_weight_smooth(module, act_max[name], config)
                    smooth_stats.append(
                        {
                            "layer": f"layers.{layer_idx}.{name}",
                            "scale_min": float(scale.min().item()),
                            "scale_max": float(scale.max().item()),
                            "scale_mean": float(scale.mean().item()),
                        }
                    )
                if config.activation_quant or config.activation_to_weight_smooth:
                    num_activation_pre_hooks += _ensure_activation_pre_hook(module, config)

            gptq = {}
            for qidx, (name, module) in enumerate(subset.items()):
                qdev = parallel_devices[qidx % len(parallel_devices)]
                gptq_module = module if qdev == _module_device(module) else _temporary_linear_from_weight(module.weight.detach().to(qdev))
                gptq[name] = GPTQ(gptq_module)
                gptq[name].quantizer = MXQuantizer()
                _configure_quantizer(gptq[name].quantizer, config)

            handles = []
            for name, module in subset.items():
                def add_batch(layer_name):
                    def hook(_, inp, out):
                        _gptq_add_batch(gptq[layer_name], inp[0].detach())
                    return hook
                handles.append(module.register_forward_hook(add_batch(name)))

            for sample_idx in range(config.nsamples):
                outs[sample_idx] = _call_layer(
                    layer,
                    inps[sample_idx].unsqueeze(0),
                    plan,
                    captured_kwargs,
                )
            for handle in handles:
                handle.remove()

            runnable = [(f"layers.{layer_idx}.{name}", gptq[name]) for name in subset]
            routed_expert_group = all(_routed_expert_prefix(name) is not None for name in subset)
            if _packed_process_parallel_enabled() and routed_expert_group and len(set(parallel_devices)) > 1:
                process_results = _run_fasterquant_process_many(runnable, config, parallel_devices)
                for full_name, quantized, stats in process_results:
                    name = full_name.split(f"layers.{layer_idx}.", 1)[1]
                    module = subset[name]
                    module.weight.data.copy_(quantized.to(device=module.weight.device, dtype=module.weight.dtype))
                    outlier_stats.append(stats)
                    quantizers[full_name] = gptq[name].quantizer
            else:
                for full_name, stats in _run_fasterquant_many(runnable, config):
                    name = full_name.split(f"layers.{layer_idx}.", 1)[1]
                    module = subset[name]
                    module.weight.data.copy_(gptq[name].layer.weight.data.to(device=module.weight.device, dtype=module.weight.dtype))
                    outlier_stats.append(stats)
                    quantizers[full_name] = gptq[name].quantizer
                    gptq[name].free()

        if direct_moe_layer:
            direct_result = _quantize_nemotron_moe_experts_direct(
                layer,
                layer_idx,
                inps,
                plan,
                captured_kwargs,
                config,
                GPTQ,
                MXQuantizer,
            )
            num_nemotron_direct_quantizers += direct_result["num_quantizers"]
            num_nemotron_direct_activation_wrappers += direct_result.get("num_activation_wrappers", 0)
            nemotron_direct_skipped.extend(direct_result["skipped"])
            nemotron_direct_chunks.append(
                {
                    "layer_idx": layer_idx,
                    "chunk_size": int(direct_result.get("chunk_size", 0)),
                    "num_quantizers": int(direct_result["num_quantizers"]),
                }
            )
            outlier_stats.extend(direct_result["outlier_stats"])

        packed_result = _quantize_qwen_packed_experts(
            layer,
            layer_idx,
            inps,
            plan,
            captured_kwargs,
            config,
            GPTQ,
            MXQuantizer,
        )
        num_packed_expert_quantizers += packed_result["num_quantizers"]
        num_packed_activation_wrappers += packed_result["num_activation_wrappers"]
        packed_expert_skipped.extend(packed_result["skipped"])
        outlier_stats.extend(packed_result["outlier_stats"])

        for sample_idx in range(config.nsamples):
            outs[sample_idx] = _call_layer(
                layer,
                inps[sample_idx].unsqueeze(0),
                plan,
                captured_kwargs,
            )
        plan.layers[layer_idx] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    return {
        "method": "microscopiq",
        "method_label": (
            f"MicroScopiQ_GPTQ_MX_{config.inlier_elem_format}_"
            f"{config.outlier_elem_format}_b{config.block_size}_std{config.std_dev:g}_"
            f"A{config.activation_elem_format}_b{config.activation_block_size}_"
            f"smooth{int(config.activation_to_weight_smooth)}a{config.activation_smooth_alpha:g}"
        ),
        "quant_time_sec": round(time.time() - t0, 1),
        "config": asdict(config),
        "runtime_parallel_devices": [str(device) for device in parallel_devices],
        "runtime_moe_expert_group_size": _moe_expert_group_size(),
        "module_scope": linear_scope_summary(model),
        "num_quantizers": len(quantizers) + num_packed_expert_quantizers + num_nemotron_direct_quantizers,
        "num_standard_linear_quantizers": len(quantizers),
        "num_packed_expert_quantizers": num_packed_expert_quantizers,
        "num_nemotron_direct_moe_quantizers": num_nemotron_direct_quantizers,
        "nemotron_direct_moe_enabled": use_nemotron_direct_moe,
        "num_nemotron_direct_activation_wrappers": num_nemotron_direct_activation_wrappers,
        "nemotron_direct_moe_chunks": nemotron_direct_chunks[:128],
        "num_nemotron_direct_moe_skipped": len(nemotron_direct_skipped),
        "nemotron_direct_moe_skipped": nemotron_direct_skipped[:128],
        "packed_expert_note": (
            "Qwen3.5/3.6 packed MoE experts store routed expert weights as "
            "3D gate_up/down Parameters instead of nn.Linear modules. They are "
            "quantized by applying the same MicroScopiQ GPTQ/MX math to each "
            "expert slice and writing the quantized slice back into the packed tensor."
        ),
        "num_packed_activation_wrappers": num_packed_activation_wrappers,
        "packed_expert_skipped": packed_expert_skipped[:128],
        "num_packed_expert_skipped": len(packed_expert_skipped),
        "skipped_control_linears": skipped_control_linears[:128],
        "num_skipped_control_linears": len(skipped_control_linears),
        "num_outliers": sum(row["num_outliers"] for row in outlier_stats),
        "num_pruned_for_outlier_storage": sum(
            row["num_pruned_for_outlier_storage"] for row in outlier_stats
        ),
        "num_outlier_blocks": sum(row.get("num_outlier_blocks", 0) for row in outlier_stats),
        "num_outlier_blocks_total": sum(
            row.get("num_outlier_blocks_total", 0) for row in outlier_stats
        ),
        "outlier_block_rate_pct": (
            100.0
            * sum(row.get("num_outlier_blocks", 0) for row in outlier_stats)
            / max(1, sum(row.get("num_outlier_blocks_total", 0) for row in outlier_stats))
        ),
        "max_outliers_per_block": max(
            [row.get("max_outliers_per_block", 0) for row in outlier_stats] or [0]
        ),
        "outlier_storage_pruning_applied": True,
        "outlier_stats": outlier_stats[:128],
        "num_activation_quant_wrappers": num_activation_pre_hooks,
        "num_activation_pre_hooks": num_activation_pre_hooks,
        "activation_to_weight_smooth_stats": smooth_stats[:128],
        "num_activation_to_weight_smooth": len(smooth_stats),
        "activation_quant_note": (
            "Evaluation uses forward pre-hooks for Linear inputs: optional "
            "activation-to-weight smoothing x/s with W*s, then runtime fake quantization "
            "for activations: "
            f"MX-{config.activation_elem_format}, block_size={config.activation_block_size}, "
            f"axes={list(config.activation_axes)}. Weights remain MicroScopiQ GPTQ "
            f"{config.inlier_elem_format}/{config.outlier_elem_format}."
        ),
        "outlier_storage_note": (
            "MicroScopiQ GPTQ keeps an outlier count per block and zeros the same "
            "number of least-important quantized weights for outlier-storage budget. "
            "Counts are reported here; quantization math is unchanged."
        ),
        "algorithm_note": (
            "MicroScopiQ GPTQ/MX quantizer and fasterquant math are unchanged; "
            "model traversal and MoE/linear-attention layer ordering are framework-owned."
        ),
    }
