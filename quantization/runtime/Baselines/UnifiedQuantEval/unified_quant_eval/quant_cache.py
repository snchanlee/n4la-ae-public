from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn

from .methods import M2XFPConfig, NVM2XFPConfig, MicroScopiQConfig
from .methods.m2xfp import NVM2XFPQuantConfig
from .paths import M2XFP_ROOT, require_external_source


CACHE_VERSION = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cache_file(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix:
        return path
    return path / "quant_cache.pt"


def _meta_file(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix:
        return path.with_suffix(".json")
    return path / "quant_cache_meta.json"


def _artifact_dir(path: str | Path) -> Path:
    path = Path(path)
    return path.parent if path.suffix else path


def _as_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu")


def _get_submodule(root: nn.Module, name: str) -> nn.Module:
    mod = root
    if not name:
        return mod
    for part in name.split("."):
        if part.isdigit() and isinstance(mod, (nn.ModuleList, nn.Sequential)):
            mod = mod[int(part)]
        else:
            mod = getattr(mod, part)
    return mod


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = _get_submodule(root, ".".join(parts[:-1])) if len(parts) > 1 else root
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


def _module_dtype(module: nn.Module) -> torch.dtype:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if tensor.device.type != "meta":
            return tensor.dtype
    return torch.bfloat16


def _method_family(method: str) -> str:
    if method in {"m2xfp", "nv_m2xfp"}:
        return "m2xfp"
    if method.startswith("microscopiq"):
        return "microscopiq"
    raise ValueError(f"Quant cache is not supported for method: {method}")


def _config_dict(config: Any) -> dict:
    if config is None:
        return {}
    if hasattr(config, "__dataclass_fields__"):
        return asdict(config)
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(f"Unsupported config object: {type(config)!r}")


def _collect_m2xfp_modules(model: nn.Module) -> list[str]:
    names = []
    for name, module in model.named_modules():
        if type(module).__name__ == "QuantLinear" and hasattr(module, "weight"):
            names.append(name)
    return names


def _collect_microscopiq_modules(model: nn.Module) -> list[str]:
    names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and getattr(module, "_micro_activation_pre_hooked", False):
            names.append(name)
    return names


def _collect_module_tensors(model: nn.Module, module_names: list[str]) -> dict[str, dict[str, torch.Tensor]]:
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    for name in module_names:
        module = _get_submodule(model, name)
        row = {}
        weight = getattr(module, "weight", None)
        if torch.is_tensor(weight):
            row["weight"] = _as_cpu(weight)
        bias = getattr(module, "bias", None)
        if torch.is_tensor(bias):
            row["bias"] = _as_cpu(bias)
        tensors[name] = row
    return tensors


def _collect_m2xfp_packed_tensors(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if not getattr(module, "_m2xfp_packed_quantized", False):
            continue
        attrs = getattr(module, "_m2xfp_packed_tensor_attrs", ())
        row = {}
        for attr in attrs:
            value = getattr(module, attr, None)
            if torch.is_tensor(value):
                row[attr] = _as_cpu(value)
        if row:
            tensors[name] = row
    return tensors


def _collect_smooth_scales(model: nn.Module, module_names: list[str]) -> dict[str, torch.Tensor]:
    scales = {}
    for name in module_names:
        module = _get_submodule(model, name)
        scale = getattr(module, "_micro_activation_smooth_scale", None)
        if torch.is_tensor(scale):
            scales[name] = _as_cpu(scale)
    return scales


def _collect_microscopiq_packed_tensors(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if not getattr(module, "_micro_packed_quantized", False):
            continue
        attrs = getattr(module, "_micro_packed_tensor_attrs", ())
        row = {}
        for attr in attrs:
            value = getattr(module, attr, None)
            if torch.is_tensor(value):
                row[attr] = _as_cpu(value)
        if row:
            tensors[name] = row
    return tensors


class CachedM2XFPLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        config: M2XFPConfig | NVM2XFPConfig,
        *,
        method: str = "m2xfp",
    ):
        super().__init__()
        if method == "nv_m2xfp":
            self.quant_config = NVM2XFPQuantConfig(config)
        else:
            if str(M2XFP_ROOT) not in sys.path:
                sys.path.insert(0, str(M2XFP_ROOT))
            from mxq.quantize.quant_func import QuantConfig

            self.quant_config = QuantConfig(
                w_bit=config.w_bit,
                w_mode=config.w_mode,
                a_bit=config.a_bit,
                a_mode=config.a_mode,
                group_size=config.group_size,
            )
            from .methods.m2xfp import _set_activation_backend

            _set_activation_backend(self.quant_config, config)
        self._sms_grouped_activation_key = (
            method,
            config.a_bit,
            config.a_mode,
            config.group_size,
            getattr(config, "activation_backend", "torch"),
        )
        self.register_buffer("weight", weight.detach())
        self.register_buffer("bias", bias.detach() if bias is not None else None)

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


def _m2xfp_config(data: dict) -> M2XFPConfig:
    return M2XFPConfig(
        w_bit=int(data.get("w_bit", 4)),
        w_mode=data.get("w_mode", "mxes"),
        a_bit=int(data.get("a_bit", 4)),
        a_mode=data.get("a_mode", "mxem"),
        group_size=int(data.get("group_size", 32)),
        activation_backend=data.get("activation_backend", "torch"),
    )


def _nv_m2xfp_config(data: dict) -> NVM2XFPConfig:
    return NVM2XFPConfig(
        w_bit=int(data.get("w_bit", 4)),
        w_mode=data.get("w_mode", "mxes"),
        a_bit=int(data.get("a_bit", 4)),
        a_mode=data.get("a_mode", "mxem"),
        group_size=int(data.get("group_size", 16)),
        scale_format=data.get("scale_format", "e4m3_scale2"),
    )


def _microscopiq_config(data: dict) -> MicroScopiQConfig:
    data = dict(data)
    if "axes" in data:
        data["axes"] = tuple(data["axes"])
    if "activation_axes" in data:
        data["activation_axes"] = tuple(data["activation_axes"])
    return MicroScopiQConfig(**data)


def save_quant_cache(
    path: str | Path,
    *,
    model: nn.Module,
    method: str,
    model_id: str,
    input_kind: str,
    checkpoint: str | None,
    source_kind: str,
    config: Any,
    quantization: dict,
) -> Path:
    family = _method_family(method)
    if family == "m2xfp":
        module_names = _collect_m2xfp_modules(model)
        smooth_scales = {}
        packed_tensors = _collect_m2xfp_packed_tensors(model)
    else:
        module_names = _collect_microscopiq_modules(model)
        smooth_scales = _collect_smooth_scales(model, module_names)
        packed_tensors = _collect_microscopiq_packed_tensors(model)

    cache = {
        "cache_version": CACHE_VERSION,
        "created_at_utc": now_iso(),
        "method": method,
        "method_family": family,
        "model": model_id,
        "input_kind": input_kind,
        "checkpoint": checkpoint,
        "source_kind": source_kind,
        "config": _config_dict(config),
        "quantization": quantization,
        "module_names": module_names,
        "module_tensors": _collect_module_tensors(model, module_names),
        "packed_tensors": packed_tensors,
        "smooth_scales": smooth_scales,
        "note": (
            "Runtime quant cache stores already-quantized fake-dequant tensors "
            "and method metadata so later evaluations can skip quantization. "
            "It is not a compact hardware packed checkpoint."
        ),
    }
    out = _cache_file(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    torch.save(cache, tmp)
    tmp.replace(out)

    meta = {
        key: cache[key]
        for key in (
            "cache_version",
            "created_at_utc",
            "method",
            "method_family",
            "model",
            "input_kind",
            "checkpoint",
            "source_kind",
            "config",
            "note",
        )
    }
    meta["num_cached_modules"] = len(module_names)
    meta["num_cached_packed_tensor_modules"] = len(packed_tensors)
    meta["num_cached_packed_tensors"] = sum(len(row) for row in packed_tensors.values())
    meta["quantization"] = {
        key: value
        for key, value in quantization.items()
        if key
        in {
            "method",
            "method_variant",
            "method_label",
            "quant_time_sec",
            "num_quantizers",
            "num_packed_expert_tensors",
            "num_packed_expert_elements",
            "packed_expert_chunk_size",
            "num_outliers",
            "num_pruned_for_outlier_storage",
        }
    }
    meta_path = _meta_file(path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    _write_runtime_artifacts(_artifact_dir(path), meta)
    return out


def _shell_quote(value: str | None) -> str:
    if value is None:
        return "''"
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def _write_runtime_artifacts(path: Path, meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    cache_arg = "quant_cache.pt"
    method = str(meta["method"])
    model = str(meta["model"])
    input_kind = str(meta["input_kind"])
    checkpoint = meta.get("checkpoint")
    method_family = str(meta["method_family"])

    runtime_extra_flags = ""

    checkpoint_line = ""
    if checkpoint:
        checkpoint_line = f" \\\n  --checkpoint {_shell_quote(str(checkpoint))}"

    script = f"""#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${{ROOT:-}}" ]]; then
  ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
  while [[ "$ROOT" != "/" && ! -f "$ROOT/Baselines/UnifiedQuantEval/run.py" ]]; do
    ROOT="$(dirname "$ROOT")"
  done
  if [[ ! -f "$ROOT/Baselines/UnifiedQuantEval/run.py" ]]; then
    echo "Could not locate repository root; set ROOT=/path/to/qeams" >&2
    exit 1
  fi
fi
OUT="${{OUT:-$(pwd)/eval_results}}"
mkdir -p "$OUT"

python "$ROOT/Baselines/UnifiedQuantEval/run.py" \\
  --method {_shell_quote(method)} \\
  --model {_shell_quote(model)} \\
  --input_kind {_shell_quote(input_kind)}{checkpoint_line} \\
  --dtype bf16 \\
  --device_map "${{DEVICE_MAP:-auto}}" \\
  --quant_cache_load "$(dirname "${{BASH_SOURCE[0]}}")/{cache_arg}" \\
  --output_dir "$OUT" \\
  --wiki --c4 --acc \\
  --ppl_batch "${{PPL_BATCH:-auto}}" \\
  --ppl_max_batch_size "${{PPL_MAX_BATCH_SIZE:-16}}" \\
  --acc_batch "${{ACC_BATCH:-auto}}" \\
  --acc_max_batch_size "${{ACC_MAX_BATCH_SIZE:-16}}" \\
  --hw_artifact_save "$OUT/hw_artifact"{runtime_extra_flags}
"""
    run_path = path / "run_eval.sh"
    run_path.write_text(script, encoding="utf-8")
    run_path.chmod(0o755)

    readme = f"""# UnifiedQuantEval Quant Cache

This directory stores the fake-quantized tensors that were actually evaluated,
plus metadata for reloading them without rerunning quantization.

- Method: `{method}`
- Model: `{model}`
- Input kind: `{input_kind}`
- Cache file: `{cache_arg}`
- Metadata: `quant_cache_meta.json`

Run `./run_eval.sh` from this directory to evaluate WikiText, C4, and AvgAcc
from the saved cache. MicroScopiQ caches replay the stored software activation
quantization configuration by default; hardware-proxy flags must be enabled
explicitly for separate RTL-aligned stress studies.

This is an executable software quant cache, not a compact bit-exact hardware
checkpoint unless a separate method-specific packed artifact is present.
"""
    (path / "README.md").write_text(readme, encoding="utf-8")


def load_quant_cache(path: str | Path) -> dict:
    cache_path = _cache_file(path)
    return torch.load(cache_path, map_location="cpu", weights_only=False)


def apply_quant_cache(model: nn.Module, cache: dict) -> dict:
    if cache.get("cache_version") != CACHE_VERSION:
        raise ValueError(f"Unsupported quant cache version: {cache.get('cache_version')}")
    family = cache["method_family"]
    if family == "m2xfp":
        _apply_m2xfp_cache(model, cache)
    elif family == "microscopiq":
        _apply_microscopiq_cache(model, cache)
    else:
        raise ValueError(f"Unsupported quant cache family: {family}")

    quant = dict(cache.get("quantization", {}))
    quant["loaded_from_quant_cache"] = True
    quant["quant_time_sec"] = 0.0
    quant["quant_cache_created_at_utc"] = cache.get("created_at_utc")
    quant["num_cached_modules"] = len(cache.get("module_names", []))
    return quant


def _apply_m2xfp_cache(model: nn.Module, cache: dict) -> None:
    from .methods.m2xfp import _ensure_qwen_packed_expert_forward, _set_activation_backend

    method = cache.get("method", "m2xfp")
    config = (
        _nv_m2xfp_config(cache.get("config", {}))
        if method == "nv_m2xfp"
        else _m2xfp_config(cache.get("config", {}))
    )
    if method == "nv_m2xfp":
        quant_config = NVM2XFPQuantConfig(config)
    else:
        root = require_external_source(M2XFP_ROOT, "M2XFP")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from mxq.quantize.quant_func import QuantConfig

        quant_config = QuantConfig(
            w_bit=config.w_bit,
            w_mode=config.w_mode,
            a_bit=config.a_bit,
            a_mode=config.a_mode,
            group_size=config.group_size,
        )
        _set_activation_backend(quant_config, config)
    tensors = cache["module_tensors"]
    for name in cache["module_names"]:
        original = _get_submodule(model, name)
        device = _module_device(original)
        dtype = _module_dtype(original)
        row = tensors[name]
        weight = row["weight"].to(device=device, dtype=dtype)
        bias = row.get("bias")
        if bias is not None:
            bias = bias.to(device=device, dtype=dtype)
        _set_submodule(
            model,
            name,
            CachedM2XFPLinear(weight, bias, config, method=method).to(device),
        )

    for module_name, row in cache.get("packed_tensors", {}).items():
        module = _get_submodule(model, module_name)
        for attr, tensor in row.items():
            target = getattr(module, attr, None)
            if not torch.is_tensor(target):
                continue
            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
        module._m2xfp_packed_quantized = True
        module._m2xfp_packed_tensor_attrs = tuple(row.keys())
        if {"gate_up_proj", "down_proj"}.issubset(row):
            _ensure_qwen_packed_expert_forward(module, quant_config)


def _apply_microscopiq_cache(model: nn.Module, cache: dict) -> None:
    from .methods.microscopiq import _ensure_activation_pre_hook, _ensure_qwen_packed_expert_forward, _set_smooth_scale

    config = _microscopiq_config(cache.get("config", {}))
    tensors = cache["module_tensors"]
    for name in cache["module_names"]:
        module = _get_submodule(model, name)
        row = tensors[name]
        weight = getattr(module, "weight", None)
        if torch.is_tensor(weight) and "weight" in row:
            weight.data.copy_(row["weight"].to(device=weight.device, dtype=weight.dtype))
        bias = getattr(module, "bias", None)
        if torch.is_tensor(bias) and "bias" in row:
            bias.data.copy_(row["bias"].to(device=bias.device, dtype=bias.dtype))

    for name, scale in cache.get("smooth_scales", {}).items():
        module = _get_submodule(model, name)
        _set_smooth_scale(module, scale)

    for module_name, row in cache.get("packed_tensors", {}).items():
        module = _get_submodule(model, module_name)
        for attr, tensor in row.items():
            target = getattr(module, attr, None)
            if torch.is_tensor(target):
                target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
        module._micro_packed_quantized = True
        module._micro_packed_tensor_attrs = tuple(row.keys())
        if {"gate_up_proj", "down_proj"}.issubset(row):
            _ensure_qwen_packed_expert_forward(module, config)

    for name in cache["module_names"]:
        module = _get_submodule(model, name)
        _ensure_activation_pre_hook(module, config)
