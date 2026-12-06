from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class TransformerPlan:
    base: torch.nn.Module
    layers: torch.nn.ModuleList | list[torch.nn.Module]
    kind: str


def _layers_from(obj: Any):
    layers = getattr(obj, "layers", None)
    if layers is not None:
        return layers
    decoder = getattr(obj, "decoder", None)
    if decoder is not None and getattr(decoder, "layers", None) is not None:
        return decoder.layers
    h = getattr(obj, "h", None)
    if h is not None:
        return h
    return None


def transformer_plan(model: torch.nn.Module) -> TransformerPlan:
    """Find the transformer block list for common HF causal LM families."""
    candidates = [
        ("model", getattr(model, "model", None)),
        ("backbone", getattr(model, "backbone", None)),
        ("transformer", getattr(model, "transformer", None)),
    ]
    for name, base in candidates:
        if base is None:
            continue
        layers = _layers_from(base)
        if layers is not None:
            cfg = getattr(model, "config", None)
            model_type = str(getattr(cfg, "model_type", "")).lower()
            if "nemotron_h" in model_type or "nemotron" in type(model).__name__.lower():
                return TransformerPlan(base=base, layers=layers, kind="nemotron_h")
            if "qwen" in model_type:
                return TransformerPlan(base=base, layers=layers, kind="qwen")
            if name == "transformer":
                return TransformerPlan(base=base, layers=layers, kind="gpt_like")
            return TransformerPlan(base=base, layers=layers, kind="llama_like")
    raise NotImplementedError(f"Cannot find transformer layers for {type(model)!r}")


def input_embedding_module(model: torch.nn.Module, plan: TransformerPlan):
    for obj in (plan.base, model):
        for name in ("embed_tokens", "embeddings", "wte", "word_embeddings"):
            mod = getattr(obj, name, None)
            if isinstance(mod, torch.nn.Module):
                return mod
    getter = getattr(model, "get_input_embeddings", None)
    if getter is not None:
        mod = getter()
        if isinstance(mod, torch.nn.Module):
            return mod
    return None


def maybe_module(obj: Any, name: str):
    mod = getattr(obj, name, None)
    return mod if isinstance(mod, torch.nn.Module) else None


def move_if_module(mod, device):
    if isinstance(mod, torch.nn.Module):
        mod.to(device)


def restore_if_module(mod):
    if isinstance(mod, torch.nn.Module):
        mod.cpu()


def linear_scope_summary(model: torch.nn.Module) -> dict:
    plan = transformer_plan(model)
    names = []
    for idx, layer in enumerate(plan.layers):
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                names.append(f"layers.{idx}.{name}")
    return {
        "kind": plan.kind,
        "num_transformer_layers": len(plan.layers),
        "num_linear_modules_in_transformer_layers": len(names),
        "linear_module_examples": names[:24],
        "scope_note": "Transformer block Linear modules only; embeddings/final norms/lm_head are excluded.",
    }


def get_input_device(model: torch.nn.Module) -> torch.device:
    emb_getter = getattr(model, "get_input_embeddings", None)
    if emb_getter is not None:
        emb = emb_getter()
        if emb is not None:
            for p in emb.parameters(recurse=False):
                if p.device.type != "meta":
                    return p.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_output_device(model: torch.nn.Module) -> torch.device:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for suffix in ("lm_head", "embed_out", "output", "score"):
            for name, dev in device_map.items():
                if name == suffix or name.endswith(f".{suffix}"):
                    if isinstance(dev, int):
                        return torch.device(f"cuda:{dev}")
                    if isinstance(dev, str) and dev not in {"cpu", "disk", "meta"}:
                        return torch.device(dev)
    for name, module in model.named_modules():
        if name == "lm_head" or name.endswith(".lm_head"):
            for p in module.parameters(recurse=False):
                if p.device.type != "meta":
                    return p.device
    return get_input_device(model)
