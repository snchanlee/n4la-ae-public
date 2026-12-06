"""Memory- and time-efficient loader that builds a model with packed
NVFP4 linears WITHOUT ever materializing the dense BF16 weights.

For very large models (70B, 120B) `_load_nvfp4_dequantized` spends
10–20 minutes in a single-thread Python loop dequantizing all linear
weights to BF16, only for those weights to be replaced again with
packed uint8 by `swap_linears_to_nvfp4_packed`. This module skips the
round-trip:

  1. Initialize the HF model on the `meta` device (no storage).
  2. Walk every `nn.Linear` and replace with `NVFP4PackedLinear`,
     materializing only the (packed_w + scale_fp8 + scale2) on the
     target device — never the BF16 dense form.
  3. For non-Linear params (norms, lm_head, embed_tokens), copy the
     BF16 values from `raw_pruned` (which already holds the
     channel-permuted post-prune values) directly to the target
     device. Tiny by comparison (≈ 1–2 GB on 70B).
  4. Dispatch the populated model across GPUs via accelerate.

Result: peak CPU RAM ≈ packed source size (35 GB for 70B,
60 GB for 120B). No 200 GB+ peak from dense BF16 dequantization.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

from .fp4 import BLOCK_SIZE
from .nvfp4 import (
    NVFP4_CODEBOOK,
    _quantize_scale_to_fp8,
    packed_weight_scale_key, packed_weight_scale2_key,
    dequantize_packed_fp4_weight,
    dequantize_scaled_fp8_weight,
    is_scaled_fp8_weight_tensor,
)
from .nvfp4_trainable import NVFP4PackedLinear, _NVFP4LinearFn
from .model import (
    _causal_lm_config,
    _find_layer_list_path,
    _resolve_dispatch_device_map,
    _set_attention_implementation,
)


def _low_host_mode(config, resolved):
    from .io import low_host_io_enabled
    if not low_host_io_enabled():
        return False
    if getattr(config, "model_type", None) != "llama":
        raise ValueError("Low-host I/O is qualified only for the explicit Llama extension")
    devices = list(resolved.values()) if isinstance(resolved, dict) else [resolved]
    if not devices or any(not str(device).startswith("cuda") for device in devices):
        raise ValueError("Low-host I/O forbids CPU/disk model offload")
    return True


def _initial_combined_scale(scale, scale2, low_host):
    # Preserve the legacy CPU FP32 operation even when source tensors were
    # streamed directly to CUDA. Only one linear's small scales visit CPU.
    if low_host:
        scale, scale2 = scale.cpu(), scale2.cpu()
    return (scale.float() * scale2.float()).contiguous()


def _get_module_by_name(model, dotted_name):
    cur = model
    if not dotted_name:
        return cur
    try:
        for part in dotted_name.split("."):
            if part.isdigit() and hasattr(cur, "__getitem__"):
                cur = cur[int(part)]
            else:
                cur = getattr(cur, part)
        return cur
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def _move_tree_to_device(obj, device):
    if torch.is_tensor(obj):
        if obj.device == device or obj.device.type == "meta":
            return obj
        return obj.to(device, non_blocking=True)
    if isinstance(obj, tuple):
        return tuple(_move_tree_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree_to_device(v, device) for k, v in obj.items()}
    return obj


def _attach_sms_device_hooks(model, resolved, label):
    """Attach lightweight per-block device-transfer hooks for SMS maps.

    The packed-native loader has already placed every mapped module on its
    target GPU. Calling accelerate.dispatch_model on 40k+ submodules is slow
    and can migrate tensors while installing hooks. For SMS' deterministic
    layer split, all we need is to move tensor args at mapped block entry
    points (embedding, each transformer layer, final norm/head).
    """
    if not isinstance(resolved, dict):
        return False
    layers_path, n_layers = _find_layer_list_path(model)
    if not layers_path or n_layers <= 0:
        return False
    if not all(f"{layers_path}.{i}" in resolved for i in range(n_layers)):
        return False

    hooks = []
    seen = set()
    for name, dev in resolved.items():
        if not name or name in seen:
            continue
        mod = _get_module_by_name(model, name)
        if mod is None:
            continue
        device = torch.device(dev)

        def _pre_hook(module, args, kwargs, target=device):
            return (
                _move_tree_to_device(args, target),
                _move_tree_to_device(kwargs, target),
            )

        hooks.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        seen.add(name)

    if not hooks:
        return False
    model.hf_device_map = dict(resolved)
    model._sms_device_hooks = hooks
    print(f"[{label}] SMS lightweight device hooks attached "
          f"({len(hooks)} modules across {len(set(resolved.values()))} devices).")
    return True


def _set_attr(model, dotted_name, new_module):
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def _build_key_remap(model, raw_pruned):
    """Return a dict mapping HF-model module names → checkpoint key prefix.

    Some upstream NVFP4 checkpoints (e.g. NemotronH) use `backbone.layers.X`
    while HF transformers uses `model.layers.X`. Detect the mismatch by
    checking if any model linear has a checkpoint counterpart with one of a
    set of known prefix swaps. Returns a dict where `model_key → ckpt_key`."""
    sample_linear = None
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            sample_linear = n; break
    if sample_linear is None:
        return {}
    direct_key = sample_linear + ".weight"
    if direct_key in raw_pruned:
        return {}
    for src_prefix, dst_prefix in [
        ("model.", "backbone."),
        ("backbone.", "model."),
        ("model.", "model.language_model."),
        ("model.", ""),
    ]:
        if not sample_linear.startswith(src_prefix):
            continue
        candidate = dst_prefix + sample_linear[len(src_prefix):] + ".weight"
        if candidate in raw_pruned:
            return {"src_prefix": src_prefix, "dst_prefix": dst_prefix}
    return {}


def _remap(name, remap):
    if not remap: return name
    sp, dp = remap["src_prefix"], remap["dst_prefix"]
    if name.startswith(sp):
        return dp + name[len(sp):]
    return name


def _mark_weight_owned(owned_keys, raw_pruned, wkey):
    owned_keys.add(wkey)
    for skey in (packed_weight_scale_key(wkey), packed_weight_scale2_key(wkey)):
        if skey in raw_pruned:
            owned_keys.add(skey)


def _dequant_weight_key(raw_pruned, wkey, target_dev, dtype):
    weight = raw_pruned[wkey]
    if weight.dtype == torch.uint8:
        skey = packed_weight_scale_key(wkey)
        if skey not in raw_pruned:
            return weight.to(target_dev).to(dtype)
        s2key = packed_weight_scale2_key(wkey)
        scale2_src = raw_pruned.get(s2key, torch.tensor(1.0, dtype=torch.float32))
        return dequantize_packed_fp4_weight(
            weight.to(target_dev),
            raw_pruned[skey].to(target_dev),
            scale2_src.to(target_dev),
            dtype=dtype,
        )
    if is_scaled_fp8_weight_tensor(weight) and packed_weight_scale_key(wkey) in raw_pruned:
        return dequantize_scaled_fp8_weight(
            weight.to(target_dev),
            raw_pruned[packed_weight_scale_key(wkey)].to(target_dev),
            dtype=dtype,
        )
    return weight.to(target_dev).to(dtype if weight.is_floating_point() else weight.dtype)


class FrozenNemotronHPackedExperts(nn.Module):
    """Packed NemotronH routed experts for the frozen-expert FT path.

    NemotronH-Super remote code exposes 512 routed experts as a ModuleList of
    tiny MLPs per MoE layer. When routed expert scales are intentionally
    frozen, keeping 40k NVFP4PackedLinear modules only adds Python/module and
    optimizer overhead. This module stores all experts as four compact tensors
    per layer while still propagating grad_x through the packed weights.
    """

    def __init__(self, up_packed, up_scale, down_packed, down_scale,
                 act_fn, dtype=torch.bfloat16, trainable_scales=False,
                 use_fp8_ste=False):
        super().__init__()
        self.register_buffer("up_packed", up_packed.contiguous(), persistent=False)
        self.register_buffer("down_packed", down_packed.contiguous(), persistent=False)
        if trainable_scales:
            # Keep per-expert scale Parameters to match the original
            # NVFP4PackedLinear optimizer/autograd behavior. A single giant
            # 3D Parameter makes indexed-view backward scatter into dense
            # layer-sized grads and is slower.
            self.up_scale = nn.ParameterList(
                [nn.Parameter(up_scale[e].contiguous())
                 for e in range(up_scale.shape[0])]
            )
            self.down_scale = nn.ParameterList(
                [nn.Parameter(down_scale[e].contiguous())
                 for e in range(down_scale.shape[0])]
            )
        else:
            self.register_buffer("up_scale", up_scale.contiguous(), persistent=False)
            self.register_buffer("down_scale", down_scale.contiguous(), persistent=False)
        self.register_buffer("_codebook_fp32", NVFP4_CODEBOOK.float().contiguous(),
                             persistent=False)
        self.act_fn = act_fn
        self.dtype_fwd = dtype
        self.num_experts = int(up_packed.shape[0])
        self.trainable_scales = bool(trainable_scales)
        self.use_fp8_ste = bool(use_fp8_ste)

    def _scale_for_kernel(self, scale):
        sc = scale.clamp(min=1e-6)
        if self.use_fp8_ste:
            sc_det = sc.detach()
            fp8, sc2 = _quantize_scale_to_fp8(sc_det)
            rounded = (fp8.float() * sc2.float()).reshape_as(sc)
            sc = sc + (rounded - sc).detach()
        return sc

    def _linear(self, x, packed, scale):
        return _NVFP4LinearFn.apply(
            x, packed, self._scale_for_kernel(scale), self._codebook_fp32,
            None,
        )

    def forward(self, hidden_states, topk_indices, topk_weights):
        final_hidden_states = torch.zeros_like(
            hidden_states, dtype=topk_weights.dtype
        )
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                topk_indices, num_classes=self.num_experts
            ).permute(2, 0, 1)
            expert_hit = torch.greater(
                expert_mask.sum(dim=(-1, -2)), 0
            ).nonzero().squeeze(-1)

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t.item())
            token_indices, weight_indices = torch.where(expert_mask[expert_idx])
            if token_indices.numel() == 0:
                continue
            expert_input = hidden_states[token_indices]
            hidden = self._linear(
                expert_input,
                self.up_packed[expert_idx],
                self.up_scale[expert_idx],
            )
            hidden = self.act_fn(hidden)
            expert_output = self._linear(
                hidden,
                self.down_packed[expert_idx],
                self.down_scale[expert_idx],
            )
            weighted = expert_output * topk_weights[
                token_indices, weight_indices
            ].unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, weighted)

        return final_hidden_states.to(hidden_states.dtype)

    def export_packed_state_items(self, prefix):
        for e in range(self.num_experts):
            for proj, packed, scale in (
                ("up_proj", self.up_packed, self.up_scale),
                ("down_proj", self.down_packed, self.down_scale),
            ):
                wkey = f"{prefix}.{e}.{proj}.weight"
                sc = scale[e].detach().float().clamp(min=1e-6)
                s_fp8, sc2 = _quantize_scale_to_fp8(sc)
                yield wkey, packed[e].detach().to(torch.uint8)
                yield packed_weight_scale_key(wkey), s_fp8
                yield packed_weight_scale2_key(wkey), sc2


def _is_nemotron_modulelist_expert_linear_name(name):
    parts = name.split(".")
    return (
        len(parts) >= 4
        and parts[-1] in {"up_proj", "down_proj"}
        and parts[-2].isdigit()
        and parts[-3] == "experts"
    )


def _load_frozen_nemotron_modulelist_experts(model, raw_pruned, remap, device_of,
                                            dtype, pruned_owned_keys, label,
                                            trainable_scales=False,
                                            use_fp8_ste=False):
    n_layers = 0
    n_slices = 0
    n_missing = 0

    for moe_name, moe_mod in list(model.named_modules()):
        experts = getattr(moe_mod, "experts", None)
        if not isinstance(experts, nn.ModuleList) or len(experts) == 0:
            continue
        first = experts[0]
        if not (hasattr(first, "up_proj") and hasattr(first, "down_proj")):
            continue

        experts_name = f"{moe_name}.experts"
        ckpt_prefix = _remap(experts_name, remap)
        n_experts = len(experts)
        first_up = f"{ckpt_prefix}.0.up_proj.weight"
        first_down = f"{ckpt_prefix}.0.down_proj.weight"
        if (
            first_up not in raw_pruned
            or first_down not in raw_pruned
            or raw_pruned[first_up].dtype != torch.uint8
            or raw_pruned[first_down].dtype != torch.uint8
        ):
            continue

        target_dev = torch.device(device_of(experts_name))
        up_packed = up_scale = down_packed = down_scale = fused = None
        try:
            up0 = raw_pruned[first_up]
            down0 = raw_pruned[first_down]
            up_s0 = raw_pruned[packed_weight_scale_key(first_up)]
            down_s0 = raw_pruned[packed_weight_scale_key(first_down)]

            up_packed = torch.empty(
                (n_experts, *tuple(up0.shape)), dtype=torch.uint8,
                device=target_dev,
            )
            down_packed = torch.empty(
                (n_experts, *tuple(down0.shape)), dtype=torch.uint8,
                device=target_dev,
            )
            up_scale = torch.empty(
                (n_experts, *tuple(up_s0.shape)), dtype=torch.float32,
                device=target_dev,
            )
            down_scale = torch.empty(
                (n_experts, *tuple(down_s0.shape)), dtype=torch.float32,
                device=target_dev,
            )

            for e in range(n_experts):
                for proj, packed_dst, scale_dst in (
                    ("up_proj", up_packed, up_scale),
                    ("down_proj", down_packed, down_scale),
                ):
                    wkey = f"{ckpt_prefix}.{e}.{proj}.weight"
                    skey = packed_weight_scale_key(wkey)
                    s2key = packed_weight_scale2_key(wkey)
                    if wkey not in raw_pruned or skey not in raw_pruned:
                        n_missing += 1
                        raise KeyError(wkey if wkey not in raw_pruned else skey)
                    packed_dst[e].copy_(raw_pruned[wkey].to(target_dev))
                    scale2 = raw_pruned.get(
                        s2key, torch.tensor(1.0, dtype=torch.float32)
                    )
                    scale = raw_pruned[skey].float() * scale2.float()
                    scale_dst[e].copy_(scale.to(target_dev))
                    _mark_weight_owned(pruned_owned_keys, raw_pruned, wkey)
                    n_slices += 1

            fused = FrozenNemotronHPackedExperts(
                up_packed=up_packed,
                up_scale=up_scale,
                down_packed=down_packed,
                down_scale=down_scale,
                act_fn=first.act_fn,
                dtype=dtype,
                trainable_scales=trainable_scales,
                use_fp8_ste=use_fp8_ste,
            ).to(target_dev)
            _set_attr(model, experts_name, fused)

            def _fused_moe(self, hidden_states, topk_indices, topk_weights):
                return self.experts(hidden_states, topk_indices, topk_weights)

            moe_mod.moe = types.MethodType(_fused_moe, moe_mod)
            n_layers += 1
            del up_packed, up_scale, down_packed, down_scale, fused
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()
        except (KeyError, RuntimeError, ValueError) as ex:
            if n_missing <= 3:
                print(f"[{label}] skip frozen Nemotron experts {experts_name}: "
                      f"{type(ex).__name__}: {ex}")
            del up_packed, up_scale, down_packed, down_scale, fused
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()

    if n_layers:
        mode = "trainable" if trainable_scales else "frozen"
        print(f"[{label}] fused-{mode} {n_layers} NemotronH MoE expert sets "
              f"from {n_slices} packed expert weights.")
    return n_layers


def _load_fused_moe_experts(model, raw_pruned, remap, device_of,
                            dtype, pruned_owned_keys, label):
    """Materialize fused MoE expert Parameters from per-expert checkpoints.

    Some NVFP4 checkpoints store routed experts as per-expert Linear keys
    (`experts.0.gate_proj.weight`, `experts.0.up_proj.weight`, ...), while
    recent HF Qwen/Gemma MoE modules expose fused Parameters such as
    `mlp.experts.gate_up_proj` or `experts.gate_up_proj`. Without this bridge
    the generic tensor loader skips the per-expert keys and later zero-fills
    the fused Parameters.
    """
    n_loaded = 0
    n_slices = 0
    n_missing = 0

    for param_name, param in list(model.named_parameters()):
        if not (
            param_name.endswith(".mlp.experts.gate_up_proj")
            or param_name.endswith(".mlp.experts.down_proj")
            or param_name.endswith(".experts.gate_up_proj")
            or param_name.endswith(".experts.up_proj")
            or param_name.endswith(".experts.down_proj")
        ):
            continue

        ckpt_fused = _remap(param_name, remap)
        if ckpt_fused in raw_pruned:
            continue

        expert_prefix = param_name.rsplit(".", 1)[0]
        ckpt_prefix = _remap(expert_prefix, remap)
        target_dev = device_of(expert_prefix)
        shape = tuple(param.shape)
        if len(shape) != 3:
            continue
        n_experts = shape[0]

        try:
            fused = torch.empty(shape, device=target_dev, dtype=dtype)
            if param_name.endswith(".gate_up_proj"):
                for e in range(n_experts):
                    gate_key = f"{ckpt_prefix}.{e}.gate_proj.weight"
                    up_key = f"{ckpt_prefix}.{e}.up_proj.weight"
                    if gate_key not in raw_pruned or up_key not in raw_pruned:
                        n_missing += 1
                        raise KeyError(gate_key if gate_key not in raw_pruned else up_key)
                    gate = _dequant_weight_key(raw_pruned, gate_key, target_dev, dtype)
                    up = _dequant_weight_key(raw_pruned, up_key, target_dev, dtype)
                    slice_shape = tuple(fused[e].shape)
                    old_layout = (gate.shape[0] + up.shape[0], gate.shape[1])
                    transposed_layout = (gate.shape[1], gate.shape[0] + up.shape[0])
                    if slice_shape == old_layout:
                        mid = gate.shape[0]
                        fused[e, :mid, :].copy_(gate)
                        fused[e, mid:mid + up.shape[0], :].copy_(up)
                    elif slice_shape == transposed_layout:
                        mid = gate.shape[0]
                        fused[e, :, :mid].copy_(gate.t())
                        fused[e, :, mid:mid + up.shape[0]].copy_(up.t())
                    else:
                        raise RuntimeError(
                            f"unsupported fused gate_up layout {slice_shape}; "
                            f"gate={tuple(gate.shape)} up={tuple(up.shape)}"
                        )
                    _mark_weight_owned(pruned_owned_keys, raw_pruned, gate_key)
                    _mark_weight_owned(pruned_owned_keys, raw_pruned, up_key)
                    n_slices += 2
                    del gate, up
            elif param_name.endswith(".up_proj"):
                for e in range(n_experts):
                    up_key = f"{ckpt_prefix}.{e}.up_proj.weight"
                    if up_key not in raw_pruned:
                        n_missing += 1
                        raise KeyError(up_key)
                    up = _dequant_weight_key(raw_pruned, up_key, target_dev, dtype)
                    slice_shape = tuple(fused[e].shape)
                    if slice_shape == tuple(up.shape):
                        fused[e].copy_(up)
                    elif slice_shape == tuple(up.t().shape):
                        fused[e].copy_(up.t())
                    else:
                        raise RuntimeError(
                            f"unsupported fused up layout {slice_shape}; "
                            f"up={tuple(up.shape)}"
                        )
                    _mark_weight_owned(pruned_owned_keys, raw_pruned, up_key)
                    n_slices += 1
                    del up
            else:
                for e in range(n_experts):
                    down_key = f"{ckpt_prefix}.{e}.down_proj.weight"
                    if down_key not in raw_pruned:
                        n_missing += 1
                        raise KeyError(down_key)
                    down = _dequant_weight_key(raw_pruned, down_key, target_dev, dtype)
                    slice_shape = tuple(fused[e].shape)
                    if slice_shape == tuple(down.shape):
                        fused[e].copy_(down)
                    elif slice_shape == tuple(down.t().shape):
                        fused[e].copy_(down.t())
                    else:
                        raise RuntimeError(
                            f"unsupported fused down layout {slice_shape}; "
                            f"down={tuple(down.shape)}"
                        )
                    _mark_weight_owned(pruned_owned_keys, raw_pruned, down_key)
                    n_slices += 1
                    del down

            set_module_tensor_to_device(model, param_name, target_dev, value=fused)
            n_loaded += 1
            del fused
            if str(target_dev).startswith("cuda"):
                torch.cuda.empty_cache()
        except (KeyError, RuntimeError, ValueError) as ex:
            if n_missing <= 3:
                print(f"[{label}] skip fused MoE {param_name}: {type(ex).__name__}: {ex}")
            try:
                del fused
            except UnboundLocalError:
                pass

    if n_loaded:
        print(f"[{label}] fused {n_loaded} MoE expert tensors "
              f"from {n_slices} per-expert checkpoint weights.")
    return n_loaded


def _tie_missing_lm_head(model):
    """Materialize a tied lm_head when upstream omitted it from safetensors."""
    if not hasattr(model, "lm_head"):
        return 0
    try:
        head_w = model.lm_head.weight
    except AttributeError:
        return 0
    if not torch.is_tensor(head_w) or head_w.device.type != "meta":
        return 0
    embed = _get_module_by_name(model, "model.embed_tokens")
    if embed is None or not hasattr(embed, "weight"):
        return 0
    emb_w = embed.weight
    if not torch.is_tensor(emb_w) or emb_w.device.type == "meta":
        return 0
    set_module_tensor_to_device(
        model,
        "lm_head.weight",
        emb_w.device,
        value=emb_w.detach().to(head_w.dtype),
    )
    return 1


def _move_remaining_tensors(model, device_of):
    """Move non-meta tensors not present in checkpoint to their execution device."""
    n_moved = 0
    for n, p in list(model.named_parameters()):
        if p.device.type == "meta":
            continue
        target_dev = torch.device(device_of(n.rsplit(".", 1)[0]))
        if p.device == target_dev:
            continue
        set_module_tensor_to_device(
            model,
            n,
            target_dev,
            value=p.detach().to(target_dev),
        )
        n_moved += 1
    for n, b in list(model.named_buffers()):
        if b.device.type == "meta":
            continue
        target_dev = torch.device(device_of(n.rsplit(".", 1)[0]))
        if b.device == target_dev:
            continue
        set_module_tensor_to_device(
            model,
            n,
            target_dev,
            value=b.detach().to(target_dev),
        )
        n_moved += 1
    return n_moved


def load_packed_native_student(model_name, raw_pruned, device_map="auto",
                                use_fp8_ste=False, dtype=torch.bfloat16,
                                trust_remote_code=True):
    """Build a model whose linear layers are NVFP4PackedLinear from the
    very start — no intermediate BF16 dense weight materialization.

    `raw_pruned` is the on-disk packed checkpoint (output of
    `load_raw_checkpoint`). Linear weights stay in their packed uint8
    form; non-Linear tensors (norms, lm_head, embed) are loaded BF16
    as-is.

    Returns (model, tokenizer).
    """
    print(f"[FastLoad] Init meta-tensor model: {model_name}")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config = _set_attention_implementation(_causal_lm_config(config), model_name)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=dtype, trust_remote_code=trust_remote_code,
        )
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Resolve device map. Single-GPU returns a torch.device; multi-GPU
    # returns a dict mapping module names to device strings.
    resolved = _resolve_dispatch_device_map(model, device_map=device_map, dtype=dtype)
    low_host = _low_host_mode(config, resolved)

    if isinstance(resolved, dict):
        def _device_of(mod_name):
            candidates = mod_name
            while candidates:
                if candidates in resolved:
                    return resolved[candidates]
                if "." not in candidates:
                    break
                candidates = candidates.rsplit(".", 1)[0]
            if "" in resolved:
                return resolved[""]
            return "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        # Single device (torch.device or string).
        single_dev = resolved
        def _device_of(mod_name):
            return single_dev

    n_swapped = 0
    n_loaded_other = 0
    n_scaled_fp8 = 0
    pruned_owned_keys = set()

    remap = _build_key_remap(model, raw_pruned)
    if remap:
        print(f"[FastLoad] key remap detected: '{remap['src_prefix']}' "
              f"→ '{remap['dst_prefix']}'")

    def _is_ssm_proj(nm):
        # Mamba mixer in/out_proj: not 1:4-pruned, accessed via `.weight`
        # property by the fused mamba kernel. Keep these as plain dense
        # nn.Linear (dequanted-once BF16) instead of NVFP4PackedLinear,
        # whose `weight` shim returns a 0-element placeholder.
        return nm.endswith(".mixer.in_proj") or nm.endswith(".mixer.out_proj")

    # --- 0. Pre-resolve devices + batch H2D copies via per-device CUDA streams ---
    # Old path issued 3 sync H2D copies per Linear × 41k modules = ~120k
    # serialized cudaMemcpy launches → Python+kernel-launch overhead dominated.
    # New: enqueue all copies on per-device CUDA streams, single sync at end.
    # NVFP4_PIN=1 enables host pin_memory copy (default OFF: 41k small
    # pin_memory calls are slower than the H2D bandwidth they save).
    import os as _os
    _do_pin = _os.environ.get("NVFP4_PIN") == "1"
    _fuse_trainable_nemotron = (
        _os.environ.get("SMS_FUSE_TRAINABLE_NEMOTRON_EXPERTS") == "1"
    )
    _fuse_frozen_nemotron = (
        _os.environ.get("SMS_FUSE_FROZEN_NEMOTRON_EXPERTS") == "1"
    )
    _fuse_nemotron_experts = _fuse_frozen_nemotron or _fuse_trainable_nemotron
    if _fuse_nemotron_experts:
        mode = "trainable" if _fuse_trainable_nemotron else "frozen"
        print(f"[FastLoad] SMS_FUSE_{mode.upper()}_NEMOTRON_EXPERTS=1: "
              f"NemotronH ModuleList routed experts will be loaded as {mode} "
              "packed fused tensors.")
    _plan = []  # list of (name, ckpt_name, target_dev, packed_src, sf_src, s2_src)
    _streams = {}
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if _fuse_nemotron_experts and _is_nemotron_modulelist_expert_linear_name(name):
            continue
        ckpt_name = _remap(name, remap)
        wkey = ckpt_name + ".weight"
        if wkey not in raw_pruned or raw_pruned[wkey].dtype != torch.uint8:
            continue
        skey = packed_weight_scale_key(wkey)
        s2key = packed_weight_scale2_key(wkey)
        if skey not in raw_pruned:
            continue
        target_dev = _device_of(name)
        if str(target_dev).startswith("cuda") and target_dev not in _streams:
            _streams[target_dev] = torch.cuda.Stream(device=target_dev)
        _plan.append((name, ckpt_name, target_dev,
                      raw_pruned[wkey], raw_pruned[skey],
                      raw_pruned.get(s2key, torch.tensor(1.0, dtype=torch.float32))))

    # Pin all CPU source tensors used by GPU-bound transfers. mmap'd
    # safetensors are not pinned by default — calling .pin_memory()
    # copies them into page-locked host RAM (one extra ~packed-size
    # allocation), which is what enables true async overlap of H2D
    # with subsequent kernel launches.
    _pinned_cache = {}
    def _maybe_pin(t, dev_str):
        if not _do_pin or not dev_str.startswith("cuda"):
            return t
        if t.is_cuda:
            return t
        key = id(t)
        if key in _pinned_cache:
            return _pinned_cache[key]
        try:
            pt = t.pin_memory() if not t.is_pinned() else t
        except Exception:
            pt = t
        _pinned_cache[key] = pt
        return pt

    _moved = {}  # idx → (packed, scale_fp8, scale2, bias_init, init_scale)
    for idx, (name, ckpt_name, target_dev, w, sf, s2) in enumerate(_plan):
        bkey = ckpt_name + ".bias"
        bias_src = raw_pruned.get(bkey)
        dev_str = str(target_dev)
        needs_dense_scale = _is_ssm_proj(name)
        if dev_str.startswith("cuda"):
            stream = _streams[target_dev]
            w_p = _maybe_pin(w, dev_str)
            s2_p = _maybe_pin(s2, dev_str)
            bias_p = _maybe_pin(bias_src, dev_str) if bias_src is not None else None
            with torch.cuda.stream(stream):
                packed = w_p.to(target_dev, non_blocking=True)
                scale2 = s2_p.to(target_dev, non_blocking=True)
                if needs_dense_scale:
                    sf_p = _maybe_pin(sf, dev_str)
                    scale_fp8 = sf_p.to(target_dev, non_blocking=True)
                    init_scale = None
                else:
                    scale_fp8 = None
                    # Build the trainable FP32 scale on CPU, then move only
                    # the final tensor to GPU. This avoids a 120B-scale peak
                    # where FP8 source scales and FP32 parameters coexist.
                    init_scale = _initial_combined_scale(sf, s2, low_host)
                    init_scale = init_scale.to(target_dev)
                bias_init = None
                if bias_p is not None:
                    bias_init = bias_p.to(target_dev, non_blocking=True).to(dtype)
        else:
            packed = w.to(target_dev)
            scale2 = s2.to(target_dev)
            if needs_dense_scale:
                scale_fp8 = sf.to(target_dev)
                init_scale = None
            else:
                scale_fp8 = None
                init_scale = _initial_combined_scale(sf, s2, low_host).to(target_dev)
            bias_init = bias_src.to(target_dev).to(dtype) if bias_src is not None else None
        _moved[idx] = (packed, scale_fp8, scale2, bias_init, init_scale)
    for st in _streams.values():
        st.synchronize()
    if _do_pin and _pinned_cache:
        # Drop pinned references after H2D completes (pinned host RAM is
        # expensive — release back to OS now that GPU side has its copy).
        _pinned_cache.clear()
    _plan_idx_by_name = {p[0]: i for i, p in enumerate(_plan)}

    # --- 1. Replace each Linear with NVFP4PackedLinear ---
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if name not in _plan_idx_by_name:
            continue
        ckpt_name = _remap(name, remap)
        wkey = ckpt_name + ".weight"
        skey = packed_weight_scale_key(wkey)
        s2key = packed_weight_scale2_key(wkey)
        target_dev = _device_of(name)
        plan_idx = _plan_idx_by_name[name]
        packed, scale_fp8, scale2, bias_init, init_scale = _moved.pop(plan_idx)

        if _is_ssm_proj(name):
            # Dequant once to BF16 dense; assign onto the existing
            # meta-init nn.Linear so mamba kernels see a real weight.
            from .nvfp4 import dequantize_packed_fp4_weight
            dense = dequantize_packed_fp4_weight(packed, scale_fp8, scale2,
                                                  dtype=dtype)
            set_module_tensor_to_device(model, name + ".weight",
                                         target_dev, value=dense)
            if bias_init is not None:
                set_module_tensor_to_device(model, name + ".bias",
                                             target_dev, value=bias_init)
            pruned_owned_keys.add(wkey)
            pruned_owned_keys.add(skey)
            pruned_owned_keys.add(s2key)
            del packed, scale_fp8, scale2, dense
            n_swapped += 1
            continue

        new_lin = NVFP4PackedLinear(
            packed_w=packed,
            scale_fp8=scale_fp8,
            scale2_fp32=scale2,
            bias=bias_init,
            dtype=dtype,
            use_fp8_ste=use_fp8_ste,
            init_block_scale=init_scale,
        )
        new_lin = new_lin.to(target_dev)
        _set_attr(model, name, new_lin)
        pruned_owned_keys.add(wkey)
        pruned_owned_keys.add(skey)
        pruned_owned_keys.add(s2key)
        n_swapped += 1

    # --- 2. Materialize all remaining (non-Linear) parameters & buffers ---
    # These come from raw_pruned where stored as BF16 (or other floats).
    # Reverse-remap checkpoint keys to HF-model keys when needed.
    n_packed_nemotron_moe = 0
    if _fuse_nemotron_experts:
        n_packed_nemotron_moe = _load_frozen_nemotron_modulelist_experts(
            model, raw_pruned, remap, _device_of, dtype, pruned_owned_keys,
            "FastLoad", trainable_scales=_fuse_trainable_nemotron,
            use_fp8_ste=use_fp8_ste,
        )
    n_fused_moe = _load_fused_moe_experts(
        model, raw_pruned, remap, _device_of, dtype, pruned_owned_keys, "FastLoad"
    )

    def _to_model_key(ckpt_key):
        if not remap: return ckpt_key
        if ckpt_key.startswith("lm_head."):
            return ckpt_key
        sp, dp = remap["src_prefix"], remap["dst_prefix"]
        if dp and ckpt_key.startswith(dp):
            return sp + ckpt_key[len(dp):]
        if not dp:
            # remap was {model.→empty}; checkpoint keys have no "model." prefix
            return sp + ckpt_key
        return ckpt_key
    n_skip_warn = 0
    for k, v in raw_pruned.items():
        if k in pruned_owned_keys:
            continue
        if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
            base = k.replace(".weight_scale_2", ".weight").replace(".weight_scale", ".weight")
            if (
                base in raw_pruned
                and (
                    raw_pruned[base].dtype == torch.uint8
                    or is_scaled_fp8_weight_tensor(raw_pruned[base])
                )
            ):
                continue  # paired with a packed Linear; already handled
        # Aux inference scales we don't use (input/k/v scales etc.)
        if k.endswith((".input_scale", ".k_scale", ".v_scale")):
            continue
        model_k = _to_model_key(k)
        owner = model_k.rsplit(".", 1)[0]
        target_dev = _device_of(owner)
        try:
            if k.endswith(".weight") and is_scaled_fp8_weight_tensor(v):
                skey = packed_weight_scale_key(k)
                if skey in raw_pruned:
                    scale = raw_pruned[skey].to(target_dev)
                    value = dequantize_scaled_fp8_weight(
                        v.to(target_dev),
                        scale,
                        dtype=dtype,
                    )
                    pruned_owned_keys.add(k)
                    pruned_owned_keys.add(skey)
                    n_scaled_fp8 += 1
                else:
                    value = v.to(dtype)
            else:
                value = v.to(dtype if v.is_floating_point() else v.dtype)
            set_module_tensor_to_device(
                model, model_k, target_dev,
                value=value,
            )
            n_loaded_other += 1
        except (KeyError, AttributeError, ValueError) as ex:
            # Tied weights, unmapped keys, or arch differences — warn, skip.
            if n_skip_warn < 5:
                print(f"[FastLoad] skip {k}→{model_k}: {type(ex).__name__}: {ex}")
                n_skip_warn += 1
            pass

    # Any param still on `meta` after this is a problem. Materialize as
    # zero on the target device (caller will warn).
    n_tied = _tie_missing_lm_head(model)

    n_meta = 0
    for n, p in list(model.named_parameters()):
        if p.device.type == "meta":
            target_dev = _device_of(n.rsplit(".", 1)[0])
            try:
                set_module_tensor_to_device(
                    model, n, target_dev,
                    value=torch.zeros(p.shape, dtype=p.dtype))
                n_meta += 1
            except (KeyError, AttributeError, ValueError) as ex:
                if n_meta < 3:
                    print(f"[FastLoad] meta-fill skip {n}: {ex}")
    for n, b in list(model.named_buffers()):
        if b.device.type == "meta":
            target_dev = _device_of(n.rsplit(".", 1)[0])
            try:
                set_module_tensor_to_device(
                    model, n, target_dev,
                    value=torch.zeros(b.shape, dtype=b.dtype))
                n_meta += 1
            except (KeyError, AttributeError, ValueError) as ex:
                if n_meta < 3:
                    print(f"[FastLoad] meta-fill skip {n}: {ex}")

    n_moved = _move_remaining_tensors(model, _device_of)

    print(f"[FastLoad] {n_swapped} linears → NVFP4PackedLinear, "
          f"{n_scaled_fp8} scaled-FP8 linears dequanted, "
          f"{n_loaded_other} other tensors loaded, "
          f"{n_fused_moe} fused MoE tensors, "
          f"{n_packed_nemotron_moe} packed Nemotron MoE sets, "
          f"{n_tied} tied lm_head, {n_meta} meta→zero, "
          f"{n_moved} moved (warn).")

    # If sharded across multiple GPUs, accelerate hooks are needed so
    # cross-module tensor transfers happen automatically. dispatch_model
    # walks the device map and inserts these hooks without re-allocating
    # weights (the modules are already on their target devices).
    if isinstance(resolved, dict) and len(set(resolved.values())) > 1:
        if not _attach_sms_device_hooks(model, resolved, "FastLoad"):
            from accelerate import dispatch_model
            # Do not pass a root entry to dispatch_model: it treats the root
            # as one execution block and may migrate already-placed tensors
            # back to that device while attaching hooks.
            dispatch_map = {k: v for k, v in resolved.items() if k}
            try:
                model = dispatch_model(model, device_map=dispatch_map,
                                        skip_keys=("past_key_values",),
                                        force_hooks=True)
                print(f"[FastLoad] dispatch_model hooked across "
                      f"{len(set(resolved.values()))} devices.")
            except Exception as ex:
                print(f"[FastLoad] dispatch_model failed: {ex}")

    model.eval()
    return model, tok


def load_dequantized_streaming_student(model_name, raw_pruned, device_map="auto",
                                        dtype=torch.bfloat16,
                                        trust_remote_code=True):
    """Same load path as `load_packed_native_student` but materializes
    each Linear weight as a regular dense BF16 nn.Linear (dequantized
    on-the-fly per layer). Use this when callers need real `nn.Linear`
    instances (pruner forward-hooks, GPTQ collectors). Memory profile:
    one transient layer dequant on the target device at a time, no
    240 GB BF16 host shadow."""
    print(f"[StreamLoad] Init meta-tensor model: {model_name}")
    config = None
    if trust_remote_code and "nemotron" in model_name.lower():
        try:
            native_config = AutoConfig.from_pretrained(
                model_name,
                trust_remote_code=False,
            )
            if (
                getattr(native_config, "model_type", None) == "nemotron_h"
                and type(native_config).__module__.startswith(
                    "transformers.models.nemotron_h"
                )
            ):
                config = native_config
                trust_remote_code = False
        except (KeyError, OSError, ValueError):
            pass
    if config is None:
        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config = _set_attention_implementation(_causal_lm_config(config), model_name)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=dtype, trust_remote_code=trust_remote_code,
        )
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    resolved = _resolve_dispatch_device_map(model, device_map=device_map, dtype=dtype)
    low_host = _low_host_mode(config, resolved)
    if isinstance(resolved, dict):
        def _device_of(mod_name):
            candidates = mod_name
            while candidates:
                if candidates in resolved:
                    return resolved[candidates]
                if "." not in candidates:
                    break
                candidates = candidates.rsplit(".", 1)[0]
            if "" in resolved:
                return resolved[""]
            return "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        single_dev = resolved
        def _device_of(mod_name):
            return single_dev

    n_dequant = 0
    n_loaded_other = 0
    n_scaled_fp8 = 0
    pruned_owned_keys = set()
    remap = _build_key_remap(model, raw_pruned)
    if remap:
        print(f"[StreamLoad] key remap: '{remap['src_prefix']}' "
              f"→ '{remap['dst_prefix']}'")

    # --- 0. Pin source tensors + batch H2D on per-device CUDA streams ---
    # Same as load_packed_native_student: enqueue H2D + dequant on per-device
    # CUDA streams, single sync at end. NVFP4_PIN=1 enables host pin_memory
    # copy (default OFF: 41k small pin calls hurt more than help).
    import os as _os
    _do_pin = _os.environ.get("NVFP4_PIN") == "1"
    _streams = {}

    _pinned_cache = {}
    def _maybe_pin(t, dev_str):
        if not _do_pin or not dev_str.startswith("cuda"):
            return t
        if t is None or t.is_cuda:
            return t
        key = id(t)
        if key in _pinned_cache:
            return _pinned_cache[key]
        try:
            pt = t.pin_memory() if not t.is_pinned() else t
        except Exception:
            pt = t
        _pinned_cache[key] = pt
        return pt

    # --- 1. Per-Linear streaming dequant ---
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        ckpt_name = _remap(name, remap)
        wkey = ckpt_name + ".weight"
        if wkey not in raw_pruned:
            continue
        weight = raw_pruned[wkey]
        target_dev = _device_of(name)
        dev_str = str(target_dev)
        if dev_str.startswith("cuda") and target_dev not in _streams:
            _streams[target_dev] = torch.cuda.Stream(device=target_dev)
        stream = _streams.get(target_dev)
        if weight.dtype == torch.uint8:
            skey = packed_weight_scale_key(wkey)
            s2key = packed_weight_scale2_key(wkey)
            if skey not in raw_pruned:
                continue
            sf_src = raw_pruned[skey]
            s2_src = raw_pruned.get(s2key,
                                    torch.tensor(1.0, dtype=torch.float32))
            if stream is not None:
                w_p = _maybe_pin(weight, dev_str)
                sf_p = _maybe_pin(sf_src, dev_str)
                s2_p = _maybe_pin(s2_src, dev_str)
                with torch.cuda.stream(stream):
                    packed = w_p.to(target_dev, non_blocking=True)
                    scale_fp8 = sf_p.to(target_dev, non_blocking=True)
                    scale2 = s2_p.to(target_dev, non_blocking=True)
                    dense = dequantize_packed_fp4_weight(
                        packed, scale_fp8, scale2, dtype=dtype)
            else:
                packed = weight.to(target_dev)
                scale_fp8 = sf_src.to(target_dev)
                scale2 = s2_src.to(target_dev)
                dense = dequantize_packed_fp4_weight(
                    packed, scale_fp8, scale2, dtype=dtype)
            del packed, scale_fp8, scale2
            pruned_owned_keys.add(wkey)
            pruned_owned_keys.add(skey)
            pruned_owned_keys.add(s2key)
        elif is_scaled_fp8_weight_tensor(weight) and packed_weight_scale_key(wkey) in raw_pruned:
            skey = packed_weight_scale_key(wkey)
            sf_src = raw_pruned[skey]
            if stream is not None:
                w_p = _maybe_pin(weight, dev_str)
                sf_p = _maybe_pin(sf_src, dev_str)
                with torch.cuda.stream(stream):
                    dense = dequantize_scaled_fp8_weight(
                        w_p.to(target_dev, non_blocking=True),
                        sf_p.to(target_dev, non_blocking=True),
                        dtype=dtype,
                    )
            else:
                dense = dequantize_scaled_fp8_weight(
                    weight.to(target_dev),
                    sf_src.to(target_dev),
                    dtype=dtype,
                )
            pruned_owned_keys.add(wkey)
            pruned_owned_keys.add(skey)
            n_scaled_fp8 += 1
        else:
            # already a dense weight — copy directly.
            if stream is not None:
                w_p = _maybe_pin(weight, dev_str)
                with torch.cuda.stream(stream):
                    dense = w_p.to(target_dev, non_blocking=True).to(dtype)
            else:
                dense = weight.to(target_dev).to(dtype)
            pruned_owned_keys.add(wkey)
        # set_module_tensor_to_device must observe the dense write — sync
        # the stream that produced it before the placement.
        if stream is not None:
            stream.synchronize()
        try:
            set_module_tensor_to_device(model, name + ".weight",
                                         target_dev, value=dense)
            n_dequant += 1
        except (KeyError, AttributeError, ValueError) as ex:
            if low_host:
                raise RuntimeError("Low-host loader could not place " + name + ".weight") from ex
            print(f"[StreamLoad] skip {name}.weight: {ex}")
            continue
        bkey = ckpt_name + ".bias"
        if bkey in raw_pruned:
            try:
                bias_src = raw_pruned[bkey]
                if stream is not None:
                    b_p = _maybe_pin(bias_src, dev_str)
                    with torch.cuda.stream(stream):
                        bias_dev = b_p.to(target_dev, non_blocking=True).to(dtype)
                    stream.synchronize()
                else:
                    bias_dev = bias_src.to(target_dev).to(dtype)
                set_module_tensor_to_device(model, name + ".bias",
                                             target_dev, value=bias_dev)
                pruned_owned_keys.add(bkey)
            except (KeyError, AttributeError, ValueError):
                pass
        del dense
        if low_host:
            # Llama linears are each consumed once. Release their source GPU
            # tensors as soon as the synchronized dense destination exists.
            # This avoids retaining ~43GB packed source plus the full BF16 model.
            for key in (wkey, packed_weight_scale_key(wkey),
                        packed_weight_scale2_key(wkey), bkey):
                raw_pruned.pop(key, None)

    # All work on streams complete — drop pinned host references.
    for st in _streams.values():
        st.synchronize()
    _pinned_cache.clear()

    # --- 2. Materialize remaining (non-Linear) tensors ---
    n_fused_moe = _load_fused_moe_experts(
        model, raw_pruned, remap, _device_of, dtype, pruned_owned_keys, "StreamLoad"
    )

    def _to_model_key(ckpt_key):
        if not remap: return ckpt_key
        if ckpt_key.startswith("lm_head."):
            return ckpt_key
        sp, dp = remap["src_prefix"], remap["dst_prefix"]
        if dp and ckpt_key.startswith(dp):
            return sp + ckpt_key[len(dp):]
        if not dp:
            return sp + ckpt_key
        return ckpt_key
    n_skip_warn = 0
    for k, v in raw_pruned.items():
        if k in pruned_owned_keys:
            continue
        if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
            base = k.replace(".weight_scale_2", ".weight").replace(".weight_scale", ".weight")
            if (
                base in raw_pruned
                and (
                    raw_pruned[base].dtype == torch.uint8
                    or is_scaled_fp8_weight_tensor(raw_pruned[base])
                )
            ):
                continue
        if k.endswith((".input_scale", ".k_scale", ".v_scale")):
            continue
        model_k = _to_model_key(k)
        owner = model_k.rsplit(".", 1)[0]
        target_dev = _device_of(owner)
        try:
            set_module_tensor_to_device(
                model, model_k, target_dev,
                value=v.to(dtype if v.is_floating_point() else v.dtype),
            )
            n_loaded_other += 1
        except (KeyError, AttributeError, ValueError) as ex:
            if n_skip_warn < 5:
                print(f"[StreamLoad] skip {k}→{model_k}: {type(ex).__name__}: {ex}")
                n_skip_warn += 1

    n_tied = _tie_missing_lm_head(model)

    n_meta = 0
    for n, p in list(model.named_parameters()):
        if p.device.type == "meta":
            # Skip 0-element placeholders — these are typically `bias=False`
            # remnants. Materializing them as torch.zeros((0,)) confuses
            # downstream kernels (e.g. mamba_split_conv1d_scan_combined
            # treats `bias` numel==0 as a length mismatch instead of "no bias").
            if p.numel() == 0:
                continue
            target_dev = _device_of(n.rsplit(".", 1)[0])
            try:
                set_module_tensor_to_device(
                    model, n, target_dev,
                    value=torch.zeros(p.shape, dtype=p.dtype))
                n_meta += 1
            except (KeyError, AttributeError, ValueError):
                pass
    for n, b in list(model.named_buffers()):
        if b.device.type == "meta":
            if b.numel() == 0:
                continue
            target_dev = _device_of(n.rsplit(".", 1)[0])
            try:
                set_module_tensor_to_device(
                    model, n, target_dev,
                    value=torch.zeros(b.shape, dtype=b.dtype))
                n_meta += 1
            except (KeyError, AttributeError, ValueError):
                pass

    n_moved = _move_remaining_tensors(model, _device_of)

    print(f"[StreamLoad] {n_dequant} linears dequanted "
          f"({n_scaled_fp8} scaled-FP8), "
          f"{n_loaded_other} other tensors loaded, "
          f"{n_fused_moe} fused MoE tensors, "
          f"{n_tied} tied lm_head, {n_meta} meta→zero, "
          f"{n_moved} moved.")

    if isinstance(resolved, dict) and len(set(resolved.values())) > 1:
        if not _attach_sms_device_hooks(model, resolved, "StreamLoad"):
            from accelerate import dispatch_model
            dispatch_map = {k: v for k, v in resolved.items() if k}
            try:
                model = dispatch_model(model, device_map=dispatch_map,
                                       skip_keys=("past_key_values",),
                                       force_hooks=True)
                print(f"[StreamLoad] dispatch_model hooked across "
                      f"{len(set(resolved.values()))} devices.")
            except Exception as ex:
                print(f"[StreamLoad] dispatch_model failed: {ex}")

    model.eval()
    return model, tok
