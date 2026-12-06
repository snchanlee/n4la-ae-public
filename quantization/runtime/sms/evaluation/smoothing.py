"""SmoothQuant collection, weight transforms and normalization fusion."""

import torch
from tqdm.auto import tqdm

from ..utils import (
    BLOCK_SIZE,
    dequantize_packed_fp4_weight,
    flush_gpu_memory,
    get_model_input_device,
    pack_fp4_weight,
)
from .hooks import (
    _ActivationSmoothHook,
    _block_share_scale,
    _build_outlier_channel_mask,
    _is_norm_module,
)
from .tasks import _dedupe_preserve_order


def _smoothquant_collect_absmax(
    model, tokenizer, calib_texts, *, max_chunks=8, ctx_size=256, seqlen=2048
):
    """Collect per-input-channel activation absmax for Linear modules."""
    modules = {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    stats = {}
    for name, mod in modules.items():
        if getattr(mod, "weight", None) is None or mod.weight.ndim != 2:
            continue
        stats[name] = torch.zeros(
            int(mod.weight.shape[1]),
            dtype=torch.float32,
            device="cpu",
        )

    hooks = []

    def _make_hook(name):
        def hook(mod, inputs, output):
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0].detach()
            if x.shape[-1] != stats[name].numel():
                return
            x2 = x.float().reshape(-1, x.shape[-1])
            if x2.numel() == 0:
                return
            cur = x2.abs().amax(dim=0).cpu()
            stats[name] = torch.maximum(stats[name], cur)

        return hook

    for name, mod in modules.items():
        if name in stats:
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    dev = get_model_input_device(model)
    mx_len = max(1, int(max_chunks) + 1) * int(seqlen)
    encoded = tokenizer(
        "\n\n".join(calib_texts[: max(1, int(ctx_size))]),
        return_tensors="pt",
        truncation=True,
        max_length=mx_len,
    )
    input_ids = encoded.input_ids.to(dev)
    n_chunks = min(int(max_chunks), input_ids.shape[1] // int(seqlen))
    if n_chunks <= 0 and input_ids.shape[1] > 0:
        n_chunks = 1
    try:
        for idx in tqdm(range(n_chunks), desc="    SmoothCalib", leave=False):
            sl = input_ids[:, idx * seqlen : (idx + 1) * seqlen]
            if sl.numel() == 0:
                continue
            with torch.no_grad():
                model(sl)
    finally:
        for h in hooks:
            h.remove()
        del input_ids, encoded
        flush_gpu_memory()

    return modules, stats


def apply_activation_smoothquant(
    model,
    tokenizer,
    calib_texts,
    *,
    alpha=1.0,
    min_scale=1.0,
    max_scale=1.0e4,
    eps=1.0e-5,
    max_chunks=8,
    ctx_size=256,
    power2=False,
    skip_lm_head=True,
    **_unused,
):
    """Apply SmoothQuant preconditioning and return the runtime x/s hook.

    This is an eval-time preconditioner: it mutates dense Linear weights with
    W <- W*s and registers a pre-hook that applies x <- x/s before activation
    quantization. It does not repack W*s into NVFP4; use this as a fast
    quality probe before promoting the transform into a deployable checkpoint.
    """
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    smooth_pairs = []
    stats = {
        "num_smoothed": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
    }
    all_min = None
    all_max = None
    for name, mod in modules.items():
        if name not in act_absmax:
            continue
        if skip_lm_head and ("lm_head" in name or "embed_out" in name):
            continue
        W = getattr(mod, "weight", None)
        if W is None or W.ndim != 2 or W.shape[1] != act_absmax[name].numel():
            continue
        act = act_absmax[name].float().clamp(min=eps).to(W.device)
        w_absmax = W.detach().abs().float().amax(dim=0).clamp(min=eps)
        scale = act.pow(float(alpha)) / w_absmax.pow(1.0 - float(alpha))
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, device=scale.device, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        mod.weight.data.mul_(scale.to(dtype=W.dtype).view(1, -1))
        scale_cpu = scale.detach().float().cpu()
        smooth_pairs.append((mod, scale_cpu))
        stats["num_smoothed"] += 1
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del act, w_absmax, scale

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    print(
        "    [SmoothQuant] "
        f"smoothed={stats['num_smoothed']} "
        f"alpha={float(alpha):g} "
        f"scale=[{stats['scale_min']}, {stats['scale_max']}] "
        f"power2={bool(power2)}"
    )
    return _ActivationSmoothHook(smooth_pairs), stats


def _build_smooth_scales(
    model,
    tokenizer,
    calib_texts,
    *,
    alpha=1.0,
    min_scale=1.0,
    max_scale=1.0e4,
    eps=1.0e-5,
    max_chunks=8,
    ctx_size=256,
    power2=False,
    skip_lm_head=True,
    scale_mode="smoothquant",
    scale_block_size=16,
    scale_block_reduce="geomean",
    scale_beta=1.0,
    outlier_per_block=0,
    outlier_block_size=16,
):
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    module_scales = {}
    module_outlier_masks = {}
    stats = {
        "mode": "activation_compensated",
        "num_smoothed": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
        "outlier_per_block": int(outlier_per_block or 0),
        "outlier_block_size": int(outlier_block_size or 0),
        "outlier_channels": 0,
    }
    all_min = None
    all_max = None
    for name, mod in modules.items():
        if name not in act_absmax:
            continue
        if skip_lm_head and ("lm_head" in name or "embed_out" in name):
            continue
        W = getattr(mod, "weight", None)
        if W is None or W.ndim != 2 or W.shape[1] != act_absmax[name].numel():
            continue
        act = act_absmax[name].float().clamp(min=eps).to(W.device)
        w_absmax = W.detach().abs().float().amax(dim=0).clamp(min=eps)
        if scale_mode == "smoothquant":
            scale = act.pow(float(alpha)) / w_absmax.pow(1.0 - float(alpha))
        elif scale_mode == "act_abs":
            scale = act.pow(float(scale_beta))
        elif scale_mode == "act_block":
            base = _block_share_scale(
                act,
                int(scale_block_size or 0),
                reduce=scale_block_reduce,
            ).clamp(min=eps)
            scale = (act / base).clamp(min=eps).pow(float(scale_beta))
        else:
            raise ValueError(
                f"Unknown activation compensation scale mode: {scale_mode}"
            )
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, device=scale.device, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        scale_cpu = scale.detach().float().cpu()
        module_scales[name] = scale_cpu
        mask = _build_outlier_channel_mask(
            act,
            per_block=outlier_per_block,
            block_size=outlier_block_size,
        )
        if mask is not None:
            module_outlier_masks[name] = mask
            stats["outlier_channels"] += int(mask.sum().item())
        stats["num_smoothed"] += 1
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del act, w_absmax, scale

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    stats["scale_mode"] = scale_mode
    stats["scale_block_size"] = int(scale_block_size or 0)
    stats["scale_block_reduce"] = scale_block_reduce
    stats["scale_beta"] = float(scale_beta)
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    return module_scales, module_outlier_masks, stats


def _foldable_norm_linear_groups(model, skip_lm_head=True):
    modules = dict(model.named_modules())
    linears = {
        name: mod for name, mod in modules.items() if isinstance(mod, torch.nn.Linear)
    }
    norms = {name: mod for name, mod in modules.items() if _is_norm_module(mod)}
    groups = {}

    def add(norm_name, linear_name):
        if norm_name not in norms or linear_name not in linears:
            return
        if skip_lm_head and ("lm_head" in linear_name or "embed_out" in linear_name):
            return
        groups.setdefault(norm_name, []).append(linear_name)

    def first_norm(prefix, candidates):
        for suffix in candidates:
            name = prefix + suffix
            if name in norms:
                return name
        return None

    attn_norms = (
        ".input_layernorm",
        ".pre_attention_layernorm",
        ".self_attn_layer_norm",
        ".attention_norm",
        ".ln1",
        ".norm1",
    )
    mlp_norms = (
        ".post_attention_layernorm",
        ".pre_mlp_layernorm",
        ".mlp_layernorm",
        ".ffn_norm",
        ".ln2",
        ".norm2",
    )
    attn_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.qkv_proj",
        ".self_attn.qkv",
        ".self_attn.Wqkv",
        ".self_attn.in_proj",
        ".attention.q_proj",
        ".attention.k_proj",
        ".attention.v_proj",
        ".attention.qkv_proj",
        ".attention.in_proj",
    )
    mlp_suffixes = (
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".mlp.gate_up_proj",
        ".mlp.fc1",
        ".mlp.w1",
        ".mlp.w3",
        ".feed_forward.w1",
        ".feed_forward.w3",
    )

    for lname in linears:
        if ".mixer." in lname:
            layer_prefix, mixer_suffix = lname.split(".mixer.", 1)
            if mixer_suffix in {
                "in_proj",
                "q_proj",
                "k_proj",
                "v_proj",
                "up_proj",
            }:
                add(f"{layer_prefix}.norm", lname)
            elif mixer_suffix == "out_proj":
                add(f"{layer_prefix}.mixer.norm", lname)

        for suffix in attn_suffixes:
            if lname.endswith(suffix):
                norm_name = first_norm(lname[: -len(suffix)], attn_norms)
                if norm_name:
                    add(norm_name, lname)
                break
        for suffix in mlp_suffixes:
            if lname.endswith(suffix):
                norm_name = first_norm(lname[: -len(suffix)], mlp_norms)
                if norm_name:
                    add(norm_name, lname)
                break
        if ".mlp.experts." in lname and (
            lname.endswith(".gate_proj")
            or lname.endswith(".up_proj")
            or lname.endswith(".gate_up_proj")
        ):
            prefix = lname.split(".mlp.experts.", 1)[0]
            norm_name = first_norm(prefix, mlp_norms)
            if norm_name:
                add(norm_name, lname)

    return {
        norm_name: _dedupe_preserve_order(linear_names)
        for norm_name, linear_names in groups.items()
        if linear_names
    }


def apply_layernorm_fused_smoothquant(
    model,
    tokenizer,
    calib_texts,
    *,
    alpha=1.0,
    min_scale=1.0,
    max_scale=1.0e4,
    eps=1.0e-5,
    max_chunks=8,
    ctx_size=256,
    power2=False,
    skip_lm_head=True,
    block_scale_size=16,
    block_reduce="mean",
    requant_nvfp4=False,
    requant_quarter=8,
    requant_keep_shift_add=1,
):
    """Fold SmoothQuant into norm weights and linear weights.

    This approximates a deployable path: x/s is absorbed into the preceding
    LayerNorm/RMSNorm affine weight, while W*s is applied to downstream
    norm-fed projections. A single scale is shared by all projections fed by
    the same norm, so q/k/v or gate/up groups remain functionally consistent.
    """
    modules, act_absmax = _smoothquant_collect_absmax(
        model,
        tokenizer,
        calib_texts,
        max_chunks=max_chunks,
        ctx_size=ctx_size,
    )
    all_modules = dict(model.named_modules())
    groups = _foldable_norm_linear_groups(model, skip_lm_head=skip_lm_head)
    stats = {
        "mode": "layernorm_fused",
        "num_groups": 0,
        "num_smoothed": 0,
        "num_candidate_groups": len(groups),
        "block_scale_size": int(block_scale_size or 0),
        "block_reduce": block_reduce,
        "requant_nvfp4": bool(requant_nvfp4),
        "requant_quarter": int(requant_quarter),
        "requant_keep_shift_add": int(requant_keep_shift_add),
        "requant_linears": 0,
        "scale_min": None,
        "scale_max": None,
        "scale_mean_sum": 0.0,
        "scale_mean_count": 0,
        "power2": bool(power2),
        "skip_lm_head": bool(skip_lm_head),
        "skipped_groups": 0,
    }
    all_min = None
    all_max = None
    for norm_name, linear_names in groups.items():
        norm = all_modules.get(norm_name)
        if norm is None or getattr(norm, "weight", None) is None:
            stats["skipped_groups"] += 1
            continue
        width = int(norm.weight.numel())
        act_group = None
        w_group = None
        valid = []
        for lname in linear_names:
            mod = modules.get(lname)
            if mod is None or lname not in act_absmax:
                continue
            W = getattr(mod, "weight", None)
            if W is None or W.ndim != 2 or int(W.shape[1]) != width:
                continue
            act = act_absmax[lname].float()
            if act.numel() != width:
                continue
            w_abs = W.detach().abs().float().amax(dim=0).cpu()
            act_group = act if act_group is None else torch.maximum(act_group, act)
            w_group = w_abs if w_group is None else torch.maximum(w_group, w_abs)
            valid.append((lname, mod))
        if not valid or act_group is None or w_group is None:
            stats["skipped_groups"] += 1
            continue

        scale = act_group.clamp(min=eps).pow(float(alpha)) / w_group.clamp(min=eps).pow(
            1.0 - float(alpha)
        )
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        scale = _block_share_scale(scale, block_scale_size, reduce=block_reduce)
        if power2:
            scale = torch.pow(
                torch.tensor(2.0, dtype=scale.dtype),
                torch.round(torch.log2(scale.clamp(min=eps))),
            ).clamp(min=float(min_scale), max=float(max_scale))
        scale = scale.float()

        norm_dev = norm.weight.device
        inv = (1.0 / scale).to(device=norm_dev, dtype=norm.weight.dtype)
        norm.weight.data.mul_(inv)
        bias = getattr(norm, "bias", None)
        if bias is not None:
            bias.data.mul_(inv.to(dtype=bias.dtype))

        for _lname, mod in valid:
            W = mod.weight
            mod.weight.data.mul_(scale.to(device=W.device, dtype=W.dtype).view(1, -1))
            if requant_nvfp4:
                packed, scale_fp8, scale2 = pack_fp4_weight(
                    mod.weight.data,
                    bs=BLOCK_SIZE,
                    enforce_1q=True,
                    quarter=int(requant_quarter),
                    keep_shift_add=int(requant_keep_shift_add),
                )
                w_roundtrip = dequantize_packed_fp4_weight(
                    packed,
                    scale_fp8,
                    scale2,
                    dtype=mod.weight.dtype,
                    bs=BLOCK_SIZE,
                )
                mod.weight.data.copy_(w_roundtrip)
                stats["requant_linears"] += 1
                del packed, scale_fp8, scale2, w_roundtrip

        scale_cpu = scale.detach().cpu()
        stats["num_groups"] += 1
        stats["num_smoothed"] += len(valid)
        stats["scale_mean_sum"] += float(scale_cpu.mean().item())
        stats["scale_mean_count"] += 1
        mn = float(scale_cpu.min().item())
        mx = float(scale_cpu.max().item())
        all_min = mn if all_min is None else min(all_min, mn)
        all_max = mx if all_max is None else max(all_max, mx)
        del scale, scale_cpu, act_group, w_group
        flush_gpu_memory()

    stats["scale_min"] = all_min
    stats["scale_max"] = all_max
    stats["scale_mean"] = stats["scale_mean_sum"] / max(stats["scale_mean_count"], 1)
    stats.pop("scale_mean_sum", None)
    stats.pop("scale_mean_count", None)
    print(
        "    [SmoothQuant:LNFuse] "
        f"groups={stats['num_groups']}/{stats['num_candidate_groups']} "
        f"linears={stats['num_smoothed']} "
        f"alpha={float(alpha):g} "
        f"scale=[{stats['scale_min']}, {stats['scale_max']}] "
        f"block={stats['block_scale_size']} reduce={block_reduce} "
        f"requant_nvfp4={bool(requant_nvfp4)} "
        f"power2={bool(power2)}"
    )
    return None, stats
