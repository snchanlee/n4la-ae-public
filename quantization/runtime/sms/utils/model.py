"""Model loading, calibration data, and GPU memory management."""

import gc, os, time, sys, types
import torch
import torch.nn as nn

from .nvfp4 import dequantize_packed_state_dict
from .nvfp4_runtime import (
    native_nvfp4_available,
    packed_module_names_from_state_dict,
    replace_packed_linears,
)


def _set_attention_implementation(config, model_name=None):
    """Apply the attention backend requested for SMS model construction."""
    impl = os.environ.get("SMS_ATTN_IMPLEMENTATION", "eager").strip()
    if impl:
        config._attn_implementation = impl
    return config


# Patch mamba/causal_conv1d CUDA kernels with PyTorch fallbacks if ABI mismatch
def _patch_mamba_cuda():
    """Provide pure-PyTorch fallbacks for mamba CUDA ops."""
    import torch.nn.functional as F

    def _conv1d_fwd(x, weight, bias=None, seq_idx=None, initial_states=None,
                    return_final_states=False, activation=None, *args, **kwargs):
        B, D, L = x.shape; W = weight.shape[1]
        xp = F.pad(x, (W - 1, 0))
        out = F.conv1d(xp, weight.unsqueeze(1), bias, groups=D)
        if activation is not None and str(activation).lower() in ('silu', 'swish'):
            out = F.silu(out)
        if return_final_states:
            return out, x[:, :, -W+1:].clone() if W > 1 else None
        return out

    def _conv1d_update(x, conv_state, weight, bias=None, activation=None, *args, **kwargs):
        conv_state.copy_(torch.roll(conv_state, -1, dims=-1))
        conv_state[:, :, -1] = x.squeeze(-1) if x.dim() == 3 else x
        out = (conv_state * weight.unsqueeze(0)).sum(-1)
        if bias is not None:
            out = out + bias
        if activation is not None and str(activation).lower() in ('silu', 'swish'):
            out = F.silu(out)
        return out

    try:
        __import__('causal_conv1d_cuda')
    except (ImportError, OSError):
        causal_conv = types.ModuleType('causal_conv1d_cuda')
        causal_conv.causal_conv1d_fwd = _conv1d_fwd
        causal_conv.causal_conv1d_update = _conv1d_update
        sys.modules['causal_conv1d_cuda'] = causal_conv

    try:
        __import__('selective_scan_cuda')
    except (ImportError, OSError):
        sys.modules['selective_scan_cuda'] = types.ModuleType('selective_scan_cuda')

_patch_mamba_cuda()


def _format_max_memory(max_memory):
    """Render a compact human-readable max_memory summary."""
    if not max_memory:
        return "default"

    def _fmt(v):
        if isinstance(v, int):
            return f"{v / 1e9:.0f}GB"
        return str(v)

    parts = []
    for key, val in max_memory.items():
        dev = f"cuda:{key}" if isinstance(key, int) else str(key)
        parts.append(f"{dev}={_fmt(val)}")
    return ", ".join(parts)


def _configured_max_memory_ratio(default=0.88):
    """Return the max-memory reserve ratio, optionally overridden by env."""
    raw = os.getenv("SMS_MAX_MEMORY_RATIO")
    if not raw:
        return default
    try:
        ratio = float(raw)
    except ValueError:
        print(f"  [WARN] Ignoring invalid SMS_MAX_MEMORY_RATIO={raw!r}")
        return default
    return min(max(ratio, 0.5), 0.98)


def _auto_max_memory(reserve_ratio=None):
    """Return a per-visible-GPU max_memory dict with some headroom for activations."""
    reserve_ratio = _configured_max_memory_ratio() if reserve_ratio is None else reserve_ratio
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
        return None

    max_memory = {}
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory
        max_memory[i] = int(total * reserve_ratio)
    max_memory["cpu"] = "100GiB"
    return max_memory


def _summarize_device_map(device_map):
    """Summarize how many modules are assigned to each device."""
    if not device_map:
        return "unavailable"

    counts = {}
    for dev in device_map.values():
        key = f"cuda:{dev}" if isinstance(dev, int) else str(dev)
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{dev}={count}" for dev, count in sorted(counts.items()))


def _normalize_no_split_modules(model):
    """Normalize HF no-split metadata for accelerate helpers."""
    no_split = getattr(model, "_no_split_modules", None)
    if no_split is None:
        return None
    if isinstance(no_split, str):
        return [no_split]
    if isinstance(no_split, (set, tuple, list)):
        return list(no_split)
    return None


def _get_submodule_or_none(model, dotted_name):
    cur = model
    try:
        for part in dotted_name.split("."):
            cur = getattr(cur, part)
        return cur
    except AttributeError:
        return None


def _find_layer_list_path(model):
    for path in (
        "model.layers",
        "backbone.layers",
        "transformer.h",
        "model.decoder.layers",
        "transformer.layers",
    ):
        obj = _get_submodule_or_none(model, path)
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return path, len(obj)
    return None, 0


def _tensor_nbytes(tensor, dtype=None):
    if tensor is None:
        return 0
    elem_size = torch.empty((), dtype=dtype or tensor.dtype).element_size()
    return tensor.numel() * elem_size


def _module_persistent_nbytes(module, dtype=torch.bfloat16, recurse=True):
    total = 0
    seen = set()
    for tensor in list(module.parameters(recurse=recurse)) + list(module.buffers(recurse=recurse)):
        ident = id(tensor)
        if ident in seen:
            continue
        seen.add(ident)
        total += _tensor_nbytes(tensor, dtype=dtype if tensor.is_floating_point() else tensor.dtype)
    return total


def _format_bytes(nbytes):
    return f"{nbytes / (1024 ** 3):.1f}GiB"


def _sms_compact_memory_ratio(default=0.78):
    raw = os.getenv("SMS_COMPACT_MEMORY_RATIO")
    if not raw:
        return default
    try:
        ratio = float(raw)
    except ValueError:
        print(f"  [WARN] Ignoring invalid SMS_COMPACT_MEMORY_RATIO={raw!r}")
        return default
    return min(max(ratio, 0.5), 0.95)


def _available_cuda_capacity_bytes(n_gpus):
    if not torch.cuda.is_available():
        return []
    ratio = _sms_compact_memory_ratio()
    return [
        int(torch.cuda.get_device_properties(i).total_memory * ratio)
        for i in range(n_gpus)
    ]


def _contiguous_layer_buckets(layer_bytes, n_buckets):
    total = sum(layer_bytes)
    target = total / max(n_buckets, 1)
    buckets = [[] for _ in range(n_buckets)]
    loads = [0 for _ in range(n_buckets)]
    bucket = 0
    for idx, nbytes in enumerate(layer_bytes):
        remaining_layers = len(layer_bytes) - idx
        remaining_buckets = n_buckets - bucket
        should_advance = (
            bucket < n_buckets - 1
            and buckets[bucket]
            and loads[bucket] + nbytes > target
            and remaining_layers >= remaining_buckets
        )
        if should_advance:
            bucket += 1
        buckets[bucket].append(idx)
        loads[bucket] += nbytes
    return buckets, loads


def _sms_weight_balanced_device_map(model, dtype=torch.bfloat16, compact=False):
    """Layer-contiguous SMS map using persistent tensor byte estimates.

    This is intentionally based on parameter/buffer shapes instead of module
    counts. It gives a better first-order estimate for MoE and uneven decoder
    blocks, and compact mode chooses the smallest visible-GPU prefix that fits
    under a conservative per-GPU memory ratio.
    """
    n_visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_visible == 0:
        return torch.device("cpu")
    if n_visible == 1:
        return torch.device("cuda:0")

    layers_path, n_layers = _find_layer_list_path(model)
    if layers_path is None:
        return _sms_sequential_device_map(model)

    layers = _get_submodule_or_none(model, layers_path)
    layer_bytes = [
        _module_persistent_nbytes(layer, dtype=dtype, recurse=True)
        for layer in layers
    ]

    prefix = layers_path.rsplit(".", 1)[0]
    first_extra = 0
    last_extra = 0
    for key in (
        f"{prefix}.embed_tokens",
        f"{prefix}.wte",
        "model.embed_tokens",
        "backbone.embed_tokens",
        "transformer.wte",
    ):
        mod = _get_submodule_or_none(model, key)
        if mod is not None:
            first_extra += _module_persistent_nbytes(mod, dtype=dtype, recurse=True)
            break
    for key in (
        f"{prefix}.norm",
        f"{prefix}.norm_f",
        "model.norm",
        "model.norm_f",
        "backbone.norm",
        "backbone.norm_f",
        "transformer.ln_f",
        "lm_head",
        "embed_out",
    ):
        mod = _get_submodule_or_none(model, key)
        if mod is not None:
            last_extra += _module_persistent_nbytes(mod, dtype=dtype, recurse=True)

    capacities = _available_cuda_capacity_bytes(n_visible)
    n_target = n_visible
    if compact and capacities:
        for candidate in range(1, n_visible + 1):
            _, loads = _contiguous_layer_buckets(layer_bytes, candidate)
            loads = list(loads)
            if loads:
                loads[0] += first_extra
                loads[-1] += last_extra
            if all(loads[i] <= capacities[i] for i in range(candidate)):
                n_target = candidate
                break

    buckets, loads = _contiguous_layer_buckets(layer_bytes, n_target)
    if loads:
        loads[0] += first_extra
        loads[-1] += last_extra

    dmap = {}
    for dev, bucket in enumerate(buckets):
        for layer_idx in bucket:
            dmap[f"{layers_path}.{layer_idx}"] = f"cuda:{dev}"

    def _add_if_exists(key, dev):
        if _get_submodule_or_none(model, key) is not None:
            dmap[key] = dev

    for key in (
        f"{prefix}.embed_tokens",
        f"{prefix}.wte",
        "model.embed_tokens",
        "backbone.embed_tokens",
        "transformer.wte",
    ):
        _add_if_exists(key, "cuda:0")
    last_dev = f"cuda:{n_target - 1}"
    for key in (
        f"{prefix}.norm",
        f"{prefix}.norm_f",
        "model.norm",
        "model.norm_f",
        "backbone.norm",
        "backbone.norm_f",
        "transformer.ln_f",
        "lm_head",
        "embed_out",
    ):
        _add_if_exists(key, last_dev)

    def _covered(name):
        for prefix_name in dmap:
            if name == prefix_name or name.startswith(prefix_name + "."):
                return True
        return False

    for name, mod in model.named_modules():
        if not name or _covered(name):
            continue
        owns_param = any(True for _ in mod.named_parameters(recurse=False))
        owns_buf = any(True for _ in mod.named_buffers(recurse=False))
        if owns_param or owns_buf:
            dmap[name] = last_dev if name.endswith(("lm_head", "embed_out", "norm", "norm_f", "ln_f")) else "cuda:0"

    loads_s = ", ".join(f"cuda:{i}~{_format_bytes(n)}" for i, n in enumerate(loads))
    mode = "compact" if compact else "balanced"
    print(f"  SMS {mode} device map: {n_layers} layers over {n_target}/{n_visible} GPU(s)")
    print(f"  Estimated persistent bytes: {loads_s}")
    print(f"  Dispatch map summary: {_summarize_device_map(dmap)}")
    return dmap


def _causal_lm_config(config):
    """Return a text-only CausalLM config when a repo wraps one.

    Qwen3.5 multimodal NVFP4 checkpoints store the language model under
    `model.language_model.*` and expose the usable CausalLM shape in
    `text_config`. The pruning/eval pipeline is text-only, so instantiate the
    text model instead of the vision-language wrapper.
    """
    text_config = getattr(config, "text_config", None)
    if text_config is None:
        return config
    if getattr(config, "vocab_size", None) is not None:
        return config
    if getattr(text_config, "vocab_size", None) is None:
        return config
    if hasattr(config, "_name_or_path"):
        text_config._name_or_path = config._name_or_path
    return text_config


def _sms_sequential_device_map(model):
    """Explicit deterministic map for SMS jobs.

    The regular accelerate auto-map estimates memory as if every linear
    stayed BF16 dense. SMS packed-native jobs do not have that profile, so
    the auto-map often spreads small models unnecessarily or makes uneven
    choices for 120B. This map is intentionally simple: a single visible GPU
    stays single-GPU, while multi-GPU jobs are split by transformer layer
    ranges with embeddings on the first GPU and final norm/lm_head on the
    last GPU.
    """
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus == 0:
        return torch.device("cpu")
    if n_gpus == 1:
        return torch.device("cuda:0")

    layers_path, n_layers = _find_layer_list_path(model)
    if layers_path is None:
        return {name: f"cuda:{min(i, n_gpus - 1)}"
                for i, (name, _) in enumerate(model.named_children())}

    dmap = {}
    first_prefix = layers_path.rsplit(".", 1)[0]
    for i in range(n_layers):
        dev = min((i * n_gpus) // max(n_layers, 1), n_gpus - 1)
        dmap[f"{layers_path}.{i}"] = f"cuda:{dev}"

    def _add_if_exists(key, dev):
        if _get_submodule_or_none(model, key) is not None:
            dmap[key] = dev

    # Common embeddings and final heads. Keep only keys that exist in the
    # current architecture; passing broad fallback names to accelerate slows
    # hook attachment and can trigger unnecessary device moves.
    for key in (
        f"{first_prefix}.embed_tokens",
        f"{first_prefix}.wte",
        "model.embed_tokens",
        "backbone.embed_tokens",
        "transformer.wte",
    ):
        _add_if_exists(key, "cuda:0")
    last_dev = f"cuda:{n_gpus - 1}"
    for key in (
        f"{first_prefix}.norm",
        f"{first_prefix}.norm_f",
        "model.norm",
        "model.norm_f",
        "backbone.norm",
        "backbone.norm_f",
        "transformer.ln_f",
        "lm_head",
        "embed_out",
    ):
        _add_if_exists(key, last_dev)

    def _covered(name):
        for prefix in dmap:
            if name == prefix or name.startswith(prefix + "."):
                return True
        return False

    # Cover remaining parameter/buffer-owning leaf modules without adding
    # a root entry. A root mapping makes accelerate treat the whole model as
    # one execution block and can migrate tensors back to cuda:0 during hook
    # attachment, defeating the explicit SMS split.
    for name, mod in model.named_modules():
        if not name or _covered(name):
            continue
        owns_param = any(True for _ in mod.named_parameters(recurse=False))
        owns_buf = any(True for _ in mod.named_buffers(recurse=False))
        if owns_param or owns_buf:
            dmap[name] = last_dev if name.endswith(("lm_head", "embed_out", "norm", "norm_f", "ln_f")) else "cuda:0"
    print(f"  SMS explicit device map: {n_layers} layers over {n_gpus} GPU(s)")
    print(f"  Dispatch map summary: {_summarize_device_map(dmap)}")
    return dmap


def _resolve_dispatch_device_map(model, device_map="auto", dtype=torch.bfloat16):
    """Resolve a concrete device map or single device for inference."""
    if isinstance(device_map, dict):
        print(f"  Dispatch map summary: {_summarize_device_map(device_map)}")
        return device_map

    if isinstance(device_map, torch.device):
        return device_map

    if isinstance(device_map, str) and device_map.startswith("cuda"):
        return torch.device(device_map)

    if isinstance(device_map, str) and device_map in {"single", "cuda"}:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if isinstance(device_map, str) and device_map in {"sms", "sms_auto", "sequential"}:
        if os.getenv("SMS_AUTO_COMPACT", "").strip().lower() in {"1", "true", "yes", "on"}:
            return _sms_weight_balanced_device_map(model, dtype=dtype, compact=True)
        return _sms_sequential_device_map(model)

    if isinstance(device_map, str) and device_map in {"sms_balanced", "balanced_sms"}:
        return _sms_weight_balanced_device_map(model, dtype=dtype, compact=False)

    if isinstance(device_map, str) and device_map in {"sms_compact", "compact_sms", "sms_auto_compact"}:
        return _sms_weight_balanced_device_map(model, dtype=dtype, compact=True)

    if device_map != "auto":
        return device_map

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus == 0:
        return torch.device("cpu")
    if n_gpus == 1:
        return torch.device("cuda:0")

    from accelerate import infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    no_split = _normalize_no_split_modules(model)
    max_memory = _auto_max_memory()
    balanced_memory = get_balanced_memory(
        model,
        max_memory=max_memory,
        no_split_module_classes=no_split,
        dtype=dtype,
    )
    device_map_resolved = infer_auto_device_map(
        model,
        max_memory=balanced_memory,
        no_split_module_classes=no_split,
        dtype=dtype,
    )
    print(f"  Multi-GPU balanced max_memory: {_format_max_memory(balanced_memory)}")
    print(f"  Dispatch map summary: {_summarize_device_map(device_map_resolved)}")
    return _collapse_single_device_map(device_map_resolved)


def _place_inference_model(model, resolved_device_map):
    """Dispatch a model to a device map or move it onto a single device."""
    if isinstance(resolved_device_map, dict):
        from accelerate import dispatch_model
        return dispatch_model(model, resolved_device_map)
    if isinstance(resolved_device_map, str) and resolved_device_map in {"cpu", "disk"}:
        return model.to(resolved_device_map)
    if isinstance(resolved_device_map, torch.device):
        return model.to(resolved_device_map)
    return model


def _collapse_single_device_map(device_map):
    """Convert an all-on-one-device dispatch map into a concrete device."""
    if not isinstance(device_map, dict) or not device_map:
        return device_map

    values = []
    for dev in device_map.values():
        if isinstance(dev, str) and dev in {"cpu", "disk", "meta"}:
            return device_map
        values.append(dev)

    normalized = []
    for dev in values:
        if isinstance(dev, int):
            normalized.append(f"cuda:{dev}")
        else:
            normalized.append(str(dev))

    unique = sorted(set(normalized))
    if len(unique) == 1:
        return torch.device(unique[0])
    return device_map


def get_model_input_device(model):
    """Best-effort input device for sharded or single-device models."""
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        preferred_suffixes = (
            "embed_tokens",
            "wte",
            "word_embeddings",
            "embeddings",
        )
        for suffix in preferred_suffixes:
            for name, dev in device_map.items():
                if name == suffix or name.endswith(f".{suffix}"):
                    if isinstance(dev, int):
                        return torch.device(f"cuda:{dev}")
                    if isinstance(dev, str) and dev not in {"cpu", "disk", "meta"}:
                        return torch.device(dev)

        for dev in device_map.values():
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")
            if isinstance(dev, str) and dev not in {"cpu", "disk", "meta"}:
                return torch.device(dev)

    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def _is_nvfp4_packed(model_name):
    """Check if model uses NVFP4 packed format (uint8 weights)."""
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        # NVFP4 models typically have quantization_config or "-NVFP4" in name
        return "NVFP4" in model_name.upper() or hasattr(config, "quantization_config")
    except Exception:
        return False


def _load_nvfp4_dequantized(model_name, device_map="auto"):
    """Load NVFP4 packed model, dequantize to bf16, return as standard model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import os, json

    print(f"  Loading NVFP4 model: {model_name}")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    # Find base model architecture
    # Load as base architecture (fp16 shapes), ignoring quantization
    if hasattr(config, 'quantization_config'):
        delattr(config, 'quantization_config')
    config = _set_attention_implementation(_causal_lm_config(config), model_name)

    # Create empty model with correct architecture
    base_model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16,
                                                   trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Download NVFP4 weights
    print(f"  Downloading NVFP4 checkpoint...")
    index_path = hf_hub_download(model_name, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    shard_files = sorted(set(index["weight_map"].values()))

    nvfp4_sd = {}
    for sf in shard_files:
        path = hf_hub_download(model_name, sf)
        nvfp4_sd.update(load_file(path))
    print(f"  Loaded {len(nvfp4_sd)} tensors from {len(shard_files)} shards")

    # Dequantize packed weights once and keep the exact stored quantized state.
    bf16_sd = dequantize_packed_state_dict(nvfp4_sd, dtype=torch.bfloat16)
    for key, val in list(bf16_sd.items()):
        if torch.is_tensor(val) and torch.is_floating_point(val) and val.dtype != torch.bfloat16:
            bf16_sd[key] = val.to(torch.bfloat16)

    # Load dequantized weights
    missing, unexpected = base_model.load_state_dict(bf16_sd, strict=False)
    loaded = len(bf16_sd) - len(missing)
    print(f"  Dequantized: {loaded} layers loaded, {len(missing)} missing")

    del nvfp4_sd, bf16_sd
    gc.collect()

    resolved_device_map = _resolve_dispatch_device_map(
        base_model,
        device_map=device_map,
        dtype=torch.bfloat16,
    )
    base_model = _place_inference_model(base_model, resolved_device_map)

    base_model.eval()
    return base_model, tok


def _load_hf_packed_state_dict(model_name):
    """Download a full packed state dict from a Hugging Face model repo."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import json
    from pathlib import Path

    local_root = Path(str(model_name))
    if local_root.exists():
        index_path = local_root / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path) as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
        elif (local_root / "model.safetensors").exists():
            shard_files = ["model.safetensors"]
        else:
            raise FileNotFoundError(
                f"No safetensors checkpoint found under local NVFP4 path: {local_root}"
            )

        packed_sd = {}
        for shard_file in shard_files:
            packed_sd.update(load_file(str(local_root / shard_file)))
        return _normalize_hf_nvfp4_state_dict(packed_sd), shard_files

    try:
        index_path = hf_hub_download(model_name, "model.safetensors.index.json")
        with open(index_path) as f:
            index = json.load(f)
        shard_files = sorted(set(index["weight_map"].values()))
    except Exception as exc:
        # Some small NVFP4 repos publish a single model.safetensors without an
        # index file. Keep the indexed path as the default but support that
        # standard safetensors layout as well.
        try:
            hf_hub_download(model_name, "model.safetensors")
        except Exception:
            raise exc
        shard_files = ["model.safetensors"]

    packed_sd = {}
    for shard_file in shard_files:
        path = hf_hub_download(model_name, shard_file)
        packed_sd.update(load_file(path))
    return _normalize_hf_nvfp4_state_dict(packed_sd), shard_files


def _normalize_hf_nvfp4_state_dict(state_dict):
    """Normalize known upstream NVFP4 tensor naming into SMS packed layout.

    NVIDIA repos already publish the expected keys:
    ``*.weight``, ``*.weight_scale``, and ``*.weight_scale_2``.
    RedHat Qwen NVFP4 repos publish the same packed payload as
    ``*.weight_packed`` plus ``*.weight_global_scale``. Map those names once at
    load time so the rest of the SMS pipeline can stay layout-agnostic.
    Llama-4 multimodal repos store the text model under ``language_model.*``;
    SMS instantiates the ``text_config`` CausalLM, so strip that wrapper prefix
    and drop vision/projector tensors.
    """
    out = {}
    for key, value in state_dict.items():
        if key.endswith(".weight_packed"):
            out[key[:-len("_packed")]] = value
        elif key.endswith(".weight_global_scale"):
            base = key[:-len(".weight_global_scale")]
            out[f"{base}.weight_scale_2"] = value.reshape(()).float().reciprocal()
        elif key.endswith(".input_global_scale"):
            base = key[:-len(".input_global_scale")]
            out[f"{base}.input_scale"] = value.reshape(()).float().reciprocal()
        else:
            out[key] = value

    text_prefix = None
    for prefix in ("language_model.", "model.language_model."):
        if any(k.startswith(prefix) for k in out):
            text_prefix = prefix
            break
    if text_prefix is None:
        return out

    text_out = {}
    for key, value in out.items():
        if key.startswith(text_prefix):
            text_out[key[len(text_prefix):]] = value
        elif key.startswith("lm_head."):
            # RedHat Qwen NVFP4 checkpoints store the language backbone under
            # ``model.language_model.*`` but keep the output head at top level.
            # Preserve it when stripping the wrapper prefix; otherwise the
            # loader ties or zero-fills lm_head and original-checkpoint evals
            # collapse while SMS local checkpoints remain fine.
            text_out[key] = value
    return text_out


def _build_native_packed_model(model_name, packed_sd, device_map="auto"):
    """Build a native packed-runtime model from an on-disk packed state dict."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config = _set_attention_implementation(_causal_lm_config(config), model_name)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        resolved_device_map = _resolve_dispatch_device_map(
            model,
            device_map=device_map,
            dtype=torch.bfloat16,
        )
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    packed_modules = packed_module_names_from_state_dict(packed_sd)
    # NVFP4Linear.__init__ allocates real uint8/FP8/FP32 buffers via
    # register_buffer + torch.empty. Without init_empty_weights wrapping
    # this, the per-layer buffer alloc explodes CPU RAM by ~35 GB on 70B
    # before load_state_dict(assign=True) replaces them. Keep them meta
    # so assignment is the only allocation path.
    with init_empty_weights():
        replaced = replace_packed_linears(model, packed_modules)
    missing, unexpected = model.load_state_dict(packed_sd, strict=False, assign=True)
    del packed_sd
    gc.collect()

    model = _place_inference_model(model, resolved_device_map)
    model.eval()

    placement = (
        _summarize_device_map(resolved_device_map)
        if isinstance(resolved_device_map, dict)
        else str(resolved_device_map)
    )
    print(f"  Native NVFP4 runtime: {len(replaced)} packed linears on {placement}")
    if unexpected:
        print(f"  [WARN] Unexpected packed keys skipped: {len(unexpected)}")
    if missing:
        ignored_suffixes = ("rotary_emb.inv_freq", "input_scale", "k_scale", "v_scale")
        missing = [key for key in missing if not key.endswith(ignored_suffixes)]
        if missing:
            print(f"  [WARN] Missing keys while loading packed model: {len(missing)}")
    return model, tok


def load_native_packed_model_and_tokenizer(model_name, device_map="auto"):
    """Load HF NVFP4 model with streaming GPU dequant (per-layer, no CPU bulk).
    Returns BF16 dense model — fast F.linear forward, ~3.3× more GPU memory
    than NVFP4Linear-with-Triton-per-forward path but ~20× faster inference."""
    from .nvfp4 import state_dict_has_packed_weights
    if not native_nvfp4_available():
        return _load_nvfp4_dequantized(model_name, device_map)
    print(f"  Loading NVFP4 model with streaming GPU dequant: {model_name}")
    packed_sd, shard_files = _load_hf_packed_state_dict(model_name)
    if not state_dict_has_packed_weights(packed_sd):
        del packed_sd
        return _load_nvfp4_dequantized(model_name, device_map)
    from .nvfp4_fast_load import load_dequantized_streaming_student
    model, tok = load_dequantized_streaming_student(
        model_name, packed_sd, device_map=device_map, dtype=torch.bfloat16,
    )
    del packed_sd
    return model, tok


def load_local_packed_checkpoint_model_and_tokenizer(model_name, checkpoint_path, device_map="auto"):
    """Load a locally-saved packed checkpoint with streaming GPU dequant.
    Per-layer dequant directly on the target GPU; no CPU bulk dequant peak."""
    from .io import load_raw_checkpoint
    from .nvfp4 import state_dict_has_packed_weights

    sd, meta, checkpoint_dir = load_raw_checkpoint(checkpoint_path)
    if sd is None:
        return None, None, None

    if not native_nvfp4_available() or not state_dict_has_packed_weights(sd):
        # Fallback: dense load via legacy bulk path.
        model, tok = load_model_and_tokenizer(model_name, device_map)
        dense_sd = dequantize_packed_state_dict(sd, dtype=torch.bfloat16)
        model.load_state_dict(dense_sd, strict=False)
        return model, tok, meta

    print(f"  Loading packed checkpoint with streaming GPU dequant: {checkpoint_dir}")
    from .nvfp4_fast_load import load_dequantized_streaming_student
    model, tok = load_dequantized_streaming_student(
        model_name, sd, device_map=device_map, dtype=torch.bfloat16,
    )
    del sd
    return model, tok, meta


def load_local_packed_model_and_tokenizer(model_name, output_dir, variant, device_map="auto"):
    """Backward-compatible wrapper for a locally-saved packed checkpoint."""
    checkpoint_path = os.path.join(output_dir, variant)
    return load_local_packed_checkpoint_model_and_tokenizer(
        model_name,
        checkpoint_path,
        device_map=device_map,
    )


def load_model_and_tokenizer(model_name, device_map="auto", runtime="dense"):
    if runtime == "native":
        if not _is_nvfp4_packed(model_name):
            raise ValueError(f"Native runtime only supports packed NVFP4 models, got: {model_name}")
        return load_native_packed_model_and_tokenizer(model_name, device_map)

    # Auto-detect NVFP4 packed models
    if _is_nvfp4_packed(model_name):
        return _load_nvfp4_dequantized(model_name, device_map)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    max_memory = None
    if device_map == "auto" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        max_memory = _auto_max_memory()
        print(f"  Multi-GPU max_memory: {_format_max_memory(max_memory)}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name, low_cpu_mem_usage=True,
        torch_dtype="auto", device_map=device_map,
        max_memory=max_memory,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


_CALIB_CACHE = {}

CALIB_SOURCE_CHOICES = (
    "wikitext",
    "c4",
    "mixed",
    "external_mix",
    "pg19_fineweb",
    "mixed_external",
)


def _load_c4_train_texts(n_samples=4000):
    """Stream the first N non-empty documents from C4 train split."""
    from datasets import load_dataset
    stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
    texts = []
    iterator = iter(stream)
    try:
        for ex in iterator:
            t = ex.get("text", "")
            if t and t.strip():
                texts.append(t)
            if len(texts) >= n_samples:
                break
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    return texts


def _load_streaming_texts(dataset, config=None, split="train", n_samples=4000,
                          text_field="text"):
    """Stream non-empty text documents from a Hugging Face dataset."""
    from datasets import load_dataset
    if config:
        stream = load_dataset(dataset, config, split=split, streaming=True)
    else:
        stream = load_dataset(dataset, split=split, streaming=True)
    texts = []
    iterator = iter(stream)
    try:
        for ex in iterator:
            t = ex.get(text_field, "")
            if t and t.strip():
                texts.append(t)
            if len(texts) >= n_samples:
                break
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    return texts


def _load_dataset_texts(dataset, split, n_samples=4000, config=None,
                        text_field="text", title_field=None):
    """Load a bounded non-streaming dataset slice and return non-empty texts."""
    from datasets import load_dataset
    slice_split = f"{split}[:{n_samples}]"
    if config:
        ds = load_dataset(dataset, config, split=slice_split)
    else:
        ds = load_dataset(dataset, split=slice_split)
    texts = []
    for ex in ds:
        body = ex.get(text_field, "")
        if title_field:
            title = ex.get(title_field, "")
            body = f"{title}\n{body}" if title else body
        if body and body.strip():
            texts.append(body)
    return texts


def _interleave_lists(lists):
    out = []
    n = max((len(xs) for xs in lists), default=0)
    for i in range(n):
        for xs in lists:
            if i < len(xs):
                out.append(xs[i])
    return out


def _text_chunks(text, max_chars=6000, min_chars=200):
    text = (text or "").strip()
    if not text:
        return
    for start in range(0, len(text), max_chars):
        chunk = text[start:start + max_chars].strip()
        if len(chunk) >= min_chars:
            yield chunk


def _load_streaming_text_chunks(dataset, config=None, split="train",
                                n_chunks=4000, text_field="text",
                                max_chars=6000, min_chars=200):
    """Stream bounded, non-empty text chunks from a Hugging Face dataset."""
    from datasets import load_dataset
    if config:
        stream = load_dataset(dataset, config, split=split, streaming=True)
    else:
        stream = load_dataset(dataset, split=split, streaming=True)
    chunks = []
    iterator = iter(stream)
    for ex in iterator:
        for chunk in _text_chunks(ex.get(text_field, ""), max_chars=max_chars,
                                  min_chars=min_chars):
            chunks.append(chunk)
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


def _load_external_mix_texts(n_samples_per_source=4000):
    """Non-Wiki/C4 FT corpus from small, stable public text datasets."""
    sources = [
        _load_dataset_texts("fancyzhx/ag_news", "train", n_samples_per_source),
        _load_dataset_texts("stanfordnlp/imdb", "unsupervised",
                            n_samples_per_source),
        _load_dataset_texts("SetFit/20_newsgroups", "train",
                            n_samples_per_source),
        _load_dataset_texts("dbpedia_14", "train", n_samples_per_source,
                            text_field="content", title_field="title"),
    ]
    return _interleave_lists(sources)


def _load_pg19_fineweb_texts(n_chunks_per_source=4000):
    """1:1 PG-19 + FineWeb-Edu FT corpus, excluding WikiText and C4.

    PG-19 documents are full books and FineWeb-Edu documents vary widely in
    length, so both sources are chunked before interleaving. This keeps the
    mix close to 1:1 at the text-window level used by the FT tokenizer.
    """
    cache_path = os.environ.get(
        "SMS_PG19_FINEWEB_CACHE",
        f"output/dataset_cache/pg19_fineweb_1to1_{n_chunks_per_source}x6000.jsonl",
    )
    if os.path.exists(cache_path):
        import json
        texts = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                text = json.loads(line).get("text", "")
                if text.strip():
                    texts.append(text)
        if texts:
            return texts

    pg19 = _load_streaming_text_chunks(
        "emozilla/pg19",
        split="train",
        n_chunks=n_chunks_per_source,
        text_field="text",
    )
    fineweb = _load_streaming_text_chunks(
        "HuggingFaceFW/fineweb-edu",
        split="train",
        n_chunks=n_chunks_per_source,
        text_field="text",
    )
    return _interleave_lists([pg19, fineweb])


def load_calib_and_eval_texts(quick_test=False, calib_source="wikitext"):
    """Calibration paragraphs + wikitext-2 test eval texts.

    ``calib_source`` controls the calibration corpus:
      - ``wikitext`` (default): wikitext-2 train split.
      - ``c4``: C4 en train stream, first 4K docs.
      - ``mixed``: 50% wikitext + 50% C4 interleaved (balances
        formal-encyclopedic vs web-diverse distribution).
      - ``external_mix``: AG News + IMDB unsupervised + 20 Newsgroups
        + DBPedia train slices. This avoids WikiText and C4 entirely.
      - ``pg19_fineweb``: 1:1 PG-19 + FineWeb-Edu chunks. This avoids
        WikiText and C4 while staying closer to language-modeling text.
      - ``mixed_external``: WikiText train + C4 train + external_mix
        interleaved. This keeps the PPL recovery distribution while adding
        non-eval task-like text for downstream accuracy robustness.
    Eval texts are always wikitext-2 test for comparability.
    """
    from datasets import load_dataset
    evds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    etx = [t for t in evds["text"] if t.strip()]
    if quick_test:
        etx = etx[:200]

    key = (calib_source, bool(quick_test))
    if key in _CALIB_CACHE:
        return _CALIB_CACHE[key], etx

    if calib_source == "wikitext":
        cds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ctx = [t for t in cds["text"] if t.strip()]
    elif calib_source == "c4":
        ctx = _load_c4_train_texts(n_samples=4000)
    elif calib_source == "mixed":
        cds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        wt = [t for t in cds["text"] if t.strip()][:12000]
        c4 = _load_c4_train_texts(n_samples=12000)
        ctx = []
        # Interleave so truncation still sees both distributions.
        n = max(len(wt), len(c4))
        for i in range(n):
            if i < len(wt):
                ctx.append(wt[i])
            if i < len(c4):
                ctx.append(c4[i])
    elif calib_source == "external_mix":
        ctx = _load_external_mix_texts(n_samples_per_source=4000)
    elif calib_source == "pg19_fineweb":
        ctx = _load_pg19_fineweb_texts(n_chunks_per_source=4000)
    elif calib_source == "mixed_external":
        cds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        wt = [t for t in cds["text"] if t.strip()][:8000]
        c4 = _load_c4_train_texts(n_samples=8000)
        ext = _load_external_mix_texts(n_samples_per_source=2000)
        ctx = _interleave_lists([wt, c4, ext])
    else:
        raise ValueError(f"Unknown calib_source: {calib_source}")

    _CALIB_CACHE[key] = ctx
    return ctx, etx


_C4_CACHE = None


def load_c4_eval_texts(n_samples=2048, quick_test=False, cache_dir=None):
    """Load a fixed-size subset of the C4 validation split for PPL eval.

    Uses streaming mode (first `n_samples` non-empty documents) so we don't
    materialize the full validation set. Result is cached per-process.
    """
    global _C4_CACHE
    if quick_test:
        n_samples = min(n_samples, 200)

    cache_root = (
        None if cache_dir is None else os.path.abspath(os.fspath(cache_dir))
    )
    cache_key = (n_samples, bool(quick_test), cache_root)
    if _C4_CACHE and _C4_CACHE[0] == cache_key:
        return _C4_CACHE[1]

    if cache_root is not None:
        import json
        from pathlib import Path

        cache_path = Path(cache_root) / f"c4_validation_first_{n_samples}.json"
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            texts = payload.get("texts") if isinstance(payload, dict) else payload
            if not isinstance(texts, list) or len(texts) < n_samples:
                raise ValueError(
                    f"Invalid C4 eval cache {cache_path}: expected at least "
                    f"{n_samples} text entries"
                )
            texts = [str(text) for text in texts[:n_samples]]
            _C4_CACHE = (cache_key, texts)
            return texts

    from datasets import load_dataset
    stream = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    texts = []
    iterator = iter(stream)
    try:
        for ex in iterator:
            t = ex.get("text", "")
            if t and t.strip():
                texts.append(t)
            if len(texts) >= n_samples:
                break
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    _C4_CACHE = (cache_key, texts)
    return texts


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def flush_gpu_memory(wait=False, max_wait_secs=60):
    """Force GPU memory cleanup. Set wait=True to block until memory is released."""
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    if not wait:
        return
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
    for _retry in range(max_wait_secs // 2):
        alloc = torch.cuda.memory_allocated() / 1e9
        if alloc <= 0.1:
            break
        print(f"  Waiting for GPU memory release... ({alloc:.2f}GB still allocated)")
        time.sleep(2)
        gc.collect()
        torch.cuda.empty_cache()
    alloc = torch.cuda.memory_allocated() / 1e9
    if alloc > 0.1:
        print(f"  WARNING: {alloc:.2f}GB GPU memory still allocated after {max_wait_secs}s wait")
    else:
        print(f"  GPU memory cleared ({alloc:.3f}GB allocated)")


def find_transformer_blocks(model):
    for attr_path in ["model.layers", "transformer.h", "model.decoder.layers",
                       "transformer.layers"]:
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if isinstance(obj, nn.ModuleList) and len(obj) > 0:
                return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("Cannot find transformer blocks")


def collect_activations(model, tokenizer, layer_names, calib_texts, n_chunks=128):
    """Collect activation stats for AWQ."""
    from .collectors import ActivationCollector
    col = ActivationCollector(model, layer_names)
    dev = get_model_input_device(model)
    ce = tokenizer("\n\n".join(calib_texts[:500]),
                   return_tensors="pt", truncation=True, max_length=128 * 256)
    ci = ce.input_ids.to(dev)
    nc = min(n_chunks, ci.shape[1] // 2048)
    from tqdm.auto import tqdm
    for i in tqdm(range(nc), desc="Collecting activations", leave=False):
        with torch.no_grad():
            model(ci[:, i * 2048:(i + 1) * 2048])
    col.remove()
    print(f"  Collected activations for {len(col.stats)} layers")
    return col


def collect_input_samples(model, tokenizer, layer_names, calib_texts,
                          n_chunks=32, max_samples=256):
    """Collect input samples for OmniQuant/learned rounding."""
    from .collectors import InputSampleCollector
    col = InputSampleCollector(model, layer_names, max_samples)
    dev = get_model_input_device(model)
    ce = tokenizer("\n\n".join(calib_texts[:200]),
                   return_tensors="pt", truncation=True, max_length=64 * 256)
    ci = ce.input_ids.to(dev)
    nc = min(n_chunks, ci.shape[1] // 2048)
    from tqdm.auto import tqdm
    for i in tqdm(range(nc), desc="Collecting samples", leave=False):
        with torch.no_grad():
            model(ci[:, i * 2048:(i + 1) * 2048])
    col.remove()
    print(f"  Collected samples for {len(col.samples)} layers")
    return col
