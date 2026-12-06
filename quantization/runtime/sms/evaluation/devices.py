"""Device discovery, safe CUDA cleanup and hybrid-generation compatibility."""

import os

import torch

from ..utils import get_model_input_device


def _device_from_map_value(dev):
    if isinstance(dev, int):
        return torch.device(f"cuda:{dev}")
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str) and dev not in {"cpu", "disk", "meta"}:
        return torch.device(dev)
    return None


def _model_output_device(model):
    """Best-effort logits/lm_head device for sharded inference models."""
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        preferred_suffixes = (
            "lm_head",
            "embed_out",
            "output",
            "score",
        )
        for suffix in preferred_suffixes:
            for name, dev in device_map.items():
                if name == suffix or name.endswith(f".{suffix}"):
                    out = _device_from_map_value(dev)
                    if out is not None:
                        return out

        last = None
        for dev in device_map.values():
            out = _device_from_map_value(dev)
            if out is not None:
                last = out
        if last is not None:
            return last

    for name, module in model.named_modules():
        if name == "lm_head" or name.endswith(".lm_head"):
            for p in module.parameters(recurse=False):
                if p.device.type != "meta":
                    return p.device
    return get_model_input_device(model)


def _model_cuda_devices(model):
    devices = set()
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for dev in device_map.values():
            out = _device_from_map_value(dev)
            if out is not None and out.type == "cuda":
                devices.add(str(out))
    if devices:
        return devices
    for p in model.parameters():
        if p.device.type == "cuda":
            devices.add(str(p.device))
    return devices


def _is_nemotron_h_model(model):
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "")).lower()
    archs = " ".join(str(x).lower() for x in getattr(cfg, "architectures", []) or [])
    cls_name = type(model).__name__.lower()
    return (
        "nemotron" in model_type or "nemotron" in archs or "nemotron" in cls_name
    ) and (
        hasattr(cfg, "n_routed_experts")
        or hasattr(cfg, "num_experts_per_tok")
        or "nemotronh" in archs
        or "nemotronh" in cls_name
    )


def _patch_nemotron_h_generation_cache_position(model):
    if not _is_nemotron_h_model(model):
        return
    if getattr(model, "_sms_cache_position_patch", False):
        return

    prepare = getattr(model, "prepare_inputs_for_generation", None)
    if prepare is None:
        return

    def _sms_prepare_inputs_for_generation(
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        if cache_position is None and past_key_values is not None:
            source = input_ids if input_ids is not None else inputs_embeds
            if source is not None:
                cache_position = torch.arange(
                    source.shape[1],
                    device=source.device,
                    dtype=torch.long,
                )
        return prepare(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )

    model.prepare_inputs_for_generation = _sms_prepare_inputs_for_generation
    model._sms_cache_position_patch = True


def _default_acc_max_batch_size(is_model_parallel):
    """Heuristic cap for lm-eval's auto batch-size search.

    The cap is not the final batch size: lm-eval starts here and backs off on
    OOM. A low cap therefore silently leaves throughput on the table. B200/H100
    class multi-GPU runs have enough activation headroom to probe above 16.
    """
    raw = os.environ.get("SMS_EVAL_ACC_MAX_BATCH_SIZE")
    if raw:
        return int(raw)
    if not is_model_parallel:
        return 64
    if not torch.cuda.is_available():
        return 16
    min_total_gib = min(
        torch.cuda.get_device_properties(i).total_memory
        for i in range(torch.cuda.device_count())
    ) / (1024**3)
    if min_total_gib >= 140:
        return 64
    if min_total_gib >= 75:
        return 32
    return 16


def _default_ppl_max_batch_size(model):
    """Heuristic upper bound for PPL batch probing.

    This is only a probe cap. The actual selected batch is found by running
    increasingly large forwards and backing off on OOM.
    """
    raw = os.environ.get("SMS_EVAL_PPL_MAX_BATCH_SIZE")
    if raw:
        return max(1, int(raw))
    if not torch.cuda.is_available():
        return 1
    if _is_nemotron_h_model(model):
        # NemotronH hybrid/MoE kernels can leave the CUDA context poisoned when
        # probing very large sliding-window batches. Batch 8 has been validated
        # on the 120B checkpoint and still gives real batched PPL throughput.
        return 8

    devices = _model_cuda_devices(model)
    cuda_idxs = []
    for dev in devices:
        try:
            cuda_idxs.append(torch.device(dev).index)
        except Exception:
            pass
    if not cuda_idxs:
        cuda_idxs = list(range(torch.cuda.device_count()))

    min_total_gib = min(
        torch.cuda.get_device_properties(i).total_memory for i in cuda_idxs
    ) / (1024**3)
    if min_total_gib >= 140:
        return 64
    if min_total_gib >= 75:
        return 32
    if min_total_gib >= 40:
        return 16
    return 8


def _cuda_cleanup():
    import gc

    gc.collect()
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def _cuda_sync_all():
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def _is_cuda_oom(exc):
    msg = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in msg
        or "cuda error: out of memory" in msg
    )
