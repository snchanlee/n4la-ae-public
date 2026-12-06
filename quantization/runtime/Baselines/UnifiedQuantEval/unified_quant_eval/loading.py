from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from types import MethodType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .provenance import (
    GpuQuery,
    ProvenanceBuildInputs,
    ProvenanceConfig,
    build_provenance_record,
    preflight_provenance,
    revision_kwargs,
)
from .provenance_runtime import JsonObject, TokenizerLike


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: torch.nn.Module
    tokenizer: TokenizerLike
    source_kind: str
    metadata: JsonObject | None = None
    provenance: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class DtypeError(ValueError):
    dtype: str

    def __str__(self) -> str:
        return f"Unknown dtype: {self.dtype}"


@dataclass(frozen=True, slots=True)
class InputKindError(ValueError):
    input_kind: str

    def __str__(self) -> str:
        return f"Unknown input_kind: {self.input_kind}"


@dataclass(frozen=True, slots=True)
class CheckpointRequiredError(ValueError):
    def __str__(self) -> str:
        return "--checkpoint is required for sms_nvfp4_checkpoint"


@dataclass(frozen=True, slots=True)
class CheckpointNotFoundError(RuntimeError):
    checkpoint: str

    def __str__(self) -> str:
        return f"Checkpoint not found: {self.checkpoint}"


@dataclass(frozen=True, slots=True)
class SmsSnapshotRequiredError(RuntimeError):
    model_id: str

    def __str__(self) -> str:
        return (
            "typed provenance requires a verified local snapshot path before "
            f"SMS loading; got {self.model_id!r}"
        )


def _dtype(name: str):
    if name in {"auto", None}:
        return "auto"
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise DtypeError(name)


def disable_nemotron_fast_path(model: torch.nn.Module) -> int:
    """Route Nemotron-H Mamba mixers through the PyTorch reference path.

    The fused Mamba CUDA path can conflict with external fake-quant wrappers
    inserted around projection layers.  This does not change quantization math;
    it only selects the model author's fallback implementation for eval.
    """
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ != "NemotronHMamba2Mixer":
            continue
        torch_forward = getattr(module, "torch_forward", None)
        if torch_forward is None:
            continue
        params = set(inspect.signature(torch_forward).parameters)

        def _forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
            kwargs = {}
            if "cache_params" in params:
                kwargs["cache_params"] = cache_params
            if "cache_position" in params:
                kwargs["cache_position"] = cache_position
            if "attention_mask" in params:
                kwargs["attention_mask"] = attention_mask
            return self.torch_forward(hidden_states, **kwargs)

        module.forward = MethodType(_forward, module)
        patched += 1
    return patched


def _finish(
    model,
    tokenizer,
    source_kind: str,
    metadata=None,
    *,
    disable_nemotron_fast: bool = False,
    provenance_config: ProvenanceConfig | None = None,
    model_id: str | None = None,
) -> LoadedModel:
    metadata = dict(metadata or {})
    if disable_nemotron_fast:
        metadata["nemotron_fast_path_disabled_modules"] = disable_nemotron_fast_path(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    provenance = None
    if provenance_config is not None and model_id is not None:
        provenance = build_provenance_record(
            provenance_config,
            ProvenanceBuildInputs(
                model_id=model_id,
                loaded_source_kind=source_kind,
                source_metadata=metadata,
                tokenizer=tokenizer,
                quantizer_config={},
                activation_config={},
            ),
        )
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        source_kind=source_kind,
        metadata=metadata,
        provenance=provenance,
    )


def load_for_quant_eval(
    model_id: str,
    *,
    input_kind: str = "hf_dense",
    checkpoint: str | None = None,
    device_map: str = "auto",
    dtype: str = "auto",
    disable_nemotron_fast_path_eval: bool = False,
    provenance_config: ProvenanceConfig | None = None,
    gpu_query: GpuQuery | None = None,
) -> LoadedModel:
    """Load a model for external quantization baselines.

    NVFP4 compatibility is provided as an adapter. The external quantization
    algorithms still receive an ordinary `torch.nn.Module`.
    """
    if provenance_config is not None:
        preflight_provenance(model_id, provenance_config, gpu_query)
        if input_kind in {"sms_nvfp4_checkpoint", "hf_nvfp4"} and not Path(
            model_id
        ).is_dir():
            raise SmsSnapshotRequiredError(model_id)

    if input_kind == "sms_nvfp4_checkpoint":
        if not checkpoint:
            raise CheckpointRequiredError()
        from sms.utils import load_local_packed_checkpoint_model_and_tokenizer

        model, tokenizer, meta = load_local_packed_checkpoint_model_and_tokenizer(
            model_id,
            checkpoint,
            device_map=device_map,
        )
        if model is None:
            raise CheckpointNotFoundError(checkpoint)
        return _finish(
            model,
            tokenizer,
            "sms_nvfp4_checkpoint",
            meta,
            disable_nemotron_fast=disable_nemotron_fast_path_eval,
            provenance_config=provenance_config,
            model_id=model_id,
        )

    if input_kind == "hf_nvfp4":
        from sms.utils import load_native_packed_model_and_tokenizer

        model, tokenizer = load_native_packed_model_and_tokenizer(
            model_id,
            device_map=device_map,
        )
        return _finish(
            model,
            tokenizer,
            "hf_nvfp4_dequantized",
            None,
            disable_nemotron_fast=disable_nemotron_fast_path_eval,
            provenance_config=provenance_config,
            model_id=model_id,
        )

    if input_kind != "hf_dense":
        raise InputKindError(input_kind)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        **revision_kwargs(
            model_id,
            provenance_config.tokenizer_revision if provenance_config else None,
        ),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=_dtype(dtype),
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **revision_kwargs(
            model_id,
            provenance_config.model_revision if provenance_config else None,
        ),
    )
    return _finish(
        model,
        tokenizer,
        "hf_dense",
        None,
        disable_nemotron_fast=disable_nemotron_fast_path_eval,
        provenance_config=provenance_config,
        model_id=model_id,
    )
