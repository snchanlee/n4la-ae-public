"""Software hooks for RTL-style post-scaling accuracy simulation.

This module does not replace an RTL cosimulator.  It provides a deterministic
PyTorch approximation of the precision loss after a Linear-like module has
computed its output: the output is rounded/saturated as if it passed through a
post-scaling unit.  Raw accumulator bitwidth and exact packed metadata decode
are not modeled here because most current software baselines expose only
fake-dequantized tensors, not integer codes plus scale metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


RTL_POSTSCALE_QUANTS = ("none", "bf16", "fp16", "fp8_e4m3", "bfp")
RTL_POSTSCALE_SCALE_MODES = (
    "float",
    "e8m0",
    "e12m0",
    "e8m4",
    "e8m4_ceil",
    "e8m4_nearest",
    "e6m2",
    "e6m2_ceil",
    "e6m2_nearest",
)


@dataclass
class RTLFullSimConfig:
    enabled: bool = False
    postscale_quant: str = "bf16"
    postscale_bits: int = 8
    postscale_block_size: int = 16
    postscale_scale: str = "e8m0"
    include_lm_head: bool = False
    accum_quant: str = "none"

    def as_dict(self) -> dict:
        data = asdict(self)
        data["mode"] = "postscale_output_hook"
        data["accumulator_note"] = (
            "not modeled; current hook sees post-matmul module outputs, not raw "
            "integer partial sums"
        )
        data["metadata_decode_note"] = (
            "not modeled unless the underlying method already uses decoded "
            "packed/fake-dequantized values"
        )
        return data


def _fp8_e4m3_sat_quantize(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x
    if not hasattr(torch, "float8_e4m3fn"):
        raise ValueError("Current PyTorch build does not expose torch.float8_e4m3fn")
    mx = torch.finfo(torch.float8_e4m3fn).max
    return x.float().clamp(-mx, mx).to(torch.float8_e4m3fn).to(x.dtype)


def _exmy_grid_scale(raw_scale: torch.Tensor, *, exp_min: int, exp_max: int,
                     mant_bits: int, rounding: str = "ceil") -> torch.Tensor:
    exp = torch.floor(torch.log2(raw_scale)).clamp(exp_min, exp_max)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    top = torch.nextafter(
        torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype),
        torch.tensor(0.0, device=raw_scale.device, dtype=raw_scale.dtype),
    )
    norm = (raw_scale / base).clamp(min=1.0, max=top)
    grid = float(1 << mant_bits)
    if rounding == "nearest":
        mant = torch.round((norm - 1.0) * grid)
    else:
        mant = torch.ceil((norm - 1.0) * grid)
    overflow = mant >= grid
    mant = torch.where(overflow, torch.zeros_like(mant), mant)
    exp = torch.where(overflow, (exp + 1).clamp(exp_min, exp_max), exp)
    base = torch.pow(torch.tensor(2.0, device=raw_scale.device, dtype=raw_scale.dtype), exp)
    return base * (1.0 + mant / grid)


def _bfp_quantize_lastdim(
    x: torch.Tensor,
    *,
    bits: int = 8,
    block_size: int = 16,
    scale_mode: str = "e8m0",
) -> torch.Tensor:
    if x.numel() == 0:
        return x
    if block_size <= 0:
        raise ValueError("postscale_block_size must be positive for BFP")
    max_int = float((1 << (int(bits) - 1)) - 1)
    if max_int <= 0:
        raise ValueError("postscale_bits must be at least 2 for signed BFP")

    orig = x.shape
    last = orig[-1]
    flat = x.reshape(-1, last).float()
    pad = (-last) % int(block_size)
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, int(block_size))
    raw = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / max_int

    mode = (scale_mode or "float").lower()
    if mode == "float":
        scale = raw
    elif mode == "e8m0":
        exp = torch.ceil(torch.log2(raw)).clamp(-127, 127)
        scale = torch.pow(torch.tensor(2.0, device=raw.device, dtype=raw.dtype), exp)
    elif mode == "e12m0":
        exp = torch.ceil(torch.log2(raw)).clamp(-2047, 2047)
        scale = torch.pow(torch.tensor(2.0, device=raw.device, dtype=raw.dtype), exp)
    elif mode in {"e8m4", "e8m4_ceil"}:
        scale = _exmy_grid_scale(raw, exp_min=-127, exp_max=127, mant_bits=4, rounding="ceil")
    elif mode == "e8m4_nearest":
        scale = _exmy_grid_scale(raw, exp_min=-127, exp_max=127, mant_bits=4, rounding="nearest")
    elif mode in {"e6m2", "e6m2_ceil"}:
        scale = _exmy_grid_scale(raw, exp_min=-31, exp_max=31, mant_bits=2, rounding="ceil")
    elif mode == "e6m2_nearest":
        scale = _exmy_grid_scale(raw, exp_min=-31, exp_max=31, mant_bits=2, rounding="nearest")
    else:
        raise ValueError(f"Unknown RTL postscale BFP scale mode: {scale_mode!r}")

    q = (blocks / scale).round().clamp(-max_int, max_int)
    dq = (q * scale).reshape(flat.shape)
    if pad:
        dq = dq[:, :last]
    return dq.reshape(orig).to(dtype=x.dtype)


def quantize_postscale_output(x: torch.Tensor, cfg: RTLFullSimConfig) -> torch.Tensor:
    fmt = (cfg.postscale_quant or "none").lower()
    if fmt in {"none", "fp32"}:
        return x
    if fmt == "bf16":
        return x.to(torch.bfloat16).to(x.dtype)
    if fmt in {"fp16", "float16"}:
        return x.to(torch.float16).to(x.dtype)
    if fmt == "fp8_e4m3":
        return _fp8_e4m3_sat_quantize(x)
    if fmt == "bfp":
        return _bfp_quantize_lastdim(
            x,
            bits=cfg.postscale_bits,
            block_size=cfg.postscale_block_size,
            scale_mode=cfg.postscale_scale,
        )
    raise ValueError(f"Unknown RTL postscale quantization: {cfg.postscale_quant!r}")


def _is_linear_like_module(name: str, mod: nn.Module, *, include_lm_head: bool) -> bool:
    if not include_lm_head and (name == "lm_head" or name.endswith(".lm_head")):
        return False
    if isinstance(mod, nn.Linear):
        return True
    cls = mod.__class__.__name__
    return cls in {
        "NVFP4Linear",
        "NVFP4PackedLinear",
        "QuantLinear",
        "CachedM2XFPLinear",
    }


class RTLFullSimHooks:
    def __init__(self, model: nn.Module, config: RTLFullSimConfig):
        self.model = model
        self.config = config
        self._hooks = []
        self.num_hooks = 0

    def install(self) -> "RTLFullSimHooks":
        if not self.config.enabled:
            return self
        for name, mod in self.model.named_modules():
            if _is_linear_like_module(name, mod, include_lm_head=self.config.include_lm_head):
                self._hooks.append(mod.register_forward_hook(self._make_hook()))
        self.num_hooks = len(self._hooks)
        return self

    def _make_hook(self):
        cfg = self.config

        def hook(_module, _inputs, output):
            if torch.is_tensor(output):
                return quantize_postscale_output(output, cfg)
            if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
                return (quantize_postscale_output(output[0], cfg), *output[1:])
            return output

        return hook

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.num_hooks = 0

    def __enter__(self) -> "RTLFullSimHooks":
        return self.install()

    def __exit__(self, *_args) -> None:
        self.remove()

    def stats(self) -> dict:
        data = self.config.as_dict()
        data["num_postscale_hooks"] = int(self.num_hooks)
        return data


def install_rtl_full_sim(model: nn.Module, config: RTLFullSimConfig) -> RTLFullSimHooks | None:
    if not config.enabled:
        return None
    return RTLFullSimHooks(model, config).install()
