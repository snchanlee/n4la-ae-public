"""Packed/dense layer access, code-preserving permutations and checkpoint export."""

from contextlib import nullcontext

import torch
import torch.nn as nn

from ..utils import BLOCK_SIZE, dequantize_packed_fp4_weight, gm, pack_fp4_weight
from ..utils.nvfp4 import (
    _quantize_scale_to_fp8,
    packed_weight_scale2_key,
    packed_weight_scale_key,
)
from ..utils.nvfp4_trainable import (
    NVFP4PackedLinear,
    _materialize_dense,
    _unpack_nibbles,
)


def _layer_dense_weight(model, name, dtype=torch.bfloat16):
    """Get dense BF16 weight for `name`. Materializes a transient dense tensor
    for NVFP4PackedLinear (no persistent BF16 copy); direct .data view for
    plain nn.Linear (BF16-source layers from selective NVFP4 quant)."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return _materialize_dense(
            mod.packed_w,
            mod.scale,
            mod._codebook_fp32,
            out_dtype=dtype,
        )
    return mod.weight.data


def _layer_set_dense(
    model, name, W_new, blk_scale_combined=None, quarter=4, keep_shift_add=1
):
    """Write back a (possibly modified) dense weight to layer `name`.
    For NVFP4PackedLinear: re-encode codes from W_new under the SAME PSRO
    scale used at solve time so codes/scale stay self-consistent (and the
    pack-time post 1:Q fix-up runs on the right scale).
    For plain nn.Linear: copy-in the dense tensor directly."""
    ctx = (
        torch.cuda.device(W_new.device)
        if W_new.device.type == "cuda"
        else nullcontext()
    )
    with ctx:
        mod = gm(model, name)
        if isinstance(mod, NVFP4PackedLinear):
            if blk_scale_combined is not None:
                scale_fp32 = blk_scale_combined.float().to(W_new.device)
                # pack_fp4_weight expects per-block FP4 scale = scale_combined / 6
                # but actually it stores `scale` directly (assumes already in the
                # form value/code = scale, code in [0..6]). Pruner's blk_sc is
                # `sc_psro/6` (line 1317). Use it as-is.
                new_packed_w, fitted_fp8, fitted_s2 = pack_fp4_weight(
                    W_new,
                    bs=BLOCK_SIZE,
                    block_scale=scale_fp32,
                    enforce_1q=True,
                    quarter=quarter,
                    keep_shift_add=keep_shift_add,
                )
            else:
                new_packed_w, fitted_fp8, fitted_s2 = pack_fp4_weight(
                    W_new,
                    bs=BLOCK_SIZE,
                    enforce_1q=True,
                    quarter=quarter,
                    keep_shift_add=keep_shift_add,
                )
            mod.packed_w.data = new_packed_w.to(mod.packed_w.device).contiguous()
            if blk_scale_combined is not None:
                new_combined = blk_scale_combined.float().to(mod.scale.device)
            else:
                new_combined = (fitted_fp8.float() * fitted_s2.float()).to(
                    mod.scale.device
                )
            mod.scale.data = new_combined.reshape_as(mod.scale).contiguous()
        else:
            mod.weight.data.copy_(W_new)


def _layer_device(model, name):
    """Device of a layer's primary weight (NVFP4Packed → packed_w; nn.Linear → weight)."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return mod.packed_w.device
    return mod.weight.device


def _layer_shape(model, name):
    """Dense logical weight shape for packed or plain linear layers."""
    mod = gm(model, name)
    if isinstance(mod, NVFP4PackedLinear):
        return (mod.out_f, mod.in_f)
    return tuple(mod.weight.shape)


def _is_linear_like_module(mod):
    return isinstance(mod, (nn.Linear, NVFP4PackedLinear))


def _linear_like_shape(mod):
    if isinstance(mod, NVFP4PackedLinear):
        return (mod.out_f, mod.in_f)
    return tuple(mod.weight.shape)


def _linear_like_ptr(mod):
    if isinstance(mod, NVFP4PackedLinear):
        return mod.packed_w.data_ptr()
    return mod.weight.data_ptr()


def _pack_nibbles(codes):
    codes = codes.to(torch.uint8).contiguous()
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def _packed_permute_cols(mod, perm):
    """Column-permute packed NVFP4 codes without re-quantizing.

    The residual-stream permutation is block-local, so per-block scales remain
    attached to the same 16-wide block. This preserves source codes exactly.
    """
    gp = perm.to(mod.packed_w.device)
    codes = _unpack_nibbles(mod.packed_w)
    mod.packed_w.data.copy_(_pack_nibbles(codes[:, gp]))


def _packed_permute_rows(mod, perm):
    gp = perm.to(mod.packed_w.device)
    mod.packed_w.data.copy_(mod.packed_w.data.index_select(0, gp).contiguous())
    mod.scale.data.copy_(
        mod.scale.data.index_select(0, gp.to(mod.scale.device)).contiguous()
    )
    if mod.bias is not None and mod.bias.numel() == gp.numel():
        mod.bias.data.copy_(
            mod.bias.data.index_select(0, gp.to(mod.bias.device)).contiguous()
        )


def _model_export_packed_state_dict(
    model, *, enforce_1q=False, quarter=4, keep_shift_add=1, emit=None
):
    """Walk `model` and return a state_dict in on-disk packed NVFP4 format.

    Output keys (per Linear):
      - "<name>.weight"        uint8 packed codes (out_f, in_f//2)
      - "<name>.weight_scale"  FP8_e4m3 (out_f, in_f//bs)
      - "<name>.weight_scale_2" FP32 scalar
      - "<name>.bias"          dtype-as-stored (BF16 typically), if present
    Plain nn.Linear (BF16-source) and other modules are kept as-is via their
    own state_dict() calls. Saves zero CPU bf16-shadow.
    """
    class _KeySink:
        def __init__(self):
            self.names = {}

        def __setitem__(self, key, value):
            if key in self.names:
                raise ValueError("Duplicate exported tensor: " + key)
            emit(key, value)
            self.names[key] = None

        def keys(self):
            return self.names.keys()

    out = {} if emit is None else _KeySink()
    skip_internal = set()

    fused_scale_overrides = getattr(model, "_sms_fused_moe_scales", {})
    fused_weight_scale_overrides = getattr(model, "_sms_fused_moe_weight_scales", {})

    def _add_packed_weight(wkey, weight, scale_override=None):
        scale_override = fused_weight_scale_overrides.get(wkey, scale_override)
        block_scale = None
        if scale_override is not None:
            stored_scale, stored_scale2 = scale_override
            block_scale = stored_scale.float().to(
                weight.device
            ) * stored_scale2.float().to(weight.device)
        packed, scale, scale2 = pack_fp4_weight(
            weight,
            bs=BLOCK_SIZE,
            block_scale=block_scale,
            enforce_1q=enforce_1q,
            quarter=quarter,
            keep_shift_add=keep_shift_add,
        )
        if scale_override is not None:
            scale, scale2 = scale_override
        out[wkey] = packed.detach().cpu().contiguous().to(torch.uint8)
        out[packed_weight_scale_key(wkey)] = scale.detach().cpu().contiguous()
        out[packed_weight_scale2_key(wkey)] = scale2.detach().cpu().contiguous()

    def _export_fused_moe(name, param):
        """Save HF fused expert params back into per-expert NVFP4 keys.

        Gemma MoE checkpoints store experts as `experts.N.{gate,up,down}_proj`
        packed tensors, while the HF module exposes fused BF16 Parameters
        `experts.gate_up_proj` and `experts.down_proj`. Native prune mutates
        the fused Parameters, so export must split and repack them; otherwise
        downstream packed-native FT/eval silently treats the experts as dense
        BF16 and the 1:Q audit sees zero packed tensors.
        """
        if param.device.type == "meta" or param.dim() != 3:
            return False, 0
        if name.endswith(".experts.gate_up_proj"):
            prefix = name[: -len(".gate_up_proj")]
            n_experts = int(param.shape[0])
            mid = int(param.shape[1] // 2)
            scale_override = fused_scale_overrides.get(name)
            for e in range(n_experts):
                gate = param[e, :mid, :]
                up = param[e, mid:, :]
                gate_scale = None
                up_scale = None
                if scale_override is not None:
                    stored_scale, stored_scale2 = scale_override
                    gate_scale = (stored_scale[e, :mid], stored_scale2)
                    up_scale = (stored_scale[e, mid:], stored_scale2)
                _add_packed_weight(f"{prefix}.{e}.gate_proj.weight", gate, gate_scale)
                _add_packed_weight(f"{prefix}.{e}.up_proj.weight", up, up_scale)
            return True, n_experts * 2
        if name.endswith(".experts.down_proj"):
            prefix = name[: -len(".down_proj")]
            n_experts = int(param.shape[0])
            scale_override = fused_scale_overrides.get(name)
            for e in range(n_experts):
                expert_scale = None
                if scale_override is not None:
                    stored_scale, stored_scale2 = scale_override
                    expert_scale = (stored_scale[e], stored_scale2)
                _add_packed_weight(
                    f"{prefix}.{e}.down_proj.weight", param[e], expert_scale
                )
            return True, n_experts
        return False, 0

    for name, mod in model.named_modules():
        if isinstance(mod, NVFP4PackedLinear):
            sc = mod.scale.detach().float().clamp(min=1e-6)
            fp8, sc2 = _quantize_scale_to_fp8(sc)
            out[f"{name}.weight"] = (
                mod.packed_w.detach().cpu().contiguous().to(torch.uint8)
            )
            out[f"{name}.weight_scale"] = fp8.cpu().contiguous()
            out[f"{name}.weight_scale_2"] = sc2.cpu().contiguous()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
            skip_internal.update(
                {
                    f"{name}.scale",
                    f"{name}.packed_w",
                    f"{name}._codebook_fp32",
                }
            )
        elif isinstance(mod, nn.Linear):
            if mod.weight.device.type == "meta":
                continue
            out[f"{name}.weight"] = mod.weight.detach().cpu().contiguous()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
    # Pull all remaining non-Linear params/buffers (norms, embeddings, lm_head)
    seen = set(out.keys())
    n_fused_packed = 0
    for name, p in model.named_parameters():
        if name in seen or name in skip_internal or p.device.type == "meta":
            continue
        exported, count = _export_fused_moe(name, p.detach())
        if exported:
            skip_internal.add(name)
            n_fused_packed += count
            continue
        out[name] = p.detach().cpu().contiguous()
    for name, b in model.named_buffers():
        if name in seen or name in skip_internal or b.device.type == "meta":
            continue
        out[name] = b.detach().cpu().contiguous()
    if n_fused_packed:
        print(
            f"  [Native] exported {n_fused_packed} fused MoE expert weights "
            "as packed per-expert NVFP4 tensors"
        )
    return out


def _project_runtime_weight(weight, bs=BLOCK_SIZE, ste=False):
    """Project a dense weight through the exact packed NVFP4 save path."""
    if weight.dim() != 2 or weight.shape[1] % bs != 0:
        return weight

    w = weight.float()
    packed, scale, scale2 = pack_fp4_weight(w, bs=bs)
    projected = dequantize_packed_fp4_weight(
        packed,
        scale,
        scale2,
        dtype=torch.float32,
        bs=bs,
    ).to(w.device)
    if ste:
        return w + (projected - w).detach()
    return projected
