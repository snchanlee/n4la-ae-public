"""Activation hook lifetimes, module classification and outlier masks."""

import torch


class _ActivationOutputQuantizer(torch.nn.Module):
    def __init__(self, activation, quant_fn):
        super().__init__()
        self.activation = activation
        self.quant_fn = quant_fn

    def forward(self, values):
        return self.quant_fn(self.activation(values))


class _ActivationQuantHook:
    """Forward pre-hook that quantizes Linear inputs to a target format."""

    def __init__(
        self,
        model,
        quant_fn,
        *,
        skip_lm_head=False,
        skip_nonlinear=False,
        skip_mlp=False,
        skip_attention=False,
    ):
        self._hooks = []
        self._activation_restores = []
        for name, mod in list(model.named_modules()):
            if isinstance(mod, torch.nn.Linear):
                if skip_lm_head and ("lm_head" in name or "embed_out" in name):
                    continue
                if skip_attention and _is_attention_linear(name):
                    continue
                if skip_mlp and _is_mlp_linear(name):
                    continue
                if skip_nonlinear and _is_nonlinear_activation_consumer(name):
                    continue
                self._hooks.append(mod.register_forward_pre_hook(self._make(quant_fn)))
            elif (
                type(mod).__name__ == "NemotronHExperts"
                and torch.is_tensor(getattr(mod, "up_proj", None))
                and torch.is_tensor(getattr(mod, "down_proj", None))
            ):
                self._hooks.append(mod.register_forward_pre_hook(self._make(quant_fn)))
                original_activation = mod.act_fn
                mod.act_fn = _ActivationOutputQuantizer(
                    original_activation,
                    quant_fn,
                )
                self._activation_restores.append((mod, original_activation))

    @staticmethod
    def _make(fn):
        def hook(mod, inputs):
            values = inputs[0]
            for parameter in mod.parameters(recurse=False):
                if values.device != parameter.device:
                    values = values.to(parameter.device)
                break
            return (fn(values), *inputs[1:])

        hook._sms_grouped_key = ("activation_quant", id(fn))
        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()
        for module, activation in self._activation_restores:
            module.act_fn = activation

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()


def _view_input_channel_scale(scale, x):
    shape = [1] * x.ndim
    shape[-1] = scale.numel()
    return scale.to(device=x.device, dtype=x.dtype).view(*shape)


class _ActivationCompensatedQuantHook:
    """Forward pre-hook for per-channel companded activation quantization."""

    def __init__(
        self,
        model,
        module_scales,
        quant_fn,
        *,
        module_outlier_masks=None,
        outlier_fn=None,
        dynamic_outlier_per_block=0,
        dynamic_outlier_block_size=16,
    ):
        self._hooks = []
        module_outlier_masks = module_outlier_masks or {}
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                scale = module_scales.get(name)
                mask = module_outlier_masks.get(name)
                self._hooks.append(
                    mod.register_forward_pre_hook(
                        self._make(
                            scale,
                            quant_fn,
                            mask=mask,
                            outlier_fn=outlier_fn,
                            dynamic_outlier_per_block=dynamic_outlier_per_block,
                            dynamic_outlier_block_size=dynamic_outlier_block_size,
                        )
                    )
                )

    @staticmethod
    def _make(
        scale,
        fn,
        *,
        mask=None,
        outlier_fn=None,
        dynamic_outlier_per_block=0,
        dynamic_outlier_block_size=16,
    ):
        def hook(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            x = inputs[0]
            if scale is None or x.shape[-1] != scale.numel():
                y = fn(x)
            else:
                sc = _view_input_channel_scale(scale, x)
                y = fn(x / sc) * sc
            if mask is not None and x.shape[-1] == mask.numel():
                mask_view = _view_input_channel_scale(mask, x).bool()
                outlier_y = outlier_fn(x) if outlier_fn is not None else x
                y = torch.where(mask_view, outlier_y, y)
            if int(dynamic_outlier_per_block or 0) > 0:
                dyn_mask = _build_dynamic_outlier_mask(
                    x,
                    per_block=dynamic_outlier_per_block,
                    block_size=dynamic_outlier_block_size,
                )
                outlier_y = outlier_fn(x) if outlier_fn is not None else x
                y = torch.where(dyn_mask, outlier_y, y)
            return (y, *inputs[1:])

        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()


def _is_mlp_linear(name):
    return any(
        token in name
        for token in (
            ".mlp.",
            ".feed_forward.",
            ".ffn.",
        )
    )


def _is_attention_linear(name):
    return any(
        token in name
        for token in (
            ".self_attn.",
            ".attention.",
            ".attn.",
        )
    )


def _is_nonlinear_activation_consumer(name):
    return any(
        token in name
        for token in (
            ".down_proj",
            ".w2",
            ".fc2",
            ".fc_out",
            ".c_proj",
        )
    )


def _is_norm_module(mod):
    if getattr(mod, "weight", None) is None:
        return False
    if getattr(mod.weight, "ndim", None) != 1:
        return False
    name = mod.__class__.__name__.lower()
    return (
        isinstance(mod, torch.nn.LayerNorm) or "rmsnorm" in name or "layernorm" in name
    )


def _block_share_scale(scale, block_size, reduce="mean"):
    block_size = int(block_size or 0)
    if block_size <= 1:
        return scale
    flat = scale.flatten()
    n = flat.numel()
    if n == 0:
        return scale
    pad = (-n) % block_size
    if pad:
        flat = torch.cat([flat, flat.new_ones(pad)])
    blocks = flat.view(-1, block_size)
    if reduce == "max":
        shared = blocks.amax(dim=1, keepdim=True)
    elif reduce == "geomean":
        shared = torch.exp(
            torch.log(blocks.clamp(min=1.0e-12)).mean(dim=1, keepdim=True)
        )
    else:
        shared = blocks.mean(dim=1, keepdim=True)
    return shared.expand_as(blocks).reshape(-1)[:n].view_as(scale)


def _build_outlier_channel_mask(act, per_block=0, block_size=16):
    per_block = int(per_block or 0)
    block_size = int(block_size or 0)
    if per_block <= 0 or block_size <= 0:
        return None
    flat = act.detach().float().flatten().cpu()
    n = flat.numel()
    if n == 0:
        return torch.zeros_like(flat, dtype=torch.bool)
    pad = (-n) % block_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block_size)
    k = min(per_block, block_size)
    idx = torch.topk(blocks, k=k, dim=1, largest=True).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask.reshape(-1)[:n]


def _build_dynamic_outlier_mask(x, per_block=0, block_size=16):
    """Select runtime top-K activation lanes inside each last-dim block."""
    per_block = int(per_block or 0)
    block_size = int(block_size or 0)
    if per_block <= 0 or block_size <= 0:
        return torch.zeros_like(x, dtype=torch.bool)
    n = int(x.shape[-1])
    if n == 0:
        return torch.zeros_like(x, dtype=torch.bool)
    if per_block >= block_size:
        return torch.ones_like(x, dtype=torch.bool)
    rows = x.detach().abs().float().reshape(-1, n)
    pad = (-n) % block_size
    if pad:
        rows = torch.nn.functional.pad(rows, (0, pad))
    blocks = rows.view(rows.shape[0], -1, block_size)
    k = min(per_block, block_size)
    idx = torch.topk(blocks, k=k, dim=-1, largest=True).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    mask = mask.reshape(rows.shape[0], -1)
    if pad:
        mask = mask[:, :n]
    return mask.reshape(x.shape)


class _ActivationSmoothHook:
    """Forward pre-hook that applies SmoothQuant's x/s runtime transform."""

    def __init__(self, modules_and_scales):
        self._hooks = []
        for mod, scale in modules_and_scales:
            self._hooks.append(mod.register_forward_pre_hook(self._make(scale)))

    @staticmethod
    def _make(scale):
        def hook(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return inputs
            x = inputs[0]
            if x.shape[-1] != scale.numel():
                return inputs
            return (x / _view_input_channel_scale(scale, x), *inputs[1:])

        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove()
