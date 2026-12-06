"""Forward-hook-based data collectors for calibration."""

from __future__ import annotations

import os
import torch
import torch.nn as nn

from .fp4 import BLOCK_SIZE

try:
    from .nvfp4_trainable import NVFP4PackedLinear
    _PACKED_LINEAR_TYPES = (NVFP4PackedLinear,)
except Exception:  # pragma: no cover - optional packed-native path
    _PACKED_LINEAR_TYPES = ()


def _is_linear_like(mod):
    return isinstance(mod, (nn.Linear,) + _PACKED_LINEAR_TYPES)


# ── MoE routing-aware Hessian helpers ──

def _patched_moe(self, hidden_states, topk_indices, topk_weights):
    """Drop-in replacement for `NemotronHSparseMoeBlock.moe` that injects
    per-token gate weights onto each expert's up_proj/down_proj as
    `_gate_weights`. The Hessian collector picks them up to weight H by
    g² so each expert's H reflects its real routed-input distribution."""
    final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
    expert_mask = torch.nn.functional.one_hot(topk_indices, num_classes=len(self.experts))
    expert_mask = expert_mask.permute(2, 0, 1)

    for expert_idx in range(len(self.experts)):
        expert = self.experts[expert_idx]
        mask = expert_mask[expert_idx]
        token_indices, weight_indices = torch.where(mask)

        if token_indices.numel() > 0:
            expert_weights = topk_weights[token_indices, weight_indices]
            expert_input = hidden_states[token_indices]
            # Inject gate weights so the linear hooks can apply g² weighting.
            expert.up_proj._gate_weights = expert_weights
            expert.down_proj._gate_weights = expert_weights
            try:
                expert_output = expert(expert_input)
            finally:
                expert.up_proj._gate_weights = None
                expert.down_proj._gate_weights = None
            weighted_output = expert_output * expert_weights.unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, weighted_output)
        else:
            expert_dtype = expert.down_proj.weight.dtype
            # Mark dummy / empty-expert call so the Hessian hook skips this
            # contribution entirely. Without this marker, the hook would fall
            # back to uniform averaging and accumulate count=1 per dummy call,
            # diluting the expert's averaged H by the number of empty batches.
            zero_g = torch.zeros(1, device=hidden_states.device,
                                 dtype=topk_weights.dtype)
            expert.up_proj._gate_weights = zero_g
            expert.down_proj._gate_weights = zero_g
            try:
                dummy_out = expert(torch.zeros_like(hidden_states[0]).unsqueeze(0).to(expert_dtype))
            finally:
                expert.up_proj._gate_weights = None
                expert.down_proj._gate_weights = None
            final_hidden_states = final_hidden_states + dummy_out

    return final_hidden_states.type(hidden_states.dtype)


def enable_routing_aware_moe(model):
    """Monkey-patch every NemotronH MoE block so its experts' up_proj /
    down_proj get a `_gate_weights` attribute set during forward.
    Returns a list of (block, original_moe) for `disable_routing_aware_moe`."""
    saved = []
    for n, mod in model.named_modules():
        if type(mod).__name__ == "NemotronHSparseMoeBlock" and hasattr(mod, "moe"):
            saved.append((mod, mod.moe))
            mod.moe = _patched_moe.__get__(mod, type(mod))
    return saved


def disable_routing_aware_moe(saved):
    """Restore original `moe` methods captured by `enable_routing_aware_moe`."""
    for mod, original in saved:
        mod.moe = original


class HessianCollector:
    """Diagonal Hessian approximation via forward hooks."""

    def __init__(self, model, layer_names):
        self.h, self.c, self.hooks = {}, {}, []
        ln_set = set(layer_names)
        for nm, mod in model.named_modules():
            if nm in ln_set and _is_linear_like(mod):
                self.hooks.append(mod.register_forward_hook(self._hk(nm)))

    def _hk(self, nm):
        def f(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            sq = (x ** 2).sum(0)
            if nm not in self.h:
                self.h[nm] = sq; self.c[nm] = x.shape[0]
            else:
                self.h[nm] += sq; self.c[nm] += x.shape[0]
        return f

    def finalize(self):
        for nm in self.h:
            self.h[nm] = self.h[nm].cpu()

    def get(self, nm):
        h = self.h[nm].float() / self.c[nm]
        return h + 0.01 * h.mean().clamp(min=1e-8)

    def has(self, nm):
        return nm in self.h

    def remove(self):
        for h in self.hooks:
            h.remove()


class BlockHessianCollector:
    """Collect 16x16 block Hessians per linear layer via forward hooks."""

    def __init__(self, module, layer_names, block_size=BLOCK_SIZE,
                 max_input_samples=0, prefer_prequant_samples=False):
        self.bs = block_size
        self.h_blocks = {}
        self.counts = {}
        self.max_input_samples = int(max_input_samples or 0)
        if os.environ.get("SMS_LOW_HOST_MEMORY") == "1" and self.max_input_samples > 0:
            from .disk_samples import DiskSampleBank
            self.samples = DiskSampleBank()
        else:
            self.samples = {}
        self.prefer_prequant_samples = bool(prefer_prequant_samples)
        self.hooks = []
        ln_set = set(layer_names)
        for name, mod in module.named_modules():
            if name in ln_set and _is_linear_like(mod):
                self.hooks.append(mod.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            in_f = x.shape[1]
            n_groups = in_f // self.bs
            if n_groups == 0:
                return
            if self.max_input_samples > 0:
                if hasattr(self.samples, "row_count"):
                    have = self.samples.row_count(name)
                    cur = self.samples.get(name) if have < self.max_input_samples else None
                else:
                    cur = self.samples.get(name)
                    have = 0 if cur is None else cur.shape[0]
                if have < self.max_input_samples:
                    take = min(self.max_input_samples - have, x.shape[0])
                    if take > 0:
                        sample_x = x
                        if self.prefer_prequant_samples:
                            raw = getattr(mod, "_sms_prequant_input", None)
                            if torch.is_tensor(raw):
                                sample_x = raw.detach().float().reshape(-1, raw.shape[-1])
                        xs = sample_x[:take].cpu()
                        self.samples[name] = xs if cur is None else torch.cat([cur, xs], dim=0)
                        if hasattr(self.samples, "release"):
                            self.samples.release(name)
            if hasattr(mod, "_sms_prequant_input"):
                delattr(mod, "_sms_prequant_input")
            x_g = x[:, :n_groups * self.bs].reshape(-1, n_groups, self.bs)
            # Routing-aware weighting: when the parent MoE block has
            # injected per-row gate weights (one g per routed token),
            # we weight the Hessian by g² so each expert's H reflects
            # its real routed-input distribution rather than a uniform
            # average over the sparse subset of tokens it saw.
            g = getattr(mod, "_gate_weights", None)
            if g is not None and g.shape[0] == x.shape[0]:
                g2 = g.detach().float() ** 2  # (n_routed,)
                wsum = float(g2.sum().item())
                if wsum == 0.0:
                    # Dummy / empty-expert call (zero gate weights set by
                    # `_patched_moe` else-branch). Skip — don't distort H or
                    # the running count with a non-routed contribution.
                    return
                h = torch.einsum('t,tgi,tgj->gij', g2, x_g, x_g)
                weight_sum = wsum
            else:
                h = torch.einsum('tgi,tgj->gij', x_g, x_g)
                weight_sum = float(x.shape[0])
            if name not in self.h_blocks:
                self.h_blocks[name] = h
                self.counts[name] = weight_sum
            else:
                self.h_blocks[name] += h
                self.counts[name] += weight_sum
        return hook

    def finalize(self):
        for name in list(self.h_blocks.keys()):
            self.h_blocks[name] = self.h_blocks[name].cpu()

    def get(self, name):
        c = self.counts[name]
        h_blk = self.h_blocks[name].float() / c
        diag_mean = h_blk.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).unsqueeze(-1)
        h_blk = h_blk + 0.01 * diag_mean.clamp(min=1e-8) * torch.eye(self.bs).unsqueeze(0)
        return h_blk

    def has(self, name):
        return name in self.h_blocks

    def has_samples(self, name):
        return name in self.samples

    def get_samples(self, name):
        return self.samples.get(name, None)

    def remove(self):
        for h in self.hooks:
            h.remove()


class ActivationCollector:
    """Collect per-channel activation statistics for AWQ."""

    def __init__(self, model, layer_names):
        self.stats = {}
        self.hooks = []
        ln_set = set(layer_names)
        for nm, mod in model.named_modules():
            if nm in ln_set and _is_linear_like(mod):
                self.hooks.append(mod.register_forward_hook(self._hook(nm)))

    def _hook(self, nm):
        def f(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = x.abs().sum(0)
            sq = (x ** 2).sum(0)
            n = x.shape[0]
            if nm not in self.stats:
                self.stats[nm] = {"sum": s.cpu(), "sq_sum": sq.cpu(), "count": n}
            else:
                self.stats[nm]["sum"] += s.cpu()
                self.stats[nm]["sq_sum"] += sq.cpu()
                self.stats[nm]["count"] += n
        return f

    def get_mean_abs(self, nm):
        s = self.stats[nm]
        return (s["sum"] / s["count"]).float()

    def has(self, nm):
        return nm in self.stats

    def remove(self):
        for h in self.hooks:
            h.remove()


class InputSampleCollector:
    """Collect raw input sample tensors for reconstruction-based optimization."""

    def __init__(self, model, layer_names, max_samples=256):
        self.samples = {}
        self.hooks = []
        self.max_samples = max_samples
        ln_set = set(layer_names)
        for nm, mod in model.named_modules():
            if nm in ln_set and _is_linear_like(mod):
                self.hooks.append(mod.register_forward_hook(self._hook(nm)))

    def _hook(self, nm):
        def f(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            if nm not in self.samples:
                self.samples[nm] = x[:self.max_samples].cpu()
            elif self.samples[nm].shape[0] < self.max_samples:
                remain = self.max_samples - self.samples[nm].shape[0]
                self.samples[nm] = torch.cat([self.samples[nm], x[:remain].cpu()], dim=0)
        return f

    def get(self, nm):
        return self.samples.get(nm, None)

    def has(self, nm):
        return nm in self.samples

    def remove(self):
        for h in self.hooks:
            h.remove()
