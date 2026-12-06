"""Block Hessian preparation, weighted objectives and layer damping policy."""

import torch
import torch.nn as nn


class _HessCtx:
    """Lightweight container for block Hessian operations in pruning."""

    __slots__ = ("H_blocks", "h_pb", "n_groups", "n_full", "n_blocks", "bs")

    def __init__(self, H_blocks, h_pb, n_groups, n_full, n_blocks, bs):
        self.H_blocks = H_blocks
        self.h_pb = h_pb
        self.n_groups = n_groups
        self.n_full = n_full
        self.n_blocks = n_blocks
        self.bs = bs

    def block_hmse(self, err):
        """err^T H err per block, using full block Hessian."""
        if self.n_groups > 0 and self.n_full > 0:
            e3 = err[: self.n_full].reshape(-1, self.n_groups, self.bs)
            hm = torch.einsum("ogi,gij,ogj->og", e3, self.H_blocks, e3).reshape(-1, 1)
            if self.n_full < self.n_blocks:
                rem = (err[self.n_full :].pow(2) * self.h_pb[self.n_full :]).sum(
                    -1, keepdim=True
                )
                hm = torch.cat([hm, rem], dim=0)
            return hm
        return (err.pow(2) * self.h_pb).sum(-1, keepdim=True)

    def block_hls(self, blk, qp_v):
        """H-weighted LS scale: s = (qp^T H blk) / (qp^T H qp) per block."""
        if self.n_groups > 0 and self.n_full > 0:
            b3 = blk[: self.n_full].reshape(-1, self.n_groups, self.bs)
            q3 = qp_v[: self.n_full].reshape(-1, self.n_groups, self.bs)
            Hq = torch.einsum("gij,ogj->ogi", self.H_blocks, q3)
            nu = (Hq * b3).sum(-1, keepdim=True)
            de = (Hq * q3).sum(-1, keepdim=True).clamp(min=1e-12)
            s = (nu / de).reshape(-1, 1)
            if self.n_full < self.n_blocks:
                rem_nu = (
                    self.h_pb[self.n_full :] * blk[self.n_full :] * qp_v[self.n_full :]
                ).sum(-1, keepdim=True)
                rem_de = (
                    (self.h_pb[self.n_full :] * qp_v[self.n_full :].pow(2))
                    .sum(-1, keepdim=True)
                    .clamp(min=1e-12)
                )
                s = torch.cat([s, rem_nu / rem_de], dim=0)
            return s
        nu = (self.h_pb * blk * qp_v).sum(-1, keepdim=True)
        de = (self.h_pb * qp_v.pow(2)).sum(-1, keepdim=True).clamp(min=1e-12)
        return nu / de


def _prepare_blocks(W_target, bs):
    """Flatten, pad, and reshape weight tensor into fixed-size blocks."""
    dev = W_target.device
    flat = W_target.detach().float().reshape(-1)
    n = flat.numel()
    p = (bs - n % bs) % bs
    if p:
        flat = nn.functional.pad(flat, (0, p))
    blocks = flat.reshape(-1, bs)
    n_blocks = blocks.shape[0]
    in_f = W_target.shape[-1]
    n_groups = in_f // bs
    n_full = (n_blocks // max(n_groups, 1)) * max(n_groups, 1)
    return blocks, n, p, n_blocks, n_groups, n_full, dev


def _prepare_hessian(h_input, n_blocks, n_groups, n_full, bs, p, dev):
    """Build block Hessian context from raw input (3D block or 1D diagonal)."""
    h_input = h_input.to(dev)
    if h_input.dim() == 3:
        H_blocks = h_input
        h_blk = H_blocks.diagonal(dim1=-2, dim2=-1)
    else:
        hd = h_input
        if p:
            hd = nn.functional.pad(hd, (0, p))
        if n_groups > 0:
            h_blk = hd[: n_groups * bs].reshape(n_groups, bs)
        else:
            h_blk = torch.ones(1, bs, device=dev)
        H_blocks = torch.diag_embed(h_blk)
    g_idx = torch.arange(n_blocks, device=dev) % max(n_groups, 1)
    h_pb = h_blk[g_idx]
    return _HessCtx(H_blocks, h_pb, n_groups, n_full, n_blocks, bs), g_idx


def _manual_layer_hess_damp(
    name,
    is_attn,
    hess_damp,
    hess_damp_attn=None,
    hess_damp_mlp=None,
    hess_damp_lm_head=None,
):
    is_lm_head = ("lm_head" in name) or ("embed_out" in name)
    layer_hess_damp = hess_damp
    if hess_damp_lm_head is not None and is_lm_head:
        layer_hess_damp = hess_damp_lm_head
    elif hess_damp > 0 and hess_damp_attn is not None and is_attn:
        layer_hess_damp = hess_damp_attn
    elif hess_damp > 0 and hess_damp_mlp is not None and not is_attn:
        layer_hess_damp = hess_damp_mlp
    return float(layer_hess_damp)


def _auto_layer_hess_damp(H_blocks, is_attn, is_lm_head=False):
    """Pick a small Tikhonov damping value from Hessian diagonal stability.

    This intentionally uses a coarse bucketed rule rather than a continuous
    formula so the selected value is reproducible and easy to report.
    """
    if H_blocks is None:
        return 0.0
    with torch.no_grad():
        if H_blocks.dim() == 3:
            diag = H_blocks.diagonal(dim1=-2, dim2=-1)
        else:
            diag = H_blocks
        diag = diag.detach().float().abs().flatten()
        diag = diag[torch.isfinite(diag) & (diag > 0)]
        if diag.numel() < 8:
            return 0.0
        mean = diag.mean().clamp(min=1e-12)
        cv = (diag.std(unbiased=False) / mean).item()
        q = torch.quantile(diag, torch.tensor([0.05, 0.95], device=diag.device))
        spread = (q[1] / q[0].clamp(min=1e-12)).item()

    # MLP blocks are the usual source of unstable 1:N choices; attention gets
    # a more conservative cap unless its Hessian is very uneven.
    if cv >= 2.0 or spread >= 1000.0:
        damp = 0.2
    elif cv >= 1.0 or spread >= 100.0:
        damp = 0.1
    elif cv >= 0.5 or spread >= 20.0:
        damp = 0.05
    else:
        damp = 0.02

    if is_lm_head:
        return min(damp, 0.1)
    if is_attn:
        return min(damp, 0.1)
    return damp


def _select_layer_hess_damp(
    name,
    H_blocks,
    is_attn,
    hess_damp,
    hess_damp_attn=None,
    hess_damp_mlp=None,
    hess_damp_lm_head=None,
    hess_damp_auto=False,
):
    manual = _manual_layer_hess_damp(
        name,
        is_attn,
        hess_damp,
        hess_damp_attn=hess_damp_attn,
        hess_damp_mlp=hess_damp_mlp,
        hess_damp_lm_head=hess_damp_lm_head,
    )
    if not hess_damp_auto:
        return manual
    is_lm_head = ("lm_head" in name) or ("embed_out" in name)
    auto = _auto_layer_hess_damp(H_blocks, is_attn, is_lm_head=is_lm_head)
    return max(manual, auto)
