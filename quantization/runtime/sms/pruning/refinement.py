"""Post-assignment row and block scale refinement against retained activations."""

import os

import torch

from ..utils import BLOCK_SIZE


def _row_scale_refine(W_ref, W_out, X_samples, blk_sc=None, clip=0.25):
    """Closed-form per-output-row scale correction on calibration activations.

    This preserves the structural FP4 code assignment.  It only multiplies each
    output row's already-pruned weights, and the corresponding block scales when
    PSRO scales are supplied, by the least-squares alpha that maps
    X @ W_out.T toward X @ W_ref.T.
    """
    if X_samples is None or W_ref.dim() != 2 or W_out.dim() != 2:
        return W_out, blk_sc, None
    if W_ref.shape != W_out.shape or X_samples.dim() != 2:
        return W_out, blk_sc, None
    in_f = W_out.shape[1]
    if X_samples.shape[1] < in_f:
        return W_out, blk_sc, None

    dev = W_out.device
    X = X_samples[:, :in_f].detach().float().to(dev)
    if X.shape[0] == 0:
        del X
        return W_out, blk_sc, None

    try:
        row_chunk = int(os.environ.get("SMS_ROW_SCALE_REFINE_ROW_CHUNK", "2048"))
    except Exception:
        row_chunk = 2048
    row_chunk = max(1, row_chunk)
    lo = max(0.0, 1.0 - float(clip))
    hi = 1.0 + float(clip)

    W_ref_f = W_ref.detach().float().to(dev)
    W_new = W_out.detach().float().clone()
    alphas = []
    sse_before = 0.0
    sse_after = 0.0
    with torch.no_grad():
        for s in range(0, W_new.shape[0], row_chunk):
            e = min(s + row_chunk, W_new.shape[0])
            Y_ref = X.matmul(W_ref_f[s:e].t())
            Y_out = X.matmul(W_new[s:e].t())
            num = (Y_out * Y_ref).sum(0)
            den = Y_out.pow(2).sum(0)
            alpha = torch.where(
                den > 1e-30, num / den.clamp(min=1e-30), torch.ones_like(num)
            )
            alpha = torch.nan_to_num(alpha, nan=1.0, posinf=1.0, neginf=1.0)
            alpha = alpha.clamp(min=lo, max=hi)
            diff_before = Y_ref - Y_out
            diff_after = Y_ref - Y_out * alpha.unsqueeze(0)
            sse_before += float(diff_before.pow(2).sum().item())
            sse_after += float(diff_after.pow(2).sum().item())
            W_new[s:e].mul_(alpha.unsqueeze(1))
            if blk_sc is not None:
                blk_sc[s:e].mul_(alpha.to(blk_sc.device).reshape(-1, 1))
            alphas.append(alpha.detach().cpu())
            del Y_ref, Y_out, num, den, alpha, diff_before, diff_after

    alpha_all = torch.cat(alphas) if alphas else torch.ones(W_new.shape[0])
    stats = {
        "alpha_mean": float(alpha_all.mean().item()),
        "alpha_min": float(alpha_all.min().item()),
        "alpha_max": float(alpha_all.max().item()),
        "sse_before": sse_before,
        "sse_after": sse_after,
        "sse_ratio": float(sse_after / max(sse_before, 1e-30)),
    }
    del X, W_ref_f, alpha_all, alphas
    return W_new.to(W_out.dtype), blk_sc, stats


def _block_scale_refine(
    W_ref, W_out, X_samples, blk_sc=None, bs=BLOCK_SIZE, passes=1, clip=0.25
):
    """Coordinate-descent block scale correction on sampled activations.

    The 1:N FP4 code assignment is fixed.  Each block scale is re-solved against
    the current row output residual, so cross-block activation correlations are
    handled more directly than the local 16x16 PSRO objective.
    """
    if blk_sc is None or X_samples is None:
        return W_out, blk_sc, None
    if W_ref.dim() != 2 or W_out.dim() != 2 or W_ref.shape != W_out.shape:
        return W_out, blk_sc, None
    out_f, in_f = W_out.shape
    ng = in_f // bs
    if ng == 0 or X_samples.dim() != 2 or X_samples.shape[1] < ng * bs:
        return W_out, blk_sc, None

    dev = W_out.device
    X = X_samples[:, : ng * bs].detach().float().to(dev)
    if X.shape[0] == 0:
        del X
        return W_out, blk_sc, None
    Xg = X.reshape(X.shape[0], ng, bs)
    W_ref_f = W_ref[:, : ng * bs].detach().float().to(dev).reshape(out_f, ng, bs)
    W_out_f = W_out[:, : ng * bs].detach().float().to(dev).reshape(out_f, ng, bs)
    sc_old = blk_sc.detach().float().to(dev).reshape(out_f, ng)
    code = W_out_f / sc_old.clamp(min=1e-12).unsqueeze(-1)
    sc_new = sc_old.clone()

    try:
        row_chunk = int(os.environ.get("SMS_BLOCK_SCALE_REFINE_ROW_CHUNK", "128"))
    except Exception:
        row_chunk = 128
    row_chunk = max(1, row_chunk)
    n_passes = max(1, int(passes))
    rel_clip = float(clip)
    lo_mul = max(0.0, 1.0 - rel_clip)
    hi_mul = 1.0 + rel_clip
    sse_before = 0.0
    sse_after = 0.0

    with torch.no_grad():
        for start in range(0, out_f, row_chunk):
            end = min(start + row_chunk, out_f)
            wr = W_ref_f[start:end]
            cd = code[start:end]
            sc = sc_new[start:end]
            q = cd * sc.unsqueeze(-1)
            err_w = wr - q
            # Residual output per row: X @ (W_ref - W_cur)^T.
            resid = torch.einsum("sgb,rgb->rs", Xg, err_w)
            sse_before += float(resid.pow(2).sum().item())
            for _ in range(n_passes):
                for g in range(ng):
                    acts = torch.matmul(cd[:, g, :], Xg[:, g, :].t())  # [R, S]
                    old_out = acts * sc[:, g].unsqueeze(1)
                    target = resid + old_out
                    den = acts.pow(2).sum(1)
                    num = (acts * target).sum(1)
                    cand = torch.where(
                        den > 1e-30, num / den.clamp(min=1e-30), sc[:, g]
                    )
                    cand = torch.where(torch.isfinite(cand), cand, sc[:, g])
                    cand = torch.where(cand > 0, cand, sc[:, g])
                    if rel_clip >= 0:
                        cand = cand.clamp(min=sc[:, g] * lo_mul, max=sc[:, g] * hi_mul)
                    resid = target - acts * cand.unsqueeze(1)
                    sc[:, g] = cand
                    del acts, old_out, target, den, num, cand
            sc_new[start:end] = sc
            sse_after += float(resid.pow(2).sum().item())
            del wr, cd, sc, q, err_w, resid

    W_new = W_out.detach().float().clone()
    W_new[:, : ng * bs] = (code * sc_new.unsqueeze(-1)).reshape(out_f, ng * bs)
    blk_new = blk_sc.detach().float().clone()
    blk_new[:, :ng] = sc_new.to(blk_new.device)
    ratio = (sc_new / sc_old.clamp(min=1e-12)).detach().cpu()
    stats = {
        "scale_ratio_mean": float(ratio.mean().item()),
        "scale_ratio_min": float(ratio.min().item()),
        "scale_ratio_max": float(ratio.max().item()),
        "sse_before": sse_before,
        "sse_after": sse_after,
        "sse_ratio": float(sse_after / max(sse_before, 1e-30)),
        "passes": int(n_passes),
    }
    del X, Xg, W_ref_f, W_out_f, sc_old, code, sc_new, ratio
    return W_new.to(W_out.dtype), blk_new.to(blk_sc.dtype), stats
