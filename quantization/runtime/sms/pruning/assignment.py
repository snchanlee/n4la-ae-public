"""Hessian-weighted scale selection, iterative assignment and ratio correction."""

import torch

from ..utils import qn_chunked, qn_nearest_vals


def _select_scales(blocks, hctx, ablation, fa):
    """Select per-block scales: HOSS (7 candidates) or simple absmax."""
    dev = blocks.device
    n_blocks = blocks.shape[0]
    absmax = blocks.abs().amax(1, keepdim=True).clamp(min=1e-12)
    if not ablation["hoss"]:
        return absmax

    # If banned codes exist, use codebook without them for HOSS evaluation
    banned = ablation.get("banned_codes")
    if banned:
        allowed_mask = torch.ones(len(fa), dtype=torch.bool, device=dev)
        for ci in banned:
            allowed_mask[ci] = False
        fa_hoss = fa[allowed_mask]
    else:
        fa_hoss = fa

    mults = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
    best_scales = absmax.clone()
    best_mse = torch.full((n_blocks, 1), float("inf"), device=dev)
    abs_blocks = blocks.abs()
    signs_hoss = blocks.sign()
    for mult in mults:
        s_c = absmax * mult
        mg_c = abs_blocks / s_c.clamp(min=1e-12) * 6
        mq_c = qn_nearest_vals(mg_c, fa_hoss)
        del mg_c
        dq_c = signs_hoss * mq_c / 6 * s_c
        del mq_c
        hmse = hctx.block_hmse(blocks - dq_c)
        del dq_c
        improve = hmse < best_mse
        best_scales = torch.where(improve, s_c, best_scales)
        best_mse = torch.where(improve, hmse, best_mse)
        del hmse, improve, s_c
    del abs_blocks, best_mse, signs_hoss
    return best_scales


def _compute_prune_mask(blocks, scales, hctx, g_idx, sr, ablation, fa, fm, fc):
    """Compute cost-based pruning mask for shift-compatible selection."""
    dev = blocks.device
    mag = blocks.abs() / scales.clamp(min=1e-12) * 6

    idx_std, val_std = qn_chunked(mag, fa)
    val_m0 = qn_nearest_vals(mag, fm)
    cat_std = fc[idx_std.long()]
    is_mul = cat_std == 2

    delta_sq = (val_std - val_m0).pow(2) * (scales / 6).pow(2)
    if ablation["cost_mode"] == "coupled":
        h_w = hctx.H_blocks.abs().sum(-1)[g_idx]
    elif ablation["cost_mode"] == "diagonal":
        h_w = hctx.h_pb
    else:
        h_w = torch.ones_like(hctx.h_pb)
    cost = delta_sq * h_w
    cost[~is_mul] = 0.0
    del delta_sq, h_w

    k = int(cost.numel() * sr)
    if k > 0:
        flat_cost = cost.reshape(-1)
        if flat_cost.numel() > 10_000_000:
            sample_n = 2_000_000
            indices = torch.randint(0, flat_cost.numel(), (sample_n,), device=dev)
            th = flat_cost[indices].kthvalue(max(int(sample_n * sr), 1)).values.item()
            del indices
        else:
            th = flat_cost.kthvalue(max(k, 1)).values.item()
        del flat_cost
    else:
        th = float("-inf")
    low_mask = cost <= th

    # ── Banned codes: force-prune specific FP4 code indices ──
    banned = ablation.get("banned_codes")
    if banned:
        for code_idx in banned:
            low_mask |= idx_std == code_idx

    del idx_std, val_std, val_m0, cat_std, is_mul, cost
    return low_mask


def _iterative_assign(blocks, scales, low_mask, hctx, n_iter, ablation, fa, fm, mf):
    """ISAC: iterative assignment with HWR and scale co-optimization."""
    n_blocks, bs = blocks.shape
    dev = blocks.device
    signs = blocks.sign()
    signs[signs == 0] = 1.0
    idx_final = torch.zeros(n_blocks, bs, dtype=torch.long, device=dev)

    # ── Banned codes: build allowed codebook for free weights ──
    banned = ablation.get("banned_codes")
    if banned:
        banned_set = set(banned)
        # For free weights (not forced to SHIFT), use codebook without banned codes.
        allowed_mask = torch.ones(len(fa), dtype=torch.bool, device=dev)
        for ci in banned:
            allowed_mask[ci] = False
        fa_free = fa[allowed_mask]  # allowed FP4 values
        fa_free_idx = allowed_mask.nonzero(as_tuple=True)[
            0
        ]  # map back to original index
    else:
        banned_set = set()

    for iteration in range(n_iter):
        mag = blocks.abs() / scales.clamp(min=1e-12) * 6
        idx_final.zero_()

        for pos in range(bs):
            is_m0 = low_mask[:, pos]
            mag_p = mag[:, pos]

            if banned_set:
                # Free weights: nearest from allowed codebook (excludes banned)
                d_free = (mag_p.unsqueeze(-1) - fa_free.unsqueeze(0)).abs()
                idx_near = fa_free_idx[d_free.argmin(-1)]
            else:
                d_all = (mag_p.unsqueeze(-1) - fa.unsqueeze(0)).abs()
                idx_near = d_all.argmin(-1)

            idx_m0_local, _ = qn_chunked(mag_p, fm)
            idx_m0n = mf[idx_m0_local]

            idx_p = torch.where(is_m0, idx_m0n, idx_near)

            # HWR: for free weights, try 2nd nearest (from allowed codebook)
            if ablation["hwr"] and not is_m0.all():
                if banned_set:
                    idx_2nd = fa_free_idx[d_free.argsort(dim=-1)[:, 1]]
                else:
                    d_all_hwr = (mag_p.unsqueeze(-1) - fa.unsqueeze(0)).abs()
                    idx_2nd = d_all_hwr.argsort(dim=-1)[:, 1]
                dq_cur = signs[:, pos] * fa[idx_p] / 6 * scales.squeeze(1)
                err_cur = (blocks[:, pos] - dq_cur).pow(2) * hctx.h_pb[:, pos]
                dq_2nd = signs[:, pos] * fa[idx_2nd] / 6 * scales.squeeze(1)
                err_2nd = (blocks[:, pos] - dq_2nd).pow(2) * hctx.h_pb[:, pos]
                use2 = (err_2nd < err_cur) & (~is_m0)
                idx_p = torch.where(use2, idx_2nd, idx_p)

            idx_final[:, pos] = idx_p

        del mag

        # Scale co-optimization
        qp = signs * fa[idx_final.long()] / 6
        if ablation["scale_co_opt"]:
            nu = (blocks * qp).sum(1, keepdim=True)
            de = (qp * qp).sum(1, keepdim=True).clamp(min=1e-12)
            s_ls = (nu / de).clamp(min=1e-12)
            s_hw = hctx.block_hls(blocks, qp).clamp(min=1e-12)
            mse_ls = hctx.block_hmse(blocks - qp * s_ls)
            mse_hw = hctx.block_hmse(blocks - qp * s_hw)
            scales = torch.where(mse_hw < mse_ls, s_hw, s_ls)

    return idx_final, scales


def _chunked_argmin(vals_flat, codebook, chunk=8_000_000):
    """Chunked nearest-value lookup to avoid OOM on large tensors."""
    idx, _ = qn_chunked(vals_flat, codebook, chunk=chunk)
    return idx.reshape(-1)


def _correct_shift_ratio(
    idx_final, blocks, scales, n, sr, fa, fm, fc, mf, banned_codes=None
):
    """Post-hoc correction to match exact target shift ratio."""
    target_shift = round(n * sr)
    idx_flat = idx_final.reshape(-1)
    mag_corr = blocks.abs() / scales.clamp(min=1e-12) * 6
    mg_flat = mag_corr.reshape(-1)
    banned_set = set(banned_codes) if banned_codes else set()

    for _corr in range(5):
        cats_f = fc[idx_flat[:n].long()]
        actual_shift = (cats_f != 2).sum().item()
        diff = actual_shift - target_shift
        if diff == 0:
            break

        if diff > 0:
            # Too many shift-compatible codes: flip some back to shift+add
            # (but never to banned codes).
            new_std = _chunked_argmin(mg_flat[:n], fa)
            eligible = (cats_f != 2) & (fc[new_std.long()] == 2)
            # Exclude positions that would flip to a banned code
            if banned_set:
                for ci in banned_set:
                    eligible &= new_std != ci
            if eligible.sum().item() == 0:
                del new_std
                break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            elig_cost = (
                fa[idx_flat[elig_idx].long()] - fa[new_std[elig_idx].long()]
            ).pow(2)
            n_flip = min(diff, elig_idx.shape[0])
            _, topk = elig_cost.topk(n_flip, largest=False)
            flip_pos = elig_idx[topk]
            idx_flat[flip_pos] = new_std[flip_pos]
            del new_std, elig_idx, elig_cost, topk, flip_pos
        else:
            new_m0_idx = _chunked_argmin(mg_flat[:n], fm)
            new_m0 = mf[new_m0_idx]
            eligible = (cats_f == 2) & (fc[new_m0.long()] != 2)
            if eligible.sum().item() == 0:
                del new_m0, new_m0_idx
                break
            elig_idx = eligible.nonzero(as_tuple=True)[0]
            elig_cost = (
                fa[idx_flat[elig_idx].long()] - fa[new_m0[elig_idx].long()]
            ).pow(2)
            n_force = min(-diff, elig_idx.shape[0])
            _, topk = elig_cost.topk(n_force, largest=False)
            force_pos = elig_idx[topk]
            idx_flat[force_pos] = new_m0[force_pos]
            del new_m0, new_m0_idx, elig_idx, elig_cost, topk, force_pos

    del mag_corr
