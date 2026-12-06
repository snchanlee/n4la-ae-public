"""Exact small-group candidate searches for structured FP4 assignment."""

import os

import torch

from ..utils import qn_chunked


def _binary_choice_table(bs, device):
    """All 2^bs binary choice rows, used by reduced exact block refinement."""
    n = 1 << bs
    vals = torch.arange(n, device=device, dtype=torch.long)
    shifts = torch.arange(bs, device=device, dtype=torch.long)
    return ((vals[:, None] >> shifts[None, :]) & 1).long()


def _choice_table(width, base, device):
    """All base^width choice rows for small per-quarter candidate tables."""
    n = int(base) ** int(width)
    vals = torch.arange(n, device=device, dtype=torch.long)
    divs = int(base) ** torch.arange(width, device=device, dtype=torch.long)
    return (vals[:, None] // divs[None, :]) % int(base)


def _topk_shift_codes(mg, fm, mf, topk):
    """Top-k nearest SHIFT-compatible FP4 code indices for normalized magnitudes."""
    k = min(max(int(topk), 1), int(fm.numel()))
    if k == 1:
        m0_idx, _ = qn_chunked(mg, fm)
        return mf[m0_idx.long()].unsqueeze(-1)
    dist = (mg.unsqueeze(-1) - fm.view(1, 1, -1)).abs()
    top = dist.topk(k, dim=-1, largest=False).indices
    del dist
    return mf[top.long()]


def _lane_diag_structural_refine(
    idx,
    m0_idx,
    sg,
    flat_ref,
    hp,
    fa,
    fc,
    mf,
    quarter,
    max_per_quarter,
    chunk_rows=1_000_000,
):
    """Diagonal-H group search for 1:N SHIFT+ADD assignment.

    The initial collapse pass quickly makes the assignment legal.  This pass
    then re-opens each group and directly evaluates which lane, including an
    originally SHIFT-only lane, should receive the single SHIFT+ADD budget.
    Candidate scores use the diagonal-H PSRO objective with closed-form scale:

        max_r (h*w*r)^2 / (h*r^2)

    Non-SHIFT+ADD lanes use their nearest SHIFT-compatible code.  The chosen
    SHIFT+ADD lane is searched over {1.5, 3, 6}.  This is intentionally a
    compact structural search, not a full 8^16 codepoint enumeration.
    """
    if max_per_quarter != 1:
        return 0

    nf, bs = idx.shape
    dev = idx.device
    mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long().to(dev)
    if mul_codes.numel() == 0:
        return 0

    changed_total = 0
    eps = 1e-8
    neg_inf = torch.tensor(float("-inf"), device=dev)
    for st in range(0, nf, chunk_rows):
        en = min(st + chunk_rows, nf)
        idx_c = idx[st:en]
        m0_c = m0_idx[st:en]
        sg_c = sg[st:en]
        flat_c = flat_ref[st:en]
        hp_c = hp[st:en]

        r = sg_c * fa[idx_c.long()] / 6
        num_blk = (hp_c * flat_c * r).sum(1)
        den_blk = (hp_c * r.pow(2)).sum(1)
        base_score = torch.where(
            (den_blk > 1e-30) & (num_blk > 0),
            num_blk.pow(2) / den_blk.clamp(min=1e-30),
            neg_inf,
        )

        shift_codes_all = mf[m0_c.long()]
        for qs in range(0, bs, quarter):
            qe = qs + quarter
            cur_codes = idx_c[:, qs:qe]
            cur_valid = (fc[cur_codes.long()] == 2).sum(1) <= max_per_quarter
            cur_r = sg_c[:, qs:qe] * fa[cur_codes.long()] / 6
            cur_num = (hp_c[:, qs:qe] * flat_c[:, qs:qe] * cur_r).sum(1)
            cur_den = (hp_c[:, qs:qe] * cur_r.pow(2)).sum(1)
            rest_num = num_blk - cur_num
            rest_den = den_blk - cur_den

            best_score = torch.where(cur_valid, base_score, neg_inf)
            best_codes = cur_codes.clone()
            shift_codes = shift_codes_all[:, qs:qe]

            # fmt: off
            def _try_candidate(codes):
                nonlocal best_score, best_codes
                rr = sg_c[:, qs:qe] * fa[codes.long()] / 6  # noqa: F821 -- closure used before explicit cleanup
                cand_num = rest_num + (hp_c[:, qs:qe] * flat_c[:, qs:qe] * rr).sum(1)  # noqa: F821 -- closure used before explicit cleanup
                cand_den = rest_den + (hp_c[:, qs:qe] * rr.pow(2)).sum(1)  # noqa: F821 -- closure used before explicit cleanup
                score = torch.where(
                    (cand_den > 1e-30) & (cand_num > 0),
                    cand_num.pow(2) / cand_den.clamp(min=1e-30),
                    neg_inf,
                )
                improve = score > best_score * (1.0 + eps)
                if improve.any():
                    best_codes[improve] = codes[improve]
                    best_score[improve] = score[improve]
                del rr, cand_num, cand_den, score, improve
            # fmt: on

            _try_candidate(shift_codes)
            for lane in range(quarter):
                for c in mul_codes:
                    cand = shift_codes.clone()
                    cand[:, lane] = c
                    _try_candidate(cand)
                    del cand

            changed = (best_codes != cur_codes).any(1)
            if changed.any():
                idx_c[:, qs:qe] = best_codes
                changed_total += int(changed.sum().item())
                new_r = sg_c[:, qs:qe] * fa[best_codes.long()] / 6
                new_num = (hp_c[:, qs:qe] * flat_c[:, qs:qe] * new_r).sum(1)
                new_den = (hp_c[:, qs:qe] * new_r.pow(2)).sum(1)
                num_blk = rest_num + new_num
                den_blk = rest_den + new_den
                base_score = torch.where(
                    (den_blk > 1e-30) & (num_blk > 0),
                    num_blk.pow(2) / den_blk.clamp(min=1e-30),
                    neg_inf,
                )
                del new_r, new_num, new_den
            del cur_codes, cur_valid, cur_r, cur_num, cur_den, rest_num, rest_den
            del best_score, best_codes, shift_codes, changed
        idx[st:en] = idx_c
        del idx_c, m0_c, sg_c, flat_c, hp_c, r, num_blk, den_blk
        del base_score, shift_codes_all
    return changed_total


def _lane_fullh_structural_refine(
    idx,
    m0_idx,
    sg,
    mg,
    flat_ref,
    H_blocks,
    ng,
    fa,
    fm,
    fc,
    mf,
    quarter,
    max_per_quarter,
    hess_damp=0.0,
    shift_topk=1,
    chunk_rows=262_144,
):
    """Full-H group search for 1:N SHIFT+ADD assignment.

    Scores each candidate with the full block-Hessian PSRO objective:

        max_s -(w - s r)^T H (w - s r)
        equivalent to maximizing (r^T H w)^2 / (r^T H r).

    When shift_topk=1 this matches lane_diag's compact candidate set.  Larger
    top-k values also vary the non-SHIFT+ADD lanes over their nearest
    SHIFT-compatible codepoints.  Since one quarter changes at a time,
    candidate scores are updated from the current full-block quantities with
    the exact off-diagonal terms:

        den' = den + 2 d^T H r + d^T H d
        num' = num + d^T H w
    """
    if max_per_quarter != 1 or H_blocks is None:
        return 0

    nf, bs = idx.shape
    dev = idx.device
    mul_codes = torch.nonzero(fc == 2, as_tuple=True)[0].long().to(dev)
    if mul_codes.numel() == 0:
        return 0

    changed_total = 0
    eps = 1e-8
    neg_inf = torch.tensor(float("-inf"), device=dev)
    pos = torch.arange(bs, device=dev)

    try:
        env_rows = int(os.environ.get("SMS_LANE_FULLH_ROWS", str(chunk_rows)))
        chunk_rows = max(1, env_rows)
    except Exception:
        pass

    for st in range(0, nf, chunk_rows):
        en = min(st + chunk_rows, nf)
        idx_c = idx[st:en]
        m0_c = m0_idx[st:en]
        sg_c = sg[st:en]
        mg_c = mg[st:en]
        flat_c = flat_ref[st:en]
        rows = en - st
        g_c = (torch.arange(st, en, device=dev) % ng).long()
        Hc = H_blocks[g_c].float()
        if hess_damp > 0:
            diag_view = Hc[:, pos, pos]
            diag_view.add_(hess_damp * diag_view.mean(1, keepdim=True))

        r = sg_c * fa[idx_c.long()] / 6
        Hw = torch.bmm(Hc, flat_c.unsqueeze(-1)).squeeze(-1)
        Hr = torch.bmm(Hc, r.unsqueeze(-1)).squeeze(-1)
        num_blk = (r * Hw).sum(1)
        den_blk = (r * Hr).sum(1)
        base_score = torch.where(
            (den_blk > 1e-30) & (num_blk > 0),
            num_blk.pow(2) / den_blk.clamp(min=1e-30),
            neg_inf,
        )

        if shift_topk <= 1:
            shift_codes_all = mf[m0_c.long()]
            choice_rows = None
        else:
            shift_choices_all = _topk_shift_codes(mg_c, fm, mf, shift_topk)
            choice_rows = _choice_table(quarter, shift_choices_all.shape[-1], dev)
        for qs in range(0, bs, quarter):
            qe = qs + quarter
            cur_codes = idx_c[:, qs:qe]
            cur_valid = (fc[cur_codes.long()] == 2).sum(1) <= max_per_quarter
            cur_r = r[:, qs:qe]
            Hq = Hc[:, :, qs:qe]
            Hqq = Hc[:, qs:qe, qs:qe]

            best_score = torch.where(cur_valid, base_score, neg_inf)
            best_num = num_blk.clone()
            best_den = den_blk.clone()
            best_codes = cur_codes.clone()
            if shift_topk <= 1:
                shift_codes = shift_codes_all[:, qs:qe]
            else:
                shift_choices = shift_choices_all[:, qs:qe, :]

            # fmt: off
            def _try_candidate(codes):
                nonlocal best_score, best_num, best_den, best_codes
                rr = sg_c[:, qs:qe] * fa[codes.long()] / 6  # noqa: F821 -- closure used before explicit cleanup
                d = rr - cur_r  # noqa: F821 -- closure used before explicit cleanup
                cand_num = num_blk + (d * Hw[:, qs:qe]).sum(1)  # noqa: F821 -- closure used before explicit cleanup
                Hd = torch.bmm(Hqq, d.unsqueeze(-1)).squeeze(-1)  # noqa: F821 -- closure used before explicit cleanup
                cand_den = den_blk + 2.0 * (d * Hr[:, qs:qe]).sum(1) + (d * Hd).sum(1)  # noqa: F821 -- closure used before explicit cleanup
                score = torch.where(
                    (cand_den > 1e-30) & (cand_num > 0),
                    cand_num.pow(2) / cand_den.clamp(min=1e-30),
                    neg_inf,
                )
                improve = score > best_score * (1.0 + eps)
                if improve.any():
                    best_codes[improve] = codes[improve]
                    best_score[improve] = score[improve]
                    best_num[improve] = cand_num[improve]
                    best_den[improve] = cand_den[improve]
                del rr, d, cand_num, Hd, cand_den, score, improve
            # fmt: on

            if shift_topk <= 1:
                _try_candidate(shift_codes)
                for lane in range(quarter):
                    for c in mul_codes:
                        cand = shift_codes.clone()
                        cand[:, lane] = c
                        _try_candidate(cand)
                        del cand
            else:
                for choice in choice_rows:
                    gather_idx = choice.view(1, quarter, 1).expand(rows, -1, 1)
                    shift_codes = shift_choices.gather(2, gather_idx).squeeze(-1)
                    _try_candidate(shift_codes)
                    for lane in range(quarter):
                        for c in mul_codes:
                            cand = shift_codes.clone()
                            cand[:, lane] = c
                            _try_candidate(cand)
                            del cand
                    del gather_idx, shift_codes

            changed = (best_codes != cur_codes).any(1)
            if changed.any():
                new_r = sg_c[:, qs:qe] * fa[best_codes.long()] / 6
                d_best = new_r - cur_r
                idx_c[:, qs:qe] = best_codes
                r[:, qs:qe] = new_r
                Hr.add_(torch.bmm(Hq, d_best.unsqueeze(-1)).squeeze(-1))
                num_blk = best_num
                den_blk = best_den
                base_score = best_score
                changed_total += int(changed.sum().item())
                del new_r, d_best

            del cur_codes, cur_valid, cur_r, Hq, Hqq, best_score, best_num
            del best_den, best_codes, changed
            if shift_topk <= 1:
                del shift_codes
            else:
                del shift_choices
        idx[st:en] = idx_c
        del idx_c, m0_c, sg_c, mg_c, flat_c, g_c, Hc, r, Hw, Hr, num_blk
        del den_blk, base_score
        if shift_topk <= 1:
            del shift_codes_all
        else:
            del shift_choices_all, choice_rows
    return changed_total
