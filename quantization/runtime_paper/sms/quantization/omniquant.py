"""OmniQuant NVFP4 backend."""

import time

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..utils import (
    FP4V, FP4C, BLOCK_SIZE,
    gm, qn_chunked,
    fp4_nearest, fp4_quantize_ste, fp4_quantize_with_scale,
    flush_gpu_memory,
)
from .common import (
    build_quant_tag,
    build_quant_meta,
    collect_final_stats,
    collect_quant_calibration,
    finish_quantization,
    load_model_for_quant,
    maybe_reuse_quant,
    print_quant_banner,
)


def _quant_suffix(value):
    return str(value).replace(":", "of").replace(".", "p")


def _parse_structured(structured):
    if not structured:
        return None
    keep, _, group = str(structured).partition(":")
    if not keep or not group:
        raise ValueError(f"Invalid SMS structure: {structured!r}")
    return int(keep), int(group)


def _activation_bfp_quantize(x, bits=8, block_size=16):
    if x.numel() == 0 or bits >= 16:
        return x
    orig_shape = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    qmax = (1 << (bits - 1)) - 1
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / qmax
    q = (blocks / scale).round().clamp(-qmax, qmax)
    dq = (q * scale).reshape(-1)
    if pad:
        dq = dq[:-pad]
    return dq.reshape(orig_shape).to(x.dtype)


def _activation_mxint_quantize(x, bits=8, block_size=128):
    if x.numel() == 0 or bits >= 16:
        return x
    orig_shape = x.shape
    flat = x.reshape(-1)
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size).float()
    qmax = (1 << (bits - 1)) - 1
    raw = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / qmax
    scale = torch.pow(
        torch.tensor(2.0, device=blocks.device, dtype=blocks.dtype),
        torch.ceil(torch.log2(raw)).clamp(-127, 127),
    )
    q = (blocks / scale).round().clamp(-qmax, qmax)
    dq = (q * scale).reshape(-1)
    if pad:
        dq = dq[:-pad]
    return dq.reshape(orig_shape).to(x.dtype)


def _activation_quantize(x, kind=None, bits=8, block_size=16):
    kind = (kind or "none").lower()
    if kind in ("none", "bf16", ""):
        return x
    if kind == "bfp":
        return _activation_bfp_quantize(x, bits=bits, block_size=block_size)
    if kind == "mxint":
        return _activation_mxint_quantize(x, bits=bits, block_size=block_size)
    raise ValueError(f"Unsupported activation-aware quantization: {kind!r}")


def _sms_project_fp4(W, *, bs=BLOCK_SIZE, structured=None, h_diag=None):
    """FP4 round-to-nearest plus legal SMS 1:N demotion.

    This is used only inside the quantizer's STE path. It makes the learned
    clipping/LET parameters see the same execution-class restriction that the
    downstream SMS pruner will enforce more carefully with full Hessian stats.
    """
    parsed = _parse_structured(structured)
    if parsed is None:
        return fp4_nearest(W, bs=bs)

    keep, group = parsed
    if keep >= group:
        return fp4_nearest(W, bs=bs)
    if bs % group != 0:
        raise ValueError(f"SMS group size {group} must divide FP4 block size {bs}")

    dev = W.device
    fa = FP4V.to(dev)
    fc = FP4C.to(dev)
    # FP4M local nearest indices mapped back to full FP4V indices.
    demote = torch.tensor([0, 1, 2, 2, 4, 4, 6, 6], dtype=torch.long, device=dev)

    orig_shape = W.shape
    f = W.detach().float().reshape(-1)
    n = f.numel()
    pad = (bs - n % bs) % bs
    if pad:
        f = F.pad(f, (0, pad))

    blocks = f.reshape(-1, bs)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sign = blocks.sign()
    sign[sign == 0] = 1.0
    mag = (blocks.abs() / scale * 6).clamp(min=0)
    idx, _ = qn_chunked(mag, fa)
    idx = idx.long()

    if h_diag is not None and W.dim() == 2:
        out_ch, in_ch = W.shape
        ng = (in_ch + bs - 1) // bs
        h = h_diag.detach().float().to(dev)
        if h.numel() < ng * bs:
            h = F.pad(h, (0, ng * bs - h.numel()), value=float(h.mean().item()))
        hp = h[:ng * bs].reshape(1, ng, bs).expand(out_ch, -1, -1).reshape(-1, bs)
        if hp.shape[0] < idx.shape[0]:
            hp = F.pad(hp, (0, 0, 0, idx.shape[0] - hp.shape[0]), value=float(h.mean().item()))
        hp = hp[:idx.shape[0]]
    else:
        hp = torch.ones_like(blocks)

    for start in range(0, bs, group):
        end = start + group
        idx_g = idx[:, start:end]
        is_sa = (fc[idx_g] == 2)
        count = is_sa.sum(dim=1)
        viol = count > keep
        if not viol.any():
            continue
        old_val = fa[idx_g]
        new_idx = demote[idx_g]
        new_val = fa[new_idx]
        cost = ((old_val - new_val) * scale / 6).pow(2) * hp[:, start:end]
        cost = torch.where(is_sa, cost, torch.full_like(cost, float("inf")))
        sorted_cost, sorted_pos = cost[viol].sort(dim=1)
        finite = torch.isfinite(sorted_cost)
        rank = finite.cumsum(dim=1)
        excess = (count[viol] - keep).unsqueeze(1)
        take = finite & (rank <= excess)
        entries = take.nonzero(as_tuple=False)
        if entries.numel() == 0:
            continue
        rows = viol.nonzero(as_tuple=True)[0][entries[:, 0]]
        pos = start + sorted_pos[entries[:, 0], entries[:, 1]]
        idx[rows, pos] = demote[idx[rows, pos]]

    out = sign * fa[idx] / 6 * scale
    out = out.reshape(-1)[:n].reshape(orig_shape)
    return out.to(W.dtype)


def awq_find_scale(W, act_mean, group_size=128, n_grid=20):
    """AWQ: find per-channel scale s = act_mean^alpha minimizing quant error."""
    dev = W.device
    in_ch = W.shape[1]
    a = act_mean.to(dev).clamp(min=1e-6)
    best_scales = torch.ones(in_ch, device=dev)

    for g in range(0, in_ch, group_size):
        end = min(g + group_size, in_ch)
        W_g = W[:, g:end].float()
        a_g = a[g:end]
        best_err = float("inf")
        best_s = torch.ones(end - g, device=dev)
        for ai in range(n_grid + 1):
            alpha = ai / n_grid
            s = a_g.pow(alpha).clamp(min=1e-5)
            W_scaled = W_g * s.unsqueeze(0)
            W_q = fp4_nearest(W_scaled)
            W_recon = W_q / s.unsqueeze(0).clamp(min=1e-5)
            err = (W_g - W_recon).pow(2).sum().item()
            if err < best_err:
                best_err = err
                best_s = s.clone()
        best_scales[g:end] = best_s
    return best_scales


def omniquant_optimize_layer(W, X_samples, n_iter=200, lr_lwc=2e-2, lr_let=5e-3,
                             awq_scale_init=None, bs=BLOCK_SIZE,
                             max_m1=None, m1_penalty_weight=0.0,
                             act_aware_quant=None, act_aware_bits=8,
                             act_aware_block_size=16,
                             act_aware_match_raw=True,
                             sms_aware_structured=None,
                             sms_aware_weight=1.0):
    """OmniQuant layer optimization with LWC + LET + STE."""
    dev = W.device
    out_ch, in_ch = W.shape
    n_elem = out_ch * in_ch
    if n_elem > 100_000_000:
        max_samp = 32
    elif n_elem > 20_000_000:
        max_samp = 64
    else:
        max_samp = 128

    W_float = W.detach().float()
    X = X_samples.detach().float().to(dev)[:max_samp]
    Y_ref = X @ W_float.T
    X_runtime = _activation_quantize(
        X,
        kind=act_aware_quant,
        bits=act_aware_bits,
        block_size=act_aware_block_size,
    )
    if act_aware_quant and not act_aware_match_raw:
        Y_ref = X_runtime @ W_float.T
    h_diag = X_runtime.pow(2).mean(dim=0)

    w_min = W_float.min(dim=1).values
    w_max = W_float.max(dim=1).values
    gamma_min = torch.full_like(w_min, 4.0, requires_grad=True)
    gamma_max = torch.full_like(w_max, 4.0, requires_grad=True)

    if awq_scale_init is not None:
        delta = torch.log(awq_scale_init.to(dev).float().clamp(min=1e-5))
        delta = delta.detach().requires_grad_(True)
    else:
        delta = torch.zeros(in_ch, device=dev, requires_grad=True)

    opt = torch.optim.AdamW([
        {"params": [gamma_min, gamma_max], "lr": lr_lwc},
        {"params": [delta], "lr": lr_let},
    ])

    fc_dev = FP4C.to(dev)

    for it in range(n_iter):
        beta_min = torch.sigmoid(gamma_min) * w_min
        beta_max = torch.sigmoid(gamma_max) * w_max
        W_clip = W_float.clamp(min=beta_min.unsqueeze(1), max=beta_max.unsqueeze(1))

        s = delta.exp()
        W_eff = W_clip * s.unsqueeze(0)
        X_eff = X / s.unsqueeze(0)

        if sms_aware_structured:
            W_dq = _sms_project_fp4(
                W_eff,
                bs=bs,
                structured=sms_aware_structured,
                h_diag=h_diag,
            )
            W_q = W_eff + (W_dq - W_eff).detach()
        else:
            W_q = fp4_quantize_ste(W_eff, bs)

        if act_aware_quant:
            W_runtime = W_q / s.unsqueeze(0).clamp(min=1e-5)
            Y_q = X_runtime @ W_runtime.T
        else:
            Y_q = X_eff @ W_q.T
        loss = (Y_q - Y_ref).pow(2).mean()

        if max_m1 is not None and m1_penalty_weight > 0:
            ramp = max(0.0, (it / n_iter - 0.3) / 0.7)
            if ramp > 0:
                with torch.no_grad():
                    ng = in_ch // bs
                    nu = ng * bs
                    flat_q = W_q[:, :nu].detach().float().reshape(-1, bs)
                    sc_q = flat_q.abs().amax(1, keepdim=True).clamp(min=1e-12)
                    mg_q = flat_q.abs() / sc_q * 6
                    idx_q, _ = qn_chunked(mg_q, FP4V.to(dev))
                    shift_add_count = (fc_dev[idx_q.long()] == 2).float().sum(1)
                    excess = (shift_add_count - max_m1).clamp(min=0)
                    del flat_q, sc_q, mg_q, idx_q

                flat_eff = W_eff[:, :nu].reshape(-1, bs)
                sc_eff = flat_eff.abs().amax(1, keepdim=True).clamp(min=1e-12)
                mg_eff = flat_eff.abs() / sc_eff * 6
                # Shift-compatible values. 0.5 is SHIFT, not SHIFT+ADD.
                m0_vals = torch.tensor([0.0, 0.5, 1.0, 2.0, 4.0], device=dev)
                dist_to_m0 = (mg_eff.unsqueeze(-1) - m0_vals).abs().min(-1).values
                block_weight = excess.unsqueeze(1)
                penalty = (dist_to_m0 * block_weight).mean()
                loss = loss + m1_penalty_weight * ramp * penalty

        if sms_aware_structured and sms_aware_weight > 0:
            ramp = max(0.0, (it / n_iter - 0.2) / 0.8)
            if ramp > 0:
                with torch.no_grad():
                    W_proj = _sms_project_fp4(
                        W_eff,
                        bs=bs,
                        structured=sms_aware_structured,
                        h_diag=h_diag,
                    )
                loss = loss + (sms_aware_weight * ramp) * (W_eff - W_proj).pow(2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

    del opt
    flush_gpu_memory()

    with torch.no_grad():
        s_final = delta.exp()
        beta_min = torch.sigmoid(gamma_min) * w_min
        beta_max = torch.sigmoid(gamma_max) * w_max
        W_clip = W_float.clamp(min=beta_min.unsqueeze(1), max=beta_max.unsqueeze(1))
        W_eff = W_clip * s_final.unsqueeze(0)
        del W_clip, W_float, X, Y_ref, gamma_min, gamma_max, delta
        flush_gpu_memory()
        if sms_aware_structured:
            W_q = _sms_project_fp4(
                W_eff,
                bs=bs,
                structured=sms_aware_structured,
                h_diag=h_diag,
            )
        else:
            W_q = fp4_nearest(W_eff, bs)
        W_final = W_q / s_final.unsqueeze(0).clamp(min=1e-5)
        del W_eff, W_q

    return W_final.to(W.dtype)


def quantize_model_omniquant(model_name, output_dir, device_map="auto",
                             quick_test=False, omniquant_iters=200,
                             max_m1=None, m1_penalty_weight=0.1,
                             act_aware_quant=None, act_aware_bits=8,
                             act_aware_block_size=16,
                             act_aware_match_raw=True,
                             sms_aware_structured=None,
                             sms_aware_weight=1.0,
                             smoothquant_alpha=None,
                             **_kwargs):
    """Quantize a model with the existing OmniQuant NVFP4 path."""
    tag = build_quant_tag("omniquant", omniquant_iters=omniquant_iters)
    if smoothquant_alpha is not None:
        tag += f"_sq{_quant_suffix(smoothquant_alpha)}"
    if act_aware_quant and act_aware_quant != "none":
        tag += (
            f"_act{act_aware_quant}{act_aware_bits}"
            f"b{act_aware_block_size}"
            f"{'raw' if act_aware_match_raw else 'qref'}"
        )
    if sms_aware_structured:
        tag += f"_sms{_quant_suffix(sms_aware_structured)}"
    print_quant_banner(
        "Stage 1: OmniQuant NVFP4 Quantization",
        model_name,
        extra_rows=[
            ("Iterations", omniquant_iters),
            ("Act-aware", act_aware_quant or "none"),
            ("SMS-aware", sms_aware_structured or "none"),
        ],
    )

    reused = maybe_reuse_quant(
        output_dir,
        tag,
        reuse_check=lambda meta: (
            meta.get("omniquant_iters") == omniquant_iters
            and meta.get("act_aware_quant") == (act_aware_quant or None)
            and meta.get("act_aware_bits") == (act_aware_bits if act_aware_quant else None)
            and meta.get("act_aware_block_size") == (act_aware_block_size if act_aware_quant else None)
            and meta.get("sms_aware_structured") == (sms_aware_structured or None)
            and meta.get("smoothquant_alpha") == smoothquant_alpha
        ),
    )
    if reused is not None:
        return reused

    t0 = time.time()
    model, tok, layer_names = load_model_for_quant(model_name, device_map)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  {nparams/1e9:.1f}B params, {len(layer_names)} linear layers")

    print("  Merged calibration (activations + samples)...")
    act_col, sample_col = collect_quant_calibration(
        model,
        tok,
        layer_names,
        quick_test=quick_test,
        collect_activations=True,
        collect_samples=True,
    )
    print(f"  Collected {len(act_col.stats)} activation stats + {len(sample_col.samples)} sample sets")

    desc = "  AWQ NVFP4" if omniquant_iters == 0 else "  OmniQuant"
    for name in tqdm(layer_names, desc=desc):
        module = gm(model, name)
        W = module.weight.data

        if act_col.has(name) and sample_col.has(name) and omniquant_iters > 0:
            act_mean = act_col.get_mean_abs(name).to(W.device)
            if smoothquant_alpha is None:
                awq_s = awq_find_scale(W, act_mean)
            else:
                awq_s = act_mean.float().clamp(min=1e-6).pow(float(smoothquant_alpha))
            X = sample_col.get(name).to(W.device)
            layer_m1 = max_m1 if not ("lm_head" in name or "embed_out" in name) else None
            wq = omniquant_optimize_layer(
                W,
                X,
                n_iter=omniquant_iters,
                awq_scale_init=awq_s,
                max_m1=layer_m1,
                m1_penalty_weight=m1_penalty_weight,
                act_aware_quant=act_aware_quant,
                act_aware_bits=act_aware_bits,
                act_aware_block_size=act_aware_block_size,
                act_aware_match_raw=act_aware_match_raw,
                sms_aware_structured=(
                    None if ("lm_head" in name or "embed_out" in name)
                    else sms_aware_structured
                ),
                sms_aware_weight=sms_aware_weight,
            )
            del X, act_mean, awq_s
            flush_gpu_memory()
        elif act_col.has(name):
            act_mean = act_col.get_mean_abs(name).to(W.device)
            if smoothquant_alpha is None:
                s = awq_find_scale(W, act_mean)
            else:
                s = act_mean.float().clamp(min=1e-6).pow(float(smoothquant_alpha))
            if sms_aware_structured and "lm_head" not in name and "embed_out" not in name:
                W_eff = W * s.unsqueeze(0)
                W_proj = _sms_project_fp4(
                    W_eff,
                    structured=sms_aware_structured,
                    h_diag=act_mean.float().pow(2),
                )
                wq = W_proj / s.unsqueeze(0).clamp(min=1e-12)
                del W_eff, W_proj
            else:
                wq = fp4_quantize_with_scale(W, s)
        else:
            if sms_aware_structured and "lm_head" not in name and "embed_out" not in name:
                wq = _sms_project_fp4(W, structured=sms_aware_structured)
            else:
                wq = fp4_nearest(W)

        module.weight.data.copy_(wq)
        del wq
        flush_gpu_memory()

    duration = time.time() - t0
    totals = collect_final_stats(model, layer_names)
    meta = build_quant_meta(
        model_name,
        "omniquant",
        totals,
        duration,
        extra={
            "omniquant_iters": omniquant_iters,
            "act_aware_quant": act_aware_quant or None,
            "act_aware_bits": act_aware_bits if act_aware_quant else None,
            "act_aware_block_size": act_aware_block_size if act_aware_quant else None,
            "act_aware_match_raw": bool(act_aware_match_raw) if act_aware_quant else None,
            "sms_aware_structured": sms_aware_structured or None,
            "sms_aware_weight": float(sms_aware_weight) if sms_aware_structured else None,
            "smoothquant_alpha": smoothquant_alpha,
        },
    )
    print(f"\n  SHIFT={meta['shift_pct']:.1f}% Energy={meta['energy_pct']:.1f}% ({duration:.0f}s)")
    finish_quantization(
        model,
        output_dir,
        tag,
        meta,
        layer_names=layer_names,
    )
    del act_col, sample_col
    return meta, totals
