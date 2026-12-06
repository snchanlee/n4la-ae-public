"""OmniQuant NVFP4 backend."""

import time

import torch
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
                             max_m1=None, m1_penalty_weight=0.0):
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

        W_q = fp4_quantize_ste(W_eff, bs)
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
        W_q = fp4_nearest(W_eff, bs)
        W_final = W_q / s_final.unsqueeze(0).clamp(min=1e-5)
        del W_eff, W_q

    return W_final.to(W.dtype)


def quantize_model_omniquant(model_name, output_dir, device_map="auto",
                             quick_test=False, omniquant_iters=200,
                             max_m1=None, m1_penalty_weight=0.1,
                             **_kwargs):
    """Quantize a model with the existing OmniQuant NVFP4 path."""
    tag = build_quant_tag("omniquant", omniquant_iters=omniquant_iters)
    print_quant_banner(
        "Stage 1: OmniQuant NVFP4 Quantization",
        model_name,
        extra_rows=[("Iterations", omniquant_iters)],
    )

    reused = maybe_reuse_quant(
        output_dir,
        tag,
        reuse_check=lambda meta: meta.get("omniquant_iters") == omniquant_iters,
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
            awq_s = awq_find_scale(W, act_mean)
            X = sample_col.get(name).to(W.device)
            layer_m1 = max_m1 if not ("lm_head" in name or "embed_out" in name) else None
            wq = omniquant_optimize_layer(
                W,
                X,
                n_iter=omniquant_iters,
                awq_scale_init=awq_s,
                max_m1=layer_m1,
                m1_penalty_weight=m1_penalty_weight,
            )
            del X, act_mean, awq_s
            flush_gpu_memory()
        elif act_col.has(name):
            act_mean = act_col.get_mean_abs(name).to(W.device)
            s = awq_find_scale(W, act_mean)
            wq = fp4_quantize_with_scale(W, s)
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
        extra={"omniquant_iters": omniquant_iters},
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
