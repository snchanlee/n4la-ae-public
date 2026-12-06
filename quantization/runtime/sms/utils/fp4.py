"""FP4 constants, quantization primitives, and category counting."""

import math
import os
import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:  # pragma: no cover - optional runtime accelerator
    triton = None
    tl = None
    _TRITON_OK = False


# ── FP4 E2M1 constants ──

FP4V = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])       # all 8 magnitudes
# Hardware-cost categories:
#   0                 -> SKIP
#   0.5, 1, 2, 4      -> SHIFT
#   1.5, 3, 6         -> SHIFT+ADD
# 0.5 is deliberately treated as SHIFT for all pruning/audit constraints.
FP4M = torch.tensor([0., 0.5, 1., 2., 4.])                     # shift-compatible subset
FP4C = torch.tensor([0, 1, 1, 2, 1, 2, 1, 2], dtype=torch.int8) # SKIP=0, SHIFT=1, SHIFT+ADD=2
M0F  = torch.tensor([0, 1, 2, 4, 6], dtype=torch.long)          # shift local→full idx
FP4V_THRESH = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00])
FP4M_THRESH = torch.tensor([0.25, 0.75, 1.50, 3.00])
BLOCK_SIZE = 16


if _TRITON_OK:
    @triton.jit
    def _nearest_fixed_fp4_kernel(x_ptr, idx_ptr, val_ptr, n,
                                  KIND: tl.constexpr,
                                  WRITE_IDX: tl.constexpr,
                                  WRITE_VALS: tl.constexpr,
                                  BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        finite = (x == x) & (x < float("inf")) & (x > -float("inf"))

        # Match torch.argmin tie-breaking: exact midpoints choose the lower
        # code, so thresholds use strict greater-than.
        idx = tl.zeros((BLOCK,), dtype=tl.int32)
        idx += tl.where(x > 0.25, 1, 0)
        idx += tl.where(x > 0.75, 1, 0)
        if KIND == 8:
            idx += tl.where(x > 1.25, 1, 0)
            idx += tl.where(x > 1.75, 1, 0)
            idx += tl.where(x > 2.50, 1, 0)
            idx += tl.where(x > 3.50, 1, 0)
            idx += tl.where(x > 5.00, 1, 0)
            val = tl.where(idx == 0, 0.0,
                  tl.where(idx == 1, 0.5,
                  tl.where(idx == 2, 1.0,
                  tl.where(idx == 3, 1.5,
                  tl.where(idx == 4, 2.0,
                  tl.where(idx == 5, 3.0,
                  tl.where(idx == 6, 4.0, 6.0)))))))
        else:
            # FP4M = [0, 0.5, 1, 2, 4]
            idx += tl.where(x > 1.50, 1, 0)
            idx += tl.where(x > 3.00, 1, 0)
            val = tl.where(idx == 0, 0.0,
                  tl.where(idx == 1, 0.5,
                  tl.where(idx == 2, 1.0,
                  tl.where(idx == 3, 2.0, 4.0))))

        idx = tl.where(finite, idx, 0)
        val = tl.where(finite, val, 0.0)
        if WRITE_IDX:
            tl.store(idx_ptr + offs, idx, mask=mask)
        if WRITE_VALS:
            tl.store(val_ptr + offs, val, mask=mask)


def _fixed_fp4_nearest(mag, vals, *, indices=True, values=True, chunk=8_000_000):
    """Fast CUDA path for the two fixed SMS codebooks.

    The pruner calls nearest-code quantization thousands of times on very large
    tensors. For FP4V/FP4M the nearest bins are fixed thresholds, so a single
    Triton pass avoids the generic broadcast-subtract/abs/argmin/gather chain.
    """
    if (os.environ.get("SMS_FP4_BUCKETIZE", "1") == "1"
            and mag.is_cuda and vals.numel() in (5, 8)
            and mag.dtype in (torch.float16, torch.bfloat16, torch.float32)):
        shape = mag.shape
        f = mag.reshape(-1)
        x = f if f.dtype == torch.float32 else f.float()
        thresh = (FP4V_THRESH if vals.numel() == 8 else FP4M_THRESH).to(
            device=f.device, dtype=torch.float32)
        idx = torch.bucketize(x, thresh, right=False)
        idx = torch.where(torch.isfinite(x), idx, torch.zeros_like(idx))
        vals_dev = vals.to(f.device)
        if indices and values:
            return idx.reshape(shape), vals_dev[idx].reshape(shape)
        if indices:
            return idx.reshape(shape), None
        if values:
            return None, vals_dev[idx].reshape(shape)
        return None, None

    if (os.environ.get("SMS_FP4_TRITON", "0") != "1"
            or not _TRITON_OK or not mag.is_cuda or vals.numel() not in (5, 8)
            or mag.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None
    shape = mag.shape
    f = mag.reshape(-1)
    n = f.numel()
    idx = torch.empty(n, dtype=torch.int32, device=f.device) if indices else f
    out_vals = torch.empty(n, dtype=vals.dtype, device=f.device) if values else f
    block = 256
    grid = (triton.cdiv(n, block),)
    _nearest_fixed_fp4_kernel[grid](
        f, idx, out_vals, n,
        KIND=vals.numel(),
        WRITE_IDX=indices,
        WRITE_VALS=values,
        BLOCK=block,
        num_warps=4,
    )
    idx_out = idx.to(torch.long) if indices else idx
    if indices and values:
        return idx_out.reshape(shape), out_vals.reshape(shape)
    if indices:
        return idx_out.reshape(shape), None
    if values:
        return None, out_vals.reshape(shape)
    return None, None

# ── Hadamard ──

def _build_hadamard(n):
    if n == 1:
        return torch.tensor([[1.0]])
    h = _build_hadamard(n // 2)
    top = torch.cat([h, h], dim=1)
    bot = torch.cat([h, -h], dim=1)
    return torch.cat([top, bot], dim=0) / math.sqrt(2)

HAD16 = _build_hadamard(16)


def hadamard_matrix(n):
    """Normalized Hadamard matrix of size n (power of 2). H @ H^T = I."""
    if n == 16:
        return HAD16.clone()
    return _build_hadamard(n)


def hadamard_condition_hessian(H_blocks):
    """Apply Hadamard transform to block Hessians for better conditioning."""
    Had = HAD16.to(H_blocks.device)
    return Had @ H_blocks @ Had.T


# ── Quantization helpers ──

def gm(m, nm):
    """Get submodule by dot-separated name."""
    for p in nm.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


def get_linear_names(model):
    """Names of all 2D+ Linear layers eligible for NVFP4 quant/prune.

    Includes both plain `nn.Linear` and `NVFP4PackedLinear` (so the
    native-pruner path with packed-throughout still sees its layers — the
    packed wrapper is `nn.Module`, not `nn.Linear`).
    Excludes `lm_head` / `embed_out`.
    """
    try:
        from .nvfp4_trainable import NVFP4PackedLinear
        _packed_cls = NVFP4PackedLinear
    except Exception:
        _packed_cls = None

    def _is_eligible(m):
        if isinstance(m, nn.Linear):
            return m.weight.dim() >= 2
        if _packed_cls is not None and isinstance(m, _packed_cls):
            return getattr(m, "in_f", 0) > 0 and getattr(m, "out_f", 0) > 0
        return False

    return [n for n, m in model.named_modules()
            if _is_eligible(m)
            and "lm_head" not in n and "embed_out" not in n]


def qn_chunked(mag, vals, chunk=8_000_000):
    """Nearest-value quantization. Fast path for small tensors, chunked for large."""
    fast = _fixed_fp4_nearest(mag, vals, indices=True, values=True, chunk=chunk)
    if fast is not None:
        return fast
    shape = mag.shape
    f = mag.reshape(-1)
    dev = f.device
    vals = vals.to(dev)
    n = f.numel()
    if n <= chunk:
        idx = (f.unsqueeze(-1) - vals).abs().argmin(-1)
        return idx.reshape(shape), vals[idx.reshape(shape)]
    idx = torch.empty(n, dtype=torch.long, device=dev)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx[s:e] = (f[s:e].unsqueeze(-1) - vals).abs().argmin(-1)
    return idx.reshape(shape), vals[idx.reshape(shape)]


def qn_nearest_vals(mag, vals, chunk=8_000_000):
    """Nearest-value quantization — returns only values, no idx allocation."""
    fast = _fixed_fp4_nearest(mag, vals, indices=False, values=True, chunk=chunk)
    if fast is not None:
        return fast[1]
    shape = mag.shape
    f = mag.reshape(-1)
    dev = f.device
    vals = vals.to(dev)
    n = f.numel()
    out = torch.empty(n, dtype=f.dtype, device=dev)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ci = (f[s:e].unsqueeze(-1) - vals).abs().argmin(-1)
        out[s:e] = vals[ci]
        del ci
    return out.reshape(shape)


# ── Category counting ──

def count_categories(idx_final, n=None):
    idx = idx_final.cpu() if idx_final.numel() > 10_000_000 else idx_final
    fc = FP4C.to(idx.device)
    ct = fc[(idx.long() & 0x7)].reshape(-1)
    if n is not None:
        ct = ct[:n]
    total = ct.numel()
    shift_add = int((ct == 2).sum())
    return {
        "skip": int((ct == 0).sum()),
        "shift": int((ct == 1).sum()),
        "shift_add": shift_add,
        # Backward-compatible key; semantically this now means shift+add.
        "mul": shift_add,
        "total": total,
    }


def compute_shift_pct(cats):
    t = cats["total"]
    return (cats["skip"] + cats["shift"]) / t * 100 if t > 0 else 0.0


def compute_energy_pct(cats):
    t = cats["total"]
    shift_add = cats.get("shift_add", cats.get("mul", 0))
    return (cats["skip"] * 0 + cats["shift"] * 10 + shift_add * 100) / t if t > 0 else 0.0


# ── FP4 quantize / dequantize ──

def fp4_nearest(w, bs=BLOCK_SIZE):
    """Standard NVFP4 round-to-nearest with absmax scaling."""
    if w.dim() == 2 and w.numel() > 50_000_000:
        chunk_rows = max(1, 50_000_000 // w.shape[1])
        out = torch.empty_like(w)
        for i in range(0, w.shape[0], chunk_rows):
            out[i:i+chunk_rows] = fp4_nearest(w[i:i+chunk_rows], bs)
        return out
    f = w.detach().float().reshape(-1)
    n = f.numel()
    p = (bs - n % bs) % bs
    if p:
        f = nn.functional.pad(f, (0, p))
    b = f.reshape(-1, bs)
    s = b.abs().amax(1, keepdim=True).clamp(min=1e-12)
    sg = (b / s * 6).sign()
    mg = (b / s * 6).abs()
    _, mq = qn_chunked(mg, FP4V.to(f.device))
    return (sg * mq / 6 * s).reshape(-1)[:n].reshape(w.shape).to(w.dtype)


def fp4_quantize_ste(W, bs=BLOCK_SIZE):
    """FP4 quantize with Straight-Through Estimator."""
    dq = fp4_nearest(W, bs)
    return W + (dq - W).detach()


def fp4_quantize_with_scale(W, s, bs=BLOCK_SIZE):
    """Apply channel scaling s, FP4 quantize, return in original scale."""
    W_scaled = W * s.unsqueeze(0)
    W_q = fp4_nearest(W_scaled, bs)
    return W_q / s.unsqueeze(0).clamp(min=1e-12)


def count_fp4_categories(W, bs=BLOCK_SIZE):
    """Count SKIP/SHIFT/SHIFT+ADD categories for a weight tensor."""
    if W.dim() == 2 and W.numel() > 50_000_000:
        tc = {"skip": 0, "shift": 0, "shift_add": 0, "mul": 0, "total": 0}
        chunk_rows = max(1, 50_000_000 // W.shape[1])
        for i in range(0, W.shape[0], chunk_rows):
            ct = count_fp4_categories(W[i:i+chunk_rows], bs)
            for k in tc: tc[k] += ct[k]
        return tc
    f = W.detach().float().reshape(-1)
    n = f.numel()
    p = (bs - n % bs) % bs
    if p:
        f = nn.functional.pad(f, (0, p))
    b = f.reshape(-1, bs)
    s = b.abs().amax(1, keepdim=True).clamp(min=1e-12)
    mg = (b / s * 6).abs()
    fa = FP4V.to(W.device)
    fc = FP4C.to(W.device)
    idx, _ = qn_chunked(mg, fa)
    ct = fc[idx.long()].reshape(-1)[:n]
    return {
        "skip": int((ct == 0).sum()),
        "shift": int((ct == 1).sum()),
        "shift_add": int((ct == 2).sum()),
        "mul": int((ct == 2).sum()),
        "total": n,
    }


# ── Block Hessian helpers ──

def block_hmul(H, x):
    """H @ x per block. H:[G,16,16], x:[out,G,16] -> [out,G,16]"""
    return torch.einsum('gij,ogj->ogi', H, x)


def block_hmse(H, err):
    """err^T H err per block. H:[G,16,16], err:[out,G,16] -> [out,G]"""
    return (err * block_hmul(H, err)).sum(-1)
