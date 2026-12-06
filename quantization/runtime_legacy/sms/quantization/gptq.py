"""Layerwise GPTQ NVFP4 backend."""

import math
import time

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ..utils import (
    BLOCK_SIZE,
    find_transformer_blocks,
    flush_gpu_memory,
    fp4_nearest,
    get_linear_names,
    get_model_input_device,
    gm,
)
from .common import (
    build_quant_meta,
    build_quant_tag,
    collect_final_stats,
    collect_quant_calibration,
    finish_quantization,
    load_model_for_quant,
    maybe_reuse_quant,
    print_quant_banner,
)


class _StopForward(Exception):
    """Internal control-flow exception used to capture block inputs."""


def _tree_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_tree_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [_tree_to_cpu(v) for v in value]
    if isinstance(value, dict):
        return {k: _tree_to_cpu(v) for k, v in value.items()}
    return value


def _tree_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_tree_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_tree_to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _tree_to_device(v, device) for k, v in value.items()}
    return value


def _resolve_block_container(model):
    """Return the actual transformer block container and its prefix path."""
    for attr_path in ("model.layers", "transformer.h", "model.decoder.layers", "transformer.layers"):
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj, attr_path
    raise RuntimeError("Cannot find transformer blocks")


def _module_device(module):
    for param in module.parameters():
        if param.device.type != "meta":
            return param.device
    for buf in module.buffers():
        if buf.device.type != "meta":
            return buf.device
    return torch.device("cpu")


def _calibration_windows(model, tok, quick_test=False, seqlen=2048):
    from ..utils import load_calib_and_eval_texts

    ctx, _ = load_calib_and_eval_texts(quick_test)
    nsamples = 8 if quick_test else 32
    n_texts = 200 if quick_test else 500
    max_length = max(nsamples * seqlen, seqlen)

    encoded = tok(
        "\n\n".join(ctx[:n_texts]),
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = encoded.input_ids
    n_windows = min(nsamples, input_ids.shape[1] // seqlen)
    if n_windows == 0:
        raise RuntimeError("Calibration corpus is too short to build GPTQ windows.")

    dev = get_model_input_device(model)
    windows = [input_ids[:, i * seqlen:(i + 1) * seqlen].to(dev) for i in range(n_windows)]
    return windows


def _capture_first_block_inputs(model, windows):
    """Capture the exact inputs passed into the first transformer block."""
    blocks, _ = _resolve_block_container(model)
    first_block = blocks[0]
    samples = []

    class Catcher(nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, *args, **kwargs):
            samples.append((_tree_to_cpu(args), _tree_to_cpu(kwargs)))
            raise _StopForward

    use_cache = getattr(model.config, "use_cache", None)
    if use_cache is not None:
        model.config.use_cache = False

    blocks[0] = Catcher(first_block)
    try:
        for window in windows:
            try:
                with torch.no_grad():
                    model(window)
            except _StopForward:
                pass
            if len(samples) >= len(windows):
                break
    finally:
        blocks[0] = first_block
        if use_cache is not None:
            model.config.use_cache = use_cache

    if len(samples) != len(windows):
        raise RuntimeError(f"Expected {len(windows)} GPTQ samples, captured {len(samples)}.")
    return samples


class _HessianAccumulator:
    """Accumulate the layer input Hessian exactly like the GPTQ reference."""

    def __init__(self, module):
        self.columns = module.weight.shape[1]
        self.dev = _module_device(module)
        self.H = torch.zeros((self.columns, self.columns), device=self.dev, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t().float()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp
        self.H += inp.matmul(inp.t())

    def close(self):
        H = self.H
        self.H = None
        return H


def _fp4_quantize_column_from_context(W_ctx, col_idx, block_size=BLOCK_SIZE):
    """Quantize one column using the current NVFP4 block context."""
    n_cols = W_ctx.shape[1]
    block_start = (col_idx // block_size) * block_size
    block_end = min(block_start + block_size, n_cols)
    block = W_ctx[:, block_start:block_end]
    if block.shape[1] < block_size:
        pad = torch.zeros(
            block.shape[0],
            block_size - block.shape[1],
            device=block.device,
            dtype=block.dtype,
        )
        block = torch.cat([block, pad], dim=1)
    q_block = fp4_nearest(block, bs=block_size)
    return q_block[:, col_idx - block_start]


def gptq_quantize_weight(W, H, outer_block_size=128, damp_percent=0.01, act_order=True):
    """GPTQ sequential weight quantization adapted to the repo's NVFP4 format."""
    dev = W.device
    W_work = W.detach().float().clone()
    H_work = H.detach().float().to(dev)
    orig_dtype = W.dtype
    n_cols = W_work.shape[1]

    dead = torch.diag(H_work) == 0
    H_work[dead, dead] = 1
    W_work[:, dead] = 0

    if act_order:
        perm = torch.argsort(torch.diag(H_work), descending=True)
        inv_perm = torch.argsort(perm)
        W_work = W_work[:, perm]
        H_work = H_work[perm][:, perm]
    else:
        inv_perm = None

    damp = damp_percent * torch.mean(torch.diag(H_work)).clamp(min=1e-8)
    diag = torch.arange(n_cols, device=dev)
    H_work[diag, diag] += damp
    H_work = torch.linalg.cholesky(H_work)
    H_work = torch.cholesky_inverse(H_work)
    H_work = torch.linalg.cholesky(H_work, upper=True)
    Hinv = H_work

    Q = torch.zeros_like(W_work)

    for i1 in range(0, n_cols, outer_block_size):
        i2 = min(i1 + outer_block_size, n_cols)
        count = i2 - i1

        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = _fp4_quantize_column_from_context(W1, i)
            Q1[:, i] = q

            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        if i2 < n_cols:
            W_work[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    if act_order:
        Q = Q[:, inv_perm]

    return Q.to(orig_dtype)


def gptq_quantize_layer(W, X_samples, group_size=128, damp_percent=0.01, act_order=True):
    """Fallback GPTQ path from explicit per-layer input samples."""
    X = X_samples.detach().float()
    if X.dim() > 2:
        X = X.reshape(-1, X.shape[-1])
    H = X.t().matmul(X) / max(X.shape[0], 1)
    return gptq_quantize_weight(
        W,
        H,
        outer_block_size=max(BLOCK_SIZE, min(group_size, W.shape[1])),
        damp_percent=damp_percent,
        act_order=act_order,
    )


def _preferred_groups(block):
    """GPTQ reference-style grouping for common decoder blocks."""
    full = dict(block.named_modules())
    groups = []
    preferred = (
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("self_attn.o_proj",),
        ("mlp.up_proj", "mlp.gate_proj"),
        ("mlp.down_proj",),
    )
    used = set()

    for group in preferred:
        names = [name for name in group if name in full and isinstance(full[name], nn.Linear)]
        if names:
            groups.append(names)
            used.update(names)

    leftovers = [
        name for name, module in full.items()
        if isinstance(module, nn.Linear) and name not in used
    ]
    groups.extend([[name] for name in leftovers])
    return groups


def _run_block(block, sample_args, sample_kwargs):
    out = block(*sample_args, **sample_kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


def _quantize_transformer_blocks(model, sample_pairs, damp_percent=0.01, outer_block_size=128):
    """Quantize transformer blocks sequentially, updating block inputs after each block."""
    blocks, block_prefix = _resolve_block_container(model)

    for idx, block in enumerate(tqdm(blocks, desc="  GPTQ Blocks")):
        full = dict(block.named_modules())
        groups = _preferred_groups(block)
        block_device = _module_device(block)

        for names in groups:
            accumulators = {}
            handles = []

            for name in names:
                module = full[name]
                accumulators[name] = _HessianAccumulator(module)

                def _make_hook(module_name):
                    def _hook(_mod, inp, _out):
                        accumulators[module_name].add_batch(inp[0].data)
                    return _hook

                handles.append(module.register_forward_hook(_make_hook(name)))

            try:
                for args_cpu, kwargs_cpu in sample_pairs:
                    args_dev = _tree_to_device(args_cpu, block_device)
                    kwargs_dev = _tree_to_device(kwargs_cpu, block_device)
                    with torch.no_grad():
                        _run_block(block, args_dev, kwargs_dev)
            finally:
                for handle in handles:
                    handle.remove()

            for name in names:
                module = full[name]
                H = accumulators[name].close()
                W_q = gptq_quantize_weight(
                    module.weight.data,
                    H,
                    outer_block_size=outer_block_size,
                    damp_percent=damp_percent,
                    act_order=True,
                )
                module.weight.data.copy_(W_q)
                del H, W_q
                flush_gpu_memory()

        next_pairs = []
        for args_cpu, kwargs_cpu in sample_pairs:
            args_dev = _tree_to_device(args_cpu, block_device)
            kwargs_dev = _tree_to_device(kwargs_cpu, block_device)
            with torch.no_grad():
                hidden = _run_block(block, args_dev, kwargs_dev)

            new_args = (hidden.detach().cpu(),) + tuple(args_cpu[1:])
            next_pairs.append((new_args, kwargs_cpu))

        sample_pairs = next_pairs
        flush_gpu_memory()

    block_linear_names = set()
    for idx, block in enumerate(find_transformer_blocks(model)):
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                block_linear_names.add(f"{block_prefix}.{idx}.{name}")

    return sample_pairs, block_linear_names


def _quantize_remaining_linears(model, tok, remaining_names, quick_test=False,
                                group_size=128, damp_percent=0.01):
    if not remaining_names:
        return

    print(f"  Collecting GPTQ samples for {len(remaining_names)} non-block linear layer(s)...")
    _, sample_col = collect_quant_calibration(
        model,
        tok,
        remaining_names,
        quick_test=quick_test,
        collect_samples=True,
    )

    for name in tqdm(remaining_names, desc="  GPTQ Extra"):
        if not sample_col.has(name):
            continue
        module = gm(model, name)
        X = sample_col.get(name).to(module.weight.device)
        W_q = gptq_quantize_layer(
            module.weight.data,
            X,
            group_size=group_size,
            damp_percent=damp_percent,
            act_order=True,
        )
        module.weight.data.copy_(W_q)
        del X, W_q
        flush_gpu_memory()


def quantize_model_gptq(model_name, output_dir, device_map="auto",
                        quick_test=False, gptq_group_size=128,
                        gptq_damp_percent=0.01, **_kwargs):
    """Quantize a model with a GPTQ-style sequential NVFP4 backend."""
    tag = build_quant_tag("gptq", gptq_group_size=gptq_group_size)
    print_quant_banner(
        "Stage 1: GPTQ NVFP4 Quantization",
        model_name,
        extra_rows=[("Group size", gptq_group_size), ("Damp", gptq_damp_percent)],
    )

    reused = maybe_reuse_quant(
        output_dir,
        tag,
        reuse_check=lambda meta: meta.get("gptq_group_size") == gptq_group_size
        and abs(meta.get("gptq_damp_percent", gptq_damp_percent) - gptq_damp_percent) < 1e-12,
    )
    if reused is not None:
        return reused

    t0 = time.time()
    model, tok, layer_names = load_model_for_quant(model_name, device_map)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  {nparams/1e9:.1f}B params, {len(layer_names)} linear layers")

    windows = _calibration_windows(model, tok, quick_test=quick_test)
    print(f"  Capturing first-block inputs from {len(windows)} calibration window(s)...")
    sample_pairs = _capture_first_block_inputs(model, windows)

    sample_pairs, block_linear_names = _quantize_transformer_blocks(
        model,
        sample_pairs,
        damp_percent=gptq_damp_percent,
        outer_block_size=max(BLOCK_SIZE, gptq_group_size),
    )

    remaining_names = [name for name in get_linear_names(model) if name not in block_linear_names]
    _quantize_remaining_linears(
        model,
        tok,
        remaining_names,
        quick_test=quick_test,
        group_size=gptq_group_size,
        damp_percent=gptq_damp_percent,
    )

    duration = time.time() - t0
    totals = collect_final_stats(model, layer_names)
    meta = build_quant_meta(
        model_name,
        "gptq",
        totals,
        duration,
        extra={
            "gptq_group_size": gptq_group_size,
            "gptq_damp_percent": gptq_damp_percent,
            "act_order": True,
            "gptq_algorithm": "layerwise_sequential_nvfp4",
        },
    )
    print(f"\n  SHIFT={meta['shift_pct']:.1f}% Energy={meta['energy_pct']:.1f}% ({duration:.0f}s)")

    finish_quantization(model, output_dir, tag, meta, layer_names=layer_names)
    return meta, totals
