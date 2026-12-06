"""Fused diagonal SCR axis, retaining original global-change update semantics."""
import inspect
import torch
import triton
import triton.language as tl
from spr_diagonal_swap_kernel import _value


@triton.jit
def _axis(idx_ptr, r_ptr, sg_ptr, hp_ptr, flat_ptr, num_ptr, den_ptr,
          active_ptr, out_num_ptr, out_den_ptr, changed_ptr,
          NF: tl.constexpr, POS: tl.constexpr, ACTIVE_STRIDE: tl.constexpr,
          MUL: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < NF
    pos = rows * 16 + POS
    old_idx = tl.load(idx_ptr + pos, mask=valid, other=0).to(tl.int32)
    old_r = tl.load(r_ptr + pos, mask=valid, other=0.)
    sign = tl.load(sg_ptr + pos, mask=valid, other=1.)
    h = tl.load(hp_ptr + pos, mask=valid, other=1.)
    w = tl.load(flat_ptr + pos, mask=valid, other=0.)
    num = tl.load(num_ptr + rows, mask=valid, other=0.)
    den = tl.load(den_ptr + rows, mask=valid, other=1.)
    active = tl.load(active_ptr + rows * ACTIVE_STRIDE, mask=valid, other=0).to(tl.int1)
    hw = h * w
    num_rest = num - hw * old_r
    den_rest = den - h * (old_r * old_r)
    best_idx = old_idx
    best_ratio = tl.div_rn(num * num, tl.maximum(den, 1.e-30))
    for candidate_index in tl.static_range(3 if MUL else 5):
        if MUL:
            code = 3 + 2 * candidate_index
        else:
            code = candidate_index if candidate_index < 3 else 2 * candidate_index - 2
        new_r = sign * _value(code) * (1. / 6.)
        new_num = num_rest + hw * new_r
        new_den = tl.maximum(den_rest + h * (new_r * new_r), 1.e-30)
        new_ratio = tl.div_rn(new_num * new_num, new_den)
        improve = active & (new_ratio > best_ratio)
        best_idx = tl.where(improve, code, best_idx)
        best_ratio = tl.where(improve, new_ratio, best_ratio)
    final_r = sign * _value(best_idx) * (1. / 6.)
    final_num = num_rest + hw * final_r
    final_den = den_rest + h * (final_r * final_r)
    tl.store(idx_ptr + pos, best_idx, mask=valid)
    tl.store(r_ptr + pos, final_r, mask=valid)
    tl.store(out_num_ptr + rows, final_num, mask=valid)
    tl.store(out_den_ptr + rows, final_den, mask=valid)
    changed = tl.sum(((best_idx != old_idx) & valid).to(tl.int32), 0)
    tl.atomic_add(changed_ptr, changed)


@triton.jit
def _commit(num_ptr, den_ptr, out_num_ptr, out_den_ptr, changed_ptr, pass_changed_ptr,
            NF: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < NF
    changes = tl.load(changed_ptr)
    if changes == 0:
        tl.store(out_num_ptr + rows, tl.load(num_ptr + rows, mask=valid, other=0.), mask=valid)
        tl.store(out_den_ptr + rows, tl.load(den_ptr + rows, mask=valid, other=0.), mask=valid)
    if tl.program_id(0) == 0:
        tl.atomic_add(pass_changed_ptr, changes)


def async_axis(idx, r, sg, hp, flat_orig, num_blk, den_blk, active_mask, position, mul,
               changes, pass_changes):
    output_num = torch.empty_like(num_blk)
    output_den = torch.empty_like(den_blk)
    changes.zero_()
    grid = (triton.cdiv(idx.shape[0], 256),)
    _axis[grid](idx, r, sg, hp, flat_orig, num_blk, den_blk, active_mask,
        output_num, output_den, changes, NF=idx.shape[0], POS=position,
        ACTIVE_STRIDE=active_mask.stride(0), MUL=mul, BLOCK=256,
        num_warps=4, enable_fp_fusion=False)
    _commit[grid](num_blk, den_blk, output_num, output_den, changes, pass_changes,
                  NF=idx.shape[0], BLOCK=256, num_warps=4)
    return output_num, output_den


def refine_axis(idx, r, sg, hp, flat_orig, num_blk, den_blk, active_mask, code_indices, position):
    assert idx.is_cuda and idx.shape[1] == 16
    assert len(code_indices) in (3, 5)
    output_num = torch.empty_like(num_blk)
    output_den = torch.empty_like(den_blk)
    changes = torch.zeros((), dtype=torch.int32, device=idx.device)
    _axis[(triton.cdiv(idx.shape[0], 256),)](idx, r, sg, hp, flat_orig, num_blk, den_blk,
        active_mask, output_num, output_den, changes, NF=idx.shape[0], POS=position,
        ACTIVE_STRIDE=active_mask.stride(0), MUL=len(code_indices) == 3, BLOCK=256,
        num_warps=4, enable_fp_fusion=False)
    count = int(changes.item())
    # Original diagonal implementation recomputes num/den for ALL rows only
    # when ANY row changes. Do not replace this with per-row update masks.
    if count == 0:
        return idx, r, num_blk, den_blk, 0
    return idx, r, output_num, output_den, count


def install(pruner):
    source = inspect.getsource(pruner.enforce_quarter_structured)
    marker = '                nonlocal idx, r, num_blk, den_blk, Hr_ref\n'
    assert source.count(marker) == 1
    insertion = (marker + '                if not use_full_h_refine and idx.is_cuda and bs == 16:\n'
                 '                    idx, r, num_blk, den_blk, _axis_changes = _opt_scr_axis(idx, r, sg, hp, flat_orig, num_blk, den_blk, active_mask, code_indices, j)\n'
                 '                    return _axis_changes\n')
    source = source.replace(marker, insertion)
    namespace = dict(pruner.__dict__)
    namespace['_opt_scr_axis'] = refine_axis
    exec(compile(source, '<isolated_spr_scr_axis_candidate>', 'exec'), namespace)
    pruner.enforce_quarter_structured = namespace['enforce_quarter_structured']
