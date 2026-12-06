"""Isolated fused HOSS candidate. Exact-scale gate required before enabling."""
import torch
import triton
import triton.language as tl
from spr_diagonal_swap_kernel import _value, _torch_row_sum


@triton.jit
def _nearest(x, SHIFT: tl.constexpr):
    index = (x > .25).to(tl.int32) + (x > .75).to(tl.int32)
    if SHIFT:
        index += (x > 1.5).to(tl.int32) + (x > 3.).to(tl.int32)
        index = tl.where(index < 3, index, tl.where(index == 3, 4, 6))
    else:
        index += (x > 1.25).to(tl.int32) + (x > 1.75).to(tl.int32)
        index += (x > 2.5).to(tl.int32) + (x > 3.5).to(tl.int32) + (x > 5.).to(tl.int32)
    return index


@triton.jit
def _hoss(flat_ptr, hp_ptr, absmax_ptr, multipliers_ptr, output_ptr,
          NF: tl.constexpr, NM: tl.constexpr, ROWS: tl.constexpr, PSRO: tl.constexpr,
          debug_ptr=None, DEBUG: tl.constexpr=False,
          ambiguous_ptr=None, CHECK_TIES: tl.constexpr=False,
          QUARTER: tl.constexpr=4, KEEP: tl.constexpr=1):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lanes = tl.arange(0, 16)
    offsets = rows[:, None] * 16 + lanes[None, :]
    flat = tl.load(flat_ptr + offsets, mask=rows[:, None] < NF, other=0.)
    hp = tl.load(hp_ptr + offsets, mask=rows[:, None] < NF, other=0.)
    absmax = tl.load(absmax_ptr + rows, mask=rows < NF, other=1.)
    best_scale = absmax
    best_score = tl.full((ROWS,), float('inf'), tl.float32)
    hw2 = _torch_row_sum(hp * (flat * flat))
    ambiguous = tl.full((ROWS,), False, tl.int1)
    for multiplier_index in range(NM):
        multiplier = tl.load(multipliers_ptr + multiplier_index)
        scale = absmax * multiplier
        clipped = tl.minimum(tl.maximum(flat, -scale[:, None]), scale[:, None])
        sign = tl.where(clipped < 0., -1., 1.)
        magnitude = tl.div_rn(tl.abs(clipped), tl.maximum(scale[:, None], 1.e-12)) * 6.
        index = _nearest(magnitude, False)
        shift_index = _nearest(magnitude, True)
        mul = (index == 3) | (index == 5) | (index == 7)
        difference = (_value(index) - _value(shift_index)) * scale[:, None] * (1. / 6.)
        cost = (difference * difference) * hp
        cost = tl.where(mul, cost, float('inf'))
        # Unique finite costs have an unambiguous rank. Equal finite costs
        # choose a provisional lower lane here; install() repairs those rows
        # using the ORIGINAL CUDA sort, whose ordering is not stable.
        rank = tl.full((ROWS, 16), 0, tl.int32)
        count = tl.full((ROWS, 16), 0, tl.int32)
        for other_lane in tl.static_range(QUARTER):
            other_index = lanes // QUARTER * QUARTER + other_lane
            other_index = tl.broadcast_to(other_index[None, :], cost.shape)
            other_cost = tl.gather(cost, other_index, 1)
            other_mul = tl.gather(mul.to(tl.int32), other_index, 1)
            if CHECK_TIES:
                tied = mul & (other_mul > 0) & (other_index != lanes[None, :]) & (other_cost == cost)
                ambiguous |= tl.sum(tied.to(tl.int32), 1) > 0
            rank += ((other_cost < cost) | ((other_cost == cost) & (other_index < lanes[None, :]))).to(tl.int32)
            count += other_mul
        demote = mul & (rank < count - KEEP)
        index = tl.where(demote, shift_index, index)
        ratio = sign * _value(index) * (1. / 6.)
        if PSRO:
            num = _torch_row_sum((hp * flat) * ratio)
            den = _torch_row_sum(hp * (ratio * ratio))
            projection = tl.div_rn(num * num, tl.maximum(den, 1.e-30))
            score = hw2 - projection
        else:
            residual = flat - ratio * scale[:, None]
            score = _torch_row_sum((residual * residual) * hp)
        improve = score < best_score
        if DEBUG:
            tl.store(debug_ptr + (multiplier_index * NF + rows) * 17, score, mask=rows < NF)
            tl.store(debug_ptr + (multiplier_index * NF + rows[:, None]) * 17 + lanes[None, :] + 1,
                     index.to(tl.float32), mask=rows[:, None] < NF)
        best_scale = tl.where(improve, scale, best_scale)
        best_score = tl.where(improve, score, best_score)
    tl.store(output_ptr + rows, best_scale, mask=rows < NF)
    if CHECK_TIES:
        tl.store(ambiguous_ptr + rows, ambiguous, mask=rows < NF)


def fused_hoss(flat, hp, absmax, multipliers, psro_aware, *, return_ambiguous=False, quarter=4, keep=1):
    assert flat.shape[1] == 16
    assert quarter in (2,4,8,16) and keep == 1
    multipliers_tensor = torch.tensor(multipliers, dtype=torch.float32, device=flat.device)
    output = torch.empty_like(absmax)
    ambiguous = torch.empty(flat.shape[0], device=flat.device, dtype=torch.bool) if return_ambiguous else None
    _hoss[(triton.cdiv(flat.shape[0], 32),)](flat.contiguous(), hp.contiguous(), absmax.contiguous(),
        multipliers_tensor, output, NF=flat.shape[0], NM=len(multipliers), ROWS=32,
        PSRO=psro_aware, ambiguous_ptr=ambiguous, CHECK_TIES=return_ambiguous, QUARTER=quarter, KEEP=keep,
        num_warps=4, enable_fp_fusion=False)
    return (output, ambiguous) if return_ambiguous else output


def install(pruner):
    original = pruner._structure_aware_hoss_scales

    def hoss(flat, hp, absmax, fa, fm, fc, mf, quarter, max_per_quarter,
             multipliers=(.45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, 1.), psro_aware=False):
        if flat.is_cuda and flat.shape[1] == 16 and quarter in (2,4,8,16) and max_per_quarter == 1:
            extra = {} if quarter == 4 else dict(quarter=quarter,keep=max_per_quarter)
            result, ambiguous = fused_hoss(flat, hp, absmax, multipliers, psro_aware, return_ambiguous=True,**extra)
            # Torch's four-value CUDA sort is unstable on equal finite costs.
            # Preserve its actual demotion semantics on those rows instead of
            # imposing an invented lower-lane tie-break in the fused path.
            rows = ambiguous.nonzero(as_tuple=True)[0]
            if rows.numel():
                result[rows] = original(flat[rows], hp[rows], absmax[rows], fa, fm, fc, mf,
                    quarter, max_per_quarter, multipliers=multipliers, psro_aware=psro_aware)
            return result
        return original(flat, hp, absmax, fa, fm, fc, mf, quarter, max_per_quarter,
                        multipliers=multipliers, psro_aware=psro_aware)

    pruner._structure_aware_hoss_scales = hoss
