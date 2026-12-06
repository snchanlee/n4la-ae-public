"""Experimental Hessian-free swap fusion; acceptance requires tensor equality."""
import inspect
import torch
import triton
import triton.language as tl


@triton.jit
def _value(index):
    return tl.where(index == 0, 0., tl.where(index == 1, .5,
        tl.where(index == 2, 1., tl.where(index == 3, 1.5,
        tl.where(index == 4, 2., tl.where(index == 5, 3., tl.where(index == 6, 4., 6.)))))))


@triton.jit
def _torch_row_sum(values):
    lanes = tl.arange(0, 16)
    for offset in tl.static_range(4):
        distance = 8 >> offset
        indices = tl.minimum(lanes + distance, 15)
        indices = tl.broadcast_to(indices[None, :], values.shape)
        values = values + tl.gather(values, indices, 1)
    return tl.sum(tl.where(lanes[None, :] == 0, values, 0.), 1)


@triton.jit
def _swap(idx_ptr, m0_ptr, orig_ptr, sg_ptr, flat_ptr, hp_ptr, sc_ptr,
          collapse_ptr, error_ptr, he_ptr, hdiag_ptr, NF: tl.constexpr, QUARTER: tl.constexpr,
          KEEP: tl.constexpr, PASSES: tl.constexpr, ROWS: tl.constexpr,
          FULLH_DIAGONAL: tl.constexpr, NG: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lanes = tl.arange(0, 16)
    offset = rows[:, None] * 16 + lanes[None, :]
    mask = rows[:, None] < NF
    idx = tl.load(idx_ptr + offset, mask=mask, other=0).to(tl.int32)
    m0 = tl.load(m0_ptr + offset, mask=mask, other=0).to(tl.int32)
    orig = tl.load(orig_ptr + offset, mask=mask, other=0).to(tl.int32)
    sign = tl.load(sg_ptr + offset, mask=mask, other=1.)
    flat = tl.load(flat_ptr + offset, mask=mask, other=0.)
    hp = tl.load(hp_ptr + offset, mask=mask, other=0.)
    scale = tl.load(sc_ptr + rows, mask=rows < NF, other=1.)
    collapse = tl.load(collapse_ptr + offset, mask=mask, other=0).to(tl.int1)
    was = ((orig == 3) | (orig == 5) | (orig == 7)) & collapse
    error = tl.load(error_ptr + rows, mask=rows < NF, other=0.)
    if FULLH_DIAGONAL:
        he = tl.load(he_ptr + offset, mask=mask, other=0.)
        hdiag = tl.load(hdiag_ptr + (rows[:, None] % NG) * 16 + lanes[None, :], mask=mask, other=0.)
    iteration = 0
    active = True
    while (iteration < PASSES) & active:
        improved = tl.full((ROWS,), False, tl.int1)
        for kp in range(16):
            for cp in range(16):
                if kp != cp:
                    is_m1 = (idx == 3) | (idx == 5) | (idx == 7)
                    kp_m1 = tl.sum(tl.where(lanes[None, :] == kp, is_m1.to(tl.int32), 0), 1) > 0
                    cp_was = tl.sum(tl.where(lanes[None, :] == cp, was.to(tl.int32), 0), 1) > 0
                    cp_count = tl.sum(tl.where(lanes[None, :] // QUARTER == cp // QUARTER,
                                             is_m1.to(tl.int32), 0), 1)
                    can = kp_m1 & cp_was & ((kp // QUARTER == cp // QUARTER) | (cp_count < KEEP))
                    candidate = tl.where(lanes[None, :] == kp, m0,
                                         tl.where(lanes[None, :] == cp, orig, idx))
                    if FULLH_DIAGONAL:
                        old_q = sign * _value(idx) * (1. / 6.) * scale[:, None]
                        new_q = sign * _value(candidate) * (1. / 6.) * scale[:, None]
                        difference = old_q - new_q
                        dk = tl.sum(tl.where(lanes[None, :] == kp, difference, 0.), 1)
                        dc = tl.sum(tl.where(lanes[None, :] == cp, difference, 0.), 1)
                        hek = tl.sum(tl.where(lanes[None, :] == kp, he, 0.), 1)
                        hec = tl.sum(tl.where(lanes[None, :] == cp, he, 0.), 1)
                        hkk = tl.sum(tl.where(lanes[None, :] == kp, hdiag, 0.), 1)
                        hcc = tl.sum(tl.where(lanes[None, :] == cp, hdiag, 0.), 1)
                        delta = (2. * (dk * hek + dc * hec) + (dk * dk) * hkk
                                 + (2. * dk) * dc * 0. + (dc * dc) * hcc)
                        ne = error + delta
                    else:
                        normalized = (sign * _value(candidate)) * (1. / 6.)
                        residual = flat - normalized * scale[:, None]
                        ne = _torch_row_sum((residual * residual) * hp)
                    better = can & (ne < error) & (rows < NF)
                    idx = tl.where(better[:, None], candidate, idx)
                    error = tl.where(better, ne, error)
                    next_mask = tl.where(lanes[None, :] == kp, True,
                                         tl.where(lanes[None, :] == cp, False, collapse))
                    collapse = tl.where(better[:, None], next_mask, collapse)
                    next_was = tl.where(lanes[None, :] == kp, True,
                                        tl.where(lanes[None, :] == cp, False, was))
                    was = tl.where(better[:, None], next_was, was)
                    if FULLH_DIAGONAL:
                        he_delta = tl.where(lanes[None, :] == kp, hdiag * dk[:, None],
                                            tl.where(lanes[None, :] == cp, hdiag * dc[:, None], 0.))
                        he = tl.where(better[:, None], he + he_delta, he)
                    improved |= better
        active = tl.sum(improved.to(tl.int32), 0) > 0
        iteration += 1
    tl.store(idx_ptr + offset, idx, mask=mask)
    tl.store(collapse_ptr + offset, collapse, mask=mask)


def diagonal_swap(idx, m0_idx, orig_idx, sg, flat, hp, sc, collapse_mask, cur_err,
                  quarter, keep, passes, H_dev=None, He=None):
    assert idx.shape[1] == 16 and idx.shape[0] <= 1_000_000
    # mf maps SHIFT-subset indexes to the full codebook; the caller uses this
    # mapping outside the kernel to avoid changing the original m0 tensor.
    mf = torch.tensor([0, 1, 2, 4, 6], device=idx.device)
    full_m0 = mf[m0_idx.long()].contiguous()
    contiguous = [t.contiguous() for t in (idx, orig_idx, sg, flat, hp, sc, collapse_mask, cur_err)]
    out, orig, signs, weights, hdiag, scales, collapsed, errors = contiguous
    full_diagonal = H_dev is not None
    he_input = He.contiguous() if full_diagonal else errors
    matrix_diagonal = H_dev.diagonal(dim1=-2, dim2=-1).contiguous() if full_diagonal else errors
    _swap[(triton.cdiv(idx.shape[0], 32),)](out, full_m0, orig, signs, weights, hdiag,
        scales, collapsed, errors, he_input, matrix_diagonal, NF=idx.shape[0], QUARTER=quarter, KEEP=keep,
        PASSES=passes, ROWS=32, FULLH_DIAGONAL=full_diagonal,
        NG=H_dev.shape[0] if full_diagonal else 1, num_warps=4, enable_fp_fusion=False)
    return out, collapsed


def is_diagonal(matrix):
    return torch.equal(matrix, torch.diag_embed(matrix.diagonal(dim1=-2, dim2=-1)))


def install(pruner):
    """Compile an isolated copy; preserve full-H branch and original module file."""
    source = (pruner._spr_candidate_source if hasattr(pruner, '_spr_candidate_source')
              else inspect.getsource(pruner.enforce_quarter_structured))
    start = source.index('        for si in range(n_swap):')
    end = source.index('        del cur_err, e_all, was_collapsed, was_m1', start)
    original_loop = source[start:end]
    replacement = (
        '        if H_dev is None and bs == 16 and nf <= 1_000_000:\n'
        '            idx, collapse_mask = _opt_diagonal_swap(idx, m0_idx, orig_idx, sg, flat, hp, sc, collapse_mask, cur_err, quarter, max_per_quarter, n_swap)\n'
        '        elif H_dev is not None and bs == 16 and nf <= 1_000_000 and _opt_is_diagonal(H_dev):\n'
        '            idx, collapse_mask = _opt_diagonal_swap(idx, m0_idx, orig_idx, sg, flat, hp, sc, collapse_mask, cur_err, quarter, max_per_quarter, n_swap, H_dev, He)\n'
        '        else:\n' + ''.join('    ' + line if line.strip() else line for line in original_loop.splitlines(keepends=True)))
    source = source[:start] + replacement + source[end:]
    namespace = {**getattr(pruner, '_spr_candidate_namespace', {}), **pruner.__dict__}
    namespace['_opt_diagonal_swap'] = diagonal_swap
    namespace['_opt_is_diagonal'] = is_diagonal
    exec(compile(source, '<isolated_spr_diagonal_swap_candidate>', 'exec'), namespace)
    pruner.enforce_quarter_structured = namespace['enforce_quarter_structured']
    pruner._spr_candidate_source = source
    pruner._spr_candidate_namespace = namespace
