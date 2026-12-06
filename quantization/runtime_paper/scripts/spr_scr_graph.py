"""One exact diagonal SCR pass in a reusable CUDA graph; one host sync/pass."""
import inspect
import torch
from spr_scr_axis_kernel import async_axis


class DiagonalSCRGraphs:
    def __init__(self):
        self.cache = {}
        self.calls = 0

    def refine(self, idx, r, sg, hp, flat, num, den, nonmul, mul, shift_refine, mul_refine):
        key = (tuple(idx.shape), idx.device.index, shift_refine, mul_refine)
        inputs = (idx, r, sg, hp, flat, num, den, nonmul, mul)
        if key not in self.cache:
            buffers = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in inputs]
            changes = torch.zeros((), dtype=torch.int32, device=idx.device)
            total = torch.zeros_like(changes)

            def operation():
                bi, br, bs, bh, bf, bn, bd, bnonmul, bmul = buffers
                total.zero_()
                for position in range(16):
                    if shift_refine:
                        bn, bd = async_axis(bi, br, bs, bh, bf, bn, bd, bnonmul[:, position],
                                            position, False, changes, total)
                    if mul_refine:
                        bn, bd = async_axis(bi, br, bs, bh, bf, bn, bd, bmul[:, position],
                                            position, True, changes, total)
                return bn, bd

            for buf, src in zip(buffers, inputs):
                buf.copy_(src)
            stream = torch.cuda.Stream(device=idx.device)
            stream.wait_stream(torch.cuda.current_stream(idx.device))
            with torch.cuda.stream(stream):
                operation()  # Compile all shapes/positions before capture.
            torch.cuda.current_stream(idx.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            for buf, src in zip(buffers, inputs):
                buf.copy_(src)
            with torch.cuda.graph(graph, stream=stream):
                outputs = operation()
            self.cache[key] = (graph, buffers, total, outputs, changes)
        graph, buffers, total, outputs, changes = self.cache[key]
        for buf, src in zip(buffers, inputs):
            buf.copy_(src)
        graph.replay()
        idx.copy_(buffers[0])
        self.calls += 1
        return int(total.item())


def install(pruner):
    graphs = DiagonalSCRGraphs()
    source = (pruner._spr_candidate_source if hasattr(pruner, '_spr_candidate_source')
              else inspect.getsource(pruner.enforce_quarter_structured))
    scr_start = source.index('    # ── SCR + SACR')
    start = source.index('            for j in range(bs):', scr_start)
    end = source.index('            del r, num_blk, den_blk', start)
    original_loop = source[start:end]
    replacement = (
        '            if not use_full_h_refine and idx.is_cuda and bs == 16:\n'
        '                n_changed_scr = _opt_scr_graph(idx, r, sg, hp, flat_orig, num_blk, den_blk, is_nonmul, is_mul, shift_refine, mul_refine)\n'
        '            else:\n' + ''.join('    ' + line if line.strip() else line for line in original_loop.splitlines(keepends=True)))
    source = source[:start] + replacement + source[end:]
    namespace = {**getattr(pruner, '_spr_candidate_namespace', {}), **pruner.__dict__}
    namespace['_opt_scr_graph'] = graphs.refine
    exec(compile(source, '<isolated_spr_scr_graph_candidate>', 'exec'), namespace)
    pruner.enforce_quarter_structured = namespace['enforce_quarter_structured']
    pruner._spr_candidate_source = source
    pruner._spr_candidate_namespace = namespace
    return graphs
