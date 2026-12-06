"""Isolated CPU-backed expert export staging; requires exact tensor-byte gate."""
import inspect
import time


def install(pruner, device='cuda:0'):
    import torch
    audit = dict(staged_weights=0, staged_weight_bytes=0, staging_seconds=0.0,
                 scope='Only local export inputs moved; model parameters, output keys and scale overrides unchanged.')
    def staged(weight):
        if weight.device.type != 'cpu':
            return weight
        started = time.monotonic()
        result = weight.to(device)
        audit['staging_seconds'] += time.monotonic() - started
        audit['staged_weights'] += 1
        audit['staged_weight_bytes'] += weight.numel() * weight.element_size()
        return result
    original = pruner._model_export_packed_state_dict
    source = inspect.getsource(original)
    anchor = '    def _add_packed_weight(wkey, weight, scale_override=None):\n'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + '        weight = _opt_export_staged_weight(weight)\n', 1)
    namespace = dict(original.__globals__)
    namespace['_opt_export_staged_weight'] = staged
    exec(compile(source, '<isolated_cpu_expert_export_staging>', 'exec'), namespace)
    pruner._model_export_packed_state_dict = namespace['_model_export_packed_state_dict']
    return audit
