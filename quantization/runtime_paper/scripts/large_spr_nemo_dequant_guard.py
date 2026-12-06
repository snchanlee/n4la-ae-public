"""Scope every direct packed-pruner dequant launch to its tensor's device."""


def install(pruner, torch):
    original = pruner._materialize_dense
    audit = {'status': 'installed', 'execution_only': True,
             'math_and_recipe_unchanged': True, 'calls': 0, 'cuda_calls': 0,
             'wrong_current_device_entries': 0, 'launch_devices': {}}

    def guarded(packed_w, scale_per_block, codebook_fp32, out_dtype):
        audit['calls'] += 1
        if packed_w.is_cuda:
            before = torch.cuda.current_device()
            index = packed_w.device.index
            audit['wrong_current_device_entries'] += int(before != index)
            with torch.cuda.device(packed_w.device):
                assert torch.cuda.current_device() == index
                result = original(packed_w, scale_per_block, codebook_fp32, out_dtype)
                assert result.device == packed_w.device
                key = str(index)
                audit['launch_devices'][key] = audit['launch_devices'].get(key, 0) + 1
                audit['cuda_calls'] += 1
            assert torch.cuda.current_device() == before
            return result
        return original(packed_w, scale_per_block, codebook_fp32, out_dtype)

    pruner._materialize_dense = guarded
    return audit


def verify(audit):
    assert audit['calls'] >= audit['cuda_calls'] > 0
    assert sum(audit['launch_devices'].values()) == audit['cuda_calls']
    audit['status'] = 'passed_runtime_device_guard'
