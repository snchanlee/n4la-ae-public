"""CPU-backed/resident BF16 expert staging for one-GPU Qwen pruning.

The standard Qwen expert forward is unchanged. GPU resident experts are
bounded; other expert groups are copied exactly only for their forward.
"""
import torch


def install_loader(loader):
    original_fused = loader._load_fused_moe_experts
    original_move = loader._move_remaining_tensors
    audit = {'fused_parameters_loaded_cpu': 0, 'resident_modules': [], 'staged_modules': [],
             'staged_forward_calls': 0, 'h2d_bytes': 0, 'math_unchanged_candidate': True}

    def fused(model, raw, remap, device_of, dtype, owned, label):
        count = original_fused(model, raw, remap, lambda name: 'cpu', dtype, owned, label)
        audit['fused_parameters_loaded_cpu'] = count
        return count

    def move(model, device_of):
        def placement(name):
            if name.endswith('.mlp.experts'):
                return 'cpu'
            return device_of(name)
        return original_move(model, placement)

    loader._load_fused_moe_experts = fused
    loader._move_remaining_tensors = move
    return audit


def stage(model, audit, resident_budget_gib=112):
    assert torch.cuda.device_count() == 1
    free, total = torch.cuda.mem_get_info()
    budget = min(resident_budget_gib * 1024**3, free - 28 * 1024**3)
    assert budget > 0
    resident_bytes = 0
    for name, module in model.named_modules():
        if not (type(module).__name__.startswith('Qwen') and type(module).__name__.endswith('Experts')):
            continue
        params = {key: getattr(module, key) for key in ['gate_up_proj', 'down_proj']}
        assert all(isinstance(value, torch.nn.Parameter) and value.device.type == 'cpu' for value in params.values())
        byte_count = sum(value.numel() * value.element_size() for value in params.values())
        if resident_bytes + byte_count <= budget:
            for parameter in params.values():
                parameter.data = parameter.data.to('cuda:0')
            resident_bytes += byte_count
            audit['resident_modules'].append(name)
            continue
        audit['staged_modules'].append(name)
        backups = {}

        def enter(mod, inputs, saved=backups):
            assert not saved, 'Expert staging must not recurse.'
            for key in ['gate_up_proj', 'down_proj']:
                parameter = getattr(mod, key)
                assert parameter.device.type == 'cpu'
                saved[key] = parameter.data
                audit['h2d_bytes'] += parameter.numel() * parameter.element_size()
                parameter.data = parameter.data.to('cuda:0')
            audit['staged_forward_calls'] += 1

        def leave(mod, inputs, output, saved=backups):
            for key, cpu_value in saved.items():
                getattr(mod, key).data = cpu_value
            saved.clear()

        module.register_forward_pre_hook(enter)
        module.register_forward_hook(leave, always_call=True)
    assert len(audit['resident_modules']) + len(audit['staged_modules']) == 48
    audit['resident_gpu_bytes'] = resident_bytes
    audit['allocated_gpu_bytes_after_staging'] = torch.cuda.memory_allocated()
    return audit


def install_cpu_slice_enforcement(pruner):
    original = pruner.enforce_quarter_structured
    calls = {'cpu_expert_slices': 0, 'seconds_including_transfer': 0.}

    def enforce(weight, *args, **kwargs):
        if weight.device.type != 'cpu':
            return original(weight, *args, **kwargs)
        import time
        started = time.monotonic()
        staged = weight.to('cuda:0')
        hessian = kwargs.get('H_blocks')
        if hessian is not None:
            kwargs = {**kwargs, 'H_blocks': hessian.to('cuda:0')}
        output, scale = original(staged, *args, **kwargs)
        cpu_output = output.to('cpu')
        cpu_scale = None if scale is None else scale.to('cpu')
        calls['cpu_expert_slices'] += 1
        calls['seconds_including_transfer'] += time.monotonic() - started
        return cpu_output, cpu_scale

    pruner.enforce_quarter_structured = enforce
    return calls
