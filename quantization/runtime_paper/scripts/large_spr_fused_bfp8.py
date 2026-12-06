"""Quantize Qwen fused-expert Linear inputs missed by ordinary module hooks.

The upstream expert forward, routing, activation and reduction are unchanged.
Linear, grouped and batched projection inputs are quantized only while a
scoped expert forward executes; other projection calls are untouched.
"""
import threading
import types


class FusedExpertInputQuantizer:
    def __init__(self, model, quant_fn):
        import torch
        import torch.nn.functional as functional
        self.functional = functional
        self.previous_linear = functional.linear
        self.context = threading.local()
        self.records = {}
        self.original_forwards = []
        self.projection_restores = []
        original_linear = self.previous_linear
        records = self.records
        context = self.context

        def quantized_input(inputs, output_dim, backend):
            name = getattr(context, 'expert_name', None)
            if name is not None and not getattr(context, 'inside_projection', False):
                record = records[name]
                role = 'gate_up' if output_dim == 2 * record['intermediate_dim'] else 'down'
                record[role + '_calls'] += 1
                record['backend_calls'][backend] += 1
                inputs = quant_fn(inputs)
            return inputs

        def linear(input, weight, bias=None):
            inputs = quantized_input(input, weight.shape[0], 'eager')
            return original_linear(inputs, weight, bias)

        self.linear = linear
        for name, module in model.named_modules():
            gate_up = getattr(module, 'gate_up_proj', None)
            down = getattr(module, 'down_proj', None)
            if not (torch.is_tensor(gate_up) and gate_up.ndim == 3 and
                    torch.is_tensor(down) and down.ndim == 3):
                continue
            self.records[name] = {'class': type(module).__name__,
                'intermediate_dim': gate_up.shape[1] // 2,
                'forward_calls': 0, 'gate_up_calls': 0, 'down_calls': 0,
                'configured_backend': getattr(getattr(module, 'config', None), '_experts_implementation', None),
                'backend_calls': {'eager': 0, 'grouped_mm': 0, 'batched_mm': 0}}
            original = module.forward
            self.original_forwards.append((module, original))
            def forward(mod, *args, fn=original, label=name, **kwargs):
                previous = getattr(context, 'expert_name', None)
                context.expert_name = label
                records[label]['forward_calls'] += 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    context.expert_name = previous
            module.forward = types.MethodType(forward, module)
        if self.records:
            functional.linear = linear
            from transformers.integrations import moe
            for attribute, backend in [('_grouped_linear', 'grouped_mm'), ('_batched_linear', 'batched_mm')]:
                previous = getattr(moe, attribute)
                def projection(input, weight, *args, fn=previous, kind=backend, **kwargs):
                    # Both upstream helpers accept weights in (expert,out,in)
                    # layout unless their explicit is_transposed flag is set.
                    output_axis = -1 if kwargs.get('is_transposed', False) else -2
                    values = quantized_input(input, weight.shape[output_axis], kind)
                    old_scope = getattr(context, 'inside_projection', False)
                    context.inside_projection = True
                    try:
                        return fn(values, weight, *args, **kwargs)
                    finally:
                        context.inside_projection = old_scope
                self.projection_restores.append((moe, attribute, previous, projection))
                setattr(moe, attribute, projection)

    def verify(self):
        for name, record in self.records.items():
            assert record['forward_calls'] > 0, ('Fused expert not evaluated', name)
            assert record['gate_up_calls'] > 0 and record['down_calls'] > 0, ('Unquantized fused kernel path', name, record)
            assert record['gate_up_calls'] == record['down_calls'], (name, record)

    def remove(self):
        for module, attribute, previous, installed in self.projection_restores:
            assert getattr(module, attribute) is installed
            setattr(module, attribute, previous)
        if self.records:
            assert self.functional.linear is self.linear
            self.functional.linear = self.previous_linear
        for module, original in self.original_forwards:
            module.forward = original
