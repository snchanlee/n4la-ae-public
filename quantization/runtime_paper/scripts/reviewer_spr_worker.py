"""Isolated canonical SPR driver with the established ablation stage kernels.

No original code or checkpoint is edited. The canonical outer pruner/evaluator
is used for every job. Only Step1/Step12 select the previously defined stage
kernel; full uses the unmodified canonical kernel.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def select_calibration(path, source, seed):
    with Path(path).open() as handle:
        rows = [json.loads(line)['text'] for line in handle if line.strip()]
    if len(rows) != 8000:
        raise ValueError('Expected the verified 4000+4000 interleaved corpus')
    # Provenance follows _load_pg19_fineweb_texts: interleave([pg19, fineweb]).
    ids = list(range(len(rows)))
    if source == 'pg19':
        ids = ids[::2]
    elif source == 'fineweb':
        ids = ids[1::2]
    elif source != 'pg19_fineweb':
        raise ValueError(source)
    if seed is not None:
        random.Random(seed).shuffle(ids)
    selected = [rows[i] for i in ids]
    return selected, {'source': source, 'selection_seed': seed,
                      'pool_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                      'ordered_pool_indices': ids,
                      'first_3000_indices': ids[:3000],
                      'source_split_provenance': 'Existing loader interleaves PG19 even / FineWeb-Edu odd, 4000 each; cached rows have no explicit source labels.',
                      'hessian_budget': 'First 3000 text chunks concatenated, capped at 128 x 2048 tokens; refresh uses the same selected corpus.'}


def install_stage_kernel(pruner, ablation_file, stage):
    spec = importlib.util.spec_from_file_location('sms.reviewer_stage_kernel', ablation_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.enforce_quarter_structured
    allowed = inspect.signature(original).parameters
    safe_extra = {'recode_cost_mode': 'diagonal', 'recode_trace': None,
                  'trace_name': None, 'trace_role': None,
                  'act_refine_match_raw': False, 'act_refine_quant': None,
                  'act_refine_bits': 8, 'act_refine_block_size': 16}

    def enforce(*args, **kwargs):
        # Names are diagnostics only when no canonical recode trace sink exists.
        if kwargs.get('recode_trace') is None:
            kwargs.pop('trace_name', None)
            kwargs.pop('trace_role', None)
        for key in list(kwargs):
            if key not in allowed:
                value = kwargs.pop(key)
                if key not in safe_extra or value != safe_extra[key]:
                    raise ValueError(f'Unsupported stage-kernel option {key}={value}')
        if kwargs.get('psro_hoss') or kwargs.get('shift_refine') or kwargs.get('mul_refine'):
            raise ValueError('Step1/Step12 must exclude Step3 refinements')
        return original(*args, **kwargs)

    pruner.enforce_quarter_structured = enforce
    os.environ['SMS_SWAP_TARGETS'] = 'off' if stage == 'step1' else 'demoted'
    os.environ['SMS_SWAP_OBJECTIVE'] = 'fixed' if stage == 'step1' else 'projected_fp8'
    os.environ['SMS_DEMOTION_SCORE'] = 'hessian'
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--mode', choices=['prune', 'eval'], required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    sys.path.insert(0, job['canonical_code'])
    import torch
    import numpy as np
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(8)
    work = Path(job['work'])
    if args.mode == 'prune':
        import sms.utils
        selected, provenance = select_calibration(job['calibration_file'],
                                                  job['corpus'], job['seed'])
        write(work / 'calibration_selection.json', provenance)
        def load_texts(*args, **kwargs):
            return selected, []
        sms.utils.load_calib_and_eval_texts = load_texts
        import sms.pruner as pruner
        if job['variant'] != 'full':
            install_stage_kernel(pruner, job['ablation_pruner'], job['variant'])
        sys.argv = ['sms.pruner', *job['prune_args']]
        start = time.time()
        pruner.main()
        metadata = json.loads((Path(job['checkpoint']) / 'metadata.json').read_text())
        assert metadata['hoss_points'] == 12
        assert metadata['structured'] == f"1:{job['n']}"
        assert metadata['hess_ctx_size'] == 3000 and metadata['hess_max_chunks'] == 128
        assert metadata['use_psro'] == (job['variant'] != 'step1')
        assert metadata['psro_hoss'] == (job['variant'] == 'full')
        write(work / 'prune_verified.json', {'elapsed_seconds': time.time() - start,
              'metadata': metadata, 'stage_kernel': 'canonical' if job['variant'] == 'full' else 'established_ablation',
              'seed_semantics': 'Calibration selection seed varies separately; global Python/NumPy/Torch RNG fixed at 1234.'})
    else:
        import sms.evaluator as evaluator
        original_init = evaluator._ActivationQuantHook.__init__
        audits = []
        def checked_init(hook, model, quant_fn, **kwargs):
            before = {id(m): set(m._forward_pre_hooks) for m in model.modules()}
            original_init(hook, model, quant_fn, **kwargs)
            counts = {}
            for name, module in model.named_modules():
                added = set(module._forward_pre_hooks) - before.get(id(module), set())
                if not added:
                    continue
                if 'lm_head' in name or 'embed_out' in name:
                    raise RuntimeError('Unexpected BFP8 hook on excluded lm_head')
                counts[name] = 0
                for key in added:
                    old = module._forward_pre_hooks[key]
                    def observed(mod, inputs, fn=old, label=name):
                        counts[label] += 1
                        return fn(mod, inputs)
                    if hasattr(old, '_sms_grouped_key'):
                        observed._sms_grouped_key = old._sms_grouped_key
                    module._forward_pre_hooks[key] = observed
            if not counts:
                raise RuntimeError('No BFP8 activation hooks installed')
            expected_minimum = 252 if job['model'] == 'qwen8' else 46
            if len(counts) < expected_minimum:
                raise RuntimeError(f'Incomplete activation coverage: {len(counts)} < {expected_minimum}')
            audit = {'format': 'BFP8', 'bits': 8, 'group': 16,
                     'scale': 'e8m0', 'skip_lm_head': True,
                     'minimum_projection_count': expected_minimum,
                     'installed_points': len(counts), 'point_calls': counts}
            audits.append(audit)
            write(work / 'activation_audit.json', audits)
        evaluator._ActivationQuantHook.__init__ = checked_init
        sys.argv = ['sms.evaluator', *job['eval_args']]
        evaluator.main()
        if not audits or any(not any(a['point_calls'].values()) for a in audits):
            raise RuntimeError('Installed BFP8 hooks were never exercised')
        write(work / 'activation_audit.json', audits)


if __name__ == '__main__':
    main()
