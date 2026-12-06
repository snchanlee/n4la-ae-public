"""Fresh one-GPU generation, original per-model recipe, explicit timing/fidelity gates."""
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
import types

CANON=Path(__file__).resolve().parents[1]
REPO=Path(__file__).resolve().parents[1]
ROOT=CANON/'spr_fast_kernel_sweep_20261005'


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def fingerprints(path):
    result={}
    for p in path.iterdir():
        if p.is_file():
            s=p.stat();result[str(p)]=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    return result


def production_weight_input(weight, nemo, diagnostic_root, diagnostic_mode):
    return weight.clone() if nemo or (diagnostic_root is not None and
        diagnostic_mode=='clone_input') else weight


def independent_probe_options(options):
    """Never let one comparison branch modify the other's Hessian/activation."""
    return {key: value.clone() if key in ('H_blocks','X_samples')
            and value is not None else value for key,value in options.items()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    parser.add_argument('--retry-attempt',type=int,default=0)
    parser.add_argument('--reserve-gpu-first',action='store_true',
        help='Initialize this worker CUDA context before loading to coordinate idle-GPU backfill.')
    parser.add_argument('--diagnostic-root',type=Path,
        help='Isolated full-production slow/fast comparison; never overwrites registered results.')
    parser.add_argument('--diagnostic-mode',choices=['full_compare','clone_input'],default='full_compare')
    options=parser.parse_args()
    assert options.diagnostic_root is not None or options.diagnostic_mode=='full_compare'
    plan=json.loads((ROOT/'plan.json').read_text())
    entry=next(j for j in plan['jobs'] if j['id']==options.id)
    work=ROOT/'jobs'/entry['id'];volume=Path(entry['new_checkpoint_root'])
    assert options.retry_attempt>=0
    if options.retry_attempt:
        assert options.diagnostic_root is None
        volume=volume.with_name(volume.name+f'_retry{options.retry_attempt}')
    if options.diagnostic_root is not None:
        work=options.diagnostic_root/'audit';volume=options.diagnostic_root/'checkpoint'
        assert not options.diagnostic_root.exists(),'Preserve prior diagnostic attempts.'
    assert not work.exists() and not volume.exists()
    work.mkdir(parents=True);volume.mkdir(parents=True)
    import psutil
    started_wall=psutil.Process().create_time()
    sys.path.insert(0,str(CANON));sys.path.insert(0,str(REPO/'scripts'))
    import numpy as np
    import torch
    if options.reserve_gpu_first:
        assert torch.cuda.device_count()==1
        # No RNG draws and no benchmark kernels: make this worker's context
        # visible to the original dispatcher's idle-memory check immediately.
        gpu_reservation=torch.empty(1,device='cuda:0',dtype=torch.uint8)
    import sms.utils
    from sms.utils import nvfp4_fast_load as loader
    from reviewer_spr_worker import select_calibration
    from spr_single_gpu_acceleration import (CalibrationTokenizerCache, install_nemo_hessian_replay,
        install_hessian_prefix_stop, fp4_triton_candidate)
    import spr_hoss_kernel as hoss
    import spr_diagonal_swap_kernel as swap
    from spr_scr_graph import install as scr
    from spr_refresh_liveness import install as liveness
    assert torch.cuda.device_count()==1
    torch.set_num_threads(8)
    original_job=json.loads(Path(entry['original_generation_job']).read_text())
    model=entry['model'];qwen122=model=='qwen35_122b_a10b';nemo=model.startswith('nemotron')
    # In reviewer_spr_worker, ablation_pruner is used ONLY for Step1/Step12.
    # Full imported canonical sms.pruner, including the small8B/9B models.
    pruner_code=(CANON/'large_spr_seed11_20261004/code/qwen122_pruner_fused_hessian.py' if qwen122
        else CANON/'sms/pruner.py')
    spec=importlib.util.spec_from_file_location('sms.pruner',pruner_code)
    pruner=importlib.util.module_from_spec(spec);sys.modules['sms.pruner']=pruner;spec.loader.exec_module(pruner)
    original_collect=pruner._collect_block_hessian;original_set=pruner._layer_set_dense
    fn=pruner.enforce_quarter_structured
    reference=types.FunctionType(fn.__code__,dict(fn.__globals__),fn.__name__,fn.__defaults__,fn.__closure__)
    selected,provenance=select_calibration(Path(entry['calibration']),'pg19_fineweb',11)
    previous_metadata=entry['recipe_metadata']
    for key in list(os.environ):
        if key.startswith('SMS_') or key=='NVFP4_HOSS_FAST':os.environ.pop(key)
    os.environ.update(SMS_HOSS_MAX_MULT=str(previous_metadata['hoss_max_mult']),
        SMS_HOSS_EXTRA_STEP=str(previous_metadata['hoss_extra_step']),
        SMS_FP8_FINAL_REROUND='1' if previous_metadata['fp8_final_reround'] else '0',
        SMS_ACT_BFP_SCALE='e8m0',SMS_HESS_BATCH=('8' if model in ('qwen3_8b','nemotron_nano_9b')
            else '2' if original_job.get('gpu_count')==2 else '4'))
    original_work=Path(entry['original_generation_job']).parent
    selection_path=original_work/'calibration_selection.json'
    previous_selection=json.loads(selection_path.read_text()) if selection_path.is_file() else None
    if previous_selection is not None:
        for key in ('source','selection_seed','pool_sha256','ordered_pool_indices'):
            assert provenance[key]==previous_selection[key],f'Calibration selection changed: {key}'
    previous_inputs_path=original_work/'calibration_input_audit.json'
    previous_inputs=json.loads(previous_inputs_path.read_text()) if previous_inputs_path.is_file() else {}
    pruner.load_calib_and_eval_texts=lambda *a,**kw:(selected,[])
    sms.utils.load_calib_and_eval_texts=pruner.load_calib_and_eval_texts
    args=list(entry['original_prune_args'])
    args[args.index('--source_checkpoint')+1]=entry['source']
    args[args.index('--output_dir')+1]=str(volume)
    source=Path(entry['source']);before=fingerprints(source)
    checkpoint=volume/Path(entry['reference_checkpoint']).name
    state=dict(status='registered',id=entry['id'],model=model,n=entry['n'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        process_creation_unix=started_wall,checkpoint=str(checkpoint),prune_args=args,calibration=provenance,
        original_generation_job=entry['original_generation_job'],io_seconds={},validation=[],
        actual_fast_calls=dict(hoss=0,swap=0),calibration_inputs={},source_fingerprints=before,
        recipe_environment={k:v for k,v in os.environ.items() if k.startswith('SMS_')},
        timing_scope='OS process creation to terminal generation; exclude only recorded checkpoint read/model load-placement/save. '
            'Include imports, selection, validations, production and export. Evaluation separate.',code_sha256={})
    if options.diagnostic_root is not None:
        state['diagnostic_mode']=options.diagnostic_mode
    state['retry_attempt']=options.retry_attempt
    state['early_gpu_reservation']=options.reserve_gpu_first
    state['production_input_policy']='clone_caller_weight' if nemo else 'original'
    code=work/'code';code.mkdir()
    for path in [Path(__file__),pruner_code,*[REPO/'scripts'/name for name in (
        'spr_hoss_kernel.py','spr_diagonal_swap_kernel.py','spr_scr_graph.py','spr_scr_axis_kernel.py',
        'spr_refresh_liveness.py','spr_single_gpu_acceleration.py','spr_qwen_export_acceleration.py',
        'spr_qwen_single_gpu_memory.py','large_spr_nemo_dequant_guard.py')]]:
        content=path.read_bytes();(code/path.name).write_bytes(content)
        state['code_sha256'][str(path.relative_to(CANON))]=hashlib.sha256(content).hexdigest()
    def publish():write(work/'generation.json',state)
    def seed():random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
    original_hoss=hoss.fused_hoss
    def counted_hoss(*a,**kw):
        state['actual_fast_calls']['hoss']+=1;return original_hoss(*a,**kw)
    hoss.fused_hoss=counted_hoss
    original_swap=swap.diagonal_swap
    def counted_swap(*a,**kw):
        state['actual_fast_calls']['swap']+=1;return original_swap(*a,**kw)
    swap.diagonal_swap=counted_swap
    hoss.install(pruner);swap.install(pruner);graphs=scr(pruner)
    if model.startswith('qwen'):
        from spr_qwen_export_acceleration import install as export
        state['export_acceleration']=export(pruner)
    memory=None
    if qwen122:
        from spr_qwen_single_gpu_memory import install_loader,stage,install_cpu_slice_enforcement
        memory=install_loader(loader);state['cpu_slice_enforcement']=install_cpu_slice_enforcement(pruner)
    if nemo:
        from large_spr_nemo_dequant_guard import install as guard
        state['native_dequant_guard']=guard(pruner,torch)
    # Probe the exact production invocation, rather than guessing role-specific
    # flags from the model-wide recipe. The original function uses its untouched
    # globals; the fast function includes any model-specific slice wrapper.
    fast_enforce=pruner.enforce_quarter_structured
    def qualified_enforce(W,*positional,**named):
        if options.diagnostic_root is not None and options.diagnostic_mode=='full_compare':
            bound=inspect.signature(reference).bind(W,*positional,**named)
            bound.apply_defaults();probe=dict(bound.arguments);probe.pop('W')
            for key in ('recode_trace','trace_name','trace_role'):probe[key]=None
            # Compare the complete actual role, including full-size reduction
            # shapes; the normal first-16-row qualification cannot prove this.
            slow=reference(W.clone(),**independent_probe_options(probe))
            fast=fast_enforce(W.clone(),**independent_probe_options(probe))
            torch.cuda.synchronize()
            same_weight=torch.equal(slow[0],fast[0])
            same_scale=(slow[1] is None and fast[1] is None) or (
                isinstance(slow[1],torch.Tensor) and isinstance(fast[1],torch.Tensor)
                and torch.equal(slow[1],fast[1]))
            record=dict(kind='diagnostic_full_production',shape=list(W.shape),
                quarter=probe['quarter'],trace_name=named.get('trace_name'),
                weight_exact=same_weight,scale_exact=same_scale,
                input_policy='independent_weight_hessian_activation_clones')
            state['validation'].append(record);publish()
            if not (same_weight and same_scale):
                fixture=dict(weight=W.detach().cpu(),options={
                    key:value.detach().cpu() if isinstance(value,torch.Tensor) else value
                    for key,value in probe.items()})
                torch.save(fixture,work/'first_mismatch_fixture.pt')
                state['status']='diagnostic_full_production_mismatch';publish()
                raise AssertionError('Full-production mismatch preserved in isolated diagnostic fixture.')
            del slow
            return fast
        if not any(v['kind']=='actual_production_kernel' for v in state['validation']):
            bound=inspect.signature(reference).bind(W,*positional,**named)
            bound.apply_defaults(); probe=dict(bound.arguments);probe.pop('W')
            sample=W[:min(16,W.shape[0])].detach().to('cuda:0')
            for key in ('H_blocks','X_samples'):
                if isinstance(probe.get(key),torch.Tensor):probe[key]=probe[key].to(sample.device)
            for key in ('recode_trace','trace_name','trace_role'):probe[key]=None
            torch.cuda.synchronize();t=time.monotonic()
            slow=reference(sample.clone(),**independent_probe_options(probe))
            torch.cuda.synchronize();slow_seconds=time.monotonic()-t
            t=time.monotonic();fast=fast_enforce(sample.clone(),**independent_probe_options(probe))
            torch.cuda.synchronize();fast_seconds=time.monotonic()-t
            equal_weight=torch.equal(slow[0],fast[0])
            equal_scale=(slow[1] is None and fast[1] is None) or (
                isinstance(slow[1],torch.Tensor) and isinstance(fast[1],torch.Tensor) and
                torch.equal(slow[1],fast[1]))
            state['validation'].append(dict(kind='actual_production_kernel',shape=list(sample.shape),
                quarter=probe['quarter'],weight_exact=equal_weight,scale_exact=equal_scale,
                slow_seconds=slow_seconds,fast_seconds=fast_seconds,
                input_policy='independent_weight_hessian_activation_clones',
                timing_scope='One actual-role 16-row matrix, cold compile included; NOT whole generation speedup.'))
            publish();assert equal_weight and equal_scale,'Actual model/ratio kernel gate failed.'
            del slow,fast,sample
        # The caller may retain W for later refinement/export. An isolated
        # clone-only Nemo9 N16 run reproduced all 433 original tensor bytes;
        # keep the caller's storage independent from the optimized enforcer.
        production_input=production_weight_input(W,nemo,options.diagnostic_root,options.diagnostic_mode)
        return fast_enforce(production_input,*positional,**named)
    pruner.enforce_quarter_structured=qualified_enforce
    original_load=loader.load_packed_native_student;original_raw=pruner.load_raw_checkpoint
    original_save=pruner.save_state_dict
    def load(*a,**kw):
        state['status']='loading_model';publish();t=time.monotonic()
        loaded,tok=original_load(*a,**kw)
        if qwen122:stage(loaded,memory);state['memory_staging']=memory
        state['io_seconds']['model_loading_and_placement']=time.monotonic()-t
        loaded.eval();tok=CalibrationTokenizerCache(tok)
        if nemo:
            limits={name:[str(v) for v in m.time_step_limit] for name,m in loaded.named_modules()
                if type(m).__name__=='NemotronHMamba2Mixer'}
            expected={'nemotron_nano_9b':27,'nemotron3_nano_30b':23,'nemotron3_super_120b':40}[model]
            assert len(limits)==expected and all(float(v[0])==0.0 for v in limits.values())
            state['mamba_limits']=limits
        family='nemo' if nemo else ('qwen35_moe' if model in ('qwen36_35b_a3b','qwen35_122b_a10b') else None)
        state['status']='validating_actual_model';publish()
        names=[name for name,m in loaded.named_modules() if '.layers.1.' in name and '.experts.' not in name
            and isinstance(m,(torch.nn.Linear,pruner.NVFP4PackedLinear))]
        assert names
        opts=dict(max_chunks=1,ctx_size=3000,calib_source='pg19_fineweb',input_max_samples=32)
        seed();expected=original_collect(loaded,tok,names,**opts)
        if family:
            validation_replay=install_nemo_hessian_replay(pruner,family=family)
            actual=pruner._collect_block_hessian(loaded,tok,names,**opts)
            equal=all(torch.equal(expected.get(name),actual.get(name)) and
                torch.equal(expected.get_samples(name),actual.get_samples(name)) for name in names)
            state['validation'].append(dict(kind='actual_hessian_replay',exact=equal));assert equal
            pruner._collect_block_hessian=original_collect;pruner._layer_set_dense=original_set
        else:
            # Qwen8 does not use the model-specific boundary replay cache.
            # Its general collector can still omit the unused suffix safely.
            install_hessian_prefix_stop(pruner)
            actual=pruner._collect_block_hessian(loaded,tok,names,**opts)
            equal=all(torch.equal(expected.get(name),actual.get(name)) and
                torch.equal(expected.get_samples(name),actual.get_samples(name)) for name in names)
            state['validation'].append(dict(kind='actual_hessian_prefix_stop',exact=equal));assert equal
            pruner._collect_block_hessian=original_collect
        if family:
            state['replay_audit']=install_nemo_hessian_replay(pruner,family=family)
            state['replay_audit']['refresh_liveness']=liveness(pruner)
        else:
            state['prefix_stop_audit']=install_hessian_prefix_stop(pruner)
        collect=pruner._collect_block_hessian
        def observed_collect(*ca,**ckw):
            bound=inspect.signature(original_collect).bind(*ca,**ckw);bound.apply_defaults();v=bound.arguments
            key=f"{v['ctx_size']}:{v['max_chunks']}"
            if key not in state['calibration_inputs']:
                ids=tok('\n\n'.join(selected[:v['ctx_size']]),return_tensors='pt',truncation=True,
                    max_length=max(64,v['max_chunks']+8)*2048).input_ids
                chunks=min(v['max_chunks'],ids.shape[1]//2048)
                tokens=ids[:,:chunks*2048].numpy().astype('<i8',copy=False)
                state['calibration_inputs'][key]=dict(actual_chunks=chunks,token_ids_sha256=hashlib.sha256(memoryview(tokens)).hexdigest())
                if key in previous_inputs:
                    for field in ('actual_chunks','token_ids_sha256'):
                        assert state['calibration_inputs'][key][field]==previous_inputs[key][field],(
                            'Original calibration tokens changed',key,field)
                state['calibration_inputs'][key]['original_token_audit_available']=key in previous_inputs
            state['status']='generating';publish();result=collect(*ca,**ckw);publish();return result
        pruner._collect_block_hessian=observed_collect
        state['tokenizer_cache']=tok.audit
        seed();publish();return loaded,tok
    def raw(*a,**kw):
        t=time.monotonic();result=original_raw(*a,**kw)
        state['io_seconds']['checkpoint_read']=time.monotonic()-t;publish();return result
    def save(*a,**kw):
        state['status']='saving';publish();t=time.monotonic();result=original_save(*a,**kw)
        state['io_seconds']['checkpoint_save']=time.monotonic()-t;publish();return result
    loader.load_packed_native_student=load;pruner.load_raw_checkpoint=raw;pruner.save_state_dict=save
    publish();seed()
    try:
        sys.argv=['sms.pruner',*args]
        with fp4_triton_candidate():pruner.main()
        torch.cuda.synchronize()
        assert before==fingerprints(source)
        metadata=json.loads((checkpoint/'metadata.json').read_text())
        # Compare every recorded recipe field, excluding provenance, outputs,
        # architecture counters, and wall-time fields which necessarily change.
        ignored={'model','source_variant','source_checkpoint','time','categories','category_semantics',
            'shift_pct','shift_compatible_pct','shift_add_pct','energy_pct','self_consistent_pct',
            'qwen_fused_moe_modules','qwen_fused_moe_experts_observed','qwen_fused_moe_slices_corrected'}
        fields=set(previous_metadata)-ignored
        differences={k:[previous_metadata.get(k),metadata.get(k)] for k in fields
            if previous_metadata.get(k)!=metadata.get(k)}
        assert not differences,differences
        required_kind=('diagnostic_full_production' if options.diagnostic_root is not None
            and options.diagnostic_mode=='full_compare'
            else 'actual_production_kernel')
        assert any(v['kind']==required_kind for v in state['validation'])
        assert state['actual_fast_calls']['hoss']>0,'HOSS kernel was not exercised.'
        state['scr_graph_calls']=graphs.calls
        state.update(status='generated_requires_all_tensor_comparison_and_fresh_ppl',source_unchanged=True)
        # Include post-generation validation in the process-start envelope.
        state['inclusive_wall_seconds']=time.time()-started_wall
        state['compute_seconds']=state['inclusive_wall_seconds']-sum(state['io_seconds'].values())
        publish()
    except BaseException as error:
        state.update(status='failed_preserved',error=repr(error));publish();raise


if __name__=='__main__':main()
