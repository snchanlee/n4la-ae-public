"""Fresh PPL only, source-qualified Mamba and observed common BFP8 points."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path)
    options=parser.parse_args();job=json.loads(options.job.read_text());work=Path(job['work'])
    assert '--skip_ppl' not in job['eval_args']
    assert job.get('quality_accuracy') or '--skip_acc' in job['eval_args']
    assert not (work/'completion.json').exists()
    checkpoint=Path(job['checkpoint']);before={}
    for p in checkpoint.iterdir():
        if p.is_file():
            s=p.stat();before[str(p)]=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    sys.path.insert(0,job['canonical_code']);sys.path.insert(0,str(Path(__file__).parent))
    import numpy as np
    import torch
    import sms.evaluator as evaluator
    from large_spr_fused_bfp8 import FusedExpertInputQuantizer
    torch.set_num_threads(8);random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
    assert torch.cuda.device_count()==len(job['gpus'])
    if 'memory_budget_mib' in job:
        assert len(job['gpus'])==1 and job['scheduling']['mode']=='cohosted_reevaluation_ppl'
        total_mib=torch.cuda.get_device_properties(0).total_memory/(1024**2)
        fraction=job['memory_budget_mib']/total_mib
        assert 0<fraction<1
        torch.cuda.set_per_process_memory_fraction(fraction,device=0)
        write(work/'memory_budget.json',dict(allocator_budget_mib=job['memory_budget_mib'],fraction=fraction,
            note='PyTorch allocator limit; non-PyTorch CUDA allocations are outside this cap.'))
    payload=json.loads((Path(job['text_cache'])/'wikitext2_raw_test.json').read_text())
    wiki=payload['texts'] if isinstance(payload,dict) else payload
    evaluator.load_calib_and_eval_texts=lambda *a,**kw:([],wiki)
    def forbidden_accuracy(*a,**kw):raise AssertionError('PPL-only job must not run accuracy.')
    if not job.get('quality_accuracy'):evaluator.eval_acc=forbidden_accuracy
    original_ppl=evaluator.eval_ppl;durations=[];actual_expected_windows={};token_coverage={}
    def timed_ppl(*a,**kw):
        # Derive coverage from the actual pinned tokenizer and frozen texts.
        # Historical window counts are reference metadata, not universal caps.
        tokenizer=a[1];texts=a[2]
        ids=tokenizer('\n\n'.join(texts),return_tensors='pt').input_ids
        tokens=int(ids.shape[1]);del ids
        maximum=int(kw.get('max_length',2048));stride=int(kw.get('stride',512))
        windows=max(1,(max(0,tokens-maximum)+stride-1)//stride+1)
        cap=kw.get('max_iters')
        if cap:windows=min(windows,int(cap))
        corpus=Path(kw.get('resume_path',kw.get('resume_file',''))).name.split('_ppl')[0]
        actual_expected_windows[corpus]=windows
        token_coverage[corpus]=dict(tokenized_tokens=tokens,expected_windows=windows,
            max_length=maximum,stride=stride,max_iters=cap,
            scope='full_frozen_corpus' if cap is None else 'window_limited')
        write(work/'token_coverage.json',token_coverage)
        torch.cuda.synchronize();started=time.monotonic();value=original_ppl(*a,**kw)
        torch.cuda.synchronize();durations.append(dict(seconds=time.monotonic()-started,ppl=value,
            resume_path=str(kw.get('resume_path',kw.get('resume_file','')))))
        write(work/'ppl_timing.json',durations);return value
    evaluator.eval_ppl=timed_ppl
    audits=[];original_hook=evaluator._ActivationQuantHook.__init__
    def checked(hook,model,quant_fn,**kw):
        assert kw.get('skip_lm_head',False)
        limits={name:[str(v) for v in m.time_step_limit] for name,m in model.named_modules()
            if type(m).__name__=='NemotronHMamba2Mixer'}
        assert len(limits)==job.get('mamba_mixers',0)
        assert all(float(v[0])==0.0 and math.isinf(float(v[1])) for v in limits.values())
        previous={id(m):set(m._forward_pre_hooks) for m in model.modules()}
        original_hook(hook,model,quant_fn,**kw)
        fused=FusedExpertInputQuantizer(model,quant_fn) if job['model_key'].startswith('qwen') else None
        record=dict(format='BFP8',scale='e8m0',group=16,scale_multiplier=1.0,skip_lm_head=True,
            model_class=type(model).__module__+'.'+type(model).__name__,mamba_limits=limits,
            point_calls={},fused_down_input_calls={},fused_expert_inputs=fused.records if fused else {},
            mamba_execution_calls={})
        if fused:assert len(fused.records)==job['expected_fused_expert_modules']
        audits.append(record)
        for name,module in model.named_modules():
            if type(module).__name__=='NemotronHMamba2Mixer':
                record['mamba_execution_calls'][name]={}
                for path in ('cuda_kernels_forward','torch_forward'):
                    fn=getattr(module,path,None)
                    if not callable(fn):continue
                    record['mamba_execution_calls'][name][path]=0
                    def execution(*positional,_fn=fn,_name=name,_path=path,**named):
                        record['mamba_execution_calls'][_name][_path]+=1
                        return _fn(*positional,**named)
                    setattr(module,path,execution)
            for key in set(module._forward_pre_hooks)-previous.get(id(module),set()):
                assert 'lm_head' not in name and 'embed_out' not in name
                record['point_calls'][name]=0;callback=module._forward_pre_hooks[key]
                def counted(mod,inputs,fn=callback,label=name,counts=record['point_calls']):
                    counts[label]+=1;return fn(mod,inputs)
                if hasattr(callback,'_sms_grouped_key'):counted._sms_grouped_key=callback._sms_grouped_key
                module._forward_pre_hooks[key]=counted
            if type(module).__name__=='NemotronHExperts':
                assert isinstance(module.act_fn,evaluator._ActivationOutputQuantizer)
                record['fused_down_input_calls'][name]=0
                def down(mod,inputs,output,label=name,counts=record['fused_down_input_calls']):counts[label]+=1
                module.act_fn.register_forward_hook(down)
        original_remove=hook.remove
        def remove():
            if fused:fused.verify();fused.remove()
            original_remove();write(work/'activation_audit.json',audits)
        hook.remove=remove;write(work/'activation_audit.json',audits)
    evaluator._ActivationQuantHook.__init__=checked
    if job['model_key'].startswith('nemotron'):
        from large_spr_nemo_remote_dense import nvidia_remote_dense_loader
        context=nvidia_remote_dense_loader(job['model_id'],fuse_experts=job['fuse_experts'],
            expert_backend=job['expert_backend'])
    else:context=nullcontext(None)
    code=work/'code';code.mkdir()
    sources=[Path(__file__),Path(evaluator.__file__),Path(__file__).with_name('large_spr_fused_bfp8.py'),
        Path(__file__).with_name('large_spr_nemo_remote_dense.py')]
    hashes={}
    for source in sources:
        content=source.read_bytes();hashes[str(source)]=hashlib.sha256(content).hexdigest()
        (code/(source.parent.name+'_'+source.name)).write_bytes(content)
    started=time.monotonic();sys.argv=['sms.evaluator',*job['eval_args']]
    with context as loader:evaluator.main()
    if loader is not None:
        assert job.get('qualified_model_class') is None or loader['model_class']==job['qualified_model_class']
        assert len(loader['fused_experts'])==job['fused_expert_sets']
    assert len(durations)==2,'Require exactly full Wiki and C4 passes.'
    assert audits and all(r['point_calls'] and all(n>0 for n in r['point_calls'].values()) for r in audits)
    for r in audits:
        assert all(n>0 for n in r['fused_down_input_calls'].values())
        assert all(v['gate_up_calls']==v['down_calls']>0 for v in r['fused_expert_inputs'].values())
        assert len(r['mamba_execution_calls'])==job.get('mamba_mixers',0)
        for paths in r['mamba_execution_calls'].values():
            assert paths.get('cuda_kernels_forward',0)>0,'Require actual NVIDIA native fast-path execution.'
    for name,old in before.items():
        s=Path(name).stat();assert [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]==old
    # Identical text is tokenized differently by Qwen and Nemotron. Use the
    # tokenizer-specific full coverage recorded by the qualified baseline.
    expected_windows=actual_expected_windows
    assert set(expected_windows)=={'wiki','c4'}
    for corpus,count in expected_windows.items():
        journal=json.loads((work/'eval_resume'/f'{corpus}_ppl.json').read_text())
        assert journal['next_window']==journal['total_windows']==count
    metrics=json.loads((work/'metrics.json').read_text())['evaluation']
    assert all(math.isfinite(metrics[k]) for k in ('ppl','ppl_c4'))
    write(work/'activation_audit.json',audits)
    write(work/'completion.json',dict(status='complete_qualified_full_ppl_only',metrics=metrics,
        model_key=job['model_key'],checkpoint=str(checkpoint),checkpoint_unchanged=True,
        seconds=time.monotonic()-started,ppl_timing=durations,loader=loader,code_sha256=hashes,
        cuda_allocator_peaks=[dict(local_gpu=g,max_allocated_bytes=torch.cuda.max_memory_allocated(g),
            max_reserved_bytes=torch.cuda.max_memory_reserved(g)) for g in range(len(job['gpus']))]))


if __name__=='__main__':main()
