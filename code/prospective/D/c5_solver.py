"""One detached C5 process: qualify, predict, seal all, then truths and scoring."""
from c5_common import *
import gc,traceback
from c5_reduction import predict
from c5_truth import trace_case

def freeze_code():
    names=['c5_common.py','c5_population.py','c5_reduction.py','c5_truth.py','c5_solver.py','c5_score.py','run_c5.ps1','protocol_c5.md','c2_engine_rule.py','c4_score.py','prepare_c1.py']
    names += ['c4_engine/'+n for n in read(P/'c4_inputs.json')['engine_hashes']]
    f=P/'c5_implementation_seal.json'
    if f.exists():
        for n,h in read(f)['files'].items():assert sha(P/n)==h,n
    else:
        save(f,dict(utc=utc(),protocol_sha256=sha(P/'protocol_c5.md'),files={n:sha(P/n) for n in names}));(P/'c5_implementation_seal.sha256').write_text(sha(f)+'  '+f.name+'\n')

def checks(vp):
    f=P/'c5_restart_validation.json'
    if f.exists():assert read(f)['passed'];return
    extra=read(P/'[project path omitted]')['extra_k'];base=P/'c5_checkpoints/control'
    a=trace_case(vp,'tfv',base.with_name('full_control'),extra,diagnostic=False)
    b=trace_case(vp,'tfv',base,extra,diagnostic=False,interrupt=2)
    c=trace_case(vp,'tfv',base,extra,diagnostic=False,resume=True)
    assert a.result['rows']==c.result['rows'] and a.result['events']==c.result['events']
    ra=predict('tfv',extra,P/'c5_reduced_checkpoints/full_control',limit=300)
    rb=predict('tfv',extra,P/'c5_reduced_checkpoints/resume_control',limit=300,interrupt_steps=2)
    rc=predict('tfv',extra,P/'c5_reduced_checkpoints/resume_control',limit=300)
    assert ra['rows']==rc['rows'] and ra['events']==rc['events'],'Reduced restart changed rows'
    save(P/'c5_historical_control_tfv.json',ra)
    save(f,dict(utc=utc(),passed=True,truth_rows=len(a.result['rows']),truth_resume_residual=c.restore_residual,reduced_rows=len(ra['rows']),reduced_class=ra['class3'],reduced_status=ra['status'],bit_identical=True,historical_only=True))

def make_predictions(draw,vm,pr):
    for name in draw['order']:
        f=P/'c5_predictions'/f'{name}.json'
        if f.exists():continue
        if used_cpu()>=15*3600-120:break
        start('prediction',name);base=P/'c5_reduced_checkpoints'/name
        try:
            if ACTIVE['net_used']>=300:raise TimeoutError('Registered per-net prediction CPU cap')
            ref=P/'c5_reference'/f'{name}.json'
            if not ref.exists():
                m=vm.Frame(name,4,'sym');m.setup_symmetry();extra,kinfo=pr.crit_k(m);save(ref,dict(name=name,extra_k=extra,crit_k_scan=kinfo,utc=utc()));del m
            extra=read(ref)['extra_k'];netused=sum(r['cpu'] for r in read(P/'c5_costs.json') if r.get('stage')=='prediction' and r.get('name')==name)
            remaining=max(.001,min(300-netused-(time.process_time()-ACTIVE['start_cpu']),15*3600-used_cpu()-120))
            out=predict(name,extra,base,remaining);out.update(protocol_sha256=sha(P/'protocol_c5.md'),graph_sha256=sha(P/'c5_graphs'/f'{name}.json'),reference_sha256=sha(ref),irrep=draw['metadata'][name]['irrep'])
        except Exception as e:out=dict(name=name,status='numerical_abstention',class3='abstain',continuous_complete=False,error=repr(e),traceback=traceback.format_exc(),utc=utc(),irrep=draw['metadata'][name]['irrep'])
        save(f,out);end(out['status']);print('C5 prediction',name,out['class3'],out['status'],flush=True);gc.collect()
    # Budget exhaustion gives explicit uncomputed abstentions before any truth.
    for name in draw['order']:
        f=P/'c5_predictions'/f'{name}.json'
        if not f.exists():save(f,dict(name=name,status='not_run_budget',class3='abstain',continuous_complete=False,irrep=draw['metadata'][name]['irrep'],utc=utc()))
    files=[]
    for name in draw['order']:
        for rel in [f'c5_predictions/{name}.json',f'c5_graphs/{name}.json',f'c5_qualification/{name}.json']:
            files.append(dict(file=rel,sha256=sha(P/rel)))
        ref=P/'c5_reference'/f'{name}.json'
        if ref.exists():files.append(dict(file=ref.relative_to(P).as_posix(),sha256=sha(ref)))
    save(P/'c5_prediction_seal.json',dict(utc=utc(),protocol_sha256=sha(P/'protocol_c5.md'),draw_sha256=sha(P/'c5_draw.json'),implementation_sha256=sha(P/'c5_implementation_seal.json'),files=files,no_C5_truth_started=True))
    (P/'c5_prediction_seal.sha256').write_text(sha(P/'c5_prediction_seal.json')+'  c5_prediction_seal.json\n')

def run():
    verify()
    for proc in psutil.process_iter(['pid','cmdline']):
        if proc.pid!=os.getpid() and any(str(a).endswith('c5_solver.py') for a in (proc.info['cmdline'] or [])):raise RuntimeError('Another C5 solver active')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);watchdog();guard()
    (P/'c5_solver.pid').write_text(str(os.getpid()))
    start('startup','engine');env,vm,vp,pr=load_engine()
    from c4_common import threadpools
    pools=threadpools();end('loaded')
    save(P/'c5_execution_policy.json',dict(utc=utc(),pid=os.getpid(),threads=pools,solvers=1,RSS_limit=2*2**30,CPU_limit=15*3600,wall_slice=29*60))
    start('checks','tfv');checks(vp);end('passed')
    if not (P/'c5_draw.json').exists():
        start('qualification','reference_inventory')
        from c5_population import run as qualify
        draw=qualify();end('draw_sealed')
    else:draw=read(P/'c5_draw.json')
    freeze_code()
    if not (P/'c5_prediction_seal.json').exists():make_predictions(draw,vm,pr)
    seal=read(P/'c5_prediction_seal.json');assert sha(P/'c5_prediction_seal.json')==(P/'c5_prediction_seal.sha256').read_text().split()[0]
    assert seal['protocol_sha256']==sha(P/'protocol_c5.md') and seal['draw_sha256']==sha(P/'c5_draw.json')
    for r in seal['files']:assert sha(P/r['file'])==r['sha256']
    for name in draw['order']:
        dest=P/'c5_truths'/f'{name}.json'
        if dest.exists():continue
        if used_cpu()>=15*3600-120:break
        ref=P/'c5_reference'/f'{name}.json'
        if not ref.exists():save(dest,dict(name=name,status='censored_no_reference',start_utc=utc(),utc=utc()));continue
        start('truth',name);begin=utc();base=P/'c5_checkpoints'/name
        started=P/'c5_truth_started'/f'{name}.json'
        if not started.exists():save(started,dict(name=name,start_utc=begin,prediction_seal_sha256=sha(P/'c5_prediction_seal.json')))
        begin=read(started)['start_utc']
        netused=sum(r['cpu'] for r in read(P/'c5_costs.json') if r.get('stage')=='truth' and r.get('name')==name)
        vp.BUDGET=max(.001,min(1000-netused,15*3600-used_cpu()-120))
        try:
            if netused>=1000:
                cp=base.with_suffix('.commit.json');out=read(base.parent/read(cp)['output']) if cp.exists() else dict(name=name)
                out['status']='censored_cpu_cap'
            else:
                rec=trace_case(vp,name,base,read(ref)['extra_k'],resume=base.with_suffix('.commit.json').exists());out=rec.result;assert out is not None
            out.update(start_utc=begin,utc=utc(),prediction_seal_sha256=sha(P/'c5_prediction_seal.json'),protocol_sha256=sha(P/'protocol_c5.md'))
        except Exception as e:out=dict(name=name,status='censored_error',error=repr(e),traceback=traceback.format_exc(),start_utc=begin,utc=utc())
        save(dest,out);end(out['status']);print('C5 truth',name,out['status'],flush=True);gc.collect()
    complete=all((P/'c5_truths'/f'{n}.json').exists() for n in draw['order']);save(P/'c5_runtime.json',dict(stage='complete' if complete else 'budget_stopped',used_cpu=used_cpu(),utc=utc(),pid=os.getpid()))
    start('scoring','terminal')
    import c5_score
    c5_score.run();end('scored');save(P/'c5_runtime.json',dict(stage='scored_complete' if complete else 'scored_budget_stop',used_cpu=used_cpu(),utc=utc(),pid=os.getpid()))
if __name__=='__main__':run()
