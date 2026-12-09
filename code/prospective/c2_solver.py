'One numerical solver; isolated C2 budget, atomic outputs, no C1 outcome reads.'
from c2_engine_rule import *
import traceback,threading,ctypes
ACTIVE={}
def watchdog():
    def watch():
        while True:
            if psutil.Process().memory_info().rss>2*2**30:
                save(OUT/'c2_resource_stop.json',dict(utc=utc(),pid=os.getpid(),reason='2 GiB hard RSS limit'));os._exit(91)
            state=ACTIVE.copy()
            if state:
                elapsed=time.monotonic()-state['wall'];cpu=time.process_time()-state['cpu']
                if elapsed>=29*60 or state['used']+cpu>=10*3600:
                    log_cost(dict(name=state['name'],group=state['group'],cpu=cpu,wall=elapsed,status='checkpointed_guard_stop'))
                    save(OUT/'c2_guard_stop.json',dict(utc=utc(),pid=os.getpid(),name=state['name'],reason='29 minute slice or 10 core-hour budget',used_cpu=state['used']+cpu));os._exit(92)
            time.sleep(1)
    threading.Thread(target=watch,daemon=True).start()
def methods():return {str(p.relative_to(OUT)):sha(p) for p in [OUT/'c2_engine_rule.py',OUT/'c2_solver.py']+sorted((OUT/'c2_engine').glob('*.py'))}
def threadpools():
    result=[]
    for lib in psutil.Process().memory_maps():
        if 'openblas' not in lib.path.lower():continue
        dll=ctypes.CDLL(lib.path)
        for symbol in ['scipy_openblas_get_num_threads64_','scipy_openblas_get_num_threads','openblas_get_num_threads64_','openblas_get_num_threads']:
            try:fn=getattr(dll,symbol)
            except AttributeError:continue
            fn.restype=ctypes.c_int;result.append(dict(library=lib.path,num_threads=fn()));break
    assert result and all(p['num_threads']==1 for p in result),result
    return result
def seals():
    h,name=(OUT/'protocol_c2.sha256').read_text().strip().split('  ',1);assert sha(OUT/name)==h
def total_cpu():
    return sum(r.get('cpu',0) for r in read(OUT/'c2_costs.json')) if (OUT/'c2_costs.json').exists() else 0.
def log_cost(row):
    p=OUT/'c2_costs.json';a=read(p) if p.exists() else [];a.append(row);save(p,a)
def seal_predictions(directory,names,label):
    entries=[]
    for n in names:
        p=directory/f'{n}.json';assert p.exists();entries.append(dict(name=n,sha256=sha(p),status=read(p)['status'],nonblind=n in ['thn','ske','sit','bsn']))
    p=OUT/f'c2_{label}_seal.json'
    if not p.exists():save(p,dict(utc=utc(),protocol_sha256=sha(OUT/'protocol_c2.md'),files=entries,all_outcomes_unread=True,known_nonblind=['thn','ske','sit','bsn']))
    assert read(p)['files']==entries
    (OUT/f'c2_{label}_seal.sha256').write_text(sha(p)+'  '+p.name+'\n',encoding='utf8')
def run(limit=None):
    seals();watchdog();inp=read(OUT/'c2_inputs.json');count=0
    pools=threadpools()
    save(OUT/'c2_execution_policy.json',dict(utc=utc(),pid=os.getpid(),threadpools=pools,process_RSS_cap_bytes=2*2**30,numerical_solvers=1,CPU_cap_seconds=10*3600,slice_wall_cap_seconds=29*60))
    for group,sub in [('prospective','c2_predictions'),('old','c2_old_predictions')]:
        dest=OUT/sub;dest.mkdir(exist_ok=True)
        for name in inp[group]:
            p=dest/f'{name}.json'
            if p.exists():continue
            used=total_cpu()
            if used>=10*3600:
                save(OUT/'c2_budget_stop.json',dict(utc=utc(),used_cpu=used,remaining_group=group,remaining_name=name));return
            guard();start=time.process_time();wall=time.monotonic()
            ACTIVE.update(name=name,group=group,cpu=start,wall=wall,used=used)
            save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage=group,current=name,used_cpu=used,utc=utc()))
            try:
                r=compute(name,inp['metadata'][name]);r['method_hashes']=methods()
                save(p,r);print(group,name,r['status'],r['prediction']['class3'],'CPU',format(time.process_time()-start, ".2f"),flush=True)
            except Exception as e:
                ACTIVE.clear()
                r=dict(name=name,status='implementation_or_numerical_error',error=repr(e),traceback=traceback.format_exc(),utc=utc(),cpu=time.process_time()-start)
                err=OUT/'c2_errors'/f'{name}_{int(time.time())}.json';save(err,r);print(r['traceback'],flush=True)
                log_cost(dict(name=name,group=group,cpu=time.process_time()-start,wall=time.monotonic()-wall,status='error'))
                save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage='stopped_on_error',current=name,utc=utc()));return
            ACTIVE.clear();log_cost(dict(name=name,group=group,cpu=time.process_time()-start,wall=time.monotonic()-wall,status=r['status']))
            count+=1;gc.collect()
            if limit is not None and count>=limit:
                save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage='benchmark_returned',count=count,used_cpu=total_cpu(),utc=utc()));return
        seal_predictions(dest,inp[group],group)
    save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage='predictions_complete',used_cpu=total_cpu(),utc=utc()))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else None)
