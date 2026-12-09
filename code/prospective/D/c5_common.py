"""Isolated C5 IO, one-thread resources and aggregate 15 core-hour ledger."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','S1_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,time,hashlib,datetime,threading,ctypes
from pathlib import Path
import numpy as np
import psutil
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,Path):return str(x)
    return x
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(plain(x),indent=2,allow_nan=False),encoding='utf8')
    for i in range(40):
        try:tmp.replace(p);return
        except PermissionError:
            if i==39:raise
            time.sleep(.25)
def used_cpu():return sum(x['cpu'] for x in read(P/'c5_costs.json')) if (P/'c5_costs.json').exists() else 0.
def cost(row):
    f=P/'c5_costs.json';a=read(f) if f.exists() else [];a.append(row);save(f,a)
def verify():
    for line in (P/'protocol_c5.sha256').read_text().splitlines():
        h,n=line.split('  ',1);assert sha(P/n)==h,n
def guard():
    rss=psutil.Process().memory_info().rss
    if rss>2*2**30 or psutil.virtual_memory().available<2*2**30:raise MemoryError('C5 2 GiB RSS/free reserve guard')
    return rss
ACTIVE={}
def watchdog():
    def watch():
        while True:
            a=ACTIVE.copy();rss=psutil.Process().memory_info().rss
            if a:
                cpu=time.process_time()-a['start_cpu'];wall=time.monotonic()-a['start_wall']
                cap=300 if a.get('stage')=='prediction' else 1000 if a.get('stage')=='truth' else float('inf')
                if rss>2*2**30 or a['used']+cpu>=15*3600-120 or a.get('net_used',0)+cpu>=cap or wall>=29*60:
                    reason='rss' if rss>2*2**30 else 'budget' if a['used']+cpu>=15*3600-120 else 'net_cap' if a.get('net_used',0)+cpu>=cap else 'wall_slice'
                    save(P/'c5_guard_stop.json',dict(utc=utc(),pid=os.getpid(),reason=reason,name=a.get('name'),cpu=cpu,wall=wall,rss=rss))
                    cost(dict(name=a.get('name'),stage=a.get('stage'),cpu=cpu,wall=wall,status='guard_'+reason,utc=utc()));os._exit(92)
            time.sleep(.5)
    threading.Thread(target=watch,daemon=True).start()
def start(stage,name):
    prior=read(P/'c5_costs.json') if (P/'c5_costs.json').exists() else []
    ACTIVE.update(start_cpu=time.process_time(),start_wall=time.monotonic(),used=used_cpu(),stage=stage,name=name,net_used=sum(r['cpu'] for r in prior if r.get('stage')==stage and r.get('name')==name))
    save(P/'c5_runtime.json',dict(stage=stage,current=name,used_cpu=used_cpu(),pid=os.getpid(),utc=utc(),rss=guard()))
def end(status):
    a=ACTIVE.copy();ACTIVE.clear();cost(dict(stage=a['stage'],name=a['name'],cpu=time.process_time()-a['start_cpu'],wall=time.monotonic()-a['start_wall'],status=status,utc=utc()))
def load_engine():
    sys.path.insert(0,str(P/'c4_engine'))
    import vf_env as env
    env.SCR=P/'c5_cache';env.H=P/'c5_raw';env.H.mkdir(exist_ok=True)
    for k,n in {'K08_S1_WORK':'s1','K08_CACHE':'cache','K08_OUTPUT':'cache','NUMBA_CACHE_DIR':'numba'}.items():
        os.environ[k]=str(env.SCR/n);(env.SCR/n).mkdir(parents=True,exist_ok=True)
    import vf_model as vm, vf_path as vp, predictor as pr
    # Data-provider override only. The five census source files remain byte-identical.
    original=env.graph
    def graph(n):
        f=P/'c5_graphs'/f'{n}.json'
        return read(f) if f.exists() else original(n)
    vm.graph=graph;env.graph=graph
    return env,vm,vp,pr
