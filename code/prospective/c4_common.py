"""C4-only IO, resource accounting and frozen-input checks."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','S1_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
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
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(plain(x),indent=2,allow_nan=False),encoding='utf8')
    for i in range(40):
        try:tmp.replace(p);return
        except PermissionError:
            if i==39:raise
            time.sleep(.25)
def verify():
    for line in (P/'protocol_c4.sha256').read_text().splitlines():
        h,n=line.split('  ',1);assert sha(P/n)==h,n
def used_cpu():return sum(x['cpu'] for x in read(P/'c4_costs.json')) if (P/'c4_costs.json').exists() else 0.
def cost(row):
    f=P/'c4_costs.json';a=read(f) if f.exists() else [];a.append(row);save(f,a)
def guard():
    rss=psutil.Process().memory_info().rss
    if rss>2*2**30 or psutil.virtual_memory().available<2*2**30:raise MemoryError('C4 2 GiB RSS/free-memory guard')
    return rss
def threadpools():
    found=[]
    for lib in psutil.Process().memory_maps():
        if 'openblas' not in lib.path.lower():continue
        dll=ctypes.CDLL(lib.path)
        for symbol in ['scipy_openblas_get_num_threads64_','scipy_openblas_get_num_threads','openblas_get_num_threads64_','openblas_get_num_threads']:
            try:fn=getattr(dll,symbol)
            except AttributeError:continue
            fn.restype=ctypes.c_int;found.append(dict(library=lib.path,threads=fn()));break
    assert found and all(x['threads']==1 for x in found),found
    return found
ACTIVE={}
def watchdog():
    def watch():
        while True:
            a=ACTIVE.copy();rss=psutil.Process().memory_info().rss
            if a:
                cpu=time.process_time()-a['start_cpu'];wall=time.monotonic()-a['start_wall']
                if rss>2*2**30 or a['used']+cpu>=12*3600-2 or wall>=29*60:
                    reason='rss' if rss>2*2**30 else 'budget' if a['used']+cpu>=12*3600-2 else 'wall_slice'
                    save(P/'c4_guard_stop.json',dict(utc=utc(),pid=os.getpid(),reason=reason,name=a.get('name'),cpu=cpu,wall=wall,rss=rss))
                    cost(dict(name=a.get('name'),stage=a.get('stage'),cpu=cpu,wall=wall,status='guard_'+reason,utc=utc()))
                    os._exit(92)
            time.sleep(.5)
    threading.Thread(target=watch,daemon=True).start()
