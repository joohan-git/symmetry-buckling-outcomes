'Verifier environment: all writes go to this folder or to the temporary cache.'
import os,sys,pathlib,json,hashlib,time,types
sys.dont_write_bytecode=True
H=pathlib.Path(__file__).resolve().parent; P=H.parents[3]
CX=P/'[project path omitted]'
SCR=H.parent/'c2_cache'
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','S1_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
for k,n in {'K08_S1_WORK':'s1','K08_CACHE':'cache','K08_OUTPUT':'cache','NUMBA_CACHE_DIR':'numba'}.items():os.environ[k]=str(SCR/n)
sys.path[:0]=[str(H),str(P/'code_release'),str(P/'[project path omitted]'),str(P/'[project path omitted]')]
import numpy as np,scipy.linalg as la,scipy.sparse as sp,scipy.sparse.linalg as sla
import gemmi,psutil
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,pathlib.Path):return str(x)
    raise TypeError(type(x).__name__)
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def dump(name,obj):
    p=H/name;assert p.resolve().is_relative_to(H)
    with p.open('w',encoding='utf-8') as f:json.dump(obj,f,indent=1,default=plain)
def log(event,**kw):pass
def hydrate(g):return dict(name=g['name'],frac=np.asarray(g['frac']),A=np.asarray(g['A']),cn=np.asarray(g['cn']),edges=[(i,j,np.asarray(s,int)) for i,j,s in g['edges']],sg=gemmi.find_spacegroup_by_name(g['space_group']),lengths=g['lengths'])
_CAT=None
def graph(name):
    global _CAT
    g=read(CX/f'f1_graph_{name}.json')
    if _CAT is None:_CAT={r['name']:r for r in read(P/'code_release/computations/atlas/catalog.json')['graphs']}
    assert g['graph_sha256']==_CAT[name]['graph_sha256'],'graph hash mismatch '+name
    return g
env=types.ModuleType('environment');env.HERE=H;env.PROJECT=P;env.STAGE=P/'[project path omitted]';env.plain=plain;env.dump=dump;env.log=log
sys.modules['environment']=env
def rss():return psutil.Process().memory_info().rss
