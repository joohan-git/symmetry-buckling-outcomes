import sys,time,json
sys.path.insert(0,'[local path omitted]')
from vf_env import *
from predictor import Predictor,SECT
from vf_model import Frame
from scipy.optimize import brentq
OUT=pathlib.Path(__file__).resolve().parent
def roots(Pd,scalar_0=0.0,scalar_1=1.6,DR=0.025):
    l0=Pd.lin_lam(0.0);assert all(l0[k]>0 for k in SECT),l0
    prev=0.0;br={};ev=0
    for r in np.arange(scalar_0+DR,scalar_1+1e-9,DR):
        l=Pd.lin_lam(float(r));ev+=1
        for k in SECT:
            if k not in br and l[k]<=0:br[k]=(prev,float(r),l[k])
        prev=float(r)
        if len(br)==len(SECT):break
    out={}
    for k,(a,b,lb) in br.items():
        out[k]=brentq(lambda r:Pd.lin_lam(r,k)[k],a,b,xtol=1e-8)
    return out,l0
for name in sys.argv[1:]:
    t0=time.process_time()
    res=read(H.parent/'census'/f'{name}.json')
    fr=Frame(name,4,'sym');fr.setup_symmetry();Pd=Predictor(name,4,fr,res['extra_k'])
    ro,l0=roots(Pd)
    # sensitivity: finer scan
    ro2,_=roots(Pd,DR=0.0125)
    cpu=time.process_time()-t0
    rec=dict(name=name,old=res['lin'],new=ro,new_fine=ro2,lam_at_0=l0,cpu=cpu,rss_mb=rss()/1e6,p=Pd.p,p_inv_ratio=Pd.p_inv_ratio,cosang=Pd.cosang)
    (OUT/f'lin_{name}.json').write_text(json.dumps(rec,default=plain,indent=1))
    print(name,{k:format(v, ".5f") for k,v in ro.items()},{k:format(v, ".5f") for k,v in ro2.items()},'cpu',format(cpu, ".1f"),flush=True)
