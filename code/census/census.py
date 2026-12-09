"""Census driver (frozen).  usage: python -B census.py [pd|others]   (one process, sequential, resumable)"""
import sys,gc,hashlib,json,time
from vf_env import *
from predictor import Predictor,crit_k
from vf_model import Frame
import vf_path
SON=H.parent;OUT=SON/'census';OUT.mkdir(exist_ok=True)
VF=P/'[project path omitted]'
CLS=lambda t:'inv' if t in('fold','inv') else ('non' if t=='non' else ('acoustic' if t=='acoustic' else 'bloch'))
def truth_from_events(ev,status,rmax):
    e=[x for x in ev if 'r' in x and x.get('type') in('fold','inv','non','acoustic') or (x.get('type','').startswith('k:'))]
    if not e:return None
    e=sorted(e,key=lambda x:x['amp']);f=e[0];tie=[x for x in e if abs(x['r']-f['r'])<=2e-5]
    return dict(first_type=f['type'],first_class=CLS(f['type']),first_r=f['r'],tie_classes=sorted({CLS(x['type']) for x in tie}),events=[(x['type'],x['r'],x['amp']) for x in e[:8]])
def get_truth(name,extra_k):
    out,m,T=vf_path.trace(name,4,'sym',1.30,verbose=False,extra_k=extra_k,dr_fine=.01,stop_after_fold=.003,stop_after_loss=.002)
    t=truth_from_events(out['events'],out['status'],1.30)
    if t is None:t=dict(first_type='none',first_class='none',first_r=None,tie_classes=['none'],events=[])
    t.update(source='recomputed',status=out['status'],p_ref=out['p_ref'],cpu=out['cpu'],reached_r=out['final']['r'],lin_bloch_first=min(out['p_linear_bloch'].values())/out['p_ref'])
    del m,T;return t
def run(name):
    f=OUT/f'{name}.json'
    if f.exists():return
    t0=time.process_time();res={'name':name}
    try:
        fr=Frame(name,4,'sym');fr.setup_symmetry();ks,kinfo=crit_k(fr);res['extra_k']=ks;res['crit_k_scan']=kinfo;t0b=time.process_time();res['cpu_critk']=t0b-t0
        res['truth']=get_truth(name,ks);t1=time.process_time();res['cpu_truth']=t1-t0b
        Pd=Predictor(name,4,fr,ks);res['p_inv_ratio']=Pd.p_inv_ratio;res['cosang']=Pd.cosang;res['lin']=Pd.lin_cross()
        a=Pd.amp_first_loss();res['amp']={k:v for k,v in a.items() if k!='trace'};res['amp_trace_n']=len(a['trace']);res['rss']=rss()
        res['cpu_pred']=time.process_time()-t1;del Pd
    except Exception as ex:
        import traceback;res['error']=repr(ex);res['tb']=traceback.format_exc()[-600:]
    f.write_text(json.dumps(res,default=plain),encoding='utf-8');gc.collect()
    print(name,res.get('truth',{}).get('first_type'),res.get('truth',{}).get('first_r'),res.get('amp',{}).get('kind'),res.get('amp',{}).get('r'),res.get('error'),format(time.process_time()-t0, ".0f"),flush=True)
if __name__=='__main__':
    pop=read(SON/'population_lists.json')
    if sys.argv[1]=='pd':names=pop['pd_only']
    else:
        seed=int(hashlib.sha256((SON/'protocol.md').read_bytes()).hexdigest()[:16],16)
        names=[str(x) for x in np.random.default_rng(seed).permutation(pop['eligible_others'])]
        done=0;i=0
        while done<40 and i<len(names):
            run(names[i]);r=read(OUT/f'{names[i]}.json')
            if 'error' not in r:done+=1
            i+=1
        sys.exit()
    for n in names:run(n)
