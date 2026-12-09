import json,csv,pathlib,sys,copy
import numpy as np
from scipy.stats import fisher_exact
R=pathlib.Path(__file__).resolve().parent;SON=R.parent
sys.path.insert(0,str(SON/'code'))
import importlib.util
spec=importlib.util.spec_from_file_location('score_orig',SON/'code'/'score.py');S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
sc=json.load(open(SON/'scores.json'));rows=sc['rows']
atlas={r['name']:r for r in csv.DictReader(open(SON.parent.parent/'261203-free-crystal-law/source/f1_atlas_labels.csv',encoding='utf-8-sig'))}
SIX=['baz','cyc','lib','mgz','smh','sqs']
new={n:json.load(open(R/f'lin_{n}.json'))['new'] for n in SIX}
def rebuild(x,lin):
    """same logic as score.py main() for one row, with a substituted LIN dict"""
    y=copy.deepcopy(x);lc,lr=S.lin_first(lin);T=set(y['truth_tie']);Tr=y['truth_r']
    miss=lc not in T or (y['truth']=='none' and lr is not None and lr<=1.30)
    if y['truth']=='none' and lc=='none':miss=False
    y.update(lin=lc,lin_r=lr,lin_kind_miss=miss,lin_err=S.rel(lr,Tr),lin_noninv=lin)
    res=json.load(open(SON/'census'/f"{x['name']}.json"));res['lin']=lin
    pc,pr,fl=S.pred_first(res);Tt=T
    y.update(pred=pc,pred_r=pr,pred_flag=fl,pred_kind_ok=(pc in Tt) or (y['truth']=='none' and pc=='none'),pred_err=S.rel(pr,Tr))
    return y
orig=rows;corr=[rebuild(x,new[x['name']]) if x['name'] in new else copy.deepcopy(x) for x in rows]
# sanity: unchanged rows reproduce stored values
for a,b in zip(orig,[rebuild(x,x['lin_noninv']) for x in orig]):
    assert a['lin']==b['lin'] and a['lin_kind_miss']==b['lin_kind_miss'] and a['pred_kind_ok']==b['pred_kind_ok'],a['name']
def ev(rs):return [x for x in rs if not x['cal']]
def metrics(rs):
    n=len(rs);loss=[x for x in rs if x['truth']!='none']
    sec=sum(not x['lin_kind_miss'] for x in rs);secL=sum(not x['lin_kind_miss'] for x in loss)
    e=[abs(x['lin_err']) for x in loss if x['lin_err'] is not None];w2=sum(v<=.02 for v in e)
    # sector AND load within 2% (score.py 'LIN' line)
    l2=sum((not x['lin_kind_miss']) and (x['lin_err'] is not None and abs(x['lin_err'])<=.02 or x['truth']=='none' and x['lin']=='none') for x in rs)
    l2L=sum((not x['lin_kind_miss']) and (x['lin_err'] is not None and abs(x['lin_err'])<=.02) for x in loss)
    return dict(n=n,nloss=len(loss),sec=sec,secL=secL,load2=w2,nload=len(e),both2=l2,both2L=l2L,
                amp_sec=sum(x['pred_kind_ok'] for x in rs),med=float(np.median(e)) if e else None)
def fe(a,na,b,nb):return fisher_exact([[a,na-a],[b,nb-b]])[1]
def table(name,rs):
    pd=[x for x in ev(rs) if x['pop']=='PD'];ot=[x for x in ev(rs) if x['pop']=='other']
    A,B=metrics(pd),metrics(ot);o=dict(PD=A,other=B)
    o['p_sec']=fe(A['sec'],A['n'],B['sec'],B['n']);o['p_secL']=fe(A['secL'],A['nloss'],B['secL'],B['nloss']);o['p_load2']=fe(A['load2'],A['nload'],B['load2'],B['nload'])
    o['p_both2']=fe(A['both2'],A['n'],B['both2'],B['n'])
    return o
# post hoc grouping by atlas irrep
def grp(rs,which):
    g=[x for x in ev(rs) if (atlas[x['name']]['irrep']==which)]
    return g
out=dict(orig=table('orig',orig),corr=table('corr',corr))
for lab,rs in (('orig',orig),('corr',corr)):
    I=grp(rs,'invariant');N=grp(rs,'nontrivial');A,B=metrics(I),metrics(N)
    out[lab+'_posthoc_atlas']=dict(inv=A,non=B,p_sec=fe(A['sec'],A['n'],B['sec'],B['n']),p_secL=fe(A['secL'],A['nloss'],B['secL'],B['nloss']),p_load2=fe(A['load2'],A['nload'],B['load2'],B['nload']),
        inv_names_in_other=[x['name'] for x in I if x['pop']=='other'],non_in_PD=[x['name'] for x in N if x['pop']=='PD'])
    # grouping by corrected/stored first-linear-sector (inv vs not)
    I2=[x for x in ev(rs) if x['lin']=='inv'];N2=[x for x in ev(rs) if x['lin']!='inv'];A,B=metrics(I2),metrics(N2)
    out[lab+'_posthoc_linsector']=dict(inv=A,non=B,p_sec=fe(A['sec'],A['n'],B['sec'],B['n']),p_secL=fe(A['secL'],A['nloss'],B['secL'],B['nloss']),p_load2=fe(A['load2'],A['nload'],B['load2'],B['nload']))
# detail rows for the changed nets and special nets
det=[]
for a,b in zip(orig,corr):
    if a['name'] in SIX+['pyu','vmn','zbo']:
        det.append({k:(a[k],b[k]) for k in ('name','truth','truth_tie','truth_r','lin','lin_r','lin_err','lin_kind_miss','pred','pred_r','pred_kind_ok')})
out['detail']=det
out['atlas_irrep_counts']={p:{ir:sum(1 for x in ev(orig) if x['pop']==p and atlas[x['name']]['irrep']==ir) for ir in ('invariant','nontrivial')} for p in ('PD','other')}
out['changed_rows']=[a['name'] for a,b in zip(orig,corr) if (a['lin'],a['lin_r'],a['lin_kind_miss'])!=(b['lin'],b['lin_r'],b['lin_kind_miss'])]
json.dump(out,open(R/'rescore.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
