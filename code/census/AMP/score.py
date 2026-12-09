'Scoring (frozen). usage: python -B score.py  -> prints tables, writes [project path omitted]'
import json,sys,pathlib,hashlib
import numpy as np
SON=pathlib.Path(__file__).resolve().parent.parent;OUT=SON/'census'
CLS=lambda t:'inv' if t in('fold','inv') else t
CAL={'wft','wff','wfd'}
def lin_first(lin):
    if not lin:return ('none',None)
    k=min(lin,key=lin.get);return (k,lin[k])
def pred_first(res):
    a=res['amp'];lin=res['lin'];flag=''
    noninv={k:v for k,v in lin.items() if k!='inv'}
    if a['kind']=='fail':
        c,r=lin_first(lin);return c,r,'FAIL->LIN'
    if a['kind']=='none':c,r='none',None
    else:c,r=CLS(a['kind']),a['r']
    for k,v in noninv.items():           # early linear sector crossing stands
        if r is None and v<=1.30 or (r is not None and v<r):c,r,flag=k,v,'earlyLIN'
    return c,r,flag
def rel(a,b):return None if a is None or b is None else a/b-1
def main():
    rows=[];unres=[];errs=[]
    pdl=set(json.load(open(SON/'population_lists.json'))['pd_only'])
    for f in sorted(OUT.glob('*.json')):
        r=json.load(open(f))
        if 'error' in r:errs.append((r['name'],r['error']));continue
        t=r['truth'];st=t['status']
        if t['first_class']=='none':
            if st!='reached_rmax':unres.append((r['name'],st));continue
        elif st=='timeout':unres.append((r['name'],st));continue
        lc,lr=lin_first(r['lin']);pc,pr,fl=pred_first(r)
        T=set(t['tie_classes']);Tr=t['first_r']
        lin_miss_kind=lc not in T or (t['first_class']=='none' and lr is not None and lr<=1.30)
        # none/none counts as match
        if t['first_class']=='none' and lc=='none':lin_miss_kind=False
        pred_kind_ok=(pc in T) or (t['first_class']=='none' and pc=='none')
        row=dict(name=r['name'],pop='PD' if r['name'] in pdl else 'other',cal=r['name'] in CAL,truth=t['first_class'],truth_tie=sorted(T),truth_r=Tr,truth_r_type=t['first_type'],
                 lin=lc,lin_r=lr,lin_kind_miss=lin_miss_kind,lin_err=rel(lr,Tr),pred=pc,pred_r=pr,pred_flag=fl,pred_kind_ok=pred_kind_ok,pred_err=rel(pr,Tr),lin_noninv=r['lin'])
        rows.append(row)
    json.dump(dict(rows=rows,unresolved=unres,errors=errs),open(SON/'scores.json','w'),indent=1)
    def summ(rs,title):
        n=len(rs)
        if n==0:print(title,'n=0');return
        tl=sum(x['truth']!='none' for x in rs)
        print(f"\n== {title}: n={n}; truth first loss with loss<=1.30: {tl}, none: {n-tl}; classes: "+str({c:sum(x['truth']==c for x in rs) for c in ('inv','non','bloch','acoustic','none')}))
        lm=sum(x['lin_kind_miss'] for x in rs);print(f"LIN kind/sector misorders: {lm}/{n}")
        le=[abs(x['lin_err']) for x in rs if x['lin_err'] is not None and x['truth']!='none']
        pe=[abs(x['pred_err']) for x in rs if x['pred_err'] is not None and x['truth']!='none']
        for lab,e,k in (('LIN',le,'lin_kind_miss'),('AMP',pe,None)):
            if e:print(f"{lab} load error (truth has loss): median {np.median(e):.4f} mean {np.mean(e):.4f} max {max(e):.4f}; within2% {sum(x<=.02 for x in e)}/{len(e)}; within5% {sum(x<=.05 for x in e)}/{len(e)}")
        print(f"LIN sector correct {n-lm}/{n}; AMP sector correct {sum(x['pred_kind_ok'] for x in rs)}/{n}; AMP FAIL(fallback) {sum(x['pred_flag']=='FAIL->LIN' for x in rs)}")
        ok2=sum(x['pred_kind_ok'] and (x['pred_err'] is not None and abs(x['pred_err'])<=.02 or x['truth']=='none' and x['pred']=='none') for x in rs)
        ok5=sum(x['pred_kind_ok'] and (x['pred_err'] is not None and abs(x['pred_err'])<=.05 or x['truth']=='none' and x['pred']=='none') for x in rs)
        l2=sum((not x['lin_kind_miss']) and (x['lin_err'] is not None and abs(x['lin_err'])<=.02 or x['truth']=='none' and x['lin']=='none') for x in rs)
        l5=sum((not x['lin_kind_miss']) and (x['lin_err'] is not None and abs(x['lin_err'])<=.05 or x['truth']=='none' and x['lin']=='none') for x in rs)
        print(f"sector+load within 2%: AMP {ok2}/{n}  LIN {l2}/{n};  within 5%: AMP {ok5}/{n}  LIN {l5}/{n}")
    ev=[x for x in rows if not x['cal']]
    summ([x for x in ev if x['pop']=='PD'],'PD-only (excl. calibration nets)');summ([x for x in ev if x['pop']=='other'],'others (40 random)');summ(ev,'pooled evaluation');summ([x for x in rows if x['cal']],'calibration (wft,wff,wfd)')
    print('\nunresolved truth:',unres,'\nerrors:',errs)
    print('\nFAILURES (AMP sector wrong or load err>2% or FAIL):')
    for x in rows:
        if (not x['pred_kind_ok']) or x['pred_flag']=='FAIL->LIN' or (x['pred_err'] is not None and abs(x['pred_err'])>.02) or (x['truth']!='none' and x['pred_err'] is None):
            print(f" {x['name']:5s} {x['pop']} cal={x['cal']} truth={x['truth']}{x['truth_tie']} r={x['truth_r']} | LIN {x['lin']} {x['lin_r']} | AMP {x['pred']} {x['pred_r']} {x['pred_flag']}")
if __name__=='__main__':main()
