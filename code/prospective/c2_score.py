"""Join sealed C2 predictions to OLD outcomes only. C1 truths are never read."""
from c2_engine_rule import read,save,sha,OUT,utc
from collections import Counter
import numpy as np
from scipy.stats import binomtest,fisher_exact
D=OUT/'[project path omitted]'
def joined():
    inputs=read(OUT/'c2_inputs.json')
    for label,sub in [('prospective','c2_predictions'),('old','c2_old_predictions')]:
        seal=read(OUT/f'c2_{label}_seal.json');assert len(seal['files'])==len(inputs[label])
        for r in seal['files']:assert sha(OUT/sub/f"{r['name']}.json")==r['sha256']
    result=[]
    for r in read(D/'derived.json')['rows']:
        n=r['name'];c=read(OUT/'c2_old_predictions'/f'{n}.json');truth='passage' if r['truth']=='none' else ('fold' if r['truth']=='inv' else 'sector_change')
        lin='passage' if r['lin_r'] is None or r['lin_r']>1.3 else ('fold' if r['lin']=='inv' else 'sector_change')
        irrep='fold' if r['irrep']=='invariant' else 'sector_change'
        predictions=dict(C2=c['prediction']['class3'],irrep=irrep,LIN=lin,pencil=c['pencil']['class3'])
        result.append(dict(name=n,cohort=r['pop'],irrep=r['irrep'],truth=truth,true_sector=r['truth'],true_ties=r['tie'],true_rho=r['truth_r'],LIN_sector=r['lin'],LIN_rho=r['lin_r'],LIN_trust_truth=r['correct'],predictions=predictions,
            C2_sector=c['prediction']['sector'],C2_rho=c['prediction']['rho'],C2_ties=c['prediction']['ties'],C2_status=c['status'],pencil_sector=c['pencil']['sector'],pencil_rho=c['pencil']['rho'],pencil_ties=c['pencil']['ties'],bloch_below_gamma=c['standard_bloch_below_gamma'],n=c['n']))
    return result
CLASSES=['fold','sector_change','passage']
def accuracy(rows,key,weights=None):
    w=np.ones(len(rows)) if weights is None else np.asarray(weights)
    return float(sum(ww*(r['predictions'][key]==r['truth']) for r,ww in zip(rows,w))/sum(w))
def matrix(rows,key):
    cols=CLASSES+['abstain'];a=np.zeros((3,4),int)
    for r in rows:a[CLASSES.index(r['truth']),cols.index(r['predictions'][key])]+=1
    denom=a.sum(1);rec=np.divide(a[np.arange(3),np.arange(3)],denom,out=np.zeros(3,float),where=denom>0)
    covered=int(a[:,:3].sum());correct=int(np.trace(a[:,:3]))
    return dict(n=len(rows),accuracy=accuracy(rows,key),confusion=a.tolist(),rows=CLASSES,columns=cols,recall=rec.tolist(),macro_recall=float(rec[denom>0].mean()),correct=correct,covered=covered,coverage_conditional_accuracy=correct/covered if covered else None)
def mcnemar(rows,baseline):
    c=[r['predictions']['C2']==r['truth'] for r in rows];b=[r['predictions'][baseline]==r['truth'] for r in rows]
    gain=sum(x and not y for x,y in zip(c,b));loss=sum(y and not x for x,y in zip(c,b));p=float(binomtest(gain,gain+loss,.5).pvalue) if gain+loss else 1.
    return dict(gain=gain,loss=loss,p=p)
def binary(rows):
    out={}
    for key in ['C2','always_trust_LIN','irrep']:
        correct=0;tp=fp=tn=fn=abstain=0
        for r in rows:
            if key=='always_trust_LIN':pred=True
            elif key=='irrep':pred=r['irrep']=='nontrivial'
            elif r['C2_status']!='complete':abstain+=1;continue
            else:pred=r['LIN_sector'] in r['C2_ties'] and r['C2_sector']!='none'
            target=r['LIN_trust_truth'];correct+=pred==target;tp+=pred and target;fp+=pred and not target;tn+=(not pred) and not target;fn+=(not pred) and target
        out[key]=dict(correct=int(correct),n=len(rows),accuracy=correct/len(rows),tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),abstentions=abstain)
    return out
def pressure(rows,key):
    ev=[]
    for r in rows:
        if r['true_rho'] is None:continue
        if key=='LIN':pred_ties=[r['LIN_sector']];rho=r['LIN_rho']
        else:pred_ties=r[key+'_ties'];rho=r[key+'_rho']
        if set(pred_ties)&set(r['true_ties']) and rho is not None:ev.append(dict(name=r['name'],relative_error=rho/r['true_rho']-1))
    vals=np.array([abs(r['relative_error']) for r in ev])
    return dict(n=len(ev),within5=int(sum(vals<=.05)),median_abs=float(np.median(vals)) if len(vals) else None,max_abs=float(max(vals)) if len(vals) else None,values=ev)
def main():
    rows=joined();PD=[r for r in rows if r['cohort']=='PD'];other=[r for r in rows if r['cohort']=='other']
    groups=dict(all=rows,PD=PD,comparison=other,atlas_invariant=[r for r in rows if r['irrep']=='invariant'],atlas_nontrivial=[r for r in rows if r['irrep']=='nontrivial'])
    stats={g:{k:matrix(rr,k) for k in ['C2','irrep','LIN','pencil']} for g,rr in groups.items()}
    paired={g:{k:mcnemar(rr,k) for k in ['irrep','LIN','pencil']} for g,rr in groups.items()}
    passes=all(paired['PD'][k]['gain']>paired['PD'][k]['loss'] and paired['PD'][k]['p']<.05 for k in ['irrep','LIN']) and all(v>.5 for v in stats['PD']['C2']['recall'])
    families=[['sta','stb','stc','std','ste'],['vcv','vcx','vcy'],['wfs','wfu','wfy']]
    cluster={}
    for g,rr in [('all',rows),('PD',PD)]:
        weights=[]
        for r in rr:
            fam=next((set(f) for f in families if r['name'] in f),{r['name']});size=sum(x['name'] in fam for x in rr);weights.append(1/size)
        cluster[g]=dict(equal_family_weight={k:accuracy(rr,k,weights) for k in ['C2','irrep','LIN','pencil']},
            leave_one_family_out={','.join(f):{k:accuracy([r for r in rr if r['name'] not in f],k) for k in ['C2','irrep','LIN','pencil']} for f in families})
    below=[r['name'] for r in rows if r['bloch_below_gamma']];target=[r['name'] for r in other if r['true_sector']=='bloch']
    exact_sectors={}
    for key in ['C2','pencil','LIN']:
        correct=merged=0
        for r in rows:
            pred_ties=[r['LIN_sector']] if key=='LIN' else r[key+'_ties']
            if r['truth']=='passage':good=pred_ties==['none'];mgood=good
            else:
                good=bool(set(pred_ties)&set(r['true_ties']));mapping=lambda x:'homogeneous_breaking' if x in ['non','acoustic'] else x
                mgood=bool({mapping(x) for x in pred_ties}&{mapping(x) for x in r['true_ties']})
            correct+=good;merged+=mgood
        exact_sectors[key]=dict(original_tie_aware=correct,homogeneous_merged=merged,n=len(rows))
    selection=[]
    for cls in CLASSES:
        pool=[r for r in PD if r['truth']==cls];good=[r for r in pool if r['predictions']['C2']==cls];pick=min(good or pool,key=lambda r:(r['n'],r['name']))
        selection.append(dict(name=pick['name'],historical_class=cls,C2_prediction=pick['predictions']['C2'],C2_correct=pick in good,n=pick['n'],prospective=False))
    result=dict(utc=utc(),protocol_sha256=sha(OUT/'protocol_c2.md'),prospective_seal_sha256=sha(OUT/'c2_prospective_seal.json'),old_seal_sha256=sha(OUT/'c2_old_seal.json'),rows=rows,statistics=stats,paired=paired,retrospective_gate_pass=passes,binary={g:binary(rr) for g,rr in groups.items()},pressure_errors={g:{k:pressure(rr,k) for k in ['C2','LIN','pencil']} for g,rr in [('all',rows),('PD',PD),('comparison',other)]},family_sensitivity=cluster,
        bloch_pencil_check=dict(below_gamma=below,comparison_Bloch=target,mismatches=sorted(set(below)^set(target))),sector_scores=exact_sectors,fig3_selection=selection,
        prospective_scored=False,coverage=dict(complete=sum(r['C2_status']=='complete' for r in rows),total=len(rows)))
    save(OUT/'c2_old_scores.json',result)
    p=OUT/'c2_fig3_selection.json'
    if not p.exists():save(p,dict(utc=utc(),protocol_sha256=sha(OUT/'protocol_c2.md'),old_prediction_seal=sha(OUT/'c2_old_seal.json'),cases=selection))
    (OUT/'c2_fig3_selection.sha256').write_text(sha(p)+'  '+p.name+'\n',encoding='utf8')
    print('C2 old-net scores',json_line(stats['PD']),'gate',passes,'selected',selection,flush=True)
def json_line(x):
    import json
    return json.dumps({k:(v['correct'],v['n']) for k,v in x.items()})
if __name__=='__main__':main()
