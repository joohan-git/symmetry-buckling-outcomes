"""Registered C5 scoring, with exact per-gate censoring completion bounds."""
from c5_common import *
import csv,itertools,math
from scipy.stats import binomtest,fisher_exact,spearmanr
from c4_score import observe
CLASSES=['fold','sector_change','passage']

def observed(path):
    rows=path.get('rows',[]);valid=[]
    for r in rows:
        if r.get('res',0)>1e-9 or r.get('sym_defect',0)>1e-6:break
        valid.append(r)
    lastamp=valid[-1]['amp'] if valid else -1
    events=sorted([e for e in path.get('events',[]) if 'r' in e and e.get('amp',float('inf'))<=lastamp and e.get('residual',0)<=1e-9 and (e.get('type') in ['inv','fold','non','acoustic'] or e.get('type','').startswith('k:'))],key=lambda e:e['amp'])
    first=events[0] if events else None
    cls='fold' if first and first['type'] in ['inv','fold'] else 'sector_change' if first else 'passage' if valid and (valid[-1]['r']>=1.30 or path.get('c5_endpoint',{}).get('kind')=='reached_window') else None
    copy=dict(path)
    if 'c5_endpoint' in copy:copy['c4_endpoint']=copy['c5_endpoint']
    obs=observe(copy)
    return dict(class3=cls,first=first,continuous=obs,invariant_only=bool(cls=='fold' and not any(e['type']=='fold' for e in events)))

def paired(p,b,y):
    w=sum(x==z and q!=z for x,q,z in zip(p,b,y));l=sum(x!=z and q==z for x,q,z in zip(p,b,y));pv=float(binomtest(w,w+l,.5).pvalue) if w+l else 1.
    return dict(wins=w,losses=l,p=pv,correct=sum(x==z for x,z in zip(p,y)),baseline_correct=sum(x==z for x,z in zip(b,y)),passes=w>l and pv<.05)
def complete_gate(values):return 'PASS' if all(values) else 'FAIL' if not any(values) else 'INCONCLUSIVE'
def paired_bounds(rows,baseline):
    good=[r for r in rows if r['observed'] is not None];a=paired([r['prediction'] for r in good],[r[baseline] for r in good],[r['observed'] for r in good]);states={(a['wins'],a['losses'])}
    for r in rows:
        if r['observed'] is not None:continue
        adds={(int(r['prediction']==y and r[baseline]!=y),int(r['prediction']!=y and r[baseline]==y)) for y in CLASSES};states={(w+dw,l+dl) for w,l in states for dw,dl in adds}
    ps=[float(binomtest(w,w+l,.5).pvalue) if w+l else 1. for w,l in states];flags=[w>l and pv<.05 for (w,l),pv in zip(states,ps)]
    return dict(complete_cases=a,completion_states=sorted(states),p_range=[min(ps),max(ps)],correct_difference_range=[min(w-l for w,l in states),max(w-l for w,l in states)],gate=complete_gate(flags))
def recall_bounds(rows,label):
    a=[r for r in rows if r['observed']==label];states={(sum(r['prediction']==label for r in a),len(a))}
    for r in rows:
        if r['observed'] is not None:continue
        states=states|{(tp+int(r['prediction']==label),n+1) for tp,n in states}
    flags=[n>0 and tp/n>.5 for tp,n in states];vals=[tp/n for tp,n in states if n]
    return dict(complete_correct=sum(r['prediction']==label for r in a),complete_total=len(a),completion_states=sorted(states),range=[min(vals),max(vals)] if vals else [None,None],gate=complete_gate(flags))

def score_rows(rows,quota_met=True):
    good=[r for r in rows if r['observed'] is not None];conf=[[sum(r['observed']==y and r['prediction']==p for r in good) for p in CLASSES+['abstain']] for y in CLASSES]
    cmp={b:paired_bounds(rows,b) for b in ['irrep','always_change']};rec={c:recall_bounds(rows,c) for c in ['fold','passage']};coverage=quota_met and len(rows)==40 and len(good)>=32 and sum(r['observed']=='fold' for r in good)>=3 and sum(r['observed']=='passage' for r in good)>=5
    gates={**{k:v['gate'] for k,v in cmp.items()},**{k+'_recall':v['gate'] for k,v in rec.items()}};verdict='INCONCLUSIVE' if not coverage else 'PASS' if all(v=='PASS' for v in gates.values()) else 'FAIL' if any(v=='FAIL' for v in gates.values()) else 'INCONCLUSIVE'
    tab=[[sum((r['prediction']=='fold')==p and (r['observed']=='fold')==y for r in good) for y in [True,False]] for p in [True,False]]
    return dict(total=len(rows),valid=len(good),censored=len(rows)-len(good),confusion=conf,accuracy={k:dict(correct=sum(r[k]==r['observed'] for r in good),n=len(good)) for k in ['prediction','irrep','always_change']},paired=cmp,recalls=rec,coverage='PASS' if coverage else 'INCONCLUSIVE',gates=gates,verdict=verdict,fold_fisher_table=tab,fold_fisher_p=float(fisher_exact(tab)[1]))

def secondary(rows):
    good=[r for r in rows if r['continuous_prediction_complete'] and r['continuous']['complete']];x=np.array([r['predicted_minimum'] for r in good]);y=np.array([r['continuous']['minimum'] for r in good]);neg=int(sum(y< -1e-6));pos=int(sum(y>1e-6));cov=len(good)>=math.ceil(.8*len(rows)) and neg>=5 and pos>=5
    rs=spearmanr(x,y) if len(x)>1 and len(set(x))>1 and len(set(y))>1 else None;rank=None if rs is None else float(rs.statistic);pv=None if rs is None else float(rs.pvalue);e=abs(np.log10(np.maximum(abs(x),1e-6)/np.maximum(abs(y),1e-6)))
    med=float(np.median(e)) if len(e) else None;q90=float(np.quantile(e,.9)) if len(e) else None;sg=lambda v:np.where(v>1e-6,1,np.where(v< -1e-6,-1,0));sa=float(np.mean(sg(x)==sg(y))) if len(x) else None
    gates=dict(rank='PASS' if rank is not None and rank>=.8 and pv<.01 else 'FAIL',median_log_error='PASS' if med is not None and med<=np.log10(2) else 'FAIL',p90_log_error='PASS' if q90 is not None and q90<=1 else 'FAIL',sign_agreement='PASS' if sa is not None and sa>=.9 else 'FAIL')
    return dict(paired=len(good),observed_negative=neg,observed_positive=pos,rank=rank,p=pv,median_absolute_log10_error=med,p90_absolute_log10_error=q90,sign_agreement=sa,coverage='PASS' if cov else 'INCONCLUSIVE',gates=gates,verdict='INCONCLUSIVE' if not cov else 'PASS' if all(v=='PASS' for v in gates.values()) else 'FAIL')

def run():
    verify();seal=read(P/'c5_prediction_seal.json');assert sha(P/'c5_prediction_seal.json')==(P/'c5_prediction_seal.sha256').read_text().split()[0]
    for f in seal['files']:assert sha(P/f['file'])==f['sha256']
    draw=read(P/'c5_draw.json');rows=[]
    for n in draw['order']:
        p=read(P/'c5_predictions'/f'{n}.json');f=P/'c5_truths'/f'{n}.json';path=read(f) if f.exists() else dict(status='not_run_budget')
        if f.exists():assert path['start_utc']>seal['utc'],'Temporal seal violated: '+n
        if not f.exists():
            cp=P/'c5_checkpoints'/f'{n}.commit.json';sp=P/'c5_truth_started'/f'{n}.json'
            if cp.exists() and sp.exists():
                path=read(cp.parent/read(cp)['output']);path['status']='partial_budget_stop';assert read(sp)['start_utc']>seal['utc']
        o=observed(path);fold=p.get('fold');err=None
        if fold and o['continuous'].get('fold_rho'):err=fold['r']/o['continuous']['fold_rho']-1
        rows.append(dict(name=n,irrep='fold' if draw['metadata'][n]['irrep']=='invariant' else 'sector_change',always_change='sector_change',prediction=p.get('class3','abstain'),observed=o['class3'],truth_status=path['status'],invariant_only=o['invariant_only'],continuous=o['continuous'],continuous_prediction_complete=p.get('continuous_complete',False),predicted_minimum=p.get('minimum'),predicted_dip=p.get('dip'),predicted_fold=fold.get('r') if fold else None,fold_relative_error=err,prediction_sha256=sha(P/'c5_predictions'/f'{n}.json'),truth_sha256=sha(f) if f.exists() else None))
    out=dict(utc=utc(),protocol_sha256=sha(P/'protocol_c5.md'),prediction_seal_sha256=sha(P/'c5_prediction_seal.json'),primary=score_rows(rows,draw['quota_met']),secondary=secondary(rows),rows=rows)
    save(P/'c5_scores.json',out);(P/'c5_scores.sha256').write_text(sha(P/'c5_scores.json')+'  c5_scores.json\n')
    cols=['name','prediction','observed','truth_status','predicted_minimum','observed_minimum','continuous_complete','predicted_fold','observed_fold','fold_relative_error','predicted_dip','observed_dip']
    with (P/'c5_figure_data.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:
            v={k:r.get(k) for k in cols};v.update(observed_minimum=r['continuous'].get('minimum'),continuous_complete=r['continuous']['complete'],observed_fold=r['continuous'].get('fold_rho'),observed_dip=r['continuous'].get('dip'));w.writerow(v)
    print('C5 PRIMARY',out['primary']['verdict'],'SECONDARY',out['secondary']['verdict'],flush=True)

if __name__=='__main__':run()
