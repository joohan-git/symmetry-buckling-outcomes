"""Score immutable prospective records; no mechanics, refits, or writes to inputs."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json, hashlib, datetime, itertools, math
from collections import Counter
import numpy as np
from scipy.stats import binomtest, fisher_exact

P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
CLASSES=['fold','sector_change','passage']
KNOWN={'thn','ske','sit','bsn'}
VALID={'reached_rmax','stopped_after_first_loss','fold_passed'}

def interval(k,n):
    if not n:return None
    c=binomtest(int(k),int(n)).proportion_ci(confidence_level=.95,method='exact')
    return [float(c.low),float(c.high)]

def paired(a,b):
    gain=sum(x and not y for x,y in zip(a,b));loss=sum(y and not x for x,y in zip(a,b))
    return dict(gain=gain,loss=loss,p=float(binomtest(gain,gain+loss,.5).pvalue) if gain+loss else 1.,
                accuracy_gain=(sum(a)-sum(b))/len(a) if a else None)

def binary_metrics(target,pred):
    tab=np.zeros((2,3),int)
    for t,p in zip(target,pred):tab[int(t),2 if p is None else int(p)]+=1
    tn,fp,an=map(int,tab[0]);fn,tp,ap=map(int,tab[1]);n=len(target)
    sens=tp/sum(tab[1]) if sum(tab[1]) else None;spec=tn/sum(tab[0]) if sum(tab[0]) else None
    return dict(n=n,correct=tp+tn,accuracy=(tp+tn)/n if n else None,
        accuracy_ci95=interval(tp+tn,n),balanced_accuracy=(sens+spec)/2 if sens is not None and spec is not None else None,
        precision=tp/(tp+fp) if tp+fp else None,precision_ci95=interval(tp,tp+fp),
        recall=sens,recall_ci95=interval(tp,int(sum(tab[1]))),specificity=spec,specificity_ci95=interval(tn,int(sum(tab[0]))),
        confusion=tab.tolist(),rows=['false','true'],columns=['false','true','abstain'],
        tp=tp,fp=fp,tn=tn,fn=fn,abstentions=an+ap,
        fisher_p=float(fisher_exact(tab[:,:2]).pvalue),fisher_excludes_abstentions=bool(an+ap))

def class_metrics(target,pred):
    cols=CLASSES+['abstain'];tab=np.zeros((3,4),int)
    for t,p in zip(target,pred):tab[CLASSES.index(t),cols.index(p)]+=1
    totals=tab.sum(1);correct=int(np.trace(tab[:,:3]));covered=int(tab[:,:3].sum())
    rec=[float(tab[i,i]/n) if n else None for i,n in enumerate(totals)]
    return dict(n=len(target),correct=correct,accuracy=correct/len(target),accuracy_ci95=interval(correct,len(target)),
        confusion=tab.tolist(),rows=CLASSES,columns=cols,recall=dict(zip(CLASSES,rec)),
        recall_ci95={c:interval(int(tab[i,i]),int(totals[i])) for i,c in enumerate(CLASSES)},
        macro_recall=float(np.mean([x for x in rec if x is not None])),coverage=covered,
        coverage_conditional_accuracy=correct/covered if covered else None)

def root_class(r):return 'passage' if r=='none' else ('fold' if r=='inv' else 'sector_change')

def lin_from_c1(p):
    roots={k:v for k,v in p['lin'].items() if v is not None and 0<v<=1.30}
    if not roots:return dict(sector='none',rho=None,class3='passage',ties=['none'])
    sector=min(roots,key=roots.get);rho=roots[sector]
    return dict(sector=sector,rho=rho,class3=root_class(sector),ties=[sector])

def agree(pred,ties):
    if pred is None:return False
    return bool(set(pred)&set(ties))

def c1_scores(rows,assign=None):
    use=[r for r in rows if r['valid'] or assign is not None]
    y=[r['LIN_trust_truth'] if r['valid'] else assign[r['name']] for r in use]
    preds={k:[r['binary_predictions'][k] for r in use] for k in ['C1','irrep','always_trust']}
    stats={k:binary_metrics(y,v) for k,v in preds.items()}
    correct={k:[p is not None and p==t for p,t in zip(v,y)] for k,v in preds.items()}
    pairs={k:paired(correct['C1'],correct[k]) for k in ['irrep','always_trust']}
    m=stats['C1'];gates={
        'accuracy_at_least_0.80':m['accuracy']>=.80,
        'balanced_accuracy_at_least_0.75':m['balanced_accuracy'] is not None and m['balanced_accuracy']>=.75,
        'gain_over_always_at_least_0.10':pairs['always_trust']['accuracy_gain']>=.10-1e-14,
        'gain_over_irrep_at_least_0.05':pairs['irrep']['accuracy_gain']>=.05-1e-14,
        'paired_always_p_below_0.01_and_positive_gain':pairs['always_trust']['p']<.01 and pairs['always_trust']['gain']>pairs['always_trust']['loss'],
        'paired_irrep_p_below_0.01_and_positive_gain':pairs['irrep']['p']<.01 and pairs['irrep']['gain']>pairs['irrep']['loss']}
    return dict(metrics=stats,paired=pairs,gates={k:'PASS' if v else 'FAIL' for k,v in gates.items()},
                primary_metric_gates_pass=all(gates.values()),secondary_fisher_gate='PASS' if m['fisher_p']<.01 else 'FAIL')

def binary_completions(rows):
    cens=[r['name'] for r in rows if not r['valid']];assert len(cens)<=4
    output=[]
    for vals in itertools.product([False,True],repeat=len(cens)):
        assign=dict(zip(cens,vals));output.append(dict(assignment=assign,**c1_scores(rows,assign)))
    gates={k:('PASS' if all(x['gates'][k]=='PASS' for x in output) else
              'FAIL' if all(x['gates'][k]=='FAIL' for x in output) else 'INCONCLUSIVE') for k in output[0]['gates']}
    passes=[r['primary_metric_gates_pass'] for r in output]
    verdict='PASS' if all(passes) else ('FAIL' if not any(passes) else 'INCONCLUSIVE')
    return dict(censored=cens,count=len(output),assignments=output,verdict_by_gate=gates,metric_verdict=verdict,
                secondary_fisher_gate=('PASS' if all(x['secondary_fisher_gate']=='PASS' for x in output) else 'FAIL' if all(x['secondary_fisher_gate']=='FAIL' for x in output) else 'INCONCLUSIVE'))

def pressure(rows,key):
    vals=[]
    for r in rows:
        if not r['valid'] or r['true_rho'] is None:continue
        pred=r['operators'][key]
        if pred['rho'] is None or not agree(pred['ties'],r['true_ties']):continue
        error=pred['rho']/r['true_rho']-1
        vals.append(dict(name=r['name'],predicted_rho=pred['rho'],observed_rho=r['true_rho'],relative_error=error))
    errors=[abs(v['relative_error']) for v in vals]
    return dict(n=len(vals),values=vals,within2=sum(x<=.02 for x in errors),within5=sum(x<=.05 for x in errors),
                median_absolute=float(np.median(errors)) if errors else None,maximum_absolute=max(errors) if errors else None)

def c2_scores(rows,assign=None):
    use=[r for r in rows if r['valid'] or assign is not None]
    y=[r['truth_class3'] if r['valid'] else assign[r['name']] for r in use]
    keys=['C2','irrep','LIN','LIN_C1','pencil']
    preds={k:[r['class_predictions'][k] for r in use] for k in keys}
    stats={k:class_metrics(y,p) for k,p in preds.items()}
    correctness={k:[a==b for a,b in zip(y,p)] for k,p in preds.items()}
    pairs={k:paired(correctness['C2'],correctness[k]) for k in keys[1:]}
    gates={k:('PASS' if pairs[k]['p']<.05 and pairs[k]['gain']>pairs[k]['loss'] else 'FAIL') for k in ['irrep','LIN','LIN_C1']}
    gates.update({c+'_recall_above_half':('INCONCLUSIVE' if v is None else 'PASS' if v>.5 else 'FAIL') for c,v in stats['C2']['recall'].items()})
    return dict(metrics=stats,paired=pairs,transported_historical_criteria_diagnostic=gates,
                diagnostic_all_pass=all(gates[k]=='PASS' for k in ['irrep','LIN',*[c+'_recall_above_half' for c in CLASSES]]))

def c2_completions(rows):
    cens=[r['name'] for r in rows if not r['valid']];out=[]
    for vals in itertools.product(CLASSES,repeat=len(cens)):
        ass=dict(zip(cens,vals));s=c2_scores(rows,ass)
        out.append(dict(assignment=ass,metrics=s['metrics'],paired=s['paired'],diagnostic_gates=s['transported_historical_criteria_diagnostic'],diagnostic_all_pass=s['diagnostic_all_pass']))
    return dict(count=len(out),assignments=out,any_diagnostic_all_pass=any(x['diagnostic_all_pass'] for x in out),
                accuracy_bounds={k:[min(x['metrics'][k]['accuracy'] for x in out),max(x['metrics'][k]['accuracy'] for x in out)] for k in out[0]['metrics']},
                scope='Descriptive three-class completion bounds; no registered C2 prospective completion gate.')

def fold_scores(rows):
    valid=[r for r in rows if r['valid']];truth=[r['observed_first_fold'] for r in valid]
    candidate=[r['fold_candidate'] for r in valid];first=[None if r['C2_status']!='complete' else r['class_predictions']['C2']=='fold' for r in valid]
    events=[]
    for r in rows:
        if r['observed_first_fold'] or r['fold_candidate'] or r['partial_fold_rho'] is not None:
            q=r['fold_candidate_rho'];true=r['true_rho'] if r['valid'] and r['observed_first_fold'] else None
            events.append(dict(name=r['name'],nonblind=r['nonblind'],stratum=r['stratum'],valid_truth=r['valid'],
                candidate_rho=q,final_C2_class=r['class_predictions']['C2'],observed_first_class=r['truth_class3'],
                observed_rho=true,partial_fold_rho=r['partial_fold_rho'],status=r['truth_status'],
                relative_error=q/true-1 if q is not None and true is not None else None,
                candidate_preempted=r['fold_candidate'] is True and r['class_predictions']['C2']=='sector_change'))
    cens=[r['name'] for r in rows if not r['valid']];bounds=[]
    for values in itertools.product([False,True],repeat=len(cens)):
        ass=dict(zip(cens,values));yy=[r['observed_first_fold'] if r['valid'] else ass[r['name']] for r in rows]
        bounds.append(dict(assignment=ass,component=binary_metrics(yy,[r['fold_candidate'] for r in rows]),
                          first_event=binary_metrics(yy,[None if r['C2_status']!='complete' else r['class_predictions']['C2']=='fold' for r in rows])))
    baseline={k:[r['class_predictions'][k]=='fold' for r in valid] for k in ['irrep','LIN','LIN_C1','pencil']}
    correct_first=[p is not None and p==y for p,y in zip(first,truth)]
    correct_candidate=[p is not None and p==y for p,y in zip(candidate,truth)]
    return dict(component_against_first_fold=binary_metrics(truth,candidate),final_first_fold=binary_metrics(truth,first),events=events,
        baselines={k:binary_metrics(truth,v) for k,v in baseline.items()},
        paired_final_first_fold={k:paired(correct_first,[p==y for p,y in zip(v,truth)]) for k,v in baseline.items()},
        paired_component_against_first_fold={k:paired(correct_candidate,[p==y for p,y in zip(v,truth)]) for k,v in baseline.items()},
        observed_valid_folds=[r['name'] for r in valid if r['observed_first_fold']],predicted_final_folds=[r['name'] for r in rows if r['class_predictions']['C2']=='fold'],
        predicted_candidates=[r['name'] for r in rows if r['fold_candidate']],censoring_assignments=bounds,
        registered_gate='INCONCLUSIVE',gate_reason='No separate prospective fold success threshold was registered. Candidate false positives against first-event folds may be preempted; later folds were not followed in those cases.')

def pencil_indicator(rows):
    valid=[r for r in rows if r['valid']];y=[r['true_sector']=='bloch' for r in valid];p=[r['pencil_bloch_below_gamma'] for r in valid]
    cens=[r['name'] for r in rows if not r['valid']];bounds=[]
    for values in itertools.product([False,True],repeat=len(cens)):
        ass=dict(zip(cens,values));yy=[r['true_sector']=='bloch' if r['valid'] else ass[r['name']] for r in rows]
        bounds.append(dict(assignment=ass,metrics=binary_metrics(yy,[r['pencil_bloch_below_gamma'] for r in rows])))
    return dict(metrics=binary_metrics(y,p),predicted_names=[r['name'] for r in rows if r['pencil_bloch_below_gamma']],
        observed_valid_names=[r['name'] for r in valid if r['true_sector']=='bloch'],mismatches=[r['name'] for r in valid if (r['true_sector']=='bloch')!=r['pencil_bloch_below_gamma']],
        tie_membership_metrics=binary_metrics(['bloch' in r['true_ties'] for r in valid],p),censoring_assignments=bounds,
        gate='INCONCLUSIVE',gate_reason='No prospective pencil-indicator success gate registered; Fisher association is descriptive.')

def c2_binary_comparison(rows,own=False,assignment=None):
    use=[r for r in rows if r['valid'] or assignment is not None]
    key='C2_own_LIN' if own else 'C2';target='C2_LIN_trust_truth' if own else 'LIN_trust_truth'
    y=[r[target] if r['valid'] else assignment[r['name']] for r in use]
    pred={k:[r['binary_predictions'][k] for r in use] for k in [key,'irrep','always_trust']}
    correct={k:[p is not None and p==t for p,t in zip(v,y)] for k,v in pred.items()}
    return dict(metrics={k:binary_metrics(y,v) for k,v in pred.items()},
                paired={k:paired(correct[key],correct[k]) for k in ['irrep','always_trust']})

def build_rows():
    check=read(P/'preunseal_verification.json');assert check['all_verified'] and not check['truth_fields_read']
    expected=(P/'preunseal_verification.sha256').read_text().split()[0];assert sha(P/'preunseal_verification.json')==expected
    draw=read(P/'c1_draw.json');assert {x.stem for x in (P/'c1_results').glob('*.json')}==set(draw['order'])
    sealed={x['name']:x['sha256'] for x in read(P/'c2_prospective_seal.json')['files']}
    rows=[];discrepancies=[]
    for name in draw['order']:
        pp=P/'c1_predictions'/f'{name}.json';rp=P/'c1_results'/f'{name}.json';cp=P/'c2_predictions'/f'{name}.json'
        a=read(pp);r=read(rp);c=read(cp);assert sha(pp)==r['prediction_sha256'];assert sha(cp)==sealed[name]
        assert r['start_utc']<a['utc']<r['end_utc']
        t=r.get('truth',{});status=t.get('status',r['status']);valid=status in VALID and r['status']=='complete'
        if t.get('first_class')=='none' and status!='reached_rmax':valid=False
        if r['status']=='complete' and not valid:discrepancies.append(dict(name=name,kind='wrapper_complete_but_protocol_censored',status=status,stored_target=r.get('target')))
        ev=sorted(t.get('events',[]),key=lambda e:e[2]);sector=lambda s:'inv' if s in ['inv','fold'] else 'non' if s=='non' else 'acoustic' if s=='acoustic' else 'bloch'
        if ev:
            first=ev[0];ties=sorted({sector(e[0]) for e in ev if abs(e[1]-first[1])<=2e-5})
            assert ties==t['tie_classes'] and sector(first[0])==t['first_class']
        else:ties=['none'];assert t.get('first_class')=='none'
        lin=lin_from_c1(a);target=lin['sector'] in ties if valid else None
        if valid and target!=r.get('target'):discrepancies.append(dict(name=name,kind='stored_target_vs_protocol_window',stored=r.get('target'),recomputed=target))
        partial_fold=next((float(e[1]) for e in ev if e[0]=='fold'),None)
        observed_fold=valid and t['first_class']=='inv' and partial_fold is not None and abs(partial_fold-t['first_r'])<=2e-5
        if valid and t['first_class']=='inv':assert observed_fold
        inv=c.get('invariant',{});candidate=inv.get('root');candidate=candidate if candidate is not None and 0<candidate<=1.30 else None
        irrep=name in draw['test_nontrivial'];cls=root_class(t.get('first_class','none')) if valid else None
        c2trust=None if c['status']!='complete' else lin['sector'] in c['prediction']['ties']
        c2owntrust=None if c['status']!='complete' else c['LIN_reference']['sector'] in c['prediction']['ties']
        rows.append(dict(name=name,nonblind=name in KNOWN,stratum='nontrivial' if irrep else 'invariant',valid=valid,
            wrapper_status=r['status'],truth_status=status,reached_rho=t.get('reached_r'),true_sector=t.get('first_class'),true_ties=ties,
            true_rho=t.get('first_r') if valid else None,truth_class3=cls,LIN_trust_truth=target,
            C2_LIN_trust_truth=c['LIN_reference']['sector'] in ties if valid else None,
            binary_predictions=dict(C1=a['prediction'],irrep=irrep,always_trust=True,C2=c2trust,C2_own_LIN=c2owntrust),C1_probability=a['probability'],
            class_predictions=dict(C2=c['prediction']['class3'],irrep='sector_change' if irrep else 'fold',LIN=c['LIN_reference']['class3'],LIN_C1=lin['class3'],pencil=c['pencil']['class3']),
            operators=dict(C2=c['prediction'],LIN=c['LIN_reference'],LIN_C1=lin,pencil=c['pencil']),C2_status=c['status'],
            fold_candidate=None if c['status']!='complete' else candidate is not None,fold_candidate_rho=candidate,
            observed_first_fold=bool(observed_fold),partial_fold_rho=partial_fold,pencil_bloch_below_gamma=c['standard_bloch_below_gamma'],
            p_gamma=c['p_gamma'],truth_p_gamma=t.get('p_ref'),cpu=r['cpu'],
            sha256=dict(c1_prediction=sha(pp),c1_outcome=sha(rp),c2_prediction=sha(cp))))
    return rows,discrepancies

def main():
    rows,discrepancies=build_rows();groups={'all40':rows,'blind36':[r for r in rows if not r['nonblind']],'known4':[r for r in rows if r['nonblind']]}
    output={}
    for name,rr in groups.items():
        valid=[r for r in rr if r['valid']];comp=binary_completions(rr);c1=c1_scores(rr)
        coverage=sum(r['valid'] for r in rows)>=36
        verdict=comp['metric_verdict'] if coverage else 'INCONCLUSIVE'
        c1.update(censoring_completions=comp,registered_trial=name=='all40',verdict=verdict,
            coverage_gate='PASS' if coverage else 'INCONCLUSIVE',coverage_gate_scope='36/40 full trial, not rescaled to subsets',
            all_predictions_available_gate='PASS',censored_count_at_most_four_gate='PASS',
            stratum_scores={s:c1_scores([r for r in rr if r['stratum']==s]) for s in ['invariant','nontrivial']})
        c2=c2_scores(rr);c2.update(censoring_completions=c2_completions(rr),
            prospective_registered_verdict='INCONCLUSIVE',reason='Protocol registers a retrospective PD-only success gate only; no prospective omnibus gate.',
            pressure_errors={k:pressure(rr,k) for k in ['C2','LIN','LIN_C1','pencil']},
            stratum_scores={s:c2_scores([r for r in rr if r['stratum']==s]) for s in ['invariant','nontrivial']},
            binary_same_C1_target={k:binary_metrics([r['LIN_trust_truth'] for r in valid],[r['binary_predictions'][k] for r in valid]) for k in ['C2','irrep','always_trust']},
            binary_own_LIN_target={k:binary_metrics([r['C2_LIN_trust_truth'] for r in valid],[r['binary_predictions'][k] for r in valid]) for k in ['C2_own_LIN','irrep','always_trust']})
        c2['binary_same_C1_comparison']=c2_binary_comparison(rr)
        c2['binary_own_LIN_comparison']=c2_binary_comparison(rr,own=True)
        cens=[r['name'] for r in rr if not r['valid']]
        c2['binary_descriptive_completions']=[dict(assignment=dict(zip(cens,v)),
            same_C1=c2_binary_comparison(rr,assignment=dict(zip(cens,v))),
            own_LIN=c2_binary_comparison(rr,own=True,assignment=dict(zip(cens,v)))) for v in itertools.product([False,True],repeat=len(cens))]
        sectors={}
        for key in ['C2','LIN','LIN_C1','pencil']:
            exact=sum(agree(r['operators'][key]['ties'],r['true_ties']) for r in valid)
            merge=lambda x:'Gamma_acoustic' if x in ['non','acoustic'] else x
            merged=sum(agree([merge(x) for x in r['operators'][key]['ties']],[merge(x) for x in r['true_ties']]) for r in valid)
            sectors[key]=dict(correct=exact,merged=merged,n=len(valid),sector_plus_2percent=pressure(rr,key)['within2'])
        output[name]=dict(total=len(rr),valid=len(valid),censored=[r['name'] for r in rr if not r['valid']],
            observed_classes=dict(Counter(r['truth_class3'] for r in valid)),C1=c1,C2=c2,
            fold_component=fold_scores(rr),pencil_indicator=pencil_indicator(rr),sector_scores=sectors)
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),preunseal_check_sha256=sha(P/'preunseal_verification.json'),
        conventions_sha256=sha(P/'scoring_conventions.md'),protocols={x:sha(P/f'protocol_{x}.md') for x in ['c1','c2']},
        no_refit=True,no_new_thresholds=True,known_nonblind=sorted(KNOWN),rows=rows,discrepancies=discrepancies,populations=output,
        C2_registered_retrospective_verdict='FAIL' if not read(P/'c2_old_scores.json')['retrospective_gate_pass'] else 'PASS',
        baseline_convention='C2 primary LIN is its sealed LIN_reference; LIN_C1 also reports the original C1 root comparator. C2 secondary binary scores show both targets explicitly.',
        LIN_sector_differences=[r['name'] for r in rows if r['operators']['LIN']['sector']!=r['operators']['LIN_C1']['sector']],
        cpu_core_hours=sum(r['cpu'] for r in rows)/3600)
    (P/'c1c2_scores.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (P/'c1c2_scores.sha256').write_text(sha(P/'c1c2_scores.json')+'  c1c2_scores.json\n')
    for g,v in output.items():
        print(g,'valid',v['valid'],'C1',v['C1']['verdict'],{k:(m['correct'],m['n']) for k,m in v['C1']['metrics'].items()},'paired',v['C1']['paired'])
        print('C2',{k:(m['correct'],m['n']) for k,m in v['C2']['metrics'].items()},'folds',v['fold_component']['observed_valid_folds'],'pencil misses',v['pencil_indicator']['mismatches'])
    print('Discrepancies',discrepancies)

if __name__=='__main__':main()
