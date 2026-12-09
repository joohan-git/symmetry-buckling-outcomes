"""Terminal C4 extraction/scoring and parameter-free figure data."""
from c4_common import *
import csv
from scipy.stats import spearmanr

def observe(path):
    rows=path.get('rows',[])
    if not rows:return dict(complete=False,reason=path.get('status','missing_rows'),minimum=None,dip=None)
    folds=[e for e in path.get('events',[]) if e.get('type')=='fold' and e.get('r') is not None]
    fold=min(folds,key=lambda e:e['amp']) if folds else None
    stop=None;kind=None;width=None
    for i in range(1,len(rows)):
        if fold is not None and rows[i-1]['amp']>=fold['amp'] and rows[i-1]['tr']<0<=rows[i]['tr']:
            stop=i;kind='recovered';width=abs(rows[i]['r']-rows[i-1]['r']);break
        if rows[i]['r']>=1.30 and rows[i-1]['r']<1.30:
            stop=i;kind='reached_window';width=abs(rows[i]['r']-rows[i-1]['r']);break
    selected=rows if stop is None else rows[:stop+1]
    endpoint=path.get('c4_endpoint')
    if endpoint and stop is not None and endpoint['kind']==kind:selected=rows[:stop]+[endpoint['row']]
    valid=all(r.get('res',0)<=1e-9 and r['sym_defect']<=1e-6 for r in selected)
    complete=stop is not None and valid
    minimum=min(float(r['inv']) for r in selected);ix=int(np.argmin([r['inv'] for r in selected]));neigh=selected[max(0,ix-1):min(len(selected),ix+2)]
    if complete and kind=='recovered':
        recovery=float(endpoint['row']['r']) if endpoint else min(rows[stop-1]['r'],rows[stop]['r'])
        dip=float(fold['r']-recovery)
    elif complete and fold is None:dip=0.
    else:dip=None
    lower=0. if fold is None else max(0.,float(fold['r'])-min(r['r'] for r in selected if r['amp']>=fold['amp']))
    return dict(complete=complete,reason=kind if complete else 'invalid_branch' if not valid else path.get('status','truncated'),minimum=minimum,minimum_bound=None if complete else '<=',
        minimum_index=ix,minimum_neighborhood=[dict(rho=r['r'],amplitude=r['amp'],stiffness=r['inv']) for r in neigh],
        fold_rho=None if fold is None else fold['r'],dip=dip,dip_lower_bound=lower if dip is None else None,
        endpoint_bracket_width=width,endpoint_refined=bool(endpoint),used_rows=len(selected),total_rows=len(rows))

def metrics(records,group,threshold=True):
    paired=[r for r in records if r['prediction_valid'] and r['observation']['complete']]
    observed=[r for r in records if r['observation']['complete']]
    x=np.array([r['predicted_minimum'] for r in paired]);y=np.array([r['observation']['minimum'] for r in paired]);sign=lambda a:np.where(a>1e-6,1,np.where(a< -1e-6,-1,0))
    if len(x)>=2 and len(set(x))>1 and len(set(y))>1:rank=spearmanr(x,y);rs,p=float(rank.statistic),float(rank.pvalue)
    else:rs=p=None
    e=abs(np.log10(np.maximum(abs(x),1e-6)/np.maximum(abs(y),1e-6))) if len(x) else np.array([])
    median=float(np.median(e)) if len(e) else None;q90=float(np.quantile(e,.9,method='linear')) if len(e) else None
    signs=float(np.mean(sign(x)==sign(y))) if len(x) else None
    neg=int(sum(y< -1e-6));pos=int(sum(y>1e-6));need=(58,5) if group=='historical' else (10,2)
    coverage=len(x)>=need[0] and neg>=need[1] and pos>=need[1]
    gates=dict(coverage='PASS' if coverage else 'INCONCLUSIVE',rank='PASS' if rs is not None and rs>=.8 and p<.01 else 'FAIL',
        median_log_error='PASS' if median is not None and median<=np.log10(2) else 'FAIL',p90_log_error='PASS' if q90 is not None and q90<=1 else 'FAIL',sign_agreement='PASS' if signs is not None and signs>=.9 else 'FAIL')
    verdict='INCONCLUSIVE' if not coverage else 'PASS' if all(g=='PASS' for g in gates.values()) else 'FAIL'
    dips=[r for r in paired if r['predicted_dip'] is not None and r['observation']['dip'] is not None]
    dx=np.array([r['predicted_dip'] for r in dips]);dy=np.array([r['observation']['dip'] for r in dips]);de=abs(np.log10(np.maximum(dx,1e-6)/np.maximum(dy,1e-6)))
    dr=spearmanr(dx,dy) if len(dips)>1 and len(set(dx))>1 and len(set(dy))>1 else None
    fe=[r['predicted_fold']/r['observation']['fold_rho']-1 for r in paired if r['predicted_fold'] is not None and r['observation']['fold_rho'] is not None]
    return dict(total=len(records),observed_complete=len(observed),paired=len(paired),observed_negative=neg,observed_positive=pos,
        rank=rs,rank_p=p,median_absolute_log10_error=median,p90_absolute_log10_error=q90,sign_agreement=signs,
        gates=gates if threshold else None,verdict=verdict if threshold else 'DESCRIPTIVE SUBSET',
        dip_secondary=dict(n=len(dips),rank=None if dr is None else dr.statistic,p=None if dr is None else dr.pvalue,median_absolute_log10_error=None if not len(de) else np.median(de)),
        fold_pressure_secondary=dict(n=len(fe),median_absolute=None if not fe else np.median(np.abs(fe)),maximum_absolute=None if not fe else max(abs(v) for v in fe),within5=sum(abs(v)<=.05 for v in fe)))

def run():
    verify();state=read(P/'c4_runtime.json');assert state['stage'] in ['paths_complete','budget_stopped'],'Do not score a live partial sequence'
    start=time.process_time();wall=time.monotonic();ACTIVE.update(start_cpu=start,start_wall=wall,used=used_cpu(),stage='scoring',name='terminal');guard()
    inp=read(P/'c4_inputs.json');seal=read(P/'c4_prediction_seal.json');assert sha(P/'c4_prediction_seal.json')==(P/'c4_prediction_seal.sha256').read_text().split()[0]
    for r in seal['files']:assert sha(P/r['file'])==r['sha256']
    for r in inp['prospective_path_inputs']:assert sha(P/r['file'])==r['sha256'],r['file']
    for r in inp['protected']:assert sha(P/r['file'])==r['sha256'],r['file']
    disclosure=read(P/'disclosures.json');flags={r['name']:r for r in disclosure['rows']};records=[]
    for item in inp['polynomial_inputs']:
        group=item['group'];n=item['name'];predfile=P/'c4_predictions'/group/(n+'.json');pred=read(predfile);source=P/('c4_diagnostics' if group=='historical' else 'c1_paths')/(n+'.json')
        if source.exists():path=read(source)
        else:
            commit=P/'c4_checkpoints'/f'{n}.commit.json'
            if commit.exists():source=commit.parent/read(commit)['output'];path=read(source)
            else:path=dict(status='not_run_budget')
        obs=observe(path);obspath=P/'c4_observations'/group/(n+'.json');save(obspath,dict(name=n,group=group,source=source.relative_to(P),source_sha256=sha(source) if source.exists() else None,observable=obs))
        q=pred.get('prediction',{});valid=pred['status']=='complete';fold=q.get('fold');row=dict(name=n,group=group,prediction_valid=valid,predicted_minimum=q.get('minimum') if valid else None,
            predicted_dip=q.get('dip') if valid else None,predicted_fold=fold.get('rho') if valid and fold else None,prediction_status=pred['status'],
            known=flags.get(n,{}).get('known'),time_sealed=flags.get(n,{}).get('time_sealed'),observation=obs,prediction_sha256=sha(predfile),observation_sha256=sha(obspath))
        records.append(row)
    scores={g:metrics([r for r in records if r['group']==g],g) for g in ['historical','prospective']}
    scores['prospective_nominal_blind']=metrics([r for r in records if r['group']=='prospective' and not r['known']],'prospective',False)
    scores['prospective_time_sealed']=metrics([r for r in records if r['group']=='prospective' and r['time_sealed']],'prospective',False)
    out=dict(utc=utc(),protocol_sha256=sha(P/'protocol_c4.md'),prediction_seal_sha256=sha(P/'c4_prediction_seal.json'),post_unsealing=True,populations=scores,rows=records)
    save(P/'c4_scores.json',out);(P/'c4_scores.sha256').write_text(sha(P/'c4_scores.json')+'  c4_scores.json\n',encoding='utf8')
    f=P/'c4_figure_data.csv'
    with f.open('w',newline='',encoding='utf8') as stream:
        cols=['name','group','known','time_sealed','prediction_status','predicted_minimum','observed_minimum','observation_complete','observation_status','minimum_bound','predicted_dip','observed_dip','observed_dip_lower_bound','predicted_fold','observed_fold','prediction_sha256','observation_sha256']
        w=csv.DictWriter(stream,fieldnames=cols);w.writeheader()
        for r in records:
            v={k:r[k] for k in cols if k in r};o=r['observation'];v.update(observed_minimum=o['minimum'],observation_complete=o['complete'],observation_status=o['reason'],minimum_bound=o.get('minimum_bound'),observed_dip=o['dip'],observed_dip_lower_bound=o.get('dip_lower_bound'),observed_fold=o.get('fold_rho'));w.writerow(v)
    ACTIVE.clear();cost(dict(stage='scoring',name='terminal',cpu=time.process_time()-start,wall=time.monotonic()-wall,status='scored',utc=utc()))
    print(json.dumps(plain(scores),indent=2),flush=True)
if __name__=='__main__':run()
