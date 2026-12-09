'Fit exactly one pre-specified ridge logistic rule on the 111 check rows.\nOnly old training outcomes and linear metadata are read. No test truth is read.\n'
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import json, hashlib, re, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest, fisher_exact
O=Path(__file__).resolve().parent; P=O.parents[1]; F=P/'261203-free-crystal-law/source'; S=P/'261204-prebuckling-drag/source'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(n,x): (O/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
def features(lin,cosang,irrep,order):
    roots=sorted(lin.values()); first=roots[0] if roots else 1.6
    censored=len(roots)<2; second=roots[1] if not censored else 1.6
    gap=max(0.,second/first-1)
    return [float(irrep=='nontrivial'),float(np.log10(max(gap,1e-6))),float(np.log10(max(abs(cosang),1e-6))),float(np.log2(order)),float(censored)]
def geo_signature(g):
    # Include signed axis permutations that preserve the stored lattice metric.
    A=np.around(np.array(g['A'])@np.array(g['A']).T,8).tolist();pts0=np.array(g['frac']); versions=[]
    transforms=[]
    for perm in itertools.permutations(range(3)):
      for signs in itertools.product([-1,1],repeat=3):
        R=np.eye(3)[list(perm)]*np.array(signs)[:,None]
        if np.allclose(R@A@R.T,A,atol=1e-8,rtol=0):transforms.append(R)
    for R in transforms:
      pts=pts0@R.T
      for origin in pts:
        z=pts-origin;flo=np.floor(z+1e-8).astype(int);z=np.around(z-flo,8)
        order=sorted(range(len(z)),key=lambda i:tuple(z[i]));rank={i:j for j,i in enumerate(order)}
        edges=[]
        for i,j,sh in g['edges']:
            sh=np.array(sh)@R.T+flo[j]-flo[i];a=(rank[i],rank[j],*map(int,sh));b=(rank[j],rank[i],*map(int,-sh));edges.append(min(a,b))
        versions.append(json.dumps([A,z[order].tolist(),sorted(edges)],separators=(',',':')))
    return hashlib.sha256(min(versions).encode()).hexdigest()
def main():
    rows=read(O/'check.json')['L2']['rows'];labels={r['name']:r for r in read(F/'f1_labels_v4.json')}
    X=[]; y=[];training=[]
    for r in rows:
        n=r['name'];raw=read(S/'census'/f'{n}.json');lin=raw['lin'];p=S/'repair'/f'lin_{n}.json'
        if p.exists():lin=read(p)['new']
        x=features(lin,raw['cosang'],r['irrep'],labels[n]['point_group_order']);X.append(x);y.append(int(r['correct']))
        training.append(dict(name=n,features=x,target=int(r['correct'])))
    X=np.array(X);y=np.array(y);mu=X.mean(0);sd=X.std(0);sd[sd==0]=1;Z=(X-mu)/sd;Z=np.c_[np.ones(len(Z)),Z]
    def fun(w):
        z=Z@w;loss=np.logaddexp(0,z).sum()-y@z+.5*(w[1:]@w[1:]);grad=Z.T@(expit(z)-y)+np.r_[0,w[1:]]
        return loss,grad
    opt=minimize(fun,np.zeros(Z.shape[1]),jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':2000});w=opt.x;prob=expit(Z@w);pred=prob>=.5
    assert np.max(abs(fun(w)[1]))<1e-6
    for t,p,q in zip(training,prob,pred):t.update(probability=float(p),prediction=bool(q))
    model=dict(family='ridge logistic; unweighted summed log loss + 0.5*sum(nonintercept_beta^2)',threshold=.5,feature_names=['atlas_nontrivial','log10_sector_gap_clipped_1e-6','log10_abs_invariant_load_overlap_clipped_1e-6','log2_point_group_order','second_root_censored_at_1.6'],mean=mu.tolist(),sd=sd.tolist(),beta=w.tolist(),alpha=.02,training_n=len(rows),training_correct=int(sum(pred==y)),training_always_correct=int(sum(y)),training_irrep_correct=int(sum((X[:,0]==1)==y)),gradient_max=float(np.max(abs(fun(w)[1]))),optimizer_message=str(opt.message))
    save('c1_model.json',model);save('c1_training.json',training)
    # Inventory all source graphs, purely geometrical, without mechanical solves.
    graphs={};groups={}
    for p in sorted(F.glob('f1_graph_*.json')):
        if not re.fullmatch(r'f1_graph_[a-z]{3}',p.stem):continue
        g=read(p);n=g['name'];sig=geo_signature(g);graphs[n]=dict(signature=sig,n=6*(g['nodes']+3*len(g['edges']))+3)
        groups.setdefault(sig,[]).append(n)
    census={p.stem for p in (S/'census').glob('*.json')}
    prior={m.group(1) for p in F.glob('f1_path*.json') if (m:=re.search(r'_([a-z]{3})_d[248](?:\D|$)',p.stem))}
    exclusions=census|prior;excluded_sigs={graphs[n]['signature'] for n in exclusions if n in graphs}
    candidates={n for n,g in graphs.items() if n in labels and g['n']<=1500 and n not in exclusions and g['signature'] not in excluded_sigs}
    # One alphabetically first representative per exact embedding family.
    pool=sorted(min(n for n in names if n in candidates) for names in groups.values() if any(n in candidates for n in names))
    inv=[n for n in pool if labels[n]['irrep']=='invariant'];non=[n for n in pool if labels[n]['irrep']=='nontrivial']
    seed_text='Paper C C1 prospective crystal-only validation 2026-12-07 version 1';seed=int(hashlib.sha256(seed_text.encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed);pick_i=[str(n) for n in rng.permutation(inv)[:20]];pick_n=[str(n) for n in rng.permutation(non)[:20]]
    assert len(pick_i)==len(pick_n)==20,(len(inv),len(non))
    order=[z for pair in zip(pick_i,pick_n) for z in pair]
    save('c1_draw.json',dict(seed_text=seed_text,seed=seed,eligible_invariant=inv,eligible_nontrivial=non,n_pool=len(pool),test_invariant=pick_i,test_nontrivial=pick_n,order=order,excluded_census=sorted(census),excluded_prior_path_names=sorted(prior),graph_metadata={n:graphs[n] for n in order}))
    # Sensitivity analysis retains the frozen 111-net primary score.
    check=read(O/'check.json');ev=check['L2']['rows'];evnames={r['name'] for r in ev};dups=[ns for ns in groups.values() if len(set(ns)&evnames)>1]
    unique=[r for r in ev if r['name']==min(n for n in groups[graphs[r['name']]['signature']] if n in evnames)]
    def contrast(rr):
        a=[r for r in rr if r['pop']=='PD'];b=[r for r in rr if r['pop']=='other'];table=[[sum(r['correct'] for r in a),sum(not r['correct'] for r in a)],[sum(r['correct'] for r in b),sum(not r['correct'] for r in b)]]
        return dict(n=len(rr),table=table,p=float(fisher_exact(table)[1]))
    save('c1_population_check.json',dict(signature_scope='same lattice Gram matrix, metric-preserving signed axis permutations, fractional origin shift, node relabeling, undirected edge orientation; not arbitrary lattice basis/isomorphism',graph_count=len(graphs),all_duplicate_groups=[ns for ns in groups.values() if len(ns)>1],evaluation_duplicate_groups=dups,original=contrast(ev),deduplicated=contrast(unique),missing_case_bounds=dict(PD=[26/75,29/75],other=[36/40,37/40]),test_pool=len(pool)))
    print(json.dumps(model,indent=2));print('DRAW',order,'eligible',len(inv),len(non),'duplicates',dups)
if __name__=='__main__':main()
