"""8-cubed grid plus continuous Bloch refinement, unchanged element model."""
from refined_search_common import *
from scipy.optimize import minimize
from bloch_scalar_3 import representatives
import time

EXCLUDE=.025/4
CENSOR=.027/4

def scan(f,old):
    start=time.time(); f.prestress('stress')
    from refined_search_fast_bloch import install
    assembly_check=install(f)
    points=representatives(f,8)
    grid=sorted([(float(f.eigen(k,1)[0]),np.asarray(k)) for k in points],key=lambda x:x[0])
    scale=grid[0][0]; trials=[(v,k,'grid') for v,k in grid]
    seeds=[np.asarray(old['micro']['k'])]
    seeds += [k for v,k in grid if la.norm(k-np.rint(k))>1e-9][:6]
    n=np.asarray(old['LE']['direction']); k=f.A@n; k=k/la.norm(k)*.012
    seeds.append(k)
    opts=[]
    def objective(k):
        q=np.asarray(k)-np.rint(k)
        if la.norm(q)<EXCLUDE: return 1e3+(EXCLUDE-la.norm(q))*1e3
        return float(f.eigen(q,1)[0])/scale
    for seed in seeds:
        if la.norm(seed-np.rint(seed))<EXCLUDE: continue
        initial=float(f.eigen(seed,1)[0]); trials.append((initial,seed,'seed'))
        opt=minimize(objective,seed,method='Nelder-Mead',options={'maxiter':220,'xatol':5e-7,'fatol':2e-10})
        q=opt.x-np.rint(opt.x); val=float(f.eigen(q,1)[0])
        opts.append(dict(seed=seed,k=q,load=val,nit=opt.nit,success=bool(opt.success),origin_distance=float(la.norm(q))))
        if la.norm(q)>=EXCLUDE: trials.append((val,q,'refined'))
    best=min(trials,key=lambda x:x[0]); q=best[1]-np.rint(best[1]); near=0<la.norm(q)<CENSOR
    mu=dict(load=best[0],k=q.tolist(),grid=8,points=len(grid),near_excluded_origin=bool(near),gamma_optical=float(f.eigen([0,0,0],1)[0]))
    newclass=classify(old['PD_pressure_pV'],old['LE'],mu)
    return dict(name=old['name'],r=old['r_over_each_parent_length'],old_class=old['class_pressure_pV'],new_class=newclass,
                old_micro=old['micro'],micro=mu,lambda_mu=None if near else best[0]*old['p0'],
                sampled_micro_upper_pressure=best[0]*old['p0'],lambda_PD=old['lambda_PD_pressure'],lambda_LE=old['lambda_LE_pressure'],
                micro_relative_change=best[0]/old['micro']['load']-1,
                minimum_root_over_PD=None if old['PD_pressure_pV']['load'] is None else best[0]/old['PD_pressure_pV']['load'],
                grid_samples=[dict(k=k,load=v) for v,k in grid],refinements=opts,
                preload_pressure_relative_change=float((-np.trace(f.pre['stress'])/3)/old['p0']-1),
                graph_sha256=graph(old['name'])['graph_sha256'],cached_assembly_root_relative_errors=assembly_check,seconds=time.time()-start)

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--chunk',type=int,default=0); ap.add_argument('--chunks',type=int,default=1)
    ap.add_argument('--aggregate',action='store_true'); args=ap.parse_args()
    rows=atlas_rows(); pd=sorted({x['name'] for x in rows if x['class_pressure_pV'].startswith('PD-only')})
    eligible=sorted(set.intersection(*[{x['name'] for x in rows if x['r_over_each_parent_length']==r and x['class_pressure_pV']=='PD+LE'} for r in RADII]))
    controls=sorted(np.random.default_rng(120026).choice(eligible,40,replace=False).tolist())
    jobs=[(n,r,'PD-only union' if n in pd else 'PD+LE control') for n in pd+controls for r in RADII]
    results=[]; start=time.time()
    for idx,(name,r,group) in enumerate(jobs):
        if not args.aggregate and idx%args.chunks!=args.chunk: continue
        target=DEST/'bloch'/f'refined_search_{name}_{r:.2f}.json'
        if target.exists(): result=read(target)
        else:
            assert not args.aggregate, str(target)
            result=scan(frame(name,r),raw(name,r)); result['group']=group; save(target,result)
        if args.aggregate:
            checked=DEST/'threshold_checks'/f'refined_search_{name}_{r:.2f}.json'
            if checked.exists():
                diagnostic=read(checked)
                if diagnostic['relative_LE_change']<0:
                    result=dict(result,grid_class_before_acoustic_check=result['new_class'],
                                new_class=diagnostic['refined_class'],LE_update=diagnostic['refined_LE'],
                                lambda_LE=diagnostic['new_lambda_LE'],acoustic_check=diagnostic)
        results.append(result)
        print('bloch',idx+1,len(jobs),name,r,result['old_class'],result['new_class'],format(result['seconds'], ".2f"),flush=True)
    if args.chunks>1 and not args.aggregate: return
    out=dict(model=raw('cco',.02)['model'],grid=8,full_grid_points=512,exclude_radius=EXCLUDE,censor_radius=CENSOR,
             wavevector_units='fractional reciprocal coordinates, Euclidean distance after nearest-integer wrapping',
             pdonly_union=pd,control_seed=120026,control_eligible=eligible,controls=controls,n_rows=len(results),rows=results,
             method='All symmetry/time-reversal representatives of 8x8x8 grid including optical Gamma; generalized first positive instability root, followed by Nelder-Mead from six lowest non-Gamma grid points, old minimum and small-k LE direction. Old/grid seeds retained. Same raw-root classifier and quarter-sized near-Gamma censor. Near-Gamma minima >0.1% below old LE trigger exact acoustic-limit checks; lower refined LE replaces the missed direction.',
             class_changes=[x for x in results if x['old_class']!=x['new_class']],
             acoustic_material_changes=[dict(name=x['name'],r=x['r'],relative_LE_change=x['acoustic_check']['relative_LE_change'],
                                                old_lambda_LE=x['acoustic_check']['old_lambda_LE'],new_lambda_LE=x['lambda_LE'])
                                         for x in results if 'acoustic_check' in x and x['acoustic_check']['relative_LE_change']<-1e-6],
             summary={str(r):dict(pdonly_old=sum(x['r']==r and x['old_class'].startswith('PD-only') for x in results),
                 pdonly_stay=sum(x['r']==r and x['old_class'].startswith('PD-only') and x['new_class'].startswith('PD-only') for x in results),
                 control_stay=sum(x['r']==r and x['group']=='PD+LE control' and x['new_class']=='PD+LE' for x in results)) for r in RADII},
             certification='Numerical grid/local convergence check, not interval-certified global minimization.',threadpools=POOLS,
             compute_seconds_sum=sum(x['seconds'] for x in results),aggregation_seconds=time.time()-start)
    publish('refined_search_bloch_pdonly.json',out)
    print('DONE',out['summary'],flush=True)

if __name__=='__main__': main()
