from f1_env import *
from f1_seal import seal
from computations.validation.beam_validation import ConsistentFrame
from scipy.spatial import cKDTree
import traceback,collections,gc
def projector(fr,V):
    U=la.orth(V.real);coords=fr.frac%1;tree=cKDTree(coords,boxsize=1.0);PV=np.zeros_like(U)
    ops=fr.operations();maps=[]
    for R,t,Q in ops:
        dd,ix=tree.query((coords@R.T+t)%1)
        assert max(dd)<1e-6 and len(set(ix))==len(ix), 'Ambiguous symmetry permutation'
        assert la.norm(Q.T@Q-np.eye(3))<1e-6
        v=U.reshape(-1,6,U.shape[1]);w=np.zeros_like(v)
        w[ix,:3]=np.einsum('ij,njk->nik',Q,v[:,:3]);w[ix,3:]=np.linalg.det(Q)*np.einsum('ij,njk->nik',Q,v[:,3:]);w[:,:3]-=w[:,:3].mean(axis=0)
        PV+=w.reshape(U.shape)/len(ops)
    D=U.T@PV;vals=la.eigvalsh((D+D.T)/2);closure=la.norm(PV-U@D)/max(la.norm(PV),1e-30)
    return vals,closure,len(ops)
def run():
    verify('f1_stage1_seal.json');stop,peak=guard('labels');t=time.perf_counter();cpu=time.process_time()
    rows=[r.copy() for r in read(P/'data/atlas_sym/refined_search_rows.json') if r['r_over_each_parent_length']==.02]
    # Stored refined wavevectors are available for this subset only. No later atlas substituted.
    stored={x['name']:x['micro'] for x in read(P/'code_release/computations/atlas/bloch_checks.json')['rows'] if x['r']==.02}
    for j,r in enumerate(rows):
        n=r['name'];c=r['class_pressure_pV'];r.update(irrep='unresolved',kind=c)
        if c.startswith('PD-only') or c=='PD+LE':
            f=r['invariant_fraction'];r['irrep']='invariant' if f>1-1e-8 else 'nontrivial' if f<1e-8 else 'unresolved'
            r['kind']='homogeneous' if c.startswith('PD-only') else 'homogeneous_acoustic_tie'
            r['label_source']='stored homogeneous strain projector; no new solve'
        else:
            try:
                fr=ConsistentFrame(n,.02,2,hydrate(graph(n)));pre=fr.prestress('stress');p0=-np.trace(pre['stress'])/3
                ev,V=fr.eigen([0,0,0],count=16,vectors=True);p=ev*p0;pm=r['lambda_micro_pressure'];r['Gamma_optical_pressure']=float(p[0]);r['micro_Gamma_ratio']=float(p[0]/pm)
                if p[0]>pm*(1+1e-6):
                    r.update(irrep='nontrivial',kind='Bloch',label_source='stored micro load below newly computed matched div2 Gamma; translation character')
                elif abs(p[0]/pm-1)<1e-6:
                    cluster=p<=p[0]*(1+1e-6);assert sum(cluster)<16
                    vals,closure,order=projector(fr,V[:,cluster]);r.update(projector_eigenvalues=vals.tolist(),projector_closure=closure,group_order=order,kind='Gamma_optical_or_tied_Bloch',label_source='div2 optical critical cluster Reynolds projection')
                    r['irrep']='nontrivial' if max(vals)<1e-8 else 'invariant' if min(vals)>1-1e-8 and closure<1e-7 else 'mixed_or_unresolved'
                else:raise ValueError('Gamma lies below stored micro load: '+str(p[0]/pm))
                del fr,V;gc.collect()
            except Exception as e:r.update(label_error=repr(e),traceback=traceback.format_exc())
        if n in stored:r['stored_micro_k']=stored[n]['k'];r['stored_micro_detail']=stored[n]
        dump('f1_labels_partial.json',rows[:j+1])
        if j%25==0:print(j+1,n,r['irrep'],flush=True)
    dump('f1_labels.json',rows,True)
    summary={'n':len(rows),'kinds':dict(collections.Counter(r['kind'] for r in rows)),'irreps':dict(collections.Counter(r['irrep'] for r in rows)),'errors':[r['name'] for r in rows if 'label_error' in r],'seconds':time.perf_counter()-t,'cpu_seconds':time.process_time()-cpu,'peak_RSS':peak[0]}
    dump('f1_labels_summary.json',summary,True);stop.set();print(summary,flush=True)
    seal('f1_stage2_seal.json',source_paths()+[H/'f1_stage1_seal.json',H/'f1_labels.json',H/'f1_labels_summary.json',H/'f1_graph_manifest.json',P/'data/atlas_sym/refined_search_rows.json',P/'code_release/computations/atlas/bloch_checks.json']+list(H.glob('f1_graph_*.json')))
if __name__=='__main__':run()
