from f1_env import *
from f1_seal import seal
from computations.validation.beam_validation import ConsistentFrame
import collections,traceback
def project(fr,V):
    U=la.orth(V.real);coords=fr.frac%1;PV=np.zeros_like(U);ops=fr.operations()
    for R,t,Q in ops:
        target=(coords@R.T+t)%1;delta=target[:,None]-coords[None,:];delta-=np.rint(delta)
        dist=la.norm(delta,axis=2);ix=np.argmin(dist,axis=1)
        assert dist[np.arange(len(ix)),ix].max()<1e-6 and len(set(ix))==len(ix)
        v=U.reshape(-1,6,U.shape[1]);w=np.zeros_like(v)
        w[ix,:3]=np.einsum('ij,njk->nik',Q,v[:,:3]);w[ix,3:]=np.linalg.det(Q)*np.einsum('ij,njk->nik',Q,v[:,3:]);w[:,:3]-=w[:,:3].mean(axis=0)
        PV+=w.reshape(U.shape)/len(ops)
    D=U.T@PV;return la.eigvalsh((D+D.T)/2),la.norm(PV-U@D)/max(la.norm(PV),1e-30)
def run():
    verify('f1_stage2_seal.json');rows=read(H/'f1_labels.json');repairs=[]
    for r in rows:
        if 'periodic box' not in r.get('label_error',''):continue
        n=r['name'];fr=ConsistentFrame(n,.02,2,hydrate(graph(n)));pre=fr.prestress('stress');ev,V=fr.eigen([0,0,0],16,True);use=ev<=ev[0]*(1+1e-6)
        vals,closure=project(fr,V[:,use]);r['prior_label_error']=r.pop('label_error');r.pop('traceback',None)
        r.update(kind='Gamma_optical_or_tied_Bloch',projector_eigenvalues=vals.tolist(),projector_closure=float(closure),label_source='div2 Reynolds; periodic-distance repair')
        r['irrep']='nontrivial' if max(vals)<1e-8 else 'invariant' if min(vals)>1-1e-8 and closure<1e-7 else 'mixed_or_unresolved'
        repairs.append({'name':n,'irrep':r['irrep']})
    dump('f1_labels_v2.json',rows,True);dump('f1_label_repair.json',{'reason':'KDTree rejects 1.0 produced by negative roundoff modulo 1; exact periodic distance fixes representation only. No draw change. nch has null stored micro pressure; hjm graph mismatch remains unresolved.','repairs':repairs,'irreps':dict(collections.Counter(r['irrep'] for r in rows))},True)
    seal('f1_stage2_repair_seal.json',source_paths()+[H/'f1_labels_v2.json',H/'f1_label_repair.json',H/'f1_stage2_seal.json',H/'f1_draw_seal.json'])
    print(read(H/'f1_label_repair.json')['irreps'])
if __name__=='__main__':
    seal('f1_label_repair_input_seal.json',[H/'f1_labels_repair.py',H/'f1_stage2_seal.json',H/'f1_draw_seal.json']);run()
