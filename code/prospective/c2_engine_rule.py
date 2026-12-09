"""Frozen C2 reference-state calculation. Never reads nonlinear outcomes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,time,json,hashlib,datetime,math,gc
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from numpy.polynomial import Polynomial as Poly
import psutil
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    return x
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(plain(x),indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def guard():
    p=psutil.Process();rss=p.memory_info().rss
    if rss>2*2**30 or psutil.virtual_memory().available<2*2**30:raise MemoryError('C2 memory guard')
    return rss
def load_engine():
    sys.path.insert(0,str(OUT/'c2_engine'))
    import vf_env as env
    env.SCR=OUT/'c2_cache'
    for k,n in {'K08_S1_WORK':'s1','K08_CACHE':'cache','K08_OUTPUT':'cache','NUMBA_CACHE_DIR':'numba'}.items():
        os.environ[k]=str(env.SCR/n);(env.SCR/n).mkdir(parents=True,exist_ok=True)
    import vf_model as vm, predictor as pr, vf_path as vp
    return env,vm,pr,vp
def sym(A):return (A+A.conj().T)/2
def whiten(A,L):
    X=la.solve_triangular(L,A,lower=True,check_finite=False)
    return sym(la.solve_triangular(L,X.conj().T,lower=True,check_finite=False).conj().T)
def real_roots(c):
    c=np.array(c,float)
    while len(c)>1 and abs(c[-1])<1e-13*max(np.max(abs(c)),1e-30):c=c[:-1]
    if len(c)<=1:return []
    return sorted(float(z.real) for z in np.polynomial.polynomial.polyroots(c) if abs(z.imag)<1e-7*max(1,abs(z.real)))
def quadratic_roots(mu,nu):
    mu=np.asarray(mu);nu=np.asarray(nu);roots=np.full(mu.shape,np.inf)
    linear=abs(nu)<1e-13;ix=linear&(mu<0);roots[ix]=-1/mu[ix]
    discr=mu*mu-4*nu;ix=(~linear)&(discr>=0)
    sq=np.sqrt(np.maximum(discr[ix],0));q=-.5*(mu[ix]+np.where(mu[ix]>=0,1.,-1.)*sq)
    a=q/nu[ix];b=np.divide(1.,q,out=np.full_like(q,np.inf),where=abs(q)>1e-30)
    roots[ix]=np.minimum(np.where(a>0,a,np.inf),np.where(b>0,b,np.inf))
    return roots
def drift(A1,A2):
    mu,V=la.eigh(sym(A1),check_finite=False);nu=np.real(np.einsum('ij,ij->j',V.conj(),A2@V))
    i=0
    while i<len(mu):
        j=i+1
        while j<len(mu) and abs(mu[j]-mu[i])<=1e-6*max(1,abs(mu[i]),abs(mu[j])):j+=1
        if j-i>1:nu[i:j]=la.eigvalsh(sym(V[:,i:j].conj().T@A2@V[:,i:j]),check_finite=False);mu[i:j]=np.mean(mu[i:j])
        i=j
    rr=quadratic_roots(mu,nu);j=int(np.argmin(rr))
    return dict(root=float(rr[j]),mu=float(mu[j]),nu=float(nu[j]),linear_root=float(-1/mu[0]) if mu[0]<0 else np.inf,
                lowest_drift=float(mu[0]),modes=len(mu),candidates=sorted(float(v) for v in rr if 0<v<=1.6)[:20])
def volume_terms(m,x,p):
    from nonlinear_frame import volume_terms as vt
    v,g,H,F=vt(x[-6:],m.f.basis,m.f.volume)
    out=np.zeros(m.n);out[-6:]=p*g
    mat=np.zeros((m.n,m.n));mat[-6:,-6:]=p*H
    return out,mat
def norm_direction(m,b):
    z=m.element_displacements(b);L=m.length
    return max(float(np.max(la.norm(z[:,6:9]-z[:,:3],axis=1)/L)),float(np.max(abs(z[:,3:6]))),float(np.max(abs(z[:,9:12]))),float(np.max(abs(b[-6:]))),1e-30)
def energy_reduction(m,p,a,phi,K,S,step_factor=1.):
    l,H=volume_terms(m,np.zeros(m.n),p);c0=la.cho_factor(K)
    h=float(-phi@l/S);u=a-h*phi
    def samples(b):
        eps=float(np.clip(2e-4/norm_direction(m,b),1e-5,.02))*step_factor
        kp=m.evaluate(eps*b,0.)[2];km=m.evaluate(-eps*b,0.)[2]
        return (kp-km)/(2*eps),(kp+km-2*K)/eps**2,eps
    Tq,Dqq,hq=samples(phi);Tu,Duu,hu=samples(u)
    tq=Tq@phi;tu=Tu@u;tqu=.5*(Tq@u+Tu@phi)
    cubic=[u@tu,phi@tu,phi@tqu,phi@tq]
    fourth=[u@Duu@u,phi@Duu@u,.5*(phi@Duu@phi+u@Dqq@u),u@Dqq@phi,phi@Dqq@phi]
    Vq=(volume_terms(m,phi,p)[1]-H);Vu=(volume_terms(m,u,p)[1]-H)
    vol3=[u@Vu@u,phi@Vu@u,phi@Vq@u,phi@Vq@phi]
    E=np.zeros((5,5));E[2,0]=.5;E[0,2]=.5*(u@K@u)/S
    E[1,1]=phi@l/S;E[0,2]+=u@l/S
    for j in range(4):E[j,3-j]+=math.comb(3,j)*cubic[j]/(6*S)
    E[2,1]+=.5*(phi@H@phi)/S;E[1,2]+=phi@H@u/S;E[0,3]+=.5*(u@H@u)/S
    for j in range(5):E[j,4-j]+=math.comb(4,j)*fourth[j]/(24*S)
    for j in range(4):E[j,4-j]+=math.comb(3,j)*vol3[j]/(6*S)
    # f2 coefficients, indexed by q degree; rho degree is 2-j.
    f=[.5*tu+H@u,tqu+H@phi,.5*tq]
    inv=[la.cho_solve(c0,v)-phi*(phi@v)/S for v in f]
    for i in range(3):
        for j in range(3):E[i+j,4-i-j]-=.5*(f[i]@inv[j])/S
    return E,dict(load_coupling=h,cubic=float(cubic[3]/S),quartic_raw=float(fourth[4]/S),quartic_condensed=float(24*E[4,0]),
                  step_phi=hq,step_u=hu,geometry_phi=norm_direction(m,phi),geometry_u=norm_direction(m,u))
def invariant_branch(E):
    R=np.array([i*E[i] for i in range(1,5)])
    d,c,b,a=[Poly(v) for v in R]
    disc=18*a*b*c*d-4*b**3*d+b*b*c*c-4*a*c**3-27*a*a*d*d
    candidates=[]
    for r in real_roots(disc.coef):
        if 1e-8<r<=1.30:
            coef=np.array([Poly(row)(r) for row in R]);der=np.array([i*coef[i] for i in range(1,4)])
            for q in real_roots(der):
                residual=abs(np.polynomial.polynomial.polyval(q,coef));scale=max(1.,np.sum(abs(coef)*np.maximum(1,abs(q))**np.arange(4)))
                if residual<1e-7*scale:candidates.append((r,q))
    candidates.sort();qprev=0.;last=0.;path=[dict(rho=0.,q=0.,stiffness=float(R[1,0]))]
    def stable_at(r,previous):
        coef=np.array([Poly(row)(r) for row in R]);rr=real_roots(coef)
        stable=[q for q in rr if np.polynomial.polynomial.polyval(q,np.array([i*coef[i] for i in range(1,4)]))>0]
        if not stable:raise ArithmeticError('No connected stable reduced-energy root')
        q=min(stable,key=lambda x:abs(x-previous));stiff=np.polynomial.polynomial.polyval(q,np.array([i*coef[i] for i in range(1,4)]))
        return q,float(stiff)
    for endpoint,qfold in candidates+[(1.30,np.nan)]:
        stop=endpoint-1e-8 if np.isfinite(qfold) else endpoint
        if stop<last:continue
        for r in np.linspace(last,stop,max(2,int(math.ceil((stop-last)/.0025))+1))[1:]:
            qprev,stiff=stable_at(float(r),qprev)
            if len(path)==1 or r-path[-1]['rho']>=.01 or r==stop:path.append(dict(rho=float(r),q=qprev,stiffness=stiff))
        last=stop
        if np.isfinite(qfold) and abs(qprev-qfold)<.003*max(1,abs(qfold)):
            return dict(root=endpoint,q=qfold,path=path,candidates=candidates,kind='fold')
    return dict(root=np.inf,q=qprev,path=path,candidates=candidates,kind='passage')
def path_derivatives(m,p,a,K,ke0,h):
    fp,Kp,dp=m.evaluate(h*a,h*p)[1:];fm,Km,dm=m.evaluate(-h*a,-h*p)[1:]
    b=-la.cho_solve(la.cho_factor(K),(fp+fm)/(2*h*h))
    _,_,kp,ep=m.evaluate(h*a+h*h*b,h*p);_,_,km,em=m.evaluate(-h*a+h*h*b,-h*p)
    return b,(Kp-Km)/(2*h),(kp+km-2*K)/(2*h*h),(dp['ke']-dm['ke'])/(2*h),(ep['ke']+em['ke']-2*ke0)/(2*h*h)
def acoustic_drifts(m,e0,e1,e2):
    h=5e-4;C0=m.c9(e0);Cp=m.c9(e0+h*e1+h*h*e2);Cm=m.c9(e0-h*e1+h*h*e2)
    C1=(Cp-Cm)/(2*h);C2=(Cp+Cm-2*C0)/(2*h*h)
    def at(N):
        N=np.atleast_2d(N);Q=[np.einsum('ijkl,nj,nl->nik',C,N,N) for C in (C0,C1,C2)]
        L=np.linalg.cholesky(Q[0]);Li=np.linalg.inv(L);A1=Li@Q[1]@Li.transpose(0,2,1);A2=Li@Q[2]@Li.transpose(0,2,1)
        mu,V=np.linalg.eigh((A1+A1.transpose(0,2,1))/2);nu=np.einsum('nij,nij->nj',V,A2@V)
        deg=np.where(np.any(abs(np.diff(mu,axis=1))<=1e-6*np.maximum(1,np.maximum(abs(mu[:,:-1]),abs(mu[:,1:]))),axis=1))[0]
        rr=quadratic_roots(mu,nu);best=rr.min(1)
        for i in deg:best[i]=drift(A1[i],A2[i])['root']
        return best,A1,A2
    th=np.arccos(np.linspace(1,0,60));ph=np.linspace(0,2*np.pi,120,endpoint=False);TH,PH=np.meshgrid(th,ph,indexing='ij')
    N=np.c_[(np.sin(TH)*np.cos(PH)).ravel(),(np.sin(TH)*np.sin(PH)).ravel(),np.cos(TH).ravel()]
    roots,_,_=at(N);ix=int(np.argmin(roots));best=float(roots[ix]);n=N[ix];step=.03
    if np.isfinite(best):
        for _ in range(40):
            u=np.cross(n,[1,0,0] if abs(n[0])<.9 else [0,1,0]);u/=la.norm(u);v=np.cross(n,u);tt=np.linspace(-step,step,9)
            cand=(n+tt[:,None,None]*u+tt[None,:,None]*v).reshape(-1,3);cand/=la.norm(cand,axis=1)[:,None]
            rr,_,_=at(cand);j=int(np.argmin(rr))
            if rr[j]<best:best=float(rr[j]);n=cand[j]
            step*=.6
    rr,A1,A2=at(n);out=drift(A1[0],A2[0]);out['direction']=n.tolist();out['root']=best
    return out
def acoustic_first(m,ke0,ke1,stop):
    last=0.;root=np.inf
    stop=min(stop+2e-5,1.30)
    grid=list(np.arange(.025,stop,.025))+[stop]
    for r in grid:
        val=m.acoustic(ke0+r*ke1,refine=False)[0]
        if val<=0:
            # Angular refinement can move the zero before the coarse bracket.
            lo=last
            while lo>0 and m.acoustic(ke0+lo*ke1,refine=True)[0]<=0:lo=max(0.,lo-.025)
            root=float(brentq(lambda x:m.acoustic(ke0+x*ke1,refine=True)[0],lo,r,xtol=1e-8));break
        last=r
    if not np.isfinite(root):
        val=m.acoustic(ke0+stop*ke1,refine=True)[0]
        if val<=0:root=float(brentq(lambda x:m.acoustic(ke0+x*ke1,refine=True)[0],0.,stop,xtol=1e-8))
    return root
def classify(candidates):
    finite={k:float(v) for k,v in candidates.items() if v is not None and np.isfinite(v) and 0<v<=1.30}
    if not finite:return dict(class3='passage',sector='none',rho=None,ties=['none'])
    r=min(finite.values());ties=sorted(k for k,v in finite.items() if abs(v-r)<=2e-5);sector=min(finite,key=finite.get)
    return dict(class3='fold' if sector=='inv' else 'sector_change',sector=sector,rho=r,ties=ties)

def compute(name,metadata):
    env,vm,pr,vp=load_engine();start=time.process_time();guard();base=OUT/'c2_checkpoints'/name;base.mkdir(parents=True,exist_ok=True)
    if metadata['n']>2200:raise MemoryError('Reference dimension >2200 deferred before dense assembly under 2 GiB policy')
    m=vm.Frame(name,4,'sym');m.setup_symmetry();p=float(m.linear(8)[0][0]);K=m.evaluate(np.zeros(m.n),0.)[2];ke0=m.f.Ke.copy();L=la.cholesky(K,lower=True)
    l,H=volume_terms(m,np.zeros(m.n),p);a=-la.cho_solve((L,True),l);S=float(a@K@a)
    prep=base/'reference.json'
    if prep.exists():extra=read(prep)['extra_k'];kinfo=read(prep)['crit_k_scan']
    else:
        extra,kinfo=pr.crit_k(m);save(prep,dict(name=name,extra_k=extra,crit_k_scan=kinfo,p_gamma=p,n=m.n,utc=utc()))
    ks=vp.HALF+extra;guard()
    arrfile=base/'derivatives.npz';infofile=base/'derivatives.json'
    if arrfile.exists() and infofile.exists():
        arrays=np.load(arrfile);K1=arrays['K1'];K2=arrays['K2'];e1=arrays['e1'];e2=arrays['e2'];b=arrays['b'];E=arrays['E'];info=read(infofile)
    else:
        if m.Ui.shape[1]:
            w,V=la.eigh(sym(m.Ui.T@m.Hlin@m.Ui));inds=np.where(abs(w-w[-1])<=1e-6*max(abs(w[-1]),1e-30))[0];basis=m.Ui@V[:,inds]
            phi=basis@(basis.T@K@a)
            if phi@K@phi<1e-24*S:phi=basis[:,0]
            phi*=np.sqrt(S/(phi@K@phi))
            if phi@l>0:phi=-phi
            Eb,ib=energy_reduction(m,p,a,phi,K,S,1.);E,info=energy_reduction(m,p,a,phi,K,S,.5)
            info['energy_coefficient_difference']=float(np.max(abs(E-Eb))/max(np.max(abs(E)),1e-6));info['primary_step_coefficients']=ib
        else:E=np.zeros((5,5));info=dict(no_invariant_sector=True,energy_coefficient_difference=0.)
        bb,K1b,K2b,e1b,e2b=path_derivatives(m,p,a,K,ke0,1e-3);b,K1,K2,e1,e2=path_derivatives(m,p,a,K,ke0,5e-4)
        W=whiten(K2,L);info['K2_difference']=float(la.norm(whiten(K2-K2b,L))/max(la.norm(W),1e-6))
        info['K1_difference']=float(la.norm(whiten(K1-K1b,L))/max(la.norm(whiten(K1,L)),1e-6))
        info['path_second_norm_ratio']=float(np.sqrt(max(0,b@K@b)/S));info['K1_vs_pencil']=float(la.norm(whiten(K1+p*m.Hlin,L))/la.norm(whiten(p*m.Hlin,L)))
        tmp=base/'derivatives.tmp.npz';np.savez_compressed(tmp,K1=K1,K2=K2,e1=e1,e2=e2,b=b,E=E);tmp.replace(arrfile);save(infofile,info)
        del K1b,K2b,e1b,e2b,bb,W;gc.collect()
    guard();invariant=invariant_branch(E) if not info.get('no_invariant_sector') else dict(root=np.inf,kind='absent',path=[])
    sectors={};pencil={};linear={}
    for label,U in [('inv',m.Ui),('non',m.Un)]:
        if not U.shape[1]:continue
        sectors[label]=drift(U.T@K1@U,U.T@K2@U)
        top=float(la.eigvalsh(sym(p*U.T@m.Hlin@U),subset_by_index=[U.shape[1]-1,U.shape[1]-1])[0]);pencil[label]=1/top if top>0 else np.inf
        linear[label]=sectors[label]['linear_root']
    bcache=base/'bloch.json';bs=read(bcache) if bcache.exists() else {}
    for k in ks:
        key=','.join(f'{v:.12g}' for v in k)
        if key in bs:continue
        guard();A0=m.f.assemble(ke0,k).toarray();Lb=la.cholesky(sym(A0),lower=True)
        A1=whiten(m.f.assemble(e1,k).toarray(),Lb);A2=whiten(m.f.assemble(e2,k).toarray(),Lb)
        r=drift(A1,A2);r['pencil_root']=float(m.linear_bloch(k,1)[0]/p);r['k']=k;bs[key]=r;save(bcache,bs)
        del A0,Lb,A1,A2;gc.collect()
    finite_b=[v for v in bs.values() if v.get('root') is not None];sectors['bloch']=min(finite_b,key=lambda x:x['root']) if finite_b else dict(root=np.inf)
    pencil['bloch']=min((v['pencil_root'] for v in bs.values() if v['pencil_root']>0),default=np.inf)
    linear['bloch']=min((v['linear_root'] for v in bs.values() if v['linear_root'] is not None and v['linear_root']>0),default=np.inf)
    acfile=base/'acoustic.json'
    if acfile.exists():ac=read(acfile)
    else:
        ac=acoustic_drifts(m,ke0,e1,e2)
        ac['pencil_root']=acoustic_first(m,ke0,-p*m.f.He/m.f.p0,min(pencil.values()))
        ac['linear_exact_root']=acoustic_first(m,ke0,e1,min(linear.values()))
        save(acfile,ac)
    sectors['acoustic']=ac;pencil['acoustic']=ac['pencil_root'];linear['acoustic']=ac['linear_exact_root']
    prediction=classify({'inv':invariant['root'],'non':sectors.get('non',{}).get('root'),'bloch':sectors['bloch']['root'],'acoustic':ac['root']})
    valid=info['energy_coefficient_difference']<=.05 and info['K2_difference']<=.05
    out=dict(name=name,status='complete' if valid else 'numerical_abstention',protocol_sha256=sha(OUT/'protocol_c2.md'),graph_sha256=metadata['graph_sha256'],nonblind=name in ['thn','ske','sit','bsn'],n=m.n,p_gamma=p,extra_k=extra,coefficients=info,energy_polynomial=E,invariant=invariant,sectors=sectors,bloch=bs,prediction=prediction,pencil=classify(pencil),pencil_roots=pencil,LIN_reference=classify(linear),LIN_roots=linear,
             standard_bloch_below_gamma=pencil['bloch']<1-1e-8,symmetry=m.symcheck,cpu=time.process_time()-start,rss=guard(),utc=utc())
    if not valid:out['prediction_before_quality_gate']=prediction;out['prediction']=dict(class3='abstain',sector=None,rho=None,ties=[])
    return plain(out)
