'FROZEN predictor (see formula.md).\nLIN: per-sector eigenvalue buckling with the consistent tangent family K0 + r K1 (plain linear analysis, same sectors).\nAMP: amplitude-parametrised two-vector Ritz family + one constrained Newton corrector, sector eigenvalues of the tangent\n     at the corrected state; first loss = first sector sign change or load maximum (fold) along increasing amplitude q.'
from vf_env import *
from vf_model import Frame
from vf_path import HALF
SECT=['inv','non','bloch','acoustic']
RMAX=1.30
def eig_all(m,K,ke,only=None,refine=False,ks=HALF):
    o={}
    if only in (None,'inv','non'):
        g=m.gamma(K,1);o['inv']=float(g['inv'][0][0]);o['non']=float(g['non'][0][0])
    if only in (None,'bloch'):o['bloch']=float(min(m.bloch(ke,k)[0] for k in ks))
    if only in (None,'acoustic'):o['acoustic']=float(m.acoustic(ke,refine=refine)[0])
    return o
class Predictor:
    def __init__(s,name,div=4,m=None,extra_k=()):
        s.m=m=m or Frame(name,div,'sym');s.ks=[list(k) for k in HALF]+[list(k) for k in extra_k]
        if m.__dict__.get('ops') is None:m.setup_symmetry()
        s.name=name;n=s.n=m.n
        lin,V=m.linear(8);s.lin=lin;s.p=p=float(lin[0]);c0=la.cho_factor(m.K0dense)
        f0=p*m.fp(np.zeros(n));s.xl=xl=-la.cho_solve(c0,f0);s.dual=np.sqrt(f0@la.cho_solve(c0,f0))
        s.M=m.K0dense/(xl@m.K0dense@xl)
        e=1e-4;_,_,Kp,dp=m.evaluate(e*xl,e*p);_,_,Km,dm=m.evaluate(-e*xl,-e*p)
        s.K1=(Kp-Km)/(2*e);s.K1=(s.K1+s.K1.T)/2;s.ke1=(dp['ke']-dm['ke'])/(2*e);s.ke0=m.f.Ke
        Ui=m.Ui;w,Vi=la.eigh(Ui.T@m.Hlin@Ui,Ui.T@m.K0dense@Ui);j=int(np.argmax(w));phi=Ui@Vi[:,j];s.p_inv_ratio=float(1/w[j]/p)
        phi=phi/np.sqrt(phi@s.M@phi)
        if phi@s.M@xl<0:phi=-phi
        s.cosang=float(phi@s.M@xl)   # unit M-vectors; |cos|~1 => B near-singular
        s.phi=phi;s.B=np.c_[xl,phi];s.c=m.K0dense@phi;s.degenerate=bool(abs(s.cosang)>0.9999)
        s.q1=0.;s.r=0.
    # ---------- LIN
    def lin_lam(s,r,only=None):return eig_all(s.m,s.m.K0dense+r*s.K1,s.ke0+r*s.ke1,only,ks=s.ks)
    def lin_cross(s,scalar_0=.5,scalar_1=1.6,DR=.05):
        from scipy.optimize import brentq
        prev=None;cr={}
        for r in np.arange(scalar_0,scalar_1+1e-9,DR):
            l=s.lin_lam(float(r))
            for k in SECT:
                if k not in cr and l[k]<=0:
                    cr[k]=(prev,float(r))
            prev=float(r)
        out={}
        for k,(a,b) in cr.items():
            try:out[k]=brentq(lambda r:s.lin_lam(r,k)[k],a,b,xtol=1e-6)
            except Exception:out[k]=b
        return out
    # ---------- AMP
    def ritz(s,q2,q1,r):
        m=s.m;p=s.p;B=s.B
        for it in range(30):
            x=B@[q1,q2];_,F,K,d=m.evaluate(x,r*p);g=B.T@F
            if la.norm(g)<1e-13*s.dual*np.sqrt(s.xl@m.K0dense@s.xl):break
            J=np.c_[B.T@K@s.xl,B.T@(p*m.fp(x))];z=la.solve(J,-g);q1+=z[0];r+=z[1]
        return q1,r,x,F,K
    def state(s,q2,q1=None,r=None):
        m=s.m;p=s.p;n=s.n
        q1,r,x,F,K=s.ritz(q2,s.q1 if q1 is None else q1,s.r if r is None else r)
        aug=np.zeros((n+1,n+1));aug[:n,:n]=K;aug[:n,n]=p*m.fp(x);aug[n,:n]=s.c
        z=la.solve(aug,-np.r_[F,0.]);x1=x+z[:n];scalar_1=r+z[n];_,F1,K1,d1=m.evaluate(x1,scalar_1*p)
        return dict(q1=q1,scalar_0=r,r=float(scalar_1),K=K1,ke=d1['ke'],ok=bool(la.det(d1['F'])>0 and np.isfinite(scalar_1)))
    def amp_first_loss(s,dq0=.05,grow=1.15,qmax=8.,maxsteps=70):
        """march amplitude; return dict(kind, sector, r, q, trace)."""
        s.q1=0.;s.r=0.;q=0.;dq=dq0;trace=[];prev=dict(q=0.,r=0.,lam={k:1.0 for k in SECT})
        rmax_seen=0.;best=None
        for it in range(maxsteps):
            qn=q+dq
            try:st=s.state(qn)
            except Exception as ex:
                dq*=.5
                if dq<1e-4:return dict(kind='fail',r=None,trace=trace)
                continue
            if not st['ok']:return dict(kind='fail',r=None,trace=trace)
            rr=st['r']
            if prev['r']>0.5 and abs(rr-prev['r'])>0.02:
                if dq>2e-3:
                    dq*=.5;continue
                return dict(kind='fail',r=None,trace=trace)
            lam=eig_all(s.m,st['K'],st['ke'],ks=s.ks);trace.append((qn,rr,dict(lam)))
            # fold: load decreases after having risen
            ev=[]
            for k in ('non','bloch','acoustic'):
                if prev['lam'][k]>0 and lam[k]<=0:
                    t=prev['lam'][k]/(prev['lam'][k]-lam[k]);ev.append((k,prev['r']+t*(rr-prev['r']),prev['q']+t*(qn-prev['q'])))
            if rr<prev['r'] and prev['r']>0:
                if lam['inv']<prev['lam']['inv']:ev.append(('fold',prev['r'],prev['q']))   # load maximum with inv eigenvalue falling
                else:return dict(kind='fail',r=None,trace=trace,why='branch hop: load fell while lambda_inv rose')
            if ev:
                ev=s.refine(ev,prev,qn,rr,trace)
                ev.sort(key=lambda e:e[2]);k,r_,q_=ev[0]
                return dict(kind=k,r=float(r_),q=float(q_),trace=trace,q_prev=prev['q'],r_prev=prev['r'])
            if rr>RMAX:return dict(kind='none',r=float(rr),q=qn,trace=trace)
            s.q1=st['q1'];s.r=st['scalar_0'];prev=dict(q=qn,r=rr,lam=lam);q=qn;dq*=grow
            if q>qmax:return dict(kind='fail',why='qmax',r=None,q=qn,trace=trace)
        return dict(kind='fail',why='steps',r=None,trace=trace)

def crit_k(m):
    """linear critical k (atlas-style linear Bloch pencil): 48-point grid, refine best two distinct minima (Nelder-Mead)."""
    from scipy.optimize import minimize
    import itertools
    f=lambda k:float(m.linear_bloch(list(k),1)[0])
    pts=[k for k in itertools.product([0,.25,.5],[-.25,0,.25,.5],[-.25,0,.25,.5]) if any(k)]
    vals=sorted((f(k),k) for k in pts);out=[]
    for v,k in vals[:6]:
        if any(np.allclose(k,o[1],atol=1e-9) for o in out):continue
        r=minimize(lambda x:f(x),np.array(k,float),method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-10,maxfev=60));out.append((r.fun,r.x))
        if len(out)==2:break
    return [list(map(float,x)) for v,x in out if not any(np.allclose(x,h,atol=1e-3) for h in HALF)],[(float(v),[float(c) for c in x]) for v,x in out]

def _refine(s,ev,prev,qn,rr,trace):
    """bisect (8x) each sector crossing inside (prev q, qn); golden-section (10x) the load maximum inside (q before prev, qn)."""
    out=[]
    for k,r_,q_ in ev:
        if k=='fold':
            qa=trace[-3][0] if len(trace)>=3 else 0.;qb=qn;g=.381966
            c1=qa+g*(qb-qa);c2=qb-g*(qb-qa)
            def R(q):
                try:return s.state(q,s.q1,s.r)['r']
                except Exception:return -1.
            f1,f2=R(c1),R(c2);best=(max(prev['r'],f1,f2),0)
            for _ in range(10):
                if f1<f2:qa=c1;c1=c2;f1=f2;c2=qb-g*(qb-qa);f2=R(c2)
                else:qb=c2;c2=c1;f2=f1;c1=qa+g*(qb-qa);f1=R(c1)
            qm=.5*(qa+qb);out.append(('fold',max(prev['r'],f1,f2),qm))
        else:
            qa,qb=prev['q'],qn;ra,rb=prev['r'],rr
            for _ in range(8):
                qm=.5*(qa+qb)
                try:st=s.state(qm,s.q1,s.r);l=eig_all(s.m,st['K'],st['ke'],k,ks=s.ks)[k]
                except Exception:break
                if l>0:qa=qm;ra=st['r']
                else:qb=qm;rb=st['r']
            out.append((k,.5*(ra+rb),.5*(qa+qb)))
    return out
Predictor.refine=_refine
