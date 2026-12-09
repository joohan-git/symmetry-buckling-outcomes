"""Frozen C5 nonlinear Galerkin model. No nonlinear-outcome reader."""
from c5_common import *
import scipy.linalg as la
from scipy.optimize import brentq
from c2_engine_rule import volume_terms,norm_direction,sym

def basis(m,p):
    K=m.K0dense;cf=la.cho_factor(K);l,H=volume_terms(m,np.zeros(m.n),p);a=-la.cho_solve(cf,l);S=float(a@K@a)
    def Td(v):
        h=float(np.clip(1e-4/norm_direction(m,v),5e-6,.01))
        return (m.evaluate(h*v,0.)[2]-m.evaluate(-h*v,0.)[2])/(2*h)
    if m.Ui.shape[1]:
        w,V=la.eigh(sym(m.Ui.T@m.Hlin@m.Ui));ix=np.where(abs(w-w[-1])<=1e-6*max(abs(w[-1]),1e-30))[0];bb=m.Ui@V[:,ix];phi=bb@(bb.T@K@a)
        if phi@K@phi<1e-24*S:phi=bb[:,0]
        phi*=np.sqrt(S/(phi@K@phi))
        if phi@l>0:phi=-phi
        h=-phi@l/S;u=a-h*phi;Tq=Td(phi);Tu=Td(u);tqu=.5*(Tq@u+Tu@phi)
        fs=[.5*Tu@u+H@u,tqu+H@phi,.5*Tq@phi];ws=[-la.cho_solve(cf,f)+phi*(phi@f)/S for f in fs];raw=np.column_stack([phi,u,*ws])
    else:raw=np.column_stack([a,-la.cho_solve(cf,.5*Td(a)@a+H@a)])
    L=la.cholesky(K,lower=True);Z=L.T@raw/np.sqrt(S);norm=la.norm(Z,axis=0);Z=Z[:,norm>1e-14*max(norm)];Z/=la.norm(Z,axis=0)
    U,s,Vh=la.svd(Z,full_matrices=False);rank=int(sum(s>1e-10*s[0]));B=la.solve_triangular(L.T,U[:,:rank],lower=False)*np.sqrt(S)
    return B,S,dict(rank=rank,singular_values=s.tolist(),n=m.n,dim_invariant=m.Ui.shape[1],orthogonality_error=float(la.norm(B.T@K@B/S-np.eye(rank))))

class Reduction:
    def __init__(self,m,B,S,p,ks):
        self.m=m;self.B=B;self.S=S;self.p=p;self.ks=ks;self.n=B.shape[1];self.cf=la.cho_factor(m.K0dense)
    def evaluate(self,y,r):
        en,g,K,d=self.m.evaluate(self.B@y,r*self.p)
        return self.B.T@g/self.S,sym(self.B.T@K@self.B/self.S),K,d,g
    def correct(self,yp,rp,t):
        y=yp.copy();r=float(rp)
        for it in range(25):
            f,K,full,d,g=self.evaluate(y,r);con=t[:-1]@(y-yp)+t[-1]*(r-rp)
            if la.norm(f)<1e-10 and abs(con)<1e-12:return y,r,K,full,d,g
            A=np.block([[K,(self.B.T@self.m.fp(self.B@y)*self.p/self.S)[:,None]],[t[None,:]]]);delta=la.solve(A,-np.r_[f,con]);y+=delta[:-1];r+=delta[-1]
            if not np.isfinite(r) or la.det(d['F'])<=0:break
        raise ArithmeticError('Galerkin corrector failed')
    def tangent(self,y,K,t):
        A=np.block([[K,(self.B.T@self.m.fp(self.B@y)*self.p/self.S)[:,None]],[t[None,:]]]);v=la.solve(A,np.r_[np.zeros(self.n),1.]);return v/la.norm(v)
    def diag(self,y,r,full,d,g,t):
        ga=self.m.gamma(full);row=dict(r=float(r),inv=float(ga['inv'][0][0]),non=float(ga['non'][0][0]),amp=float(la.norm(y)),tr=float(t[-1]),
            projected_residual=float(la.norm(self.B.T@g/self.S)),full_residual=float(np.sqrt(max(0,g@la.cho_solve(self.cf,g))/self.S)),sym_defect=float(la.norm(self.m.Pm@(self.B@y)-self.B@y)/max(la.norm(self.B@y),1e-300)))
        for k in self.ks:row['k:'+','.join(f'{v:.6g}' for v in k)]=float(self.m.bloch(d['ke'],k)[0])
        row['acoustic']=float(self.m.acoustic(d['ke'],refine=False)[0]);return row

def predict(name,extra,base,limit=300.,interrupt_steps=None):
    start_cpu=time.process_time();env,vm,vp,pr=load_engine();m=vm.Frame(name,4,'sym');m.setup_symmetry();p=float(m.linear(8)[0][0]);B,S,info=basis(m,p);T=Reduction(m,B,S,p,vp.HALF+extra)
    commit=base.with_suffix('.commit.json');lastsave=0
    if commit.exists():
        c=read(commit);f=base.parent/c['state'];assert sha(f)==c['sha256'];z=read(f);y=np.array(z['y']);r=z['r'];t=np.array(z['t']);ds=z['ds'];rows=z['rows'];events=z['events'];step=z['step'];folded=z['folded'];f,K,full,d,g=T.evaluate(y,r);assert la.norm(f)<1e-9
    else:
        y=np.zeros(T.n);r=0.;f,K,full,d,g=T.evaluate(y,r);t=T.tangent(y,K,np.r_[np.zeros(T.n),1.]);ds=.05;rows=[T.diag(y,r,full,d,g,t)];events=[];step=0;folded=False
    def checkpoint():
        nonlocal lastsave
        slot=1-read(commit)['slot'] if commit.exists() else 0;dest=base.with_suffix(f'.slot{slot}.json');save(dest,dict(y=y,r=r,t=t,ds=ds,rows=rows,events=events,step=step,folded=folded));save(commit,dict(slot=slot,state=dest.name,sha256=sha(dest),utc=utc()));lastsave=time.monotonic()
    status='step_cap';endpoint=None
    while step<4000:
        if time.process_time()-start_cpu>=limit:status='timeout';break
        guard();step+=1;cap=.05 if r<.85 else .01;ds=min(ds,cap/max(abs(t[-1]),1e-3),.25)
        for retry in range(30):
            try:
                yn,rn,Kn,Fn,dn,gn=T.correct(y+ds*t[:-1],r+ds*t[-1],t)
                if la.norm(np.r_[yn-y-ds*t[:-1],rn-r-ds*t[-1]])>.3*ds:raise ArithmeticError('large correction')
                break
            except (ArithmeticError,la.LinAlgError,ValueError):ds*=.5
        else:status='stalled';break
        tn=T.tangent(yn,Kn,t);qn=T.diag(yn,rn,Fn,dn,gn,tn);q=rows[-1]
        def at(s):return T.correct(y+s*t[:-1],r+s*t[-1],t)
        def val(s,key):
            ys,rs,Ks,Fs,dds,gs=at(s)
            if key=='tr':return T.tangent(ys,Ks,t)[-1]
            if key in ['inv','non']:return m.gamma(Fs)[key][0][0]
            if key=='acoustic':return m.acoustic(dds['ke'])[0]
            return m.bloch(dds['ke'],[float(v) for v in key[2:].split(',')])[0]
        keys=['tr','inv','non','acoustic']+[k for k in q if k.startswith('k:')]
        for key in keys:
            if q[key]>0>=qn[key] and not any(e['type']==('fold' if key=='tr' else key) for e in events):
                lo=0.;hi=ds
                if key=='acoustic' and not (val(lo,key)>0>=val(hi,key)):continue
                es=brentq(lambda s:val(s,key),lo,hi,xtol=ds*1e-10,rtol=1e-14);ys,rs,Ks,Fs,dds,gs=at(es)
                events.append(dict(type='fold' if key=='tr' else key,r=float(rs),amp=float(la.norm(ys)),step=step,fraction=es/ds))
        if t[-1]>0>=tn[-1]:folded=True
        if (folded and t[-1]<0<=tn[-1]) or (r<1.30<=rn):
            kind='recovered' if folded and t[-1]<0<=tn[-1] else 'reached_window'
            es=brentq(lambda s:val(s,'tr') if kind=='recovered' else at(s)[1]-1.30,0.,ds,xtol=ds*1e-10,rtol=1e-14);yn,rn,Kn,Fn,dn,gn=at(es);tn=T.tangent(yn,Kn,t);qn=T.diag(yn,rn,Fn,dn,gn,tn);endpoint=kind;status=kind
        rows.append(qn);y,r,t=yn,rn,tn;ds*=1.3
        if time.monotonic()-lastsave>10 or endpoint:checkpoint()
        if interrupt_steps is not None and step>=interrupt_steps:
            checkpoint();return dict(status='intentional_interrupt',rows=rows)
        if endpoint:break
    checkpoint();events.sort(key=lambda e:(e['step'],e['fraction']));complete=endpoint is not None
    fold=next((e for e in events if e['type']=='fold'),None);first=events[0] if events else None;class3='passage' if complete else 'abstain'
    if first:
        if first['type']=='inv':class3='fold' if fold and abs(fold['r']-first['r'])<=2e-5 else 'abstain'
        elif first['type']=='fold':class3='fold'
        else:class3='sector_change'
    # A numerical prediction timeout abstains even if a partial candidate exists, as registered.
    if not complete:class3='abstain'
    return dict(name=name,status='complete' if complete else 'numerical_abstention',continuation_status=status,class3=class3,first=first,events=events,fold=fold,
        minimum=min(v['inv'] for v in rows),continuous_complete=complete,dip=fold['r']-rows[-1]['r'] if fold and status=='recovered' else 0. if complete and not fold else None,
        rows=rows,p_gamma=p,extra_k=extra,basis=info,cpu=time.process_time()-start_cpu,utc=utc())
