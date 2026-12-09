"""Full-space pseudo-arclength continuation of the principal branch (no symmetry projection of
iterates), with sector-resolved stability events located by root finding in arclength."""
from vf_env import *
from vf_model import Frame
import itertools,time,sys
from scipy.optimize import brentq

BUDGET=1500.
HALF=[list(k) for k in itertools.product([0.,.5],repeat=3) if any(k)]

class Tracer:
    def __init__(s,m,pref,ks,tol=1e-10):
        s.m=m;s.p=pref;s.ks=[list(map(float,k)) for k in ks];s.tol=tol
        s.c0=la.cho_factor(m.K0dense);load=pref*m.fp(np.zeros(m.n));s.load_dual=np.sqrt(load@la.cho_solve(s.c0,load))
        xl=-la.cho_solve(s.c0,load);s.M=m.K0dense/float(xl@m.K0dense@xl);s.newton_count=0
    def res(s,F):return float(np.sqrt(max(0.,F@la.cho_solve(s.c0,F)))/s.load_dual)
    def norm(s,x,r=0.):return float(np.sqrt(x@s.M@x+r*r))
    def corrector(s,xp,rp,t):
        m=s.m;x=xp.copy();r=rp
        for it in range(25):
            _,F,K,d=m.evaluate(x,r*s.p);err=s.res(F);con=t[0]@s.M@(x-xp)+t[1]*(r-rp);s.newton_count+=1
            if err<s.tol and abs(con)<1e-12:return x,r,K,d,err
            aug=np.zeros((m.n+1,m.n+1));aug[:-1,:-1]=K;aug[:-1,-1]=s.p*m.fp(x);aug[-1,:-1]=t[0]@s.M;aug[-1,-1]=t[1]
            z=la.solve(aug,-np.r_[F,con]);x=x+z[:-1];r=r+z[-1]
            if not np.isfinite(r) or la.det(d['F'])<=0:break
        raise RuntimeError('corrector failed')
    def tangent(s,x,K,prev):
        m=s.m;aug=np.zeros((m.n+1,m.n+1));aug[:-1,:-1]=K;aug[:-1,-1]=s.p*m.fp(x);aug[-1,:-1]=prev[0]@s.M;aug[-1,-1]=prev[1]
        z=la.solve(aug,np.r_[np.zeros(m.n),1.]);nn=s.norm(z[:-1],z[-1]);return z[:-1]/nn,float(z[-1]/nn)
    def diag(s,x,r,K,d,full=True):
        m=s.m;g=m.gamma(K);q={'r':float(r),'inv':float(g['inv'][0][0]),'non':float(g['non'][0][0]),'coupling':g['coupling'],
            'inv_vals':g['inv'][0].tolist(),'non_vals':g['non'][0].tolist()}
        if full:
            for k in s.ks:q['k:'+','.join(f'{c:.6g}' for c in k)]=float(m.bloch(d['ke'],k)[0])
            a=m.acoustic(d['ke'],refine=False);q['acoustic']=a[0];q['acoustic_n']=a[1].tolist()
        q['J']=float(d['volume']/m.f.volume);q['max_rot']=float(la.norm(d['u'][:,3:6],axis=1).max())
        Px=m.Pm@x;q['sym_defect']=s.norm(x-Px)/max(s.norm(x),1e-300);q['amp']=s.norm(x);q['strain']=x[-6:].tolist()
        return q
    def keys(s,q):return ['inv','non','acoustic']+[k for k in q if k.startswith('k:')]

def trace(name,div,mode='sym',rmax=1.10,ks=None,dr_fine=.004,verbose=True,extra_k=(),stop_after_fold=.003,stop_after_loss=None,restart=None):
    t0=time.process_time();m=Frame(name,div,mode);sc=m.setup_symmetry()
    ks=list(ks or HALF)+[list(k) for k in extra_k]
    lin=m.linear(8)[0];linb={','.join(f'{c:.6g}' for c in k):float(m.linear_bloch(k,1)[0]) for k in ks}
    pref=float(lin[0]);T=Tracer(m,pref,ks)
    out={'name':name,'div':div,'mode':mode,'n':m.n,'symcheck':sc,'p_linear_gamma':lin.tolist(),'p_linear_bloch':linb,'p_ref':pref,
         'p_ref_is_first_linear_root':bool(pref<=min(linb.values())),'rows':[],'events':[],'ks':ks}
    if restart is None:
        x=np.zeros(m.n);r=0.;_,F,K,d=m.evaluate(x,0.);t=T.tangent(x,K,(np.zeros(m.n),1.));q=T.diag(x,r,K,d);q['tr']=t[1];out['rows'].append(q)
        ds=.05;folded=None;steps=0
    else:
        state=np.load(str(restart)+'.npz');out=read(str(restart)+'.json')
        x=state['x'].copy();r=float(state['r']);_,F,K,d=m.evaluate(x,r*pref)
        t=(state['t0'].copy(),float(state['t1']));q=out['rows'][-1]
        ds=float(state['ds']);steps=int(state['steps']);folded=float(state['folded'])
        if not np.isfinite(folded):folded=None
        if T.res(F)>T.tol:raise ValueError('restart equilibrium residual exceeds original tolerance')
        if len(x)!=m.n:raise ValueError('restart dimension mismatch')

    while steps<4000:
        steps+=1
        if time.process_time()-t0>BUDGET:out['status']='timeout';break
        cap=.05 if r<.85 else (.01 if r<.95 else dr_fine)
        ds=min(ds,cap/max(abs(t[1]),1e-3),0.25)
        for retry in range(30):
            try:
                xp=x+ds*t[0];rp=r+ds*t[1];xx,rr,KK,dd,err=T.corrector(xp,rp,t)
                if T.norm(xx-xp,rr-rp)>.3*ds:raise RuntimeError('correction too large')
                break
            except Exception as e:ds*=.5
        else:out['status']='stalled';break
        tt=T.tangent(xx,KK,t);qq=T.diag(xx,rr,KK,dd);qq['tr']=tt[1];qq['res']=err;out['rows'].append(qq)
        # events between (x,r) and (xx,rr)
        def state(sv):
            xp=x+sv*t[0];rp=r+sv*t[1];return T.corrector(xp,rp,t)
        for key in T.keys(qq)+['tr']:
            if q[key]>0 and qq[key]<=0:
                def fun(sv,key=key):
                    xs,rs,Ks,dsd,_=state(sv)
                    if key=='tr':return T.tangent(xs,Ks,t)[1]
                    if key in('inv','non'):gg=m.gamma(Ks);return gg[key][0][0]
                    if key=='acoustic':return m.acoustic(dsd['ke'])[0]
                    return m.bloch(dsd['ke'],[float(c) for c in key[2:].split(',')])[0]
                if key=='acoustic':  # refined values at ends
                    flo=m.acoustic(d['ke'])[0];fhi=m.acoustic(dd['ke'])[0]
                    if flo<=0 or fhi>0:
                        out['events'].append({'type':key,'note':'refined acoustic ends not bracketing','flo':flo,'fhi':fhi,'r_lo':r,'r_hi':rr});continue
                sc_=brentq(fun,0.,ds,xtol=ds*1e-10,rtol=1e-14,maxiter=200)
                xs,rs,Ks,dsd,es=state(sc_);ev={'type':'fold' if key=='tr' else key,'r':float(rs),'s_frac':sc_/ds,'amp':T.norm(xs),'row':T.diag(xs,rs,Ks,dsd),'residual':es,'tr':T.tangent(xs,Ks,t)[1]}
                if key in('non','inv'):
                    gg=m.gamma(Ks,6);v=gg[key][1][:,0];ev['values']=gg[key][0].tolist();ev['characters']=m.characters(v)
                    ev['inv_fraction']=float(v@m.K0dense@(m.Pm@v)/(v@m.K0dense@v));fpv=m.fp(xs);ev['load_work']=float(v@fpv/np.sqrt(fpv@la.cho_solve(T.c0,fpv))/np.sqrt(v@m.K0dense@v))
                    ev['strain_part']=v[-6:].tolist();ev['strain_fraction_K0']=float(v[-6:]@m.f.MK@v[-6:]/(v@m.K0dense@v))
                    vv=v/np.abs(m.element_displacements(v)[:,3:6]).max();fd=[]
                    for h in(1e-5,3e-6):
                        Fp=m.evaluate(xs+h*vv,rs*pref)[1];Fm=m.evaluate(xs-h*vv,rs*pref)[1];fd.append(float(la.norm((Fp-Fm)/(2*h)-Ks@vv)/la.norm(m.K0dense@vv)))
                    ev['fd_hessian_error']=fd;ev['eig_residual']=float(la.norm(Ks@v-gg[key][0][0]*m.K0dense@v)/la.norm(m.K0dense@v))
                    np.savez_compressed(H/f'crit_{name}_d{div}_{mode}_{key}.npz',x=xs,r=rs,p=rs*pref,mode=v)
                if key=='acoustic':a=m.acoustic(dsd['ke']);ev['direction']=a[1].tolist();ev['value']=a[0]
                out['events'].append(ev)
                if verbose:print('  EVENT',ev['type'],f"r={ev['r']:.9f} amp={ev['amp']:.6g}",flush=True)
        if q['tr']>0 and qq['tr']<=0 and folded is None:folded=max(r,rr)
        x,r,K,d,t,q=xx,rr,KK,dd,tt,qq
        if verbose and steps%25==0:print(f" step {steps} r={r:.6f} tr={t[1]:+.3e} inv={q['inv']:.3e} non={q['non']:.3e} ac={q['acoustic']:.3e} minB={min(q[k] for k in q if k.startswith('k:')):.3e} amp={q['amp']:.4g} symdef={q['sym_defect']:.1e}",flush=True)
        ds*=1.3
        if r>=rmax:out['status']='reached_rmax';break
        if folded is not None and r<folded-stop_after_fold:out['status']='fold_passed';break
        if stop_after_loss is not None:
            first=[e['r'] for e in out['events'] if e['type']!='fold' and e['type']!='inv' and 'r' in e]
            if first and r>min(first)+stop_after_loss:out['status']='stopped_after_first_loss';break
    else:out['status']='step_cap'
    out['final']={'x_norm':T.norm(x),'r':r};out['cpu']=time.process_time()-t0;out['rss']=rss();out['newton_evals']=T.newton_count
    np.savez_compressed(H/f'last_{name}_d{div}_{mode}.npz',x=x,r=r)
    out['events'].sort(key=lambda e:e.get('amp',1e9))
    return out,m,T

if __name__=='__main__':
    name=sys.argv[1];div=int(sys.argv[2]);mode=sys.argv[3] if len(sys.argv)>3 else 'sym';rmax=float(sys.argv[4]) if len(sys.argv)>4 else 1.10
    extra=[list(map(float,a.split(','))) for a in sys.argv[5:]]
    import os
    saf=float(os.environ.get('VF_STOP_FOLD','.003'));sal=os.environ.get('VF_STOP_LOSS');sal=float(sal) if sal else None
    out,m,T=trace(name,div,mode,rmax,extra_k=extra,stop_after_fold=saf,stop_after_loss=sal)
    dump(f'path_{name}_d{div}_{mode}.json',out)
    print(name,div,mode,out['status'],'cpu',format(out['cpu'], ".1f"),'rss',out['rss']/1e9)
    for e in out['events']:print('  ',e['type'],e.get('r'),e.get('amp'),e.get('inv_fraction'),e.get('characters'),e.get('note'))
