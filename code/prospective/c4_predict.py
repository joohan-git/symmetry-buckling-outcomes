"""Connected scalar polynomial continuation; no nonlinear observation reader."""
from c4_common import *
from scipy.optimize import brentq
import traceback

def branch(E,factor=1.):
    from numpy.polynomial.polynomial import polyder,polyval2d
    R=polyder(E,axis=0);Q=polyder(R,axis=0);H=polyder(R,axis=1)
    def val(A,z):return float(polyval2d(z[0],z[1],A))
    def tangent(z,old):
        v=np.array([-val(H,z),val(Q,z)]);v/=np.linalg.norm(v)
        return v if np.dot(v,old)>=0 else -v
    def correct(pred,t):
        z=pred.copy()
        for _ in range(30):
            f=val(R,z);c=float((z-pred)@t)
            scale=max(1.,np.sum(abs(R)*np.maximum(1,abs(z[0]))**np.arange(R.shape[0])[:,None]*np.maximum(1,abs(z[1]))**np.arange(R.shape[1])[None,:]))
            if abs(f)<=1e-10*scale and abs(c)<=1e-12:return z
            A=np.array([[val(Q,z),val(H,z)],t]);z-=np.linalg.solve(A,[f,c])
            if not np.all(np.isfinite(z)):break
        raise ArithmeticError('Reduced corrector did not converge')
    z=np.zeros(2);t=tangent(z,np.array([0.,1.]));ds=.05*factor;fold=None;rows=[]
    def row(z,t):return dict(q=z[0],rho=z[1],stiffness=val(Q,z),t_rho=t[1])
    rows.append(row(z,t))
    status='step_cap'
    for step in range(50000):
        cap=(.05 if z[1]<.85 else .01 if z[1]<.95 else .005)*factor
        ds=min(ds,cap/max(abs(t[1]),1e-3),.25*factor)
        for _ in range(30):
            try:
                zn=correct(z+ds*t,t)
                if np.linalg.norm(zn-z-ds*t)>.3*ds:raise ArithmeticError('large correction')
                break
            except (ArithmeticError,np.linalg.LinAlgError,ValueError):ds*=.5
        else:status='stalled';break
        tn=tangent(zn,t)
        def at(s):return correct(z+s*t,t)
        def turn(s):x=at(s);return tangent(x,t)[1]
        if t[1]>0>=tn[1] and fold is None:
            sf=brentq(turn,0.,ds,xtol=1e-12);zf=at(sf);fold=dict(rho=float(zf[1]),q=float(zf[0]));rows.append(row(zf,tangent(zf,t)))
        if fold is not None and t[1]<0<=tn[1]:
            sm=brentq(turn,0.,ds,xtol=1e-12);zm=at(sm);rows.append(row(zm,tangent(zm,t)));status='recovered';break
        if zn[1]>=1.30 and z[1]<1.30:
            se=brentq(lambda s:at(s)[1]-1.30,0.,ds,xtol=1e-12);ze=at(se);rows.append(row(ze,tangent(ze,t)));status='reached_window';break
        rows.append(row(zn,tn));z,t=zn,tn;ds*=1.3
    minimum=min(r['stiffness'] for r in rows)
    complete=status in ['recovered','reached_window']
    dip=0. if fold is None and complete else fold['rho']-rows[-1]['rho'] if status=='recovered' else None
    return dict(status=status,complete=complete,minimum=minimum,minimum_index=int(np.argmin([r['stiffness'] for r in rows])),fold=fold,dip=dip,rows=rows)

def math_check():
    E=np.zeros((5,5));E[2,0]=.5;E[1,1]=-1
    p=branch(E);assert p['complete'] and abs(p['minimum']-1)<1e-12 and p['dip']==0
    E[3,0]=-1/3;E[4,0]=.075
    q=branch(E,.125);roots=np.roots([.9,-2,1]);rho=lambda x:x-x*x+.3*x*x*x
    expected=abs(rho(roots[0])-rho(roots[1]));assert q['status']=='recovered'
    assert abs(q['dip']-expected)<1e-8 and abs(q['minimum']+1/9)<.001
    save(P/'c4_math_checks.json',dict(utc=utc(),linear_min=p['minimum'],cusp_min=q['minimum'],analytic_cusp_min=-1/9,dip=q['dip'],analytic_dip=expected,passed=True))

def run():
    verify();inp=read(P/'c4_inputs.json');start=time.process_time();wall=time.monotonic();ACTIVE.update(start_cpu=start,start_wall=wall,used=used_cpu(),stage='scalar',name='112_polynomials');watchdog();guard()
    math_check();manifest=[]
    for item in inp['polynomial_inputs']:
        f=P/item['file'];assert sha(f)==item['sha256'];dest=P/'c4_predictions'/item['group']/(item['name']+'.json')
        if not dest.exists():
            r=read(f);c=r.get('coefficients',{});out=dict(name=item['name'],group=item['group'],polynomial_sha256=item['sha256'],protocol_sha256=sha(P/'protocol_c4.md'),c2_status=r['status'])
            try:
                assert not c.get('no_invariant_sector') and c.get('energy_coefficient_difference',1) <=.05,'Absent or unconverged invariant energy'
                E=np.asarray(r['energy_polynomial']);coarse=branch(E);fine=branch(E,.5)
                good=coarse['complete'] and fine['complete'] and coarse['status']==fine['status'] and abs(coarse['minimum']-fine['minimum'])<=max(1e-5,.02*abs(fine['minimum']))
                for key in ['dip']:
                    if coarse[key] is not None and fine[key] is not None:good &= abs(coarse[key]-fine[key])<=1e-5
                    else:good &= coarse[key] is None and fine[key] is None
                if coarse['fold'] and fine['fold']:good &= abs(coarse['fold']['rho']-fine['fold']['rho'])<=1e-5
                else:good &= (coarse['fold'] is None)==(fine['fold'] is None)
                out.update(status='complete' if good else 'numerical_abstention',prediction=fine,coarse_summary={k:v for k,v in coarse.items() if k!='rows'})
            except Exception as e:out.update(status='numerical_abstention',error=repr(e),traceback=traceback.format_exc())
            out['utc']=utc();save(dest,out)
        manifest.append(dict(name=item['name'],group=item['group'],file=dest.relative_to(P).as_posix(),sha256=sha(dest),status=read(dest)['status']))
        print('C4 polynomial',item['group'],item['name'],manifest[-1]['status'],flush=True)
    f=P/'c4_prediction_seal.json';save(f,dict(utc=utc(),protocol_sha256=sha(P/'protocol_c4.md'),files=manifest,observed_C4_minima_extracted=False))
    (P/'c4_prediction_seal.sha256').write_text(sha(f)+'  '+f.name+'\n',encoding='utf8');ACTIVE.clear();cost(dict(stage='scalar',name='112_polynomials',cpu=time.process_time()-start,wall=time.monotonic()-wall,status='sealed',utc=utc()))
if __name__=='__main__':run()
