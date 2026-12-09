'One restartable diagnostic solver using byte-identical census sources.'
from c5_common import *
import inspect,traceback,gc,importlib
from scipy.optimize import brentq

class StopDiagnostic(Exception):pass
class StopBenchmark(Exception):pass

class Recorder:
    def __init__(self,vp,name,base,diagnostic=True,interrupt=None,resume=False):
        self.vp=vp;self.name=name;self.base=base;self.base.parent.mkdir(parents=True,exist_ok=True)
        source=inspect.getsource(vp).splitlines()
        self.loop=next(i for i,s in enumerate(source,1) if 'while steps<4000:' in s)
        self.accept=next(i for i,s in enumerate(source,1) if 'if r>=rmax:' in s)
        self.lastsave=0.;self.last=None;self.restored=False;self.diagnostic=diagnostic;self.interrupt=interrupt;self.resume=resume
        self.result=None;self.restore_residual=None
    def checkpoint(self,l):
        commit=self.base.with_suffix('.commit.json')
        slot=1-read(commit)['slot'] if commit.exists() else 0
        state=self.base.with_suffix(f'.slot{slot}.npz');output=self.base.with_suffix(f'.slot{slot}.json')
        tmp=state.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,x=l['x'],r=l['r'],t0=l['t'][0],t1=l['t'][1],ds=l['ds'],steps=l['steps'],folded=np.nan if l['folded'] is None else l['folded'])
        # Write the inactive slot completely, then atomically switch its pointer.
        # An interrupted write never invalidates the previously committed slot.
        save(output,l['out'])
        for i in range(40):
            try:tmp.replace(state);break
            except PermissionError:
                if i==39:raise
                time.sleep(.25)
        save(commit,dict(slot=slot,state=state.name,output=output.name,state_sha256=sha(state),output_sha256=sha(output),step=l['steps'],utc=utc()))
        self.lastsave=time.monotonic()
    def restore(self,frame):
        l=frame.f_locals;m=l['m'];T=l['T'];commit=read(self.base.with_suffix('.commit.json'))
        state=self.base.parent/commit['state'];output=self.base.parent/commit['output']
        assert sha(state)==commit['state_sha256'] and sha(output)==commit['output_sha256']
        z=np.load(state);out=read(output)
        x=z['x'].copy();r=float(z['r']);_,F,K,d=m.evaluate(x,r*l['pref']);err=T.res(F)
        assert err<=T.tol and abs(out['rows'][-1]['r']-r)<1e-10,'Inconsistent checkpoint'
        fold=float(z['folded']);t=(z['t0'].copy(),float(z['t1']))
        l.update(x=x,r=r,K=K,d=d,F=F,t=t,q=out['rows'][-1],ds=float(z['ds']),steps=int(z['steps']),folded=None if not np.isfinite(fold) else fold,out=out)
        ctypes.pythonapi.PyFrame_LocalsToFast(ctypes.py_object(frame),ctypes.c_int(0))
        self.restore_residual=err;self.restored=True;self.last=(x.copy(),r,(t[0].copy(),t[1]))
    def endpoint(self,l,kind):
        T=l['T'];xp,rp,tp=self.last;step=l['ds']/1.3
        def at(s):return T.corrector(xp+s*tp[0],rp+s*tp[1],tp)
        def value(s):
            x,r,K,d,e=at(s)
            return T.tangent(x,K,tp)[1] if kind=='recovered' else r-1.30
        s=brentq(value,0.,step,xtol=step*1e-10,rtol=1e-14,maxiter=200)
        x,r,K,d,e=at(s);row=T.diag(x,r,K,d);row.update(tr=T.tangent(x,K,tp)[1],res=e)
        return dict(kind=kind,row=row,bracket=[rp,l['r']],arc_fraction=s/step)
    def __call__(self,frame,event,arg):
        if event=='call':return self if frame.f_code is self.vp.trace.__code__ else None
        if frame.f_code is not self.vp.trace.__code__:return None
        if event=='line' and frame.f_lineno==self.loop and not self.restored:
            if self.resume:self.restore(frame)
            else:
                l=frame.f_locals;self.last=(l['x'].copy(),l['r'],(l['t'][0].copy(),l['t'][1]));self.restored=True
        if event=='line' and frame.f_lineno==self.accept:
            l=frame.f_locals;out=l['out'];row=out['rows'][-1]
            if time.monotonic()-self.lastsave>10 or self.interrupt is not None:self.checkpoint(l);guard()
            if self.interrupt and l['steps']>=self.interrupt:
                self.result=out;raise StopBenchmark('intentional accepted-step interrupt')
            if self.diagnostic:
                if row.get('res',0)>1e-9 or row['sym_defect']>1e-6:
                    out['status']='c5_invalid_branch';self.result=out;self.checkpoint(l);raise StopDiagnostic()
                kind=None
                if self.last[2][1]<0<=l['t'][1] and any(e['type']=='fold' and 'r' in e for e in out['events']):kind='recovered'
                elif l['r']>=1.30 and self.last[1]<1.30:kind='reached_window'
                if kind:
                    out['c5_endpoint']=self.endpoint(l,kind);out['status']='c5_'+kind;self.result=out;self.checkpoint(l);raise StopDiagnostic()
            self.last=(l['x'].copy(),l['r'],(l['t'][0].copy(),l['t'][1]))
        if event=='return' and arg is not None:
            self.checkpoint(frame.f_locals);self.result=arg[0]
        return self

def trace_case(vp,name,base,extra,**kw):
    recorder=Recorder(vp,name,base,**kw);sys.settrace(recorder)
    try:
        out,m,T=vp.trace(name,4,'sym',1.30 if kw.get('diagnostic',True) else .15,verbose=False,extra_k=extra,dr_fine=.01,stop_after_fold=float('inf'),stop_after_loss=None)
        recorder.result=out;del m,T
    except (StopDiagnostic,StopBenchmark):pass
    finally:sys.settrace(None)
    return recorder

