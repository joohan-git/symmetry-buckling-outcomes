"""Restartable Figure 3 diagnostics, run only after both prediction seals exist."""
from c2_engine_rule import *
from c2_solver import watchdog,ACTIVE,threadpools,log_cost,total_cpu
import importlib.util,inspect,traceback
_original_save=save
def save(p,x):
    for attempt in range(40):
        try:return _original_save(p,x)
        except PermissionError:
            if attempt==39:raise
            time.sleep(.25)
def replace_file(source,target):
    for attempt in range(40):
        try:return source.replace(target)
        except PermissionError:
            if attempt==39:raise
            time.sleep(.25)
class IntentionalStop(Exception):pass
class Recorder:
    def __init__(self,module,name,stop_step=None):
        self.module=module;self.name=name;self.stop_step=stop_step;self.base=OUT/'c2_fig3/checkpoints'/name;self.base.parent.mkdir(parents=True,exist_ok=True)
        self.line=next(i for i,s in enumerate(inspect.getsource(module).splitlines(),1) if 'if r>=rmax:' in s)
        states=self.base.with_suffix('.states.npz')
        if states.exists():
            a=np.load(states);self.states=list(a['x']);self.rhos=list(a['rho']);self.steps=list(a['step']);self.tangents=list(a['tangent_x']);self.tangent_r=list(a['tangent_rho'])
        else:self.states=[];self.rhos=[];self.steps=[];self.tangents=[];self.tangent_r=[]
    def write(self,loc):
        tmp=self.base.with_suffix('.tmp.npz');np.savez_compressed(tmp,x=loc['x'],r=loc['r'],t0=loc['t'][0],t1=loc['t'][1],ds=loc['ds'],steps=loc['steps'],folded=np.nan if loc['folded'] is None else loc['folded']);replace_file(tmp,self.base.with_suffix('.npz'))
        save(self.base.with_suffix('.json'),loc['out'])
        if not self.states:
            m=loc['m'];T=loc['T'];x0=np.zeros_like(loc['x']);K0=m.K0dense;t0=T.tangent(x0,K0,(x0.copy(),1.))
            self.states=[x0];self.rhos=[0.];self.steps=[0];self.tangents=[t0[0]];self.tangent_r=[t0[1]]
        if int(loc['steps'])>self.steps[-1]:
            self.states.append(loc['x'].copy());self.rhos.append(float(loc['r']));self.steps.append(int(loc['steps']));self.tangents.append(loc['t'][0].copy());self.tangent_r.append(float(loc['t'][1]))
        tmp=self.base.with_suffix('.states.tmp.npz');np.savez_compressed(tmp,x=np.array(self.states),rho=np.array(self.rhos),step=np.array(self.steps),tangent_x=np.array(self.tangents),tangent_rho=np.array(self.tangent_r));replace_file(tmp,self.base.with_suffix('.states.npz'))
        guard()
    def __call__(self,frame,event,arg):
        if event=='call':return self if frame.f_code is self.module.trace.__code__ else None
        if frame.f_code is not self.module.trace.__code__:return None
        if event=='line' and frame.f_lineno==self.line:
            self.write(frame.f_locals)
            if self.stop_step is not None and frame.f_locals['steps']>=self.stop_step:raise IntentionalStop('Checkpoint/restart exercise at accepted step '+str(self.stop_step))
        if event=='return' and arg is not None:self.write(frame.f_locals)
        return self
def first_event(out):
    events=sorted([e for e in out['events'] if 'r' in e],key=lambda e:e['amp'])
    cls=lambda t:'inv' if t in ['inv','fold'] else ('bloch' if t.startswith('k:') else t)
    if not events:return dict(first_class='none',rho=None,ties=['none'],resolved=out['status']=='reached_rmax')
    r=events[0]['r'];return dict(first_class=cls(events[0]['type']),rho=r,ties=sorted({cls(e['type']) for e in events if abs(e['r']-r)<=2e-5}),resolved=out['status'] in ['reached_rmax','stopped_after_first_loss','fold_passed'])
def run():
    selection=read(OUT/'c2_fig3_selection.json');assert read(OUT/'c2_old_scores.json')['prospective_scored'] is False
    assert sha(OUT/'c2_old_seal.json')==selection['old_prediction_seal']
    watchdog();env,vm,pr,vp=load_engine();threadpools()
    # Analytic scalar normal forms check the fold/continuation machinery.
    E=np.zeros((5,5));E[2,0]=.5;E[1,1]=-1.;E[3,0]=-1/6
    fold_test=invariant_branch(E);assert abs(fold_test['root']-.5)<1e-10 and abs(fold_test['q']-1)<1e-8
    E[3,0]=0.;E[4,0]=.25;pass_test=invariant_branch(E);assert not np.isfinite(pass_test['root'])
    drift_test=drift(np.diag([-2.,-1.]),np.diag([.5,.1]));assert abs(drift_test['root']-(2-np.sqrt(2)))<1e-12
    save(OUT/'c2_math_checks.json',dict(utc=utc(),fold_root=fold_test['root'],fold_amplitude=fold_test['q'],quartic_stable_passage=True,quadratic_root=drift_test['root'],passed=True))
    spec=importlib.util.spec_from_file_location('c2_path_restart',OUT/'c2_path_restart.py');pathmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(pathmod)
    raw=OUT/'c2_fig3/raw';raw.mkdir(parents=True,exist_ok=True);pathmod.H=raw
    data=OUT/'[project path omitted]'
    for index,case in enumerate(selection['cases']):
        name=case['name'];dest=OUT/'c2_fig3'/f'{name}.json'
        if dest.exists() and read(dest)['status'] in ['reached_rmax','fold_passed','stopped_after_first_loss']:continue
        pred=read(OUT/'c2_old_predictions'/f'{name}.json');base=OUT/'c2_fig3/checkpoints'/name
        resumed=0
        while total_cpu()<10*3600-60:
            used=total_cpu();start=time.process_time();wall=time.monotonic();ACTIVE.update(name=name,group='fig3',cpu=start,wall=wall,used=used)
            pathmod.BUDGET=min(1200.,10*3600-used-30)
            restart=base if base.with_suffix('.npz').exists() else None
            force=10 if index==0 and restart is None else None
            recorder=Recorder(pathmod,name,force);sys.settrace(recorder)
            save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage='fig3',current=name,restart=restart is not None,used_cpu=used,utc=utc()))
            try:
                out,m,T=pathmod.trace(name,4,'sym',1.30,extra_k=pred['extra_k'],dr_fine=.01,stop_after_fold=.003,stop_after_loss=.002,verbose=False,restart=restart)
            except IntentionalStop:
                sys.settrace(None);ACTIVE.clear();log_cost(dict(name=name,group='fig3',cpu=time.process_time()-start,wall=time.monotonic()-wall,status='intentional_restart'))
                resumed+=1;print('FIG3',name,'checkpoint saved; restarting',flush=True);continue
            except Exception as e:
                sys.settrace(None);ACTIVE.clear();log_cost(dict(name=name,group='fig3',cpu=time.process_time()-start,wall=time.monotonic()-wall,status='error'))
                save(OUT/'c2_fig3'/f'{name}_error.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()));raise
            finally:sys.settrace(None)
            ACTIVE.clear();truth=first_event(out);original=read(data/f'{name}.json')['truth']
            out.update(selection=case,selection_sha256=sha(OUT/'c2_fig3_selection.json'),prediction_sha256=sha(OUT/'c2_old_predictions'/f'{name}.json'),protocol_sha256=sha(OUT/'protocol_c2.md'),path_code_sha256=sha(OUT/'c2_path_restart.py'),diagnostics_code_sha256=sha(OUT/'c2_path_solver.py'),new_truth=truth,
                census_comparison=dict(original_class=original['first_class'],new_class=truth['first_class'],original_rho=original['first_r'],absolute_rho_difference=abs(truth['rho']-original['first_r']) if truth['rho'] is not None and original['first_r'] is not None else None),restart_slices=resumed,utc=utc())
            save(dest,out);log_cost(dict(name=name,group='fig3',cpu=time.process_time()-start,wall=time.monotonic()-wall,status=out['status']))
            print('FIG3',name,out['status'],truth,'CPU',format(time.process_time()-start, ".2f"),flush=True);del m,T;gc.collect()
            if out['status']!='timeout':break
            resumed+=1
        else:save(OUT/'c2_fig3_budget_stop.json',dict(utc=utc(),name=name,used_cpu=total_cpu()));return
    save(OUT/'c2_runtime.json',dict(pid=os.getpid(),stage='fig3_complete',used_cpu=total_cpu(),utc=utc()))
if __name__=='__main__':run()
