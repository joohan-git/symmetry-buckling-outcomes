'Prior-use check and reference-only candidate qualification. No truth reader.'
from c5_common import *
import re,gc,shutil
import scipy.linalg as la
from prepare_c1 import geo_signature
CGD=Path('[local path omitted]')
F=P.parent.parent/'261203-free-crystal-law/source'
SEED='Paper C C5 fresh nonlinear modal reduction 2026-12-08 v1'

def check():
    if (P/'c5_population_check.json').exists():return read(P/'c5_population_check.json')
    text=CGD.read_text(encoding='utf8');names=set(re.findall(r'^\s*NAME\s+([a-z]{3})\s*$',text,re.M));used={};sources=[]
    def add(n,s):
        if n in names:used.setdefault(n,[]).append(s)
    for n in read(P/'c1_draw.json')['excluded_census']:add(n,'118 census')
    for n in read(P/'c1_draw.json')['order']:add(n,'C1 draw')
    for r in read(P/'c3_cohort.json'):add(r['name'],'C3 loaded spectra')
    # Broad filename check: any named prior experiment, excluding reference graph caches.
    paths=Path(P/'c5_prior_inventory.txt').read_text(encoding='utf-16').splitlines()
    joint=[]
    for raw in paths:
        f=Path(raw);low=raw.lower().replace('\\','/');stem=f.stem.lower()
        if any(s in low for s in ['/stage','/installer','/versions/','/__pycache__/','/reference_geometry_diagnosis/','/c5_']):continue
        if any(s in stem for s in ['graph','catalog','label','manifest','protocol','population','pool','draw','candidate','atlas']):continue
        # Pure source prose/scripts do not establish an experiment; numerical artifacts do.
        if f.suffix.lower() not in ['.json','.npz','.csv']:continue
        if '/scan/' in low:
            for token in re.findall(r'(?<![a-z])[a-z]{3}(?![a-z])','/'.join(f.parts[-4:]).lower()):add(token,raw)
            # Named scan directory identifies the net; do not read a live Paper A result.
            continue
        for token in re.findall(r'(?<![a-z])[a-z]{3}(?![a-z])',stem):
            if token not in ['raw','sym','lin','all','net','old','new','out','ref','log','csv','cpu','max','min','err','inv','non','row','run','dim','eig']:add(token,raw)
        if f.suffix=='.json' and any(s in stem for s in ['result','score','cohort']) and f.stat().st_size<8*2**20:joint.append(f)
    seen=set()
    def walk(v,source):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ['name','net','net_name'] and isinstance(x,str):add(x,source)
                if k in names and isinstance(x,(dict,list)):add(k,source)
                if isinstance(x,(dict,list)):walk(x,source)
        elif isinstance(v,list):
            for x in v:walk(x,source)
    for f in joint:
        save(P/'c5_check_progress.json',dict(file=str(f),unique_completed=len(seen),total=len(joint),utc=utc()))
        h=sha(f)
        if h in seen:continue
        seen.add(h)
        try:walk(read(f),str(f));sources.append(dict(file=str(f),sha256=h))
        except (ValueError,UnicodeError):pass
    labels={r['name']:r for r in read(F/'f1_labels_v4.json')};cat=read(P/'[project path omitted]');catalog={r['name'] for r in cat['graphs']}
    remain=sorted(n for n,r in labels.items() if r['irrep']=='invariant' and n not in used and (F/f'f1_graph_{n}.json').exists())
    # The source contains many nets never present in the 878-net atlas. Geometry is screened later.
    new=sorted(names-set(used)-catalog);oldnon=sorted(n for n,r in labels.items() if r['irrep']=='nontrivial' and n not in used and (F/f'f1_graph_{n}.json').exists())
    seed=int(hashlib.sha256(SEED.encode()).hexdigest()[:16],16);rng=np.random.default_rng(seed)
    out=dict(utc=utc(),seed_text=SEED,seed=seed,CGD=str(CGD),CGD_sha256=sha(CGD),source_names=len(names),excluded={n:sorted(set(v)) for n,v in sorted(used.items())},joint_sources=sources,
        remaining_atlas_invariant=remain,new_reference_order=[str(n) for n in rng.permutation(new)],old_nontrivial_order=[str(n) for n in rng.permutation(oldnon)],old_invariant_order=[str(n) for n in rng.permutation(remain)],
        prior_inventory_sha256=sha(P/'c5_prior_inventory.txt'),scope='All locally enumerated named numerical experiments and joint result files; unloaded atlas/graph/label inventories are allowed reference data. Filenames are conservatively excluded. Exact-embedding dedup is applied before selection; no claim of arbitrary graph isomorphism.')
    save(P/'c5_population_check.json',out);return out

def qualify(n,source,vm,nets,build_graph):
    dest=P/'c5_qualification'/f'{n}.json'
    if dest.exists():return read(dest)
    t=time.process_time();r=dict(name=n,source=source,start_utc=utc())
    try:
        if source=='atlas':g=read(F/f'f1_graph_{n}.json')
        else:
            # Cheap orbit-size rejection before edge construction; both origin settings retained by build_graph.
            from computations.common.rcsr_loader import expand
            net=next(z for z in nets if z['name']==n);nn=expand(net)
            if nn is None or len(nn[0])>24:raise ValueError('expanded cell >24 nodes or unknown group')
            g=build_graph(n,nets)
        if g['nodes']>24:raise ValueError('final symmetry-aware cell >24 nodes')
        dim=6*(g['nodes']+3*len(g['edges']))+3
        if dim>2200:raise ValueError('four-element dimension >2200')
        sig=geo_signature(g);r.update(n=dim,signature=sig,graph_sha256=g['graph_sha256'])
        save(P/'c5_graphs'/f'{n}.json',g)
        m=vm.Frame(n,4,'sym');m.setup_symmetry();p,V=m.linear(8);v=V[:,0];frac=float(v@m.K0dense@(m.Pm@v)/(v@m.K0dense@v))
        if not np.isfinite(p[0]) or p[0]<=0:raise ValueError('No positive first Gamma pencil root')
        if frac>=1-1e-6:label='invariant'
        elif frac<=1e-6:label='nontrivial'
        else:raise ValueError('mixed or numerically ambiguous first Gamma irrep')
        if max(m.symcheck[k] for k in ['projector_idempotence','K0_invariance','spectrum_defect'])>1e-6:raise ValueError('symmetry validation failed')
        r.update(status='eligible',irrep=label,invariant_fraction=frac,p_gamma=float(p[0]),symmetry=m.symcheck)
    except Exception as e:r.update(status='excluded',reason=repr(e))
    r.update(cpu=time.process_time()-t,end_utc=utc());save(dest,r);gc.collect();return r

def run():
    verify();save(P/'c5_screening_progress.json',dict(stage='check',utc=utc()));a=check();env,vm,vp,pr=load_engine()
    from computations.common.rcsr_loader import read_cgd
    from computations.atlas.bootstrap import build_graph
    save(P/'c5_screening_progress.json',dict(stage='CGD_parse',utc=utc()));nets=read_cgd(str(CGD));picked={'invariant':[],'nontrivial':[]};signatures=set();excluded_sigs=set()
    # Exclude exact embeddings of every prior-use net that has an available frozen graph.
    sigfile=P/'c5_excluded_signatures.json'
    if sigfile.exists():excluded_sigs=set(read(sigfile)['signatures'])
    else:
        cache=P/'c5_prior_signature_cache.json';done=read(cache) if cache.exists() else {}
        catalog={r['name']:r for r in read(P/'[project path omitted]')['graphs']}
        for n in a['excluded']:
            if n in done:
                if done[n] is not None:excluded_sigs.add(done[n])
                continue
            save(P/'c5_screening_progress.json',dict(stage='prior_embedding_signatures',current=n,completed=len(done),total=len(a['excluded']),utc=utc()))
            f=F/f'f1_graph_{n}.json'
            if f.exists():
                try:
                    g=build_graph(n,nets);assert g['graph_sha256']==catalog[n]['graph_sha256']
                except Exception:g=read(f)
                done[n]=geo_signature(g)
            else:done[n]=None
            if done[n] is not None:excluded_sigs.add(done[n])
            save(cache,done)
        save(sigfile,dict(signatures=sorted(excluded_sigs),scope='same metric/origin/axis/node/edge signature as C1'))
    def consider(n,source,only=None):
        save(P/'c5_screening_progress.json',dict(stage='qualifying',current=n,source=source,picked=picked,utc=utc()))
        r=qualify(n,source,vm,nets,build_graph)
        if r['status']!='eligible':return
        label=r['irrep'];sig=r['signature']
        if sig in excluded_sigs or sig in signatures or (only and label!=only) or len(picked[label])>=20:return
        picked[label].append(n);signatures.add(sig)
        save(P/'c5_draw_partial.json',dict(utc=utc(),picked=picked,qualification_only=True))
        print('C5 qualified',n,label,len(picked['invariant']),len(picked['nontrivial']),flush=True)
    for n in a['old_invariant_order']:consider(n,'atlas','invariant')
    for n in a['old_nontrivial_order']:
        if len(picked['nontrivial'])>=20:break
        consider(n,'atlas','nontrivial')
    for n in a['new_reference_order']:
        if len(picked['invariant'])>=20 and len(picked['nontrivial'])>=20:break
        if time.process_time()-ACTIVE['start_cpu'] + sum(v['cpu'] for v in read(P/'c5_costs.json') if v.get('stage')=='qualification')>=2*3600:break
        guard();consider(n,'new_CGD')
    order=[z for pair in __import__('itertools').zip_longest(picked['invariant'],picked['nontrivial']) for z in pair if z]
    out=dict(utc=utc(),protocol_sha256=sha(P/'protocol_c5.md'),population_check_sha256=sha(P/'c5_population_check.json'),seed=a['seed'],strata=picked,order=order,quota_met=all(len(v)==20 for v in picked.values()),metadata={n:read(P/'c5_qualification'/f'{n}.json') for n in order})
    save(P/'c5_draw.json',out);(P/'c5_draw.sha256').write_text(sha(P/'c5_draw.json')+'  c5_draw.json\n');return out
if __name__=='__main__':print(json.dumps(check(),indent=2))
