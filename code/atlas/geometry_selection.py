'Freeze load_sym and check every operation of every accepted graph.'
from validated_catalog_common import *
from collections import Counter
import time
import numpy as np
import scipy.linalg as la
import gemmi

def edge(i, j, sh):
    sh = tuple(int(x) for x in sh)
    return min((int(i), int(j), sh), (int(j), int(i), tuple(-x for x in sh)))

def check_graph(g, sg):
    pts = g['frac']; edges = Counter(edge(i,j,sh) for i,j,sh in g['edges'])
    operations = []
    for op in sg.operations():
        R = np.asarray(op.rot, float) / op.DEN
        t = np.asarray(op.tran, float) / op.DEN
        x = pts @ R.T + t
        delta = x[:,None,:] - pts[None,:,:]
        dist = la.norm(delta - np.rint(delta), axis=2)
        perm = dist.argmin(axis=1)
        shifts = np.rint(x - pts[perm]).astype(int)
        shift_error = max(float(np.max(abs(R @ sh - np.rint(R @ sh)))) for _,_,sh in g['edges'])
        moved = Counter(edge(perm[i], perm[j], shifts[j] + np.rint(R @ sh).astype(int) - shifts[i])
                        for i,j,sh in g['edges'])
        Q = g['A'].T @ R @ la.inv(g['A'].T)
        row = dict(operation=op.triplet(), node_error=float(dist[np.arange(len(pts)),perm].max()),
                   node_bijection=len(set(perm)) == len(pts), integer_shift_error=shift_error,
                   missing_edges=sum((edges-moved).values()), extra_edges=sum((moved-edges).values()),
                   metric_error=float(la.norm(Q.T@Q-np.eye(3))))
        row['passed'] = (row['node_bijection'] and row['node_error'] < 5e-12
                         and row['missing_edges'] == row['extra_edges'] == 0
                         and shift_error < 5e-12 and row['metric_error'] < 5e-12)
        operations.append(row)
    return dict(all_operations_pass=all(r['passed'] for r in operations),
                operation_count=len(operations), operations=operations)

def main():
    start=time.time(); storage()
    source=PROJECT/'code/rcsr_net.py'; snapshot=ROOT/'validated_catalog_rcsr_net.py'
    shutil.copyfile(source, snapshot)
    ld={}; exec(compile(snapshot.read_text(encoding='utf-8'),str(snapshot),'exec'),ld)
    nets=ld['read_cgd']()
    catalog=read(PROJECT/'data/atlas_ec/ec_catalog.json')
    candidates=sorted({r['name'] for kind in ['selected','rejected'] for r in catalog[kind]})
    assert len(candidates)==938, len(candidates)
    old=old_rows(); old_names={r['name'] for r in old}
    old_catalog={r['name']:r for r in catalog['selected']}
    graphs=[]; rejected=[]; checks=[]; oversized=[]
    for k,name in enumerate(candidates):
        g=ld['load_sym'](name,nets)
        if g is None or not g['ok']:
            rejected.append(dict(name=name,reason='load_sym not ok',
                nodes=None if g is None else len(g['frac']),
                degrees=None if g is None else g['deg'].tolist(),
                required_cn=None if g is None else g['cn'].tolist()))
            continue
        if len(g['frac'])>12:
            row=dict(name=name,reason='cell exceeds 12 nodes',nodes=len(g['frac']))
            rejected.append(row); oversized.append(row)
            continue
        sg=gemmi.find_spacegroup_by_name(g['net']['group']+(g['setting'] or ''))
        check=check_graph(g,sg)
        lengths=np.array([la.norm((g['frac'][j]+sh-g['frac'][i])@g['A']) for i,j,sh in g['edges']])
        graph=dict(name=name, frac=g['frac'].tolist(), cn=g['cn'].tolist(),
                   edges=[[int(i),int(j),list(map(int,sh))] for i,j,sh in g['edges']],
                   A=(g['A']/lengths.mean()).tolist(), lengths=(lengths/lengths.mean()).tolist(),
                   space_group=sg.xhm(), crystal_system=sg.crystal_system_str(), setting=g['setting'],
                   nodes=len(g['frac']), edge_count=len(g['edges']), mean_parent_length=float(lengths.mean()))
        graph['graph_sha256']=identity(graph)
        dump(DEST/'graphs'/f'{name}.json', graph)
        graphs.append({key:graph[key] for key in ['name','graph_sha256','nodes','edge_count','space_group','crystal_system']})
        checks.append(dict(name=name,space_group=sg.xhm(),**check))
        dump(DEST/'symmetry'/f'{name}.json',checks[-1])
        if not check['all_operations_pass']: print('SYMMETRY EXCEPTION',name,flush=True)
        if (k+1)%100==0: print('PREPARE',k+1,len(candidates),'valid',len(graphs),flush=True)
    names={g['name'] for g in graphs}; validation=read(PROJECT/'data/loader_symmetry_validation.json')
    counts_changed=[dict(name=g['name'],old_nodes=old_catalog[g['name']]['nodes'],new_nodes=g['nodes'],
                        old_edges=old_catalog[g['name']]['edges'],new_edges=g['edge_count'])
                    for g in graphs if g['name'] in old_catalog and
                    (g['nodes']!=old_catalog[g['name']]['nodes'] or g['edge_count']!=old_catalog[g['name']]['edges'])]
    out=dict(storage=storage(),candidate_count=len(candidates),graph_count=len(graphs),graphs=graphs,
             rejected=rejected,oversized=oversized,new_vs_initial_catalog=sorted(names-old_names),removed_vs_initial_catalog=sorted(old_names-names),
             common_vs_initial_catalog=len(names&old_names),node_edge_count_changes=counts_changed,
             validation=dict(reported_ok=validation['ok'],matches_count=len(graphs)==validation['ok'],
                matches_rejected={r['name'] for r in rejected}=={r[0] for r in validation['bad']},
                reported_gain=validation['gain'],gain_already_in_initial_catalog=sorted(set(validation['gain'])&old_names),
                reported_gain_not_in_validated_catalog=sorted(set(validation['gain'])-names)),
             hashes={str(p):sha(p) for p in [source,snapshot,Path(ld['CGD']),PROJECT/'data/loader_symmetry_validation.json',
                     PROJECT/'data/atlas_ec/ec_catalog.json',ROOT/'initial_catalog_beam.py',ROOT/'initial_catalog_validate.py',
                     ROOT/'atlas/atlas_ec.py',ROOT/'bloch_scalar_3.py']},seconds=time.time()-start)
    publish('validated_catalog_catalog.json',out)
    publish('validated_catalog_graph_symmetry.json',dict(nets=checks,nets_count=len(checks),
        operations_count=sum(r['operation_count'] for r in checks),
        all_pass=all(r['all_operations_pass'] for r in checks),
        exceptions=[r for r in checks if not r['all_operations_pass']]))
    print(json.dumps({k:v for k,v in out.items() if k not in ['graphs','rejected','hashes']},ensure_ascii=False,indent=2))
    print('initial_catalog solver seconds',sum(r['seconds'] for r in old),'max',max(r['seconds'] for r in old))
    assert len(graphs)==878 and out['validation']['matches_rejected']
    assert all(r['all_operations_pass'] for r in checks)

if __name__=='__main__': main()
