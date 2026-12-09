'Merge the refinement check into the refinement atlas (no recomputation here).\n- class, lambda_LE and lambda_mu from the 8^3 Bloch recheck of every net that is PD-only at either radius plus 40 PD+LE controls\n  (source/refined_search_bloch_pdonly.json);\n- force-normalized preload residual for all rows (source/refined_search_preload.json).\nWrites data/atlas_sym/refined_search_rows.json and refined_search_summary.json (same schema as refinement, plus the residual).'
import json, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CX = os.path.join(ROOT, '_pair', '261025-1838_mech-idea', 'source')
D = os.path.join(ROOT, 'data', 'atlas_sym')
J = lambda *p: json.load(open(os.path.join(*p), encoding='utf-8'))

rows = J(D, 'validated_catalog_rows.json')
bl = {(r['name'], r['r']): r for r in J(CX, 'refined_search_bloch_pdonly.json')['rows']}
pre = {(r['name'], r['r']): r for r in J(CX, 'refined_search_preload.json')['rows']}
changed = []
for r in rows:
    key = (r['name'], r['r_over_each_parent_length'])
    p = pre[key]
    r['preload_force_normalized_residual'] = p['force_normalized_residual']
    r['preload_abs_residual'] = p['abs_residual']
    if key in bl:
        b = bl[key]
        assert abs(b['lambda_PD'] / r['lambda_PD_pressure'] - 1) < 1e-9, key
        new = dict(class_pressure_pV=b['new_class'], lambda_LE_pressure=b['lambda_LE'], lambda_micro_pressure=b['lambda_mu'])
        if any(r[k] != v for k, v in new.items()): changed.append((key, {k: (r[k], v) for k, v in new.items() if r[k] != v}))
        r.update(new); r['bloch_recheck'] = '8^3 grid, Gamma censor/4 (refinement)'

summ = dict(n_rows=len(rows), source='validated_catalog atlas + refinement check (source/refined_search_bloch_pdonly.json, refined_search_preload.json)', radii={})
for scalar_0 in (0.02, 0.05):
    rs = [r for r in rows if r['r_over_each_parent_length'] == scalar_0]
    cls = collections.Counter(r['class_pressure_pV'] for r in rs)
    bysys = collections.defaultdict(collections.Counter)
    for r in rs: bysys[r['crystal_system']][r['class_pressure_pV']] += 1
    pdo = [r for r in rs if r['class_pressure_pV'] == 'PD-only-nonvolumetric']
    win = []
    for r in pdo:
        c = [x for x in (r['lambda_LE_pressure'], r['lambda_micro_pressure']) if x]
        if c: win.append(dict(name=r['name'], window=min(c) / r['lambda_PD_pressure'] - 1))
    w = np.array([x['window'] for x in win])
    hb = [r for r in rs if r['lambda_PD_pressure'] and abs(r['invariant_fraction']) < 0.5]
    gaps = np.array([r['lambda_LE_pressure'] / r['lambda_PD_pressure'] - 1 for r in hb if r['lambda_LE_pressure']])
    f = np.array([abs(r['invariant_fraction']) for r in rs if r['lambda_PD_pressure']])
    res = np.array([r['preload_force_normalized_residual'] for r in rs])
    summ['radii'][str(scalar_0)] = dict(
        n=len(rs), classes=dict(cls), by_crystal_system={k: dict(v) for k, v in bysys.items()},
        PD_only_n=len(pdo), PD_only_invariant_n=int(sum(abs(r['invariant_fraction']) > 0.99 for r in pdo)),
        protection_window=dict(n=len(w), median=float(np.median(w)), q25=float(np.percentile(w, 25)), q75=float(np.percentile(w, 75)),
                               min=float(w.min()), max=float(w.max()), max_net=win[int(np.argmax(w))]['name'], nets=win),
        selection_rule_test=dict(n_breaking_defined=int(len(gaps)), max_gap=float(gaps.max()), n_gap_gt_1e8=int((gaps > 1e-8).sum()),
                                 n_inv_between_1e9_and_099=int(((f > 1e-9) & (f < 0.99)).sum())),
        preload_force_normalized_residual=dict(max=float(res.max()), p99=float(np.percentile(res, 99))))
by = collections.defaultdict(dict)
for r in rows: by[r['name']][r['r_over_each_parent_length']] = r['class_pressure_pV']
summ['n_nets'] = len(by)
summ['class_same_both_radii'] = sum(1 for v in by.values() if len(v) == 2 and v[0.02] == v[0.05])
summ['changes_from_validated_catalog'] = [dict(name=k[0], r=k[1], changes={a: list(b) for a, b in c.items()}) for k, c in changed]
json.dump(rows, open(os.path.join(D, 'refined_search_rows.json'), 'w', encoding='utf-8'))
json.dump(summ, open(os.path.join(D, 'refined_search_summary.json'), 'w', encoding='utf-8'), indent=1)
for scalar_0, v in summ['radii'].items():
    print(scalar_0, v['classes'], 'PD-only inv', v['PD_only_invariant_n'], '/', v['PD_only_n'],
          'window n %d median %.4f q25 %.4f q75 %.4f max %.3f (%s)' % (v['protection_window']['n'], v['protection_window']['median'],
          v['protection_window']['q25'], v['protection_window']['q75'], v['protection_window']['max'], v['protection_window']['max_net']),
          v['selection_rule_test'], v['preload_force_normalized_residual'])
print('class same', summ['class_same_both_radii'], 'changed rows', len(changed))
