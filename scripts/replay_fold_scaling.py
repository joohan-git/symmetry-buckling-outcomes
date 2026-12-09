"""Reproduce the retrospective leading-fold comparison from supplied records.

Run from any directory. Requires Python and NumPy; prints JSON and writes nothing.
"""
from pathlib import Path
import json,math
import numpy as np
data=Path(__file__).resolve().parents[1]/'data'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
cases=[r for r in read(data/'fold_reduction/scores.json')['rows'] if r['cohort']=='PD']
rows=[];correct=0
for r in cases:
    n=r['name'];c=read(data/f'fold_reduction/reference_predictions/{n}.json');e=np.array(c['energy_polynomial'])
    h=-e[1,1];gamma=6*e[3,0];kappa=-2*e[2,1]
    is_fold=r['truth']=='fold';correct+=int(is_fold==(gamma<0))
    if not is_fold:continue
    rho=read(data/f'census/4_element/{n}.json')['truth']['first_r']
    s=math.sqrt(2*abs(gamma)*h) if gamma<0 else None
    leading=4/(math.sqrt(s*s+4*kappa)+s)**2 if s is not None else None
    rows.append(dict(name=n,h=h,gamma3=gamma,kappa=kappa,observed_rho=rho,
        leading_rho=leading,ratio=(1-rho)/s if s is not None else None,
        exact_leading_ratio=(1-rho)/(1-leading) if leading is not None else None))
def stats(key):
    v=[r[key] for r in rows if r[key] is not None]
    return dict(n=len(v),minimum=min(v),median=float(np.median(v)),maximum=max(v))
assert len(cases)==72 and len(rows)==26 and correct==60
print(json.dumps(dict(sign_correct=correct,nets=len(cases),square_root=stats('ratio'),
    exact_leading=stats('exact_leading_ratio'),rows=rows),indent=2))
