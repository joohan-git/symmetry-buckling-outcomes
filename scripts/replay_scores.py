"""Read-only numerical replay of A-D from the released per-net score rows.

No continuation, fitting, graphics, tables or manuscript files are generated.
Requires Python, NumPy and SciPy. Run from any working directory.
"""
from pathlib import Path
import os
for _key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[_key]='1'
import ast,json,itertools,math
import numpy as np
from scipy.stats import binomtest,fisher_exact,spearmanr

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf8'))

def functions(relative):
    # Evaluate function definitions only: legacy drivers and their IO never run.
    tree=ast.parse((ROOT/relative).read_text(encoding='utf8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    namespace=dict(np=np,binomtest=binomtest,fisher_exact=fisher_exact,spearmanr=spearmanr,
                   math=math,itertools=itertools,CLASSES=['fold','sector_change','passage'])
    exec(compile(tree,relative,'exec'),namespace)
    return namespace

def same(a,b):
    a=json.loads(json.dumps(a));b=json.loads(json.dumps(b))
    if isinstance(a,dict):
        assert isinstance(b,dict)
        for k,v in a.items():same(v,b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14),(a,b)
    else:assert a==b,(a,b)

def main():
    first=read(ROOT/'data/prospective/AB_scores.json')
    ab=functions('code/prospective/score_AB.py');out={}
    groups={'all40':first['rows'],'blind36':[r for r in first['rows'] if not r['nonblind']]}
    for label,rows in groups.items():
        a=ab['c1_scores'](rows);b=ab['c2_scores'](rows)
        same(a,first['populations'][label]['C1']);same(b,first['populations'][label]['C2'])
        bounds=ab['binary_completions'](rows)
        same(bounds,first['populations'][label]['C1']['censoring_completions'])
        out[label]={'A':{k:v['correct'] for k,v in a['metrics'].items()},
                    'A_completion_verdict':bounds['metric_verdict'],
                    'B':{k:v['correct'] for k,v in b['metrics'].items()}}
    continuous=read(ROOT/'data/prospective/C/scores.json');c=functions('code/prospective/c4_score.py');out['C']={}
    for group in ['historical','prospective']:
        stats=c['metrics']([r for r in continuous['rows'] if r['group']==group],group)
        same(stats,continuous['populations'][group]);out['C'][group]=stats
    last=read(ROOT/'data/prospective/D/scores.json');d=functions('code/prospective/D/c5_score.py')
    primary=d['score_rows'](last['rows']);secondary=d['secondary'](last['rows'])
    same(primary,last['primary']);same(secondary,last['secondary'])
    out['D']=dict(valid=primary['valid'],accuracy=primary['accuracy'],gates=primary['gates'],
                  coverage=primary['coverage'],verdict=primary['verdict'],paired=primary['paired'])
    out['comparison']='All recomputed values match the released score records.'
    print(json.dumps(out,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x))

if __name__=='__main__':main()
