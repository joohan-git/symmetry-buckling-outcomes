from pathlib import Path
import json, csv, math, collections, itertools
import numpy as np
import networkx as nx
from scipy.stats import linregress, beta
P=Path(__file__).resolve().parents[1]
M=P
R=P
D=M/'data/fold_reduction/critical_states'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
out={}
rows=list(csv.DictReader((R/'data/fold_reduction/fold_scaling.csv').open()))

good=[r for r in read(R/'data/fold_reduction/fold_scaling.json')['fold_rows'] if r['leading_fold_exists']]
def metrics(rr):
 x=np.array([r['sqrt_deficit'] for r in rr]);y=np.array([r['observed_deficit'] for r in rr])
 fit=linregress(np.log10(x),np.log10(y))
 return dict(n=len(rr),slope=fit.slope,pearson_r=fit.rvalue,log10_span=np.ptp(np.log10(x)),ratio_min=min(y/x),ratio_median=np.median(y/x),ratio_max=max(y/x))
out['scaling']={k:metrics(rr) for k,rr in [('all25',good),('pair_once24',[r for r in good if r['name']!='sqc']),('without_pair23',[r for r in good if r['name'] not in ['knc','sqc']])]}
out['PD_indicator_intervals']={str(n):[0,float(beta.ppf(.975,1,n))] for n in [8,64]}
gs={n:read(R/f'data/atlas/graphs/{n}.json') for n in ['knc','sqc']}
graphs={};geo={}
for n,g in gs.items():
 G=nx.MultiGraph();G.add_nodes_from(range(len(g['frac'])));G.add_edges_from((i,j) for i,j,s in g['edges']);graphs[n]=G
 A=np.array(g['A']);f=np.array(g['frac']);vec=np.array([(f[j]+s-f[i])@A for i,j,s in g['edges']])
 adj=[[] for _ in f]
 for (i,j,s),v in zip(g['edges'],vec):adj[i].append(v);adj[j].append(-v)
 # Orient every undirected vector by the first nonzero Cartesian component.
 canon=[]
 for v in vec:
  if v[np.flatnonzero(abs(v)>1e-10)[0]]<0:v=-v
  canon.append(tuple(np.around(v,12)))
 stars=[]
 for vs in adj:
  v=np.array(vs);gram=v@v.T
  stars.append(dict(degree=len(v),inversion_symmetric=all(any(np.linalg.norm(a+b)<1e-10 for b in v) for a in v),gram_upper=sorted(np.around(gram[np.triu_indices(len(v),1)],10).tolist())))
 geo[n]=dict(vertices=len(f),edges=len(vec),degree_multiplicities=dict(collections.Counter(dict(G.degree()).values())),cell=A.tolist(),edge_length_range=[float(np.linalg.norm(vec,axis=1).min()),float(np.linalg.norm(vec,axis=1).max())],undirected_vectors=[dict(vector=list(v),multiplicity=c) for v,c in sorted(collections.Counter(canon).items())],local_star_signatures=[dict(signature=json.loads(k),multiplicity=c) for k,c in collections.Counter(json.dumps(v,sort_keys=True) for v in stars).items()])
gm=nx.algorithms.isomorphism.MultiGraphMatcher(graphs['knc'],graphs['sqc'])
iso=gm.is_isomorphic()
out['geometry']=dict(graphs=geo,quotient_multigraph_isomorphic=iso,quotient_mapping=gm.mapping if iso else None,same_undirected_beam_vector_multiset=geo['knc']['undirected_vectors']==geo['sqc']['undirected_vectors'],scope='Quotient graph omits cell translations. Edge vectors and local-star signatures are geometric diagnostics, not a proof of equality of loaded equilibria or full spectra.')
import shutil
profiles=[];modeprofiles=[];state_stats={}
for n,g in gs.items():
 src=D/f'crit_{n}_d8_sym_inv.npz'
 z=np.load(src);x=z['x'];v=z['mode'];v=v/v[-6]
 f=np.array(g['frac']);A=np.array(g['A']);ux=np.r_[np.zeros(3),x[:-6]].reshape(-1,6);uv=np.r_[np.zeros(3),v[:-6]].reshape(-1,6)
 state_stats[n]=dict(rho=float(z['r']),cell_strain=x[-6:].tolist(),parent_nonaffine_translation_max=float(abs(ux[:12,:3]).max()),degree8_rotation_max=float(abs(ux[8:12,3:]).max()),degree4_rotation_magnitudes=np.linalg.norm(ux[:8,3:],axis=1).tolist())
 for e,(i,j,s) in enumerate(g['edges']):
  delta=(f[j]+s-f[i])@A;chain=[i]+list(range(12+7*e,12+7*e+7))+[j]
  Q=np.eye(3)
  if abs(delta[1])>abs(delta[0]):Q=Q[[1,0,2]]
  Q=np.diag(np.sign(Q@delta))@Q
  for field,arr in [(ux,profiles),(uv,modeprofiles)]:
   # Nonaffine beam profiles; homogeneous cell strain is compared separately.
   q=field[chain].copy();q[:,:3]-=field[i,:3];q[:,:3]=q[:,:3]@Q.T;q[:,3:]=q[:,3:]@(np.linalg.det(Q)*Q.T)
   arr.append(q)
out['geometry']['fold_motif']=dict(states=state_stats,max_nonaffine_profile_difference=float(np.max(abs(np.array(profiles)-profiles[0]))),max_normalized_mode_profile_difference=float(np.max(abs(np.array(modeprofiles)-modeprofiles[0]))),cell_strain_max_difference=float(max(abs(np.array(state_stats['knc']['cell_strain'])-state_stats['sqc']['cell_strain']))),interpretation='At the refined folds all 64 parent beams share a single local deformation profile under signed Cartesian axis permutations; degree-four joints rotate, degree-eight joints do not, and parent nonaffine translations vanish. Equal local beam deformations and cell strains explain the matched fold configurations; this check does not establish equality of the whole nonlinear branches or competing spectra.')
out['reference_matched_group']=[r for r in csv.DictReader((R/'data/census/evaluation.csv').open()) if r['name'] in ['sta','stc','std']]
print(json.dumps(out,indent=2))
