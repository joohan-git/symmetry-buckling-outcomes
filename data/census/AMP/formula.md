> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# Predictor formula (frozen)

Notation: x = (free nodal dofs, 6 cell strains), p = r p_lin, F(x,p) force residual, K(x,p)=dF/dx tangent, K0=K(0,0),
p_lin = first Gamma root of the same-mesh linear pencil, x_l = -K0^-1 p_lin f_p (linear preload state at r=1, f_p = dF/dp), M = K0/(x_l.K0 x_l).
Sectors s: inv (Gamma, point-group-invariant), non (Gamma, non-invariant), bloch (min over the 7 half-integer k), acoustic (min over directions of the
homogenised acoustic tensor). lambda_s(K) = lowest eigenvalue in sector s, K0-normalised (>0 means stable).

1. Plain linear (LIN). K1 = dK/dr at r=0 along (r x_l, r p_lin) (central difference, eps=1e-4), element tangent ke1 likewise.
   lambda_s^lin(r) = lambda_s(K0 + r K1) (ke0 + r ke1 for bloch/acoustic). r_s^lin = first root. Small-r link:
   d lambda_s / dr = phi_s^T K1 phi_s (first-order perturbation along the prebuckling direction; this is the Koiter/Budiansky first-order term).
2. Amplitude-parametrised correction (AMP). phi = invariant-sector eigenvector of the lowest invariant linear root, M-unit, sign so that phi.M x_l >= 0 (NOT orthogonalised; orthogonalising makes r undetermined at small q).
   For amplitude q>=0 solve the 2-dof Galerkin problem B^T F(q1 x_l + q phi, r p_lin)=0, B=[x_l,phi], for (q1,r) (continuation in q, warm start).
   One constrained Newton corrector: [K  p f_p; (K0 phi)^T 0][dx; dr] = -[F; 0], x* = x + dx, r* = r + dr.
   Sector eigenvalues lambda_s(q) = lambda_s(K(x*, r* p_lin)). Predicted first loss: march q (dq0=0.05, x1.15 per step, step halved if r jumps >0.02),
   first event along q among: sign change of lambda_non / lambda_bloch / lambda_acoustic (linear interpolation of r in the step) and
   load maximum of r*(q) ("fold", = loss of the invariant branch). If r* exceeds 1.30 without event: no loss to 1.30. Fold requires lambda_inv falling at the load drop; a load drop with rising lambda_inv, |dr|>0.02 at dq<2e-3, q>8 or >70 steps = FAIL (family lost; evaluation falls back to the LIN prediction and counts it as a predictor failure).
   Rationale: the drag is a function of path amplitude, not of load (a load-parametrised one-Newton-step state fails at the fold, tested on wft).
3. Corrected crossing load per sector = r* at the event. LIN crossing used for "plain linear" comparison; LIN first loss = min over sectors of r_s^lin
   (inv sector reported as the invariant-mode root).

## Additions before freeze (second edition)
- k list for Bloch sectors (LIN, AMP, truth): the 7 half-integer k plus up to 2 "linear critical k" per net: 48-point grid over k1 in {0,.25,.5}, k2,k3 in {-.25,0,.25,.5}
  on the atlas-style linear Bloch pencil, best minima refined by Nelder-Mead (60 evals) (predictor.crit_k).
- Events inside an amplitude step are located by 8 bisections (sector crossings) or 10 golden-section steps (load maximum). 
- Combined predictor (done in score.py): AMP first event, except that a LIN crossing in the non/bloch/acoustic sectors at a load below it stands (covers losses before the first AMP sample r~0.9).
