> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# C5: nonlinear reference-generated Galerkin reduction

Frozen before any C5 candidate prediction or nonlinear truth. Historical paths and C1 outcomes have been seen. They support retrospective diagnosis only. The retrospective diagnosis was completed before specifying this reduction. No historical C5 score is a validation result.

## One physical reduction

Use the unchanged four-element, radius/parent-length 0.02 beam energy Pi(x,rho)=U(x)+rho*W(x), W=p_Gamma(V-V0). Construct every basis vector at zero load. Write K0=U'', l=W', H=W'', T=U''' and a=-K0^-1 l, S=a^T K0 a. Select the softest invariant initial-stress eigenspace; project a into it, or use its first numerical basis vector if that projection vanishes. Normalize phi^T K0 phi=S, orient -phi^T l>=0, h=-phi^T l/S, u=a-h*phi. This is the C2 choice, including the same degeneracy tolerance 1e-6.

Let A_perp=K0^-1-phi phi^T/S. The second-order static relaxation has coefficients

- w0=-A_perp{T[u,u]/2+Hu};
- w1=-A_perp{T[phi,u]+Hphi};
- w2=-A_perp T[phi,phi]/2.

The reduced space is span{phi,u,w0,w1,w2}. Its orthonormalized columns B satisfy B^T K0 B=S I. Remove numerical zero/dependent columns by column normalization and relative SVD tolerance 1e-10. This is a numerical rank tolerance, not a fitted mechanical parameter. Derivatives use the symmetric Hessian difference and half step already defined by C2, geometric scale 1e-4 and bounds [5e-6,0.01]. If the invariant sector is absent, use span{a,-K0^-1(T[a,a]/2+Ha)}. Record rank and singular values.

Follow the connected stationary branch of the exact restricted potential E_G(y,rho)=Pi(By,rho)/S, satisfying B^T grad Pi=0. Retain the full beam geometry, rather than truncating E_G at quartic order. The reference-generated passive directions acquire independent nonlinear amplitudes. Never enrich B from observed paths, residual snapshots or test outcomes. There are no fitted constants, regression, selected Padé orders, empirical rescalings or outcome-dependent switches.

At x=By evaluate full consistent element and cell tangents. Use the full invariant/complementary Gamma generalized eigenvalues, sampled Bloch eigenvalues and relaxed acoustic minimum, normalized by each unloaded stiffness. The continuous prediction is therefore the full invariant eigenvalue, not scalar E_qq. Competing sectors are evaluated on the reduced nonlinear branch, not rho*a+rho^2*b. This is Galerkin equilibrium, not the full nonlinear truth solve. Record the full force residual in omitted directions as a diagnostic; do not fit a rejection threshold.

The first reduced pressure turning point predicts fold. The first non-invariant Gamma, sampled Bloch or acoustic zero predicts sector change. No event through rho=1.30 predicts passage. Order events by arclength, using the existing 2e-5 pressure tie tolerance. A full invariant eigenvalue crossing before the reduced fold, outside that tolerance, is an unresolved invariant instability and gives an abstention. It is not called a turning point or passage. Every abstention is incorrect in accuracy denominators.

Continuation uses the K0/S arclength metric: initial step .05, maximum .25; pressure increments .05 below .85, .01 thereafter; projected residual 1e-10 and arclength residual 1e-12; at most 25 Newton iterations and 30 step halvings. Reject a correction exceeding .3 of the step. Locate first events by bracketed arclength roots, tolerance step*1e-10. Continue to the first completed pressure dip after the first fold, or first increasing crossing of rho=1.30. Maximum 4000 accepted steps. Incomplete numerical predictions abstain; incomplete continuous minima remain bounds. Do not relax tolerances after truths start.

## Fresh population and fixed draw

The existing atlas has only five graph-available invariant names outside the census and C1 draw before the wider prior-use check. Raising its old 1500-coordinate limit cannot supply an enriched test. Expand the reference inventory to the locally available 2026 RCSR file at [local path omitted]. Hash its bytes in data/new_samples/D_pool.json. Use three-letter names, the atlas symmetry-aware graph loader/degree validation and mean-parent-length normalization, at most 24 conventional nodes (formerly 12), and estimated four-element dimension <=2200 (formerly 1500 for prospective comparisons). Require positive unloaded stiffness, symmetry defects <=1e-6, and an unambiguous first Gamma pencil label: invariant energy fraction >=1-1e-6 or <=1e-6. Mixed labels are excluded before draw.

Exclude the 118 census names, all 40 C1 names, earlier nonlinear paths, C3 loaded spectra, and every locally enumerated named numerical experiment or joint result/cohort record. Unloaded atlas spectra, geometry and irrep inventories remain allowed reference information. Save the conservative filename/joint-record check, reasons and hashes. It cannot certify experiments absent from the accessible project. Exclude exact embedding duplicates of previously used or selected nets under the C1 metric/origin/axis/node/edge signature. This is not arbitrary periodic graph-isomorphism certification.

Seed text: `Paper C C5 fresh nonlinear modal reduction 2026-12-08 v1`. Its SHA-256 first 16 hexadecimal characters give the integer seed for numpy default_rng. Starting with sorted lists, permute in this fixed order: new CGD names absent from the 878-net atlas and prior-use check; remaining atlas nontrivial names; remaining atlas invariant names. Take remaining eligible atlas-invariant names up to 20, and the first 20 eligible atlas-nontrivial names. Then qualify the new-CGD permutation with reference calculations only, filling deficient strata until 20 invariant and 20 nontrivial nets are obtained. Selection never uses C5 predicted class, nonlinear information or desired fold/pass labels. Interleave the selected invariant/nontrivial lists for execution.

Save/hash the draw, graphs and reference qualifications before predictions. Screening is limited to two core-hours. If either quota cannot be reached, freeze the smaller draw and report quota INCONCLUSIVE. Do not substitute used nets or change seed/filter. This is an invariant-enriched, size-filtered RCSR population, not the PD-only census. The new first-Gamma irrep definition serves both stratification and baseline; distinguish it from the old atlas homogeneous-label convention.

## Seals and nonlinear truths

Seal this protocol and input/code manifests before C5 predictions. Compute every selected prediction and baseline without reading C5 truths. Once every selected net has a prediction or explicit abstention, seal one manifest containing protocol, draw, graphs, code and every prediction. No C5 truth starts before that complete seal. Both per-net prediction times and the full seal must precede every truth. No refits, revised frozen predictions or new thresholds after unsealing. Implementation errors require a separately disclosed amendment, never silent replacement of this test.

Truths use the five byte-identical census sources under c4_engine: vf_env, vf_model, vf_path, predictor and census. Only the graph data provider points to newly validated graphs. Test the same seven nonzero half-integer Bloch vectors plus at most two critical vectors returned by original crit_k, sealed per prediction. Acoustic search is unchanged. The full-space truth corrector is not projected into B or the invariant subspace.

For continuous diagnostics extend stopping to the first recovered pressure minimum or rho=1.30, with no early sector-loss stop; retain original steps, tolerances and 4000-step cap. First-event class uses original census truth_from_events ordering and invariant/fold mapping. A fold includes shallow recovering turning points; separately flag invariant-only events. A completed first-loss search or window passage is valid for three-class scoring even if its later continuous extension times out. Timeout before any located first event or certified window endpoint is censored. Residual >1e-9 or symmetry defect >1e-6 invalidates subsequent principal-branch observations. A preceding located event remains valid only if preceding rows and its located residual passed these checks. Retain every stop and partial observation.

## Primary gates

Evaluate all selected nets; none is a known/nonblind case. Historical controls remain separate. Irrep-only predicts fold for invariant-first and sector change otherwise; always-change predicts sector change for all. C5 abstentions count as wrong. Use exact two-sided McNemar/binomial tests on discordant correctness pairs, requiring C5 strictly more correct and p<0.05 against EACH baseline. Both must pass, an intersection-union claim without selecting the favorable comparator. Passage recall must exceed 0.50 and fold recall must exceed 0.50. Fisher exact tests of fold selection are descriptive, not substitutes for paired gates.

Coverage requires both quotas, at least 32/40 valid first outcomes, at least three observed folds and five passages. A smaller frozen draw has coverage INCONCLUSIVE. No observed-class enrichment or replacement after truths.

Report complete-case counts, confusion and exact paired probabilities. For each censored net consider all three possible true classes, holding predictions fixed. For each paired gate obtain all possible (wins,losses) by dynamic programming; for each recall obtain all possible (true positives,total class count). Gate PASS means every possible completion passes; FAIL means every completion fails; otherwise INCONCLUSIVE. Overall PASS requires coverage and every primary gate PASS. Overall FAIL requires coverage and at least one certified FAIL gate. Otherwise overall INCONCLUSIVE. Store ranges, counts, discordances and denominators. This conservative per-gate rule never substitutes favorable completions.

## Continuous secondary: C4 agreement targets

Predicted and observed m are the minimum full invariant generalized eigenvalue along the principal branch from zero to the first completed load dip or first increasing rho=1.30 crossing. Use accepted rows and the refined endpoint; record sampled-minimum neighborhoods. Dip is first maximum minus first following minimum, zero if the complete window has no fold. Record first fold pressure only where a turning point exists. An unfinished descending segment does not establish a minimum.

Require >=80% of selected nets to give accepted prediction/complete observed-minimum pairs, at least five negative and five positive observed minima. Floor: 1e-6; sign-zero band: +/-1e-6. Gates: Spearman rank >=0.80 and two-sided p<0.01; median absolute log10 magnitude error <=log10(2); 90th percentile <=1 decade; sign agreement >=90%. All are required. Insufficient coverage/signs gives INCONCLUSIVE; otherwise any failure gives FAIL. Report dip and fold-pressure errors separately, without fitting slopes or normalization. Historical/C1 C4 results remain unchanged and separate.

## Local execution and stopping

One numerical process, one BLAS/OpenMP/Numba thread, below-normal priority, <=2 GiB RSS and >=2 GiB free-memory reserve.  Total computation budget <=15 CPU core-hours, including diagnostics, screening, benchmarks, predictions, truths and scoring. Screening <=2 core-hours, predictions <=300 CPU seconds per net, truth extensions <=1000 CPU seconds per net. Aggregate budget takes precedence; reserve 120 CPU seconds for scoring. Accepted-state checkpoints use atomic two-slot commit pointers. Process slices are <=29 minutes. A detached controller resumes wall-slice stops. Resource guards retain partial states and stop safely. Missing truths are censored; unresolved minima remain bounds. Score automatically only at terminal completion or aggregate-budget stop. A fresh launch resumes checkpoints and never recomputes or replaces sealed predictions.
