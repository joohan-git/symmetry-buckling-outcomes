> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# C4 v1: continuous invariant-branch prediction, 2026-12-07

## Status and hypothesis

This is a frozen **post-unsealing analysis**, not a new blind prospective test. The C1/C2 outcomes, the independent independent review, and its reported shallow tcg/ecu recoveries are already known. Freeze this document and c4_inputs.json with SHA-256 before extracting or scoring C4 minima or dips. Preserve every C1/C2/C3 protocol, seal, prediction and result. Use only the already frozen C2 invariant energy polynomial; no new mechanical coefficient, regression, fitted scale, offset, choice of polynomial order or threshold search is allowed.

Hypothesis: the signed minimum curvature of the connected reduced equilibrium branch predicts the signed minimum invariant tangent stiffness of the full branch, including positive passages and negative excursions through shallow turning points. Test a parameter-free identity plot, not a fitted collapse. A successful comparison would support this observable at the fixed model and window; it would not by itself establish a universal cusp law.

## Fixed populations and inputs

Historical: the fixed 72 PD-only evaluation names in check.json, excluding calibration and unresolved names exactly as before. Prospective-origin: the fixed 40 C1 names, with known four, nominally blind 36 and temporally sealed 26 flags preserved separately. The primary prospective-origin metric uses all cases with an observed diagnostic endpoint; report nominally blind and time-sealed subsets separately. These outcomes have been unsealed, so C4 is post-unsealing even for time-sealed C2 predictions.

Use the full-precision energy_polynomial from c2_old_predictions or c2_predictions. Its coefficient indexing is E(q,rho)=sum E[i,j] q^i rho^j, with E_qq(0,0)=1 and the C2 pressure normalization rho=p/p_Gamma. Require a present invariant polynomial and the frozen energy_coefficient_difference <=0.05. C2's separate competing-sector derivative failure does not invalidate a converged invariant polynomial; preserve the C2 abstention flag in the data. A failed/missing invariant prediction counts against C4 predictive coverage, never as passage or zero stiffness.

All 72 historical census summaries are event records, not a complete collection of step diagnostics. Inventory older path filenames and existing Figure 3 records without selecting on minima. Regardless of partial historical availability, use a uniform new 72-net diagnostic sequence if the complete matching collection is absent. Keep existing paths as checks, not selectively substituted outcomes.

## Continuous branch and exactly matched endpoints

Reduced branch: follow F(q,rho)=E_q=0 continuously from (0,0), initially in the increasing-pressure direction. Use pseudo-arclength continuation and retain negative E_qq segments. Do not jump between stable roots at a fold. The former C2 stable-root trace stops at the fold and cannot supply a signed stiffness minimum by itself.

The diagnostic interval starts at zero and ends at the earlier of:

1. the first increasing-path crossing of rho=1.30;
2. the first pressure minimum following the first pressure maximum (the first completed load dip).

Locate crossings/turning endpoints along the connected branch. The first pressure maximum is a fold even if the load recovers shortly afterwards. The interval deliberately includes the descending branch. It does not extend into a second loading cycle. A branch ending by CPU/wall/memory/step limits, loss of equilibrium, or invalid geometry before either endpoint is censored. In particular, fold_passed after a fixed 0.003 pressure drop does **not** prove that the invariant minimum or full load dip was observed.

Reduced continuation uses a normalized tangent proportional to (-F_rho,F_q), oriented continuously. Newton correction enforces F=0 and the arclength plane, with scaled residual <=1e-10. Maximum step is 0.25 in (q,rho); pressure increments are capped at 0.05 below rho=0.85, 0.01 below 0.95 and 0.005 thereafter. Maximum 50,000 accepted steps; 30 step halvings on failed correction. Repeat with all step caps halved. Require minimum-stiffness differences <=max(1e-5,0.02*abs(finer minimum)) and pressure/dip differences <=1e-5. Use the finer result; otherwise declare numerical abstention. These are numerical convergence checks, not tuned agreement criteria.

Observed branch: use the original four-element symmetric-endpoint census model, alpha=0.02, original p_Gamma and original census extra_k. Preserve the byte-identical vf_env.py, vf_model.py, vf_path.py, predictor.py and census.py files. The new wrapper may redirect output/cache directories, record diagnostics, restore a checkpoint, and detect the diagnostic endpoint. It must not change the energy, Newton equations, step adaptation, tolerances, tested sectors or pressure scale.

For new historical diagnostics call the original trace with rmax=1.30, dr_fine=0.01, **stop_after_fold=infinity and stop_after_loss=None**. This explicitly extends the observation past the census's early fold/competing-loss stops; it is not a replacement census truth. Stop at the first recovered pressure minimum as defined above. A competing instability does not terminate this mathematical principal-branch diagnostic. Record every accepted step's invariant/nontrivial Gamma, acoustic and tested Bloch stiffnesses, residual, volume, symmetry defect, amplitude and pressure tangent, plus restart state. Preserve the original 4000-step cap. Symmetry defect >1e-6 or accepted-step residual >1e-9 makes the affected interval invalid/censored. No symmetry projection of iterates is introduced.

The wrapper may restore the recorded local continuation variables at the original loop boundary using a Python trace hook; the source files remain byte-identical. Validate interruption/restoration against an uninterrupted cheap control before the sequence. Record hashes and the exact restart mechanism. The guard stops are external resource control, not changes to mechanical stopping events.

For prospective-origin observations use only the existing c1_paths step rows, with the same interval definition. If the stored path reaches the window or completes its first dip, the observable is available even when later rows exist. Other truncated paths provide one-sided bounds, not completed minima. Do not rerun or overwrite C1 paths. Existing rows need no saved displacement to extract their recorded invariant generalized eigenvalue. An endpoint bracket from adjacent stored rows is adequate; report its pressure width and the sampling limitation. A negative-to-positive tangent crossing brackets recovery. Partial descending branches such as sow remain censored.

## Observables

Primary prediction m_hat=min E_qq(q,rho) over the reduced interval. Primary observation m=min lambda_inv along the corresponding full interval, where lambda_inv is the lowest invariant Gamma generalized eigenvalue of K(x,p) v=lambda K0 v, as stored in each row's inv field. Both equal one at zero load. Use the minimum of the accepted diagnostic samples including the located endpoint; do not smooth, fit, drop a negative point, or replace a turning point by zero. The primary observed quantity is a sampled minimum; record the local sample spacing. For pre-existing prospective rows, include only rows through the recovery bracket or first window-crossing bracket, and flag bracket-limited extraction.

The reduced curvature is a statically condensed scalar curvature, whereas the observation is a lowest generalized eigenvalue. They share the unloaded normalization and a simple-fold zero but are **not identically the same finite-displacement quantity**. The test asks whether the one-mode approximation predicts that eigenvalue's minimum without fitting; it does not assert an exact identity. Coordinate-dependent Schur-complement curvature must not silently be relabelled an exact modal eigenvalue.

Secondary: load-dip depth Delta=rho_first_max-rho_first_min >=0 when the first dip is complete, zero when the window is reached without a fold. If a fold occurs but recovery is unobserved, report only the observed lower bound; a cutoff-sized drop is not a completed dip. Use stored located fold events when present and tangent-sign brackets for recovery. Also report rho_fold and its signed relative prediction error when both branches have a fold. No predicted fold is counted as a matched fold solely because an unrelated sector crosses zero.

## Metrics and frozen pass criteria

For each historical and prospective-origin population separately, compare paired completed minima on the identity line. Use Spearman rank correlation (average ranks for ties, two-sided p), signed minimum agreement, and magnitude error

e=abs(log10(max(abs(m_hat),1e-6)/max(abs(m),1e-6))).

The numerical floor is fixed at 1e-6. Sign classes are negative below -1e-6, near-zero within +/-1e-6, and positive above 1e-6. Report every point, including opposite signs. No multiplicative alignment, optimized axis or regression is permitted. Primary PASS requires all of:

- historical: at least 58/72 completed, numerically valid pairs, including at least five negative and five positive observed minima;
- prospective-origin: at least ten completed, numerically valid pairs, including at least two negative and two positive observed minima;
- Spearman r_s >=0.80 with p<0.01;
- median e <=log10(2) and 90th percentile e <=1 (linear quantile convention);
- sign-class agreement >=0.90.

Record coverage denominators, every abstention and censoring reason. Missing predictions count against coverage; do not remove them from the inventory. If observed/paired coverage or sign representation is insufficient, the population verdict is INCONCLUSIVE. If coverage is sufficient and any accuracy criterion fails, FAIL; PASS requires every criterion. The temporally sealed and nominally blind subsets get descriptive metrics, not invented rescaled coverage gates. No success statement for all 72 is made from only the completed subset without its coverage and missingness.

Report secondary dip-depth Spearman and the same floored magnitude errors, and fold-pressure median/max absolute relative errors and fraction within 5%. Dip and fold-pressure metrics are secondary, without separate success gates. Report censored minima as m <= current sampled minimum, and censored dips as Delta >= observed drop; show open symbols/arrows separately from paired points. Unknown completion values are continuous and unbounded here, so do not import C1's finite binary-completion enumeration.

## Output, budget and execution

Seal C4 polynomial predictions separately before extracting/scoring C4 observed minima. Save c4_predictions/, a prediction manifest/hash, c4_observations/, data/prospective/C/scores.json and figure CSV/JSON with provenance. Figure: one signed-log identity plot of predicted versus observed minimum stiffness across folds, shallow recoveries and passages, with historical/prospective symbols; a companion dip panel may show the secondary observable. No fitted collapse curve. 

One local numerical solver, one BLAS/OpenMP/Numba thread, <=2 GiB RSS, at least 2 GiB free memory before work, below-normal priority on the execution environment. Total new C4 CPU budget <=12 core-hours, including scalar calculations, checks and path work. Numerical slices <=29 minutes wall time; per-net continuation CPU <=1500 seconds in total, including resumed slices. Save accepted-state checkpoints periodically and on clean exit. A watchdog enforces memory, wall-slice and cumulative CPU caps. No simultaneous C4 numerical solvers; a monitor thread may perform resource checks only. At a resource stop, preserve costs and checkpoints and list uncompleted jobs.  Score once the sequence has a terminal record for every requested net, or the budget stops it; keep partial progress unscored while work is running.
