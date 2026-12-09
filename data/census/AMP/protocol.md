> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# Protocol (pre-registered 2026-12-04, before any outcome beyond the calibration nets wft, wff, wfd was evaluated)

Calibration nets (only these were used to build/tune the predictor): wft, wff, wfd. Calibration outcome with the frozen code:
wft AMP fold 0.99114 (truth non 0.99156, fold 0.99163), wff AMP acoustic 1.00048 (truth non+acoustic 1.00112), wfd AMP FAIL (branch hop at amplitude ~3.3, truth non at amplitude 7.5, 1.0599).
(Calibration numbers above are from the version before the in-step bisection and the critical-k additions; the frozen code re-runs the three nets inside the census and those numbers are the ones reported.)
LIN on the three: inv 1.0011 / 1.0018 / 1.0013 (min over sectors).  Earlier discarded attempt: load-parametrised one-Newton-step state (fails: wft non 1.226).
Formula: formula.md. Code: predictor.py (Predictor.lin_cross = LIN, Predictor.amp_first_loss = AMP), census.py (driver), vf_model.py, vf_path.py (truth tracer, copy of verify_f1 with a 1500 s CPU budget per net).

## Population
- 78 PD-only nets: class 'PD-only-nonvolumetric' in f1_atlas_labels.csv (r/l=0.02), listed in population_lists.json.
- Others: all non-PD-only nets with a graph file and estimated dof n = 6(N+3E)+3 <= 1500 (794 eligible), listed in population_lists.json.
  Draw: seed = int(first 16 hex digits of SHA256(protocol.md as saved), 16); np.random.default_rng(seed).permutation(sorted eligible names); take first 40 that run without error
  (a net with an exception is logged and skipped; the next in the permutation is used).
- 4 elements per strut, symmetrized element, r/l = 0.02, load ratios relative to same-mesh first Gamma linear root p_lin.

## Truth
Full-space pseudo-arclength continuation of the principal branch to r = 1.30 (vf_path.trace), events located by root finding: Gamma inv, Gamma non-invariant, Bloch minimum over 7 half-integer k plus
up to 2 linear-critical k per net (predictor.crit_k, at the linear state), acoustic (60x120 grid, refined at the event) and fold (tangent). First loss = event with smallest amplitude along the path.
Class: inv (fold or inv eigenvalue), non, bloch, acoustic. Events within 2e-5 in r of the first are simultaneous (tie classes). Path stops 0.002 after the first non-invariant loss, 0.003 after a fold.
All nets recomputed (verify_f1 values are only used as a cross-check, not as truth). Limits: no k search beyond the half-integer set and the linear critical k (the critical k of the nonlinear state can differ, as in fna);
acoustic only on a coarse direction grid. Truth 'none' = no loss to r = 1.30 and status reached_rmax; timeout (1500 s CPU), stalled, step_cap = unresolved, excluded and listed.

## Metrics (score.py)
- PRIMARY = kind/sector. LIN first loss = minimum over sectors of the LIN crossing (r 0.5..1.6). LIN misorders a net if its class is not in the truth tie classes (truth 'none': LIN predicting any loss <= 1.30 is a misorder; none/none is a match).
- SECONDARY = load error, reported separately: p*/p_true - 1 (only where truth has a loss), median/mean/max, fraction within 2% and 5%.
- Combined predictor = AMP first event; a LIN crossing in non/bloch/acoustic below it stands. AMP FAIL falls back to LIN, is counted as a predictor failure and is listed.
- "Correct within 2% / 5%" = class in tie classes AND |load error| <= 2% / 5% (none/none correct). Reported for the predictor and for LIN.
- Reported per population (78 PD-only minus 3 calibration nets = 75 evaluation; 40 others), pooled, calibration nets separately. Every failure listed. No refit after this freeze.

Amendment 1 (before any non-calibration net outcome was used): the first launch (apo 809 s CPU for a crossover net, bpf 23 s) showed crossover nets would cost ~13 min each; truth continuation now uses r-step cap 0.01 above r=0.95 (was 0.004). Predictor, formula and scoring unchanged. The two outcomes seen (apo: truth none, AMP fail; bpf: truth fold) are PD-only nets and are re-run; this amendment changes census.py and the seed.

## Hashes (SHA256)
- formula.md: [internal checksum omitted]
- code/predictor.py: [internal checksum omitted]
- code/census.py: [internal checksum omitted]
- code/score.py: [internal checksum omitted]
- code/vf_model.py: [internal checksum omitted]
- code/vf_path.py: [internal checksum omitted]
- code/vf_env.py: [internal checksum omitted]
- population_lists.json: [internal checksum omitted]
