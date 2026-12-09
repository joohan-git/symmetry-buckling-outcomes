> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# mesh8 protocol (frozen 2026-12-06 before any 8-element outcome of a census net was seen)

Question: are the 25 "no loss to 1.30 p_lin" PD-only nets of source/census artefacts of 4 elements per strut?
Method: rerun the truth path only (vf_path.trace, same code, hashes below) at div=8 elements per strut, mode 'sym', r/l=0.02, rmax 1.30, same flags as census.py get_truth
(dr_fine .01, stop_after_fold .003, stop_after_loss .002), same checks: Gamma inv/non sectors, 7 half-integer k, up to 2 linear-critical k (crit_k run at div=8 on the 8-el frame), acoustic grid, fold.
Not rerun: predictor (AMP), LIN. Truth class definitions and tie rule (2e-5 in r) as in census.py.
Only deviations: (a) vf_path.BUDGET raised from 1500 to 12000 CPU s per net (cost grows about 9x with 8 elements; smoke timing tfv 4 s -> 36 s); (b) vf_env.P path index (parents[4]) and cache dir, because the copy lives in mesh8/code; the frozen census modules are otherwise byte-identical.
Smoke test before freeze: net tfv (a fold net, not a no-loss net) at div=8 to time the code: fold r=0.998094 (4 el: 0.998095). tfv is excluded from the controls.

Nets: the 25 no-loss nets (list in lists.json, ordered by 4-el CPU cost) + 5 controls.
Controls: eligible = PD-only evaluation nets whose 4-el truth is a loss (fold 26 + symmetry-breaking 21) and 4-el truth CPU <= 100 s (cost cap; list control_eligible in lists.json, 37 nets, tfv removed from the draw).
seed = int(first 16 hex of SHA256(this protocol.md as saved), 16); np.random.default_rng(seed).permutation(sorted(control_eligible minus tfv)); first 5 are the controls.

Outcome per net (8 el): class in {inv(fold or inv), non, bloch, acoustic, none}, first_r, status. 'none' requires status reached_rmax. timeout/stalled/step_cap = unresolved (listed, never counted as a flip or as confirmed).
FLIP (no-loss net) = 8-el first loss exists at r <= 1.30. Rule fixed in advance (from caller): if more than 3 of the 25 flip, the census headline must be recomputed (then recompute the 72-net contrast table with 8-el truth where available).
Control net: 'agrees' if first class (tie classes) is the same as at 4 el and first_r differs by <= 2% (ratio 8el/4el reported); otherwise listed as a discrepancy.
If not all 25 finish (cost), the verdict is stated as: flips so far, unresolved/not run, and the maximum possible flips; no extrapolation.

Execution: two detached solver processes (census8.py 1 / 2), single-thread env, claim nets by lock file in sequence order; sequence = controls (cheap) interleaved first, then no-loss nets by ascending cost.

## Hashes (SHA256)
- code/census8.py: [internal checksum omitted]
- code/predictor.py: [internal checksum omitted] (crit_k only)
- code/vf_model.py: [internal checksum omitted]
- code/vf_path.py: [internal checksum omitted]
- code/vf_env.py: [internal checksum omitted] (edited copy; original 5362d729...)
- lists.json: [internal checksum omitted]
