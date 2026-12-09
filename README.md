# Symmetry, competing instabilities, and compaction in pressurized framework crystals

Scientific data are grouped by physical question. Protocols are redacted copies
with computing-environment details removed. Protocols and predictions were fixed
with internal timestamps before outcomes were opened, with the timing exceptions
specified in the study; they were not externally registered.

| Directory | Contents |
|---|---|
| data/atlas/ | Crystal graphs, symmetry labels, initial-stress thresholds and populations |
| data/census/ | Four- and eight-element records, linear and amplitude predictions, cohort frequencies |
| data/fold_reduction/ | Reduced polynomials, fold pressures, square-root scaling and response pair |
| data/fold_refinement/ | Final eight-element fold diagnostics and pressure shifts |
| data/passage_refinement/ | Eight-element passage diagnostics, conversion and unresolved case |
| data/passage_deformation/ | Deformation, endpoint and minimum-stiffness measurements |
| data/window_sensitivity/ | Outcome frequencies for the specified pressure windows |
| data/prospective/A/ | Fitted reliability predictor |
| data/prospective/B/ | Quartic invariant reduction and sector drift |
| data/prospective/C/ | Continuous invariant-stiffness comparison |
| data/prospective/D/ | Nonlinear invariant-basis predictor |
| data/new_samples/ | Population selection, Bloch indicator and graph exclusions |
| code/ | Computation sources only |
| scripts/ | Portable numerical replays |

A and B use the same sample; their joint scores are in data/prospective/AB_scores.json.
C uses the B polynomial inputs and supplies extracted outcomes and paired values.
The original computational labels C1, C2, C4 and C5 correspond to A, B, C and D.
Private originals are unchanged. Retained JSON numeric tokens, CSV numerical cells
and binary arrays preserve their source representations. Checksums in manifest.json
identify these public bytes. No external timestamp certification is implied.

Run these commands from any directory with Python, NumPy, SciPy and NetworkX:

```
python scripts/replay_scores.py
python scripts/replay_fold_scaling.py
python scripts/replay_response_pair.py
```

The commands recompute scores, fold scaling and the matched response geometry;
they do not fit parameters or launch continuation. Numerical source modules in
code/ also document the original solvers. Their data-provider configuration and
private checksum guards need configuration before new continuation calculations.
They are not a turnkey command interface. Code comments and identifiers have been
made neutral; NumPy decimal-place rounding uses its equivalent around alias, and
diagnostic printouts use numeric formatting. Computational arithmetic is unchanged.
No plotting, table-generation, figure-generation or manuscript-build scripts are included.
