> Redacted public copy. Scientific rules and timing categories are preserved; contextual identifiers and administrative prose are omitted. References to original checksums describe private originals, not these released bytes.

# C2: reference-state asymptotic rule, version 1

Frozen before computing or scoring C2. The old 111-net outcomes and independent review are known. This is a physics-derived retrospective rule, with an outcome-blind prospective prediction set. It is not a new preregistration of the old observations. No regression, outcome-dependent threshold, coefficient selection or refit is allowed.

## Separation from C1

Read `data/prospective/A/sample.json` for names and graph dimensions only. Do not enumerate, read, import or score `data/prospective/A/outcomes/`, `data/prospective/A/diagnostics/`, C1 checkpoints or live summary outputs. The four previously known names thn, ske, sit and bsn are labelled non-blind, even though C2 does not need their outcomes. All other 36 names remain outcome-blind. Existing C1 code, processes, process record and outputs are read-only and are not changed. C2 has separate caches, checkpoints, logs and outputs.

Compute the 40 prospective reference-state predictions first, in increasing graph dimension then lexical name order. Write one JSON per net to `data/prospective/B/predictions/`, including numerical failures as failures, never as passages. Seal the complete 40-file manifest with SHA-256 before any further C1 outcome access. C1 scoring is deferred until the sequence finishes and is a separate, explicit operation; no scoring of prospective truths is part of this run.

## Model, scale and permitted information

Use the existing symmetric-endpoint four-element beam energy, free cell and alpha = 0.02. Let Pi(x,rho)=U(x)+rho W(x), W=p_Gamma[V(x)-V(0)], where p_Gamma is the first positive Gamma root of the standard initial-stress pencil on the same mesh. K=U''(0), l=W'(0), H=W''(0), T=U'''(0), D=U''''(0), and J=W'''(0). The linear hydrostatic displacement is a=-K^{-1}l and S=a^T K a. Derivatives below are taken at zero displacement and zero pressure. Small symmetric evaluations used only to estimate derivatives are permitted; nonlinear equilibrium states and path-derived coefficients are forbidden.

The wavevector set is the seven nonzero half-integer vectors plus up to two critical vectors obtained from the unloaded initial-stress Bloch search using the original 48-point search and refinement. These vectors are computed anew, without reading nonlinear event records. Gamma and acoustic comparisons use the existing free-cell and internal-relaxation definitions. The observation window is 0 < rho <= 1.30 and numerical sector ties use 2e-5 in rho.

## Invariant branch: statically condensed quartic energy

Choose the lowest-pressure invariant initial-stress mode phi and normalize phi^T K phi=S. In a relative 1e-6 degenerate eigenspace choose the direction of the K-projected hydrostatic displacement; if its projection vanishes, use a deterministic coordinate-projection basis vector. Orient phi so h=-phi^T l/S >= 0. A missing invariant subspace means no invariant candidate, not an error. Define u=a-h phi, so u^T K phi=0, and z=q phi+rho u. Set A_perp=K^{-1}-phi phi^T/S.

The transverse force at second order is f2(z,rho)=T[z,z]/2+rho H z. Eliminating the transverse displacement through that order gives

E(q,rho) = [ z^T K z/2 + rho l^T z + T[z,z,z]/6
             + rho z^T H z/2 + D[z,z,z,z]/24
             + rho J[z,z,z]/6 - f2^T A_perp f2/2 ] / S.

Terms independent of q may be retained; they do not affect the rule. This is a total-degree-four reference-state reduction, not an exact finite-pressure potential. In particular its unloaded cubic coefficient is T[phi,phi,phi]/S and its relaxed quartic coefficient is (D[phi^4]-3 T[phi,phi]^T A_perp T[phi,phi])/S. Save these and h, both raw and condensed quartic terms, and the complete polynomial coefficients. This explicitly includes the relaxation correction that an unrelaxed mode-line quartic would omit.

Follow the stable stationary root E_q=0 connected to (q,rho)=(0,0). A predicted invariant limit point is the first connected solution E_q=E_qq=0 in the window. Compute candidate roots using the polynomial discriminant, then test connection with stable roots on a rho grid no coarser than 0.0025 and one-sided refinement near each candidate. A vanishing-load-work invariant singularity is flagged separately; it is not asserted to be a generic fold. No connected invariant root loss through 1.30 means no invariant event in the truncated model, not proven nonlinear stability.

## Competing modes: the term absent from LIN

The first-order tangent is already LIN. Calling it a second-order correction would be incorrect. The actual second-order equilibrium coefficient is

b=-K^{-1}{T[a,a]/2+H a},
x(rho)=rho a+rho^2 b+O(rho^3).

The tangent expansion is K+rho K1+rho^2 K2, with

K1=T[a]+H,
K2=T[b]+D[a,a]/2+J[a].

The element-tangent coefficients follow the same expansion before assembly. For each nontrivial Gamma and tested Bloch subspace, whiten by the reference stiffness. Diagonalize the first drift matrix A1. In each relative 1e-6 degenerate drift eigenspace diagonalize A2. The second-order modal eigenvalues are 1+mu_j rho+nu_j rho^2. Keep every mode, not only the most negative mu. The first positive real root in the window across these parabolas is the competing-sector candidate. Off-diagonal mixing between distinct first-drift eigenvalues enters at the next order; it is not silently included or fitted.

For acoustics, expand the internally relaxed nine-component elasticity tensor through second order by centered differentiation of the element-tangent polynomial at zero. Contract with each direction on the existing 60 by 120 grid, whiten by the reference acoustic tensor and apply the same degenerate perturbation calculation. Refine the direction around the earliest candidate using the existing angular refinement convention, applied to the quadratic-root objective. This is a reference-state long-wavelength approximation, not the loaded acoustic spectrum.

## Outcome and baselines

The earliest invariant or competing-sector candidate inside the window decides the prediction. Output (1) invariant fold/singularity, (2) symmetry-breaking event, with nontrivial Gamma, Bloch and acoustic tie information, or (3) passage in the approximation. A numerical failure is an abstention and is never assigned class 3. Within the PD-only cohort class 2 is called a sector change relative to its invariant atlas onset. For the comparison cohort it is simply a symmetry-breaking first event.

Score the standard initial-stress pencil independently: invariant and nontrivial Gamma roots, Bloch roots at the same fixed wavevectors, and acoustic roots from the initial-stress element family with internal relaxation. Search its acoustic family from zero in increments 0.025, only up to the earlier Gamma/Bloch event plus the tie tolerance; refine brackets to 1e-8. This prevents continuing a Schur complement past an already detected bulk instability. Save all candidates and the earliest tie set. Also report the direct Bloch-below-Gamma indicator with tolerance 1e-8, including all mismatches with the historical Bloch labels.

Baselines are frozen as follows:

- Irrep-only, three classes: invariant atlas label -> invariant event; nontrivial label -> symmetry-breaking event; never predicts passage.
- Always trust LIN, three classes: take LIN's first sector, or passage if no root <= 1.30. The original repaired LIN roots are the historical comparator, not model inputs. Prospective LIN is recomputed from reference data.
- Standard pencil: its first event/tie set, or passage if no root in the window.
- Binary LIN-trust task, separately: truth means the historical LIN sector belongs to the nonlinear tie set and window passages are handled as in the original census. Always-trust predicts true; irrep-only predicts true for nontrivial atlas modes; C2 predicts trust if its event/tie set agrees with LIN under the same window convention. This binary task is secondary to the three-way physics prediction.

## Scoring and gates

After the prospective prediction manifest is sealed, compute and seal predictions for the old 111 nets. Only then join old predictions to nonlinear labels. Report full confusion matrices, accuracy, macro-averaged recall, per-class recall, numerical coverage and pressure errors on correctly assigned events. Report these for the fixed 72/39 groups, all 111, and the atlas-irrep regrouping labelled post hoc. Show sector agreement both with acoustic/nontrivial Gamma merged and with the original tie-aware labels. Count abstentions as incorrect in the headline accuracy and also report coverage-conditional accuracy.

The proposed physical rule succeeds retrospectively only if it improves three-class accuracy over both the irrep-only and always-trust-LIN baselines in the PD-only group, with two-sided exact paired McNemar p<0.05 for each comparison, and has recall >0.50 in each of the three PD-only classes. Compare with the standard pencil without assuming it must be inferior. Pressure accuracy is secondary: fraction within 5%, median, maximum and the complete errors. No pressure-error cutoff changes primary correctness. Keep the four known prospective cases separate from the 36 blind cases. No prospective success claim is made in analysis.

Report topology-equivalence and predeclared family sensitivity separately, rather than treating nominal net labels as proven independent samples. Family groups are sta/stb/stc/std/ste, vcv/vcx/vcy and wfs/wfu/wfy; exact embedded-framework equivalences identified by a graph-preserving periodic isometry are also grouped. Show leave-one-family-out results and equal-total-weight-per-family accuracy; do not estimate new coefficients from these exercises.

## Numerical implementation, checkpoints and cost

Use symmetric Hessian samples for T and D in the two directions phi and u, with a second step at half size. Scale the primary step to a maximum linear element strain/rotation of 2e-4, limited to [1e-5, 0.02] in normalized amplitude. Derive H and J from the exact cubic cell-volume expression. Obtain a,b,K1,K2 and element coefficients by symmetric evaluations around x=0 on the quadratic formal path; primary rho step 1e-3, check step 5e-4. Use the smaller-step result. Save coefficient differences and drift diagnostics. A normalized coefficient-array discrepancy >5%, K2 discrepancy >5% in the K metric, non-positive reference stiffness or nonfinite derivative causes a numerical abstention. Near-zero coefficients use an absolute dimensionless floor 1e-6 for comparison. No numerical threshold is tuned after labels are joined.

One numerical solver process, one BLAS/OpenMP/Numba thread, process RSS <=2 GiB and a 2 GiB free-memory reserve. The total new C2 plus Fig. 3 budget is 10 CPU core-hours. Benchmark the first small prospective case before projecting the remaining sequence. Checkpoint each net after reference preparation, derivative construction and prediction. A net slice is <=29 minutes; resume saved arrays, do not restart already completed stages. Stop or defer a net on a hard memory breach. sequence the rest in an source plan with measured per-net cost; do not submit jobs. No C1 resource or budget file is touched.

All prediction files contain protocol hash, graph hash, method hashes, time, cost, dimension, derivative settings, numerical status and non-blind flag. Outputs are sealed before scoring. Any implementation error is recorded as an amendment before regenerating affected predictions; original outputs and seals are retained. The mathematical rule and thresholds cannot change after scoring.

## Figure 3 selection before reruns

After old-net scoring, choose one fold, one passage and one sector-change net from the PD-only cohort. Within each historical class, prefer correctly assigned C2 cases, then minimize reference dimension and lexical name; if there is no correct case, take the smallest-dimensional member and explicitly mark the C2 disagreement. This illustrates the three mechanisms without selecting favorable pressure errors. Freeze the three names and their predictions before any new path rerun.

Use the original continuation method and perturbation set, adding restart checkpoints and saved diagnostics only. Store each accepted state, pressure, continuation amplitude, branch tangent, residual, cell volume, symmetry defect, invariant/nontrivial Gamma eigenvalues, every tested Bloch eigenvalue and wavevector, and acoustic minimum/direction. Compare these with the frozen reference-state predictions. A passage remains a finite-window observation. Do not invent a stiffness recovery or minimum if the path does not show it. Preserve an interrupted path and its status; do not draw beyond stored points.
