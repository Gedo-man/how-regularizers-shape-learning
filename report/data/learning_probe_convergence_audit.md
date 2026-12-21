# Post-freeze linear-probe convergence audit

- Audit date: `2026-07-31`
- Scope: seed-0 checkpoint-level linear probes only
- Frozen analysis plan: version `1.1` (unchanged)

The initial probe analysis standardized every layer's training features and fit
logistic-regression probes with L-BFGS and a 500-iteration budget. All 120
animal-versus-vehicle probes converged, but 33 of 120 ten-class probes reached
the iteration limit and emitted `ConvergenceWarning`. Those 33 values should
not have been presented without a convergence qualification.

The numerical correction changed no model weights, examples, labels, layers,
checkpoints, regularization conditions, hypotheses, solver, scaling procedure,
regularization strength, or evaluation endpoint. Only the affected ten-class
fits were repeated with a 2,000-iteration ceiling. The analysis now records
the convergence flag and iteration budget for every probe and fails if any fit
does not converge.

After correction, all 240 classifiers converged: 120 coarse and 120 fine. The
largest observed ten-class iteration count was 741. Across the 33 repeated
fits, validation accuracy changed by at most 0.0016, or 0.16 percentage points.
Coarse-probe accuracy and all representation-geometry measurements were
unchanged.

Artifact fingerprints:

- Initial `representation_results.csv`: `3aaa5862bf4eabc14be35ed40f4cf7086b699364d01ae16faa2d2652d307e584`
- Corrected `representation_results.csv`: `b15630a9a0e48755b0727bd58742784dacfb7b37aec4b39f21b3294bbf25cb9a`

This is a disclosed numerical remediation after the frozen plan, not a new
confirmatory analysis. The representation study still uses seed 0 only.
