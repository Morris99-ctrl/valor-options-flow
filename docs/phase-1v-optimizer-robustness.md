# Phase 1V: Optimizer robustness and paired initialization diagnostics

## Objective

Extend the Phase 1U stochastic recovery benchmark so that optimizer failures are explainable and comparisons between GJR starting values are evaluated on genuinely common simulation paths.

Phase 1V is a diagnostic and research phase. It does not change the production GARCH or GJR-GARCH likelihood, parameter transformations, default starting values, iteration limits, convergence tolerances, or forecast API.

## Why this follows Phase 1U

Phase 1U showed that estimation sample size materially affects parameter recovery and forecast accuracy. It also showed that the GJR optimizer has some non-convergence at 500 observations, while the GARCH benchmark converged on all observed paths in the 100-replication experiment.

The Phase 1U initialization summaries calculate each start's parameter and forecast errors over its own available fits. When a start fails on a path where another succeeds, those aggregate error summaries use different subsets. Such summaries are useful, but they cannot by themselves isolate the effect of the initialization.

Phase 1V adds paired error deltas on the intersection of paths where both baseline and candidate fits are available. It separately reports convergence and availability across every attempted path, so failures are not hidden by the intersection.

## 1. Paired initialization comparison

For each scenario, sample size, and replication, all GJR initializations use the same simulated return path and forecast target.

Each candidate initialization is compared with baseline using:

- The same replication index.
- The same generating parameters and training returns.
- The same forecast origin and latent future variance path.
- Parameter absolute error on paths where both fits are available.
- Absolute variance and volatility forecast error on paths where both forecast errors are available.

The reported difference is:

candidate absolute error minus baseline absolute error

A negative difference favors the candidate. A positive difference favors baseline. A value close to zero indicates similar error on the paired paths.

Every comparison also reports the number of jointly available paths, paths available only to baseline, paths available only to the candidate, and paths unavailable for both.

Convergence pairing is reported separately. The counts distinguish paths where both optimizers converged, only baseline converged, only the candidate converged, or neither converged.

This design prevents differences in the successful-fit sample from being mistaken for a paired accuracy improvement. It does not eliminate selection effects from comparing only jointly available fits. Availability and convergence counts must therefore be read alongside error deltas.

## 2. Optimizer termination diagnostics

Each fit record retains the optimizer's iteration limit, final coordinate spread, final objective spread, and whether the final spreads meet the existing convergence tolerances.

The summary classifies attempted optimizations into:

- `iteration_limit_reached`: a non-converged attempt used the full configured iteration budget.
- `non_converged_before_iteration_limit`: an attempt did not converge before reaching the configured maximum.
- `non_finite_objective`: the optimizer returned a failed or non-finite objective.
- `rejected_after_optimizer_convergence`: the optimizer converged, but subsequent fitted-parameter validation did not produce an available fit.

The benchmark also reports distributions of final coordinate and objective spreads, and the count of attempts whose final spreads satisfy the configured tolerances.

These categories describe the estimator's current control flow. They do not diagnose every possible numerical cause of a failure, and a small final simplex spread is not proof that an optimum is globally optimal or statistically well identified.

## 3. Interpretation

Read the results in this order:

1. Compare convergence and fit availability across all attempted replications.
2. Inspect iteration-limit and termination classifications.
3. Compare paired absolute-error deltas, noting their common-available sample count.
4. Review parameter recovery and forecast error alongside convergence, rather than choosing an initialization on one metric alone.
5. Keep the baseline initialization unless repeated experiments show a stable, practically meaningful improvement without an unacceptable loss of availability or computational cost.

The paired deltas are descriptive Monte Carlo summaries. They are not by themselves a formal hypothesis test, confidence interval, or proof of out-of-sample market superiority.

## 4. Commands

Run a short diagnostic smoke experiment:

    python -m scripts.benchmark_volatility_recovery --replications 2 --sample-sizes 500 --scenarios gjr_moderate --horizon 5

Run a more informative initialization comparison:

    python -m scripts.benchmark_volatility_recovery --replications 100 --sample-sizes 500,1000 --horizon 5 --json-out reports/volatility-robustness-phase-1v.json

The benchmark remains seeded and deterministic for a fixed configuration. Sample sizes reuse the same scenario and replication path seed, so smaller samples are prefixes of larger samples.

## 5. Scope and limitations

- This phase does not introduce automatic multi-start fitting, warm starts, optimizer retries, or a new production fallback.
- The baseline GJR initialization remains the default.
- The likelihood, constraints, variance-targeting assumptions, 200-iteration cap, and convergence tolerances remain unchanged.
- The recovery experiments use Gaussian synthetic innovations and fixed GARCH-family generating processes.
- Paired error deltas use only common available fits. Their sample count and all-path availability counts must be reported together.
- A successful optimizer status does not establish parameter identifiability, correct model specification, or market forecast skill.
- Results do not establish options trading profitability.

## Validation

Run:

    python -m compileall -q packages services tests scripts
    python -m unittest discover -s tests -v

The full test suite must pass locally and in the existing Python 3.11, 3.12, and 3.13 CI matrix. The Monte Carlo experiment is a research tool, not a machine-dependent CI timing gate.
