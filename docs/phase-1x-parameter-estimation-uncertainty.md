# Phase 1X: Parameter estimation uncertainty and robust predictive intervals

## Objective

Determine whether predictive intervals for Gaussian GARCH(1,1) and GJR-GARCH(1,1) become better calibrated when parameter-estimation uncertainty is incorporated. Compare a fixed-parameter predictive distribution with a parametric-bootstrap predictive mixture on identical held-out paths.

This is an opt-in Monte Carlo research phase. It does not change production estimators, likelihoods, constraints, optimizer initialization or tolerances, forecast equations, or API behavior.

## Why this follows Phase 1W

Phase 1W generated future innovations and realized-variance outcomes conditional on one fitted parameter vector and its filtered one-step conditional variance. That isolates process uncertainty, but treats estimated parameters as if they were known.

Phase 1W's high-persistence, long-horizon undercoverage motivates testing whether finite-sample estimation uncertainty contributes to interval undercoverage. Phase 1X adds a refitting bootstrap while retaining the Phase 1W fixed-parameter method as a paired reference.

## 1. Parametric bootstrap procedure

For each outer Monte Carlo replication:

1. Generate one Gaussian GARCH or GJR-GARCH training path and its held-out future path using the same data-generating scenarios and seed convention as Phase 1W.
2. Fit the existing constrained estimator to the training sample. The fit is the plug-in reference estimate.
3. Simulate B new training samples from that fitted model. Each bootstrap training sample has the same observation count as the original training sample, uses the fitted mean and long-run variance, and uses a 1,000-observation burn-in.
4. Refit the same GARCH or GJR-GARCH estimator to each successful bootstrap training sample. GJR uses the existing baseline optimizer initialization.
5. Re-filter the original outer training observations under each successful bootstrap refit's parameter vector to obtain the one-step conditional variance at the actual forecast origin. Do not use the terminal variance from the simulated bootstrap training sample, because it belongs to a different history. Then simulate K future realized-variance paths at all requested horizons. Pool these draws into a parameter-bootstrap predictive mixture.
6. Independently simulate B times K future paths from the original outer fit. This gives the fixed-parameter reference the same nominal number of predictive draws as the bootstrap mixture when every bootstrap refit succeeds.
7. Score both distributions against the exact same held-out realized-variance target for each outer replication.

The empirical distribution of bootstrap refit estimates approximates the finite-sample sampling variability of the fitted parameters under the fitted Gaussian model. Retaining each refit's complete parameter vector preserves the dependence between estimated coefficients when generating the predictive mixture.

For each bootstrap parameter draw, the fitted coefficients are re-filtered over the original outer training observations to obtain the one-step conditional variance at the actual forecast origin. The terminal state from the simulated bootstrap training sample is deliberately not used for the forecast, because it belongs to a different history. This keeps every predictive distribution conditional on the same observed outer training path while allowing the bootstrap parameter vector and its mean estimate to vary. For the realized-variance target, future bootstrap innovations are shifted by the bootstrap mean minus the original outer-fit mean before squaring. The GARCH/GJR variance recursion itself continues to use the zero-mean innovation, not this measurement offset.

## 2. Predictive distribution and paired comparison

For each outer replication and horizon, Phase 1X reports:

- Fixed-parameter central prediction intervals and empirical PIT diagnostics.
- Parametric-bootstrap mixture prediction intervals and empirical PIT diagnostics.
- Empirical coverage, covered count, 95% Wilson interval, and mean and median interval width for each confidence level.
- Paired coverage differences between methods, calculated only on outer replications where both predictive distributions are available.
- The point-forecast reference and held-out realized and latent variance means, to retain context from Phase 1W.

The paired coverage difference is bootstrap-mixture coverage minus fixed-parameter coverage. Its standard error is computed from the paired per-origin coverage-indicator differences. A positive value means the bootstrap method covered more of the same held-out outcomes; it does not by itself establish better calibration because wider intervals can cover more outcomes.

## 3. Parameter-estimation diagnostics

For every scenario and estimation sample size, the report summarizes:

- Original outer-fit parameter estimates.
- Successful parametric-bootstrap refit estimates.
- Mean, median, standard deviation, minimum, 2.5th percentile, 97.5th percentile, and maximum for each parameter.
- Outer-fit availability and optimizer status.
- Bootstrap refit attempts, successful refits, fit-status counts, and training or future simulation failures.

The reported bootstrap parameter percentiles describe the empirical refit sampling distribution under the fitted model. They are not Bayesian posterior credible intervals. They should not be interpreted as exact finite-sample confidence intervals for the unknown true parameters.

## 4. Monte Carlo resolution and interpretation

Two distinct simulation counts matter:

- B, the number of bootstrap training samples and refits, controls the resolution of the parameter-estimation distribution.
- K, the number of future paths simulated from each successful refit, controls the conditional future-process simulation effort. The maximum mixture draw count per outer fit is B times K, but those draws are clustered under B estimated parameter vectors.

Increasing K cannot replace increasing B when estimating parameter uncertainty or tail quantiles. Review the successful bootstrap-refit count as well as the total predictive draw count, especially for 95% intervals.

The Wilson interval measures Monte Carlo uncertainty in the outer empirical coverage proportion. It does not include model misspecification, parameter-bootstrap approximation error, dependence between overlapping forecast origins, or finite inner-simulation error.

A bootstrap interval that is wider and has higher coverage is not automatically superior. Compare coverage, width, paired coverage differences, PIT histograms, and bootstrap-refit availability together. A bootstrap procedure that succeeds only on an unusually easy subset of fits can produce misleading coverage.

The synthetic scenarios are Gaussian and correctly specified by the estimator family. The experiment does not test Student-t innovations, jumps, structural breaks, stochastic volatility, regime switching, model-selection uncertainty, or market microstructure effects. It does not establish calibration on live returns, option prices, or trading profitability.

## 5. Reproducibility

The outer data path uses the same seed construction as Phase 1W. The fixed-parameter and bootstrap-mixture methods therefore use identical realized held-out observations for each scenario, sample size, and replication.

Training-bootstrap samples and future predictive paths use separate deterministic seed streams. Repeating a run with the same configuration and seed produces the same benchmark result, apart from the CLI's elapsed-time field.

The Phase 1X bootstrap refits use the existing production fit functions without changing them. The GJR bootstrap always uses the existing baseline initialization, not the experimental alternative starts from Phase 1U or 1V.

## 6. Commands

Run a small GARCH smoke experiment:

    python -m scripts.benchmark_volatility_parameter_uncertainty --replications 1 --sample-sizes 500 --horizons 1,5 --parameter-bootstrap-replicates 2 --future-simulations-per-bootstrap 20 --scenarios garch_moderate

Run a small GJR smoke experiment:

    python -m scripts.benchmark_volatility_parameter_uncertainty --replications 1 --sample-sizes 500 --horizons 1,5 --parameter-bootstrap-replicates 2 --future-simulations-per-bootstrap 20 --scenarios gjr_moderate

Run the default research workload:

    python -m scripts.benchmark_volatility_parameter_uncertainty --replications 20 --sample-sizes 500,1000 --horizons 1,5,20 --parameter-bootstrap-replicates 100 --future-simulations-per-bootstrap 20 --json-out reports/volatility-parameter-uncertainty-phase-1x.json

For a higher-resolution parameter distribution on one demanding scenario:

    python -m scripts.benchmark_volatility_parameter_uncertainty --replications 50 --sample-sizes 500,1000 --horizons 1,5,20 --parameter-bootstrap-replicates 250 --future-simulations-per-bootstrap 20 --scenarios garch_high_persistence --json-out reports/garch-high-persistence-parameter-uncertainty-phase-1x.json

Start with the smoke workloads. The full benchmark refits the estimator many times and can be substantially more expensive than Phase 1W.

## Validation

Run:

    python -m compileall -q packages services tests scripts
    python -m unittest discover -s tests -v

The full suite must pass locally and in the existing Python 3.11, 3.12, and 3.13 CI matrix. Monte Carlo runtime is not a machine-dependent CI gate.
