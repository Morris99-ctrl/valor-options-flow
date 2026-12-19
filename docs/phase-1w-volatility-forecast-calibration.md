# Phase 1W: Volatility forecast calibration and prediction uncertainty

## Objective

Evaluate whether GARCH(1,1) and GJR-GARCH(1,1) expected-variance forecasts are calibrated against held-out realized variance, and whether their model-based predictive intervals achieve their stated coverage under controlled data-generating conditions.

Phase 1W is an opt-in Monte Carlo research phase. It does not change production estimators, the likelihood, fitted parameter constraints, forecast equations, optimizer settings, or API behavior.

## Why this follows Phase 1V

Phases 1U and 1V tested parameter recovery, forecast errors against latent conditional variance, and optimizer robustness. Those experiments establish whether the model can recover generating parameters and estimate conditional variance under synthetic conditions.

Forecast calibration asks a different question. A point forecast can have low average error but still be systematically biased. A prediction interval can also be too narrow or too wide even when its point forecast is reasonable.

Phase 1W therefore scores expected variance forecasts against held-out squared residuals and evaluates the full predictive distribution.

## 1. Forecast target and point calibration

For an estimation sample of N observations and a forecast horizon H, the benchmark fits the model using only the first N observations. It then forecasts the next H sessions.

The realized variance proxy is the average squared held-out residual:

    RV(H) = (1 / H) * sum((r[t] - estimated_mean)^2, t=N+1..N+H)

The model point forecast is the average expected conditional variance over the same H sessions. Both are expressed in daily variance units.

The simulator's average latent conditional variance over the same future window is reported separately. This allows the report to distinguish error caused by estimating the conditional expectation from the additional sampling noise in realized squared returns.

Each horizon reports:

- Signed forecast error, mean absolute error, median absolute error, and RMSE.
- Error against the simulator's latent average conditional variance.
- Mean realized-to-predicted variance ratio.
- QLIKE loss on positive realized variance observations.
- OLS calibration intercept, slope, and R-squared from realized variance regressed on predicted variance.
- Equal-count calibration bins comparing mean predicted and realized variance.

An ideal calibration regression has intercept zero and slope one. Estimates from small Monte Carlo samples can be noisy, and the regression is descriptive rather than a formal hypothesis test.

## 2. Predictive distribution and intervals

For each successful fit, the benchmark simulates future innovations from the fitted Gaussian model. Every simulated path starts from the fit's one-step-ahead conditional variance and recursively applies the fitted GARCH or GJR-GARCH variance equation.

For each simulated path and horizon H, the benchmark stores:

    simulated_RV(H) = (1 / H) * sum(simulated_innovation[t]^2, t=1..H)

The central 80%, 90%, and 95% predictive intervals are empirical quantiles of these simulated average squared residuals. The observed held-out RV is checked against each interval.

These are prediction intervals for a future realized variance proxy, not confidence intervals for the unknown mean forecast. They condition on the estimated parameters and current conditional variance. They do not include parameter-estimation uncertainty, model-selection uncertainty, or distributional uncertainty beyond the specified Gaussian model.

Interval results include covered count, empirical coverage, a 95% Wilson interval for the coverage proportion, and the distribution of interval widths.

## 3. Probability integral transform

For each available forecast, the probability integral transform (PIT) is the empirical predictive CDF evaluated at the held-out realized variance proxy.

If a continuous predictive distribution is calibrated, PIT values should be approximately uniform. The benchmark reports the PIT mean, variance, and a ten-bin histogram. A U-shaped histogram can indicate under-dispersion, while a concentrated central histogram can indicate over-dispersion. Skew or asymmetry may indicate distributional mismatch or bias.

PIT diagnostics are descriptive. Their shape depends on the number of replications and the finite number of predictive simulation draws.

## 4. Reproducibility and workload

The default scenarios reuse the seeded Gaussian GARCH-family data-generating processes from Phase 1U. For a fixed seed and configuration, the run is deterministic.

For each scenario and replication, the same simulation path seed is reused across estimation sample sizes. The shorter training sample is therefore a prefix of the longer training sample. Predictive-distribution simulations use separate deterministic seeds so the observed future path is not reused to construct its own interval.

Default workload:

- 100 replications.
- Estimation sample sizes 500 and 1,000.
- Forecast horizons 1, 5, and 20 sessions.
- 500 predictive simulations per successful fit.
- Central 80%, 90%, and 95% prediction intervals.

Begin with a smoke experiment before running the default workload.

## 5. Commands

Run a smoke experiment:

    python -m scripts.benchmark_volatility_calibration --replications 2 --sample-sizes 500 --horizons 1,5 --simulations 100 --scenarios garch_moderate

Run the full default experiment:

    python -m scripts.benchmark_volatility_calibration --replications 100 --sample-sizes 500,1000 --horizons 1,5,20 --simulations 500 --json-out reports/volatility-calibration-phase-1w.json

Run only the two asymmetric GJR scenarios:

    python -m scripts.benchmark_volatility_calibration --replications 100 --sample-sizes 500,1000 --horizons 1,5,20 --simulations 500 --scenarios gjr_moderate,gjr_high_leverage --json-out reports/gjr-calibration-phase-1w.json

The output is JSON. It includes a distinct horizon record for each scenario and estimation sample size. It should be retained for reproducibility rather than relying on terminal output alone.

## 6. Interpretation and limitations

- High interval coverage is not automatically better. Wider intervals can achieve higher coverage while providing less information. Read coverage together with interval width.
- The Wilson interval describes Monte Carlo uncertainty in the observed coverage proportion. It does not capture uncertainty from model misspecification or parameter estimation.
- Predictive simulations condition on fitted parameters. Parameter uncertainty is not included in this phase.
- The data-generating and predictive innovation distributions are Gaussian. Student-t tails, jumps, structural breaks, stochastic volatility, and regime switching are not evaluated.
- The GJR expected-variance forecast retains the existing symmetric-innovation expectation for future leverage contributions.
- Estimation uses the same 500 to 1,000 observation limits as the current production estimators.
- Synthetic calibration does not establish calibration on real returns, options implied volatility, or executable market prices.
- Passing these experiments does not establish trading profitability or a live trading edge.

A later phase can compare Gaussian predictive intervals with heavy-tailed innovations and bootstrap parameter uncertainty, after the conditional Gaussian baseline has been measured.

## Validation

Run:

    python -m compileall -q packages services tests scripts
    python -m unittest discover -s tests -v

The full test suite must pass locally and in the existing Python 3.11, 3.12, and 3.13 CI matrix. Monte Carlo run duration is not a machine-dependent CI gate.
