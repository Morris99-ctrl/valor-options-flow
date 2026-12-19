# Phase 1T: Volatility model robustness and residual diagnostics

## Objective

Add transparent diagnostics for the conditional-variance models introduced in Phases 1Q and 1R. The goal is to distinguish optimizer iteration exhaustion from a fit that has nearly converged, and to identify serial dependence or remaining volatility clustering in fitted standardized innovations.

This phase is diagnostic only. It does not select a production model, alter a forecast, or turn a statistical diagnostic into an automatic pass/fail rule.

## Why this phase follows Phase 1S

The Phase 1S synthetic benchmark completed 2,000 origins in 500.18 seconds on CPython 3.14.7 / Windows 11. At those origins:

- GARCH produced 2,000 available fits.
- GJR-GARCH produced 1,246 available fits and 754 `optimizer_not_converged` results.
- GJR-GARCH optimizer iterations had a median of 185 and a 95th percentile of 200, against a 200-iteration limit.
- GARCH optimizer iterations had a median of 98 and a 95th percentile of 117.

The repeated GJR iteration ceiling is a reason to investigate convergence, not permission to increase the limit or relax the stopping tolerance. The benchmark is synthetic and does not establish market forecast accuracy.

The Phase 1S synthetic return generator is deterministic: it combines sine and cosine components, a repeating modulo-nine component, and stepwise regime scaling. It is deliberately designed to create a repeatable computational workload, not to simulate conditionally independent GARCH/GJR innovations. Consequently, very small Ljung-Box p-values on this benchmark are expected to detect the fixture's deterministic serial structure. They must not be interpreted as evidence that either fitted model is misspecified on market data. The benchmark residual summaries are useful for exercising the diagnostic code path; stochastic model recovery and real-market residual review require separate datasets and tests.

## 1. Optimizer termination diagnostics

Both GARCH optimizers expose:

- Configured iteration limit.
- Final simplex coordinate spread, measured as the maximum coordinate distance from the best simplex point.
- Final simplex objective spread, measured as the maximum minus minimum objective value when every simplex value is finite.
- Existing iteration, objective-evaluation, and convergence fields.

The benchmark summary groups iteration count, evaluation count, and final simplex spreads by model status. This makes it possible to compare converged and non-converged fits directly.

A small final simplex spread can indicate that an unsuccessful fit was close to the configured convergence tolerance. A large spread indicates that the simplex remained more dispersed. Neither statistic alone proves the optimizer found a global optimum.

The maximum iteration count, parameterization, objective function, initialization, stationarity constraints, and convergence tolerances remain unchanged.

The optimizer now performs a final convergence check after the iteration loop. This is necessary because the last permitted simplex update can satisfy the existing tolerances after the normal beginning-of-iteration check has already run. The final check applies the exact same coordinate and objective thresholds; it does not extend the iteration budget or relax convergence.

## 2. Standardized innovation diagnostics

For each successful GARCH(1,1) and GJR-GARCH(1,1) fit, the estimation-window returns are demeaned and standardized by the estimation-window variance target. The conditional variance recursion then yields in-sample standardized innovations:

`z_t = \epsilon_t / \sqrt{h_t}`

The fit result includes compact diagnostics rather than the full residual series:

- Population mean and variance.
- Population skewness and excess kurtosis.
- Ljung-Box Q statistic and asymptotic chi-square p-value for standardized innovations.
- Ljung-Box Q statistic and asymptotic chi-square p-value for squared standardized innovations.

The Phase 1S benchmark's compact JSON report also aggregates these diagnostics across successful fits for each model: sample count, residual moments, Ljung-Box Q statistics, p-value distributions, and counts of unadjusted per-fit p-values below 0.05 and 0.01. These are descriptive counts across overlapping walk-forward estimation windows, not independent hypothesis tests or a request-wide multiple-testing procedure.

The default Ljung-Box lag count is 10. The squared-innovation test is useful for screening remaining volatility clustering after fitting the conditional variance process.

The p-values use an unadjusted asymptotic chi-square reference distribution with degrees of freedom equal to the requested lag count. They do not adjust for estimated parameters, model selection, multiple comparisons, or finite-sample effects. Treat them as diagnostic prompts, not definitive specification tests or acceptance thresholds. They are calculated on in-sample fitted innovations and should not be confused with out-of-sample forecast evaluation from Phases 1N and 1O.

## 3. Scope and safeguards

Included:

- A dependency-free, numerically guarded diagnostic module.
- Standardized innovation diagnostics attached to successful GARCH and GJR-GARCH fit records.
- Final simplex spread metadata on optimizer results.
- Status-conditioned optimizer summaries in the Phase 1S benchmark report.
- Deterministic unit tests for the chi-square tail calculation, residual dependence detection, input validation, and model integration.

Explicit non-goals:

- No optimizer iteration limit or convergence tolerance changes.
- No changes to GARCH or GJR-GARCH likelihood equations, variance targeting, parameter bounds, stationarity assumptions, or forecast aggregation.
- No automatic dropping or acceptance of models based on residual p-values.
- No changes to EWMA or HAR-RV forecasts.
- No claim that in-sample residual diagnostics establish out-of-sample forecast quality or trading profitability.

## Validation

Run from the repository root:

```powershell
python -m compileall -q packages services tests scripts
python -m unittest discover -s tests -v
```

The complete test suite must pass on local CPython 3.14 and the GitHub Actions Python 3.11, 3.12, and 3.13 matrix. The Phase 1S 2,000-origin benchmark remains the workload baseline. Use a smaller workload first when checking the new status-conditioned optimizer report; residual diagnostics add one linear pass over successful GARCH/GJR estimation samples.
