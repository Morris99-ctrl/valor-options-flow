# Phase 1Q: Walk-forward GARCH(1,1) volatility forecasting

## Objective

Add a stationary, variance-targeted GARCH(1,1) forecast as an independent third model beside the Phase 1P EWMA and horizon-specific HAR-RV models. Fit the model using only completed daily returns available at each option snapshot origin, produce a separate forecast for every exact target horizon, and score it on the same matured snapshot IDs used by the existing forecasts.

This is a research benchmark. It does not create trade signals, estimate executable option prices, or establish strategy profitability. The existing Phase 1N/1O response remains unchanged unless model forecasting is explicitly requested.

## Model specification

Let the daily log return be:

\[
r_t = \mu + \epsilon_t,\qquad \epsilon_t = \sigma_t z_t
\]

where the conditional innovation has zero mean and unit variance. Gaussian quasi-maximum likelihood uses the Gaussian conditional log-likelihood as an estimation criterion; it does not require the actual return innovations to be Gaussian for the estimator to be used as a quasi-likelihood benchmark.

The GARCH(1,1) conditional variance recursion is:

\[
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
\]

The conditional mean \(\mu\) is the sample mean of the estimation window. The unconditional daily variance target is the population variance of demeaned returns in the same window:

\[
\bar v = \frac{1}{N}\sum_{t=1}^{N}(r_t-\bar r)^2
\]

Variance targeting sets:

\[
\omega = (1-\alpha-\beta)\bar v
\]

The optimizer parameterizes the persistence \(\rho=\alpha+\beta\) and shock share \(\gamma=\alpha/\rho\), then maps them into a bounded region. The resulting constraints are:

- \(0 < \alpha\)
- \(0 < \beta\)
- \(0.01 < \alpha+\beta < 0.995\)

This keeps the fitted process stationary with a positive long-run variance target and prevents a unit-root IGARCH boundary fit. The upper persistence cap is a deliberate numerical and model-stability constraint, not a claim that real markets never exhibit higher persistence.

## Estimation procedure

Each fit uses the latest completed daily log returns available at the forecast origin:
- Default estimation window: latest 1,000 returns.
- Minimum estimation sample: 500 returns.
- The optional API setting min_garch_observations can raise the required count from 500 to 1,000.
- No earlier observations are substituted when the recent contiguous history is shorter than the threshold.

The initial conditional variance is backcast from the first 22 squared standardized residuals. The two free parameters are estimated by a deterministic, dependency-free Nelder-Mead minimization of the Gaussian quasi-negative log-likelihood. The variance target determines omega; the optimizer does not independently search over three unconstrained coefficients.

The implementation returns explicit unavailable statuses for:
- insufficient_training_history
- degenerate_return_variance
- optimizer_failed
- optimizer_not_converged
- invalid_fitted_parameters
- invalid_forecast_variance

No invalid, negative, non-finite, or non-converged estimate is clipped into a usable forecast.

The fitting window is capped at 1,000 returns to bound per-origin work. Forecasts sharing the same latest completed daily bar and estimation settings reuse the same fit within one model-building request. Distinct forecast horizons share the same fitted daily parameters but receive their own horizon aggregation.

## Multi-step horizon forecast

After observing return t, the one-step-ahead daily variance is:

\[
v_{t+1|t} = \omega + \alpha\epsilon_t^2+\beta\sigma_t^2
\]

For subsequent steps, the conditional expectation of the next squared innovation equals its conditional variance. Therefore:

\[
v_{t+k|t} = \omega + (\alpha+\beta)v_{t+k-1|t},\quad k\geq 2
\]

For exact horizon H, the implementation calculates the arithmetic mean of the expected daily conditional variances and annualizes it:

\[
\widehat{V}_{H,t}
= \frac{252}{H}\sum_{k=1}^{H}v_{t+k|t}
\]

The annualized volatility forecast is:

\[
\widehat{\sigma}_{H,t} = \sqrt{\widehat{V}_{H,t}}
\]

This is an average annualized daily variance level over the horizon, aligned with the scale of the Phase 1N/1P annualized volatility metrics. It is intentionally not the cumulative variance of the full H-session return. The response records the exact target horizon and annualization factor so consumers cannot mistake the aggregation.

## Point-in-time and data integrity

The builder reuses the Phase 1P price-bar identity and feature preparation:
- Ticker, provider, daily interval, and adjustment basis must match.
- A bar is available to an option snapshot only when bar.timestamp_ms + 86,400,000 <= snapshot.received_timestamp_ms.
- Daily log returns are formed from the latest contiguous completed close series.
- Duplicate timestamps and gaps that break the existing continuity rule are not bridged.
- No forward outcome label is used to estimate GARCH parameters.
- Historical provider price restatements remain a limitation because the store does not preserve immutable vendor data vintages.

The GARCH estimation window is reconstructed separately at each selected forecast origin from that origin's eligible returns. Future bars cannot alter an earlier fit. The model builder selects the same one-origin-per-forward-anchor and exact-horizon cohort as Phase 1P; repeated intraday snapshots do not become independent origins.

## Out-of-sample evaluation

The GARCH forecast is added to each selected origin under models.garch. It includes:
- Estimation source and selected return counts.
- Minimum and maximum estimation window settings.
- Estimated mean return, variance target, omega, alpha, beta, and persistence.
- One-step conditional variance and optimizer convergence diagnostics.
- Exact target horizon, expected daily variance path summary, annualized forecast variance, and annualized forecast volatility.

Only matured outcomes with available GARCH forecasts enter forecast-error metrics. Pending outcomes and unavailable fits remain visible through coverage counts. GARCH, implied volatility, and trailing 20-session/60-session realized-volatility benchmarks are scored on identical snapshot IDs for every paired comparison. Different target horizons remain separate.

## Statistical inference

When include_inference=true is requested together with include_models=true, GARCH enters the same Phase 1O paired Diebold-Mariano comparisons as EWMA and HAR-RV:
- GARCH versus midpoint-derived implied volatility.
- GARCH versus trailing 20-session realized volatility.
- GARCH versus trailing 60-session realized volatility.
- Absolute and squared forecast-error loss differentials.

The comparisons use exact paired snapshot IDs, the Phase 1O Bartlett HAC estimator with actual persisted market-session distances, and the request-wide Holm step-down family. Negative mean loss differential means GARCH had lower loss than its comparator on that paired historical sample. Underpowered or degenerate comparisons remain explicitly unavailable.

## API

The feature remains opt-in on:

GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&include_models=true

Relevant controls:
- include_models: defaults to false.
- model_history_limit: existing Phase 1P forward-anchor sample limit.
- min_model_training_observations: existing Phase 1P HAR-RV minimum.
- min_garch_observations: 500 to 1,000, default 500.
- include_inference: existing Phase 1O inference opt-in. When true with model forecasting, GARCH comparisons are included in the Holm family.
- min_inference_samples: existing Phase 1O inference sample floor.

The model_forecasts response adds garch11 methodology metadata and each forecast record adds models.garch. Horizon summaries include garch_available_count. The model_history metadata reports the configured GARCH minimum and maximum estimation observations. No new field is added to default Phase 1N/1O responses when include_models is false.

## Validation requirements

Deterministic tests cover:
- Synthetic stationary GARCH data produces finite, positive, stationary fitted parameters.
- The estimation window uses no more than the most recent 1,000 completed returns.
- The 500-observation minimum and stricter configurable floors.
- Degenerate, non-finite, boolean, and insufficient return inputs.
- Independently hand-calculated one-step and multi-step conditional variance recursion.
- Long-horizon convergence toward the estimated long-run variance.
- Exact horizon aggregation and annualization units.
- Walk-forward fit only uses bars available at the historical snapshot cutoff.
- Perturbing future OHLC bars cannot change an earlier GARCH fit or forecast.
- GARCH evaluation uses only matured forecast IDs and pairs every comparator on identical IDs.
- GARCH DM/HAC comparisons join the existing request-wide Holm family.
- API parameter validation, model opt-in, and default response compatibility.
- No live market provider, external network, or numerical dependency is required in tests.

The complete local test suite must pass on Python 3.14. GitHub Actions must pass on Python 3.11, 3.12, and 3.13. Independently calculated numerical fixtures, a final diff review, and explicit unavailable-status coverage are required before merge.

## Explicit non-goals

- No GARCH parameter optimization against forecast evaluation outcomes.
- No GARCH variants such as GJR-GARCH, EGARCH, or FIGARCH.
- No Student-t or skewed innovation distribution.
- No intraday volatility model or high-frequency realized kernel.
- No strategy selection, entry/exit signal, or parameter search.
- No option execution P&L, hedging, transaction cost, funding, borrow, or slippage simulation.
- No claim of a tradable variance-risk-premium edge or guaranteed forecast superiority.

## Interpretation limits

GARCH is a conditional variance model estimated from historical physical returns. Implied volatility is risk-neutral and option-implied. Historical forecast losses and statistical significance are sensitive to the selected sample, provider revisions, and market regime; they do not establish causality, executable pricing advantage, or profitability. The variance-targeting and persistence constraints are modeling choices that must be evaluated empirically rather than assumed universally correct.
