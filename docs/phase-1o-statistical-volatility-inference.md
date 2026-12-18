# Phase 1O: Statistical validation and volatility forecast calibration

## Objective

Extend Phase 1N's descriptive forecast evaluation with statistically defensible inference. Compare midpoint-derived ATM implied volatility with trailing realized-volatility benchmarks, quantify uncertainty under overlapping forward horizons, and measure the historical relationship between implied and subsequently realized volatility.

This phase is a statistical research layer. It does not create a trading strategy, establish a volatility risk premium, or claim that lower historical forecast error produces executable trading profits.

## Why this phase follows 1N

Phase 1N reports horizon-specific bias, MAE, RMSE, median absolute error, annualized variance-space errors, and paired RMSE comparisons against 20-session and 60-session trailing realized-volatility baselines. Its documentation correctly treats those comparisons as descriptive rather than statistical significance tests.

Phase 1O adds:
- Dependence-aware paired forecast comparison.
- Mincer-Zarnowitz-style regression diagnostics.
- Confidence intervals and p-values.
- Multiple-comparison correction.
- Explicit inference eligibility and sample coverage.
- Deterministic methodology tests and API integration.

## 1. Statistical observation and cohort construction

Inference must not count repeated snapshots of the same forward price interval as independent observations.

For each ticker, provider, and exact target-session horizon:
- Start from Phase 1M matured outcomes with finite, positive implied volatility and forward realized volatility.
- Group observations by `forward_anchor_timestamp_ms`, the first future daily bar used by the Phase 1M outcome.
- Retain one forecast origin per anchor: the observation with the latest `received_timestamp_ms` strictly before that anchor. Use `snapshot_id` as a deterministic tie-breaker.
- Do not replace the selected observation with an earlier snapshot merely because its historical baseline is available. Benchmark comparisons instead use the selected observations for which that baseline is available.
- Require the anchor timestamp to exist in the selected provider's ordered daily-bar timestamp sequence. Return an explicit data-quality exclusion when it cannot be mapped.
- Preserve exact snapshot IDs, selected receive timestamps, anchor timestamps, end timestamps, and market-session indices for auditability.

This selection gives each underlying forward start session at most one contribution per horizon and avoids pseudo-replication from multiple intraday option snapshots. It intentionally differs from Phase 1N's descriptive all-snapshot metrics; Phase 1N metrics remain unchanged.

Market-session indices must be derived from the actual selected provider's persisted daily-bar timestamps, not UTC calendar-day arithmetic or an inferred exchange calendar. If forecast origins skip sessions, their index distance must retain that gap.

Provider, ticker, interval, and adjustment-basis identity must remain isolated. Never combine observations or prices from different sources or adjustment bases.

## 2. Diebold-Mariano-style paired forecast comparison

Compare implied volatility against each available trailing realized-volatility benchmark (20 sessions and 60 sessions) on identical selected snapshot IDs.

For every exact target horizon and each benchmark, evaluate two loss functions:
- Absolute error: (L(e)=|e|).
- Squared error: (L(e)=e^2).

Define the paired loss differential as:

`d_t = L(IV_t - RV_t) - L(Benchmark_t - RV_t)`

A negative mean differential favours IV; a positive mean differential favours the historical RV benchmark.

Report:
- Selected and paired sample counts.
- Exact paired snapshot IDs and baseline-unavailable IDs.
- Mean loss differential.
- HAC standard error and 95% confidence interval for the mean differential.
- Diebold-Mariano statistic and two-sided asymptotic p-value.
- Maximum session lag and the dependence-kernel method.
- Inference status and explicit reason when unavailable.

### Dependence adjustment

Forward realized-volatility windows overlap when their anchors are close together. Estimate long-run variance with a Newey-West-style Bartlett HAC estimator using actual market-session index distance.

For a horizon of (h) sessions, include cross-products only when the absolute session-index distance is less than (h), with Bartlett weight (1 - distance/h). This accounts for overlap without treating missing forecast sessions as consecutive observations. Use the same session-distance kernel for regression covariance estimates.

Use the two-sided asymptotic normal reference distribution for the HAC-adjusted statistic. Do not apply the standard equally-spaced Harvey-Leybourne-Newbold correction because the available forecast-origin sequence may contain missing sessions and is handled through actual session indices.

The inference result must be withheld when:
- The paired sample is below the configured minimum.
- The sample does not contain enough distinct market-session origins for the horizon-specific HAC bandwidth.
- The HAC long-run variance is zero, negative, or non-finite.
- Required timestamps or market-session mappings are missing or inconsistent.

Use a default minimum of `max(30, 2 * target_sessions)` paired origins, with a documented bounded configuration if the implementation exposes a configurable threshold. Report this threshold and the actual sample size. Do not manufacture a p-value for an ineligible cohort.

The test is a comparison of historical predictive losses, not a test of strategy returns or a causal claim.

## 3. Mincer-Zarnowitz-style calibration diagnostics

For each exact horizon, fit the simple linear relationship:

`RV_t = alpha + beta * IV_t + epsilon_t`

Use the one-per-anchor selected cohort from Section 1.

Report:
- Observation count.
- OLS intercept (alpha) and slope (beta).
- HAC robust standard errors using the same actual-session-distance Bartlett kernel.
- z-statistics, two-sided p-values, and 95% confidence intervals for alpha and beta.
- R-squared.
- A joint robust Wald statistic and p-value for the identity-reference restriction alpha = 0 and beta = 1, when the covariance matrix is estimable.
- Regression and inference status, including singular-IV and insufficient-sample cases.

The identity line is a descriptive reference only. Implied volatility is risk-neutral, whereas subsequent realized volatility is a physical outcome. Do not label deviations from alpha = 0 and beta = 1 as proof of a defective forecast or a profitable variance risk premium. The regression describes historical association and calibration shape under the stated sample and market assumptions.

Use stable, dependency-light numerical routines consistent with the repository's supported Python versions. Validate matrix conditioning, finite values, covariance diagonals, and regression singularity. If a stable robust covariance cannot be estimated, return an unavailable status rather than fabricated standard errors.

## 4. Multiple-comparison control

Apply the Holm step-down family-wise error correction to the full set of eligible two-sided Diebold-Mariano p-values returned by one inference request.

The comparison family includes all evaluated combinations of:
- Exact forecast horizon.
- 20-session or 60-session benchmark.
- Absolute-error or squared-error loss.

Return each raw p-value, Holm-adjusted p-value, family size, correction method, and configured significance level (default 0.05). Preserve null adjusted values for tests that were not eligible; do not count them as valid p-values in the correction family.

Calibration regression p-values are reported as separate descriptive diagnostics and are not mixed into the forecast-comparison family.

## 5. API integration

Extend the existing read-only endpoint:

`GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&reference_dte=30&include_inference=true`

Add an additive `statistical_inference` response object containing:
- Overall inference status and methodology version.
- Cohort-selection and exclusion counts.
- Per-horizon selected-origin counts and selected snapshot IDs.
- Per-horizon Mincer-Zarnowitz-style diagnostics.
- Paired Diebold-Mariano comparisons for each benchmark and loss function.
- Raw and Holm-adjusted p-values.
- HAC bandwidth, session-distance method, confidence level, and minimum-sample requirements.
- Explicit warnings and unavailable reasons.

Keep Phase 1N's existing evaluation fields and their calculations unchanged. Inference may be opt-in through `include_inference`; when disabled, omit the new object or return an explicit disabled status without performing the inference calculations. The default must preserve existing endpoint cost and response behavior.

Reuse Phase 1N provider, ticker, history, tenor, annualization, and parameter validation. When multiple providers or adjustment bases are present, require explicit unambiguous selection. Load the selected provider's ordered daily-bar timestamps for session indexing; never use a different provider's calendar.

## 6. Documentation

Update the README and add `docs/phase-1o-statistical-volatility-inference.md` with:
- Cohort construction and one-origin-per-anchor selection.
- Why repeated intraday snapshots cannot be treated as independent observations.
- Diebold-Mariano loss differential definitions and sign interpretation.
- HAC covariance equations and actual-session-distance Bartlett weights.
- Horizon-specific overlap handling and inference sample requirements.
- Mincer-Zarnowitz-style regression equations and robust covariance.
- Interpretation of alpha, beta, R-squared, and the identity-reference test.
- Holm correction family and adjusted p-value interpretation.
- Insufficient-history, missing-session, singularity, and unavailable-statistic behavior.
- Risk-neutral IV versus physical realized-volatility limitations.
- Why statistical significance does not establish profitability or live forecast superiority.

## Explicit non-goals

- No entry or exit signals, strategy selection, or parameter optimization.
- No options execution P&L, delta hedging, transaction costs, borrow, funding, or slippage simulation.
- No GARCH or other fitted volatility forecasting model.
- No in-sample recalibration or use of future observations in historical baselines.
- No pooling of distinct forecast horizons.
- No treating repeated intraday snapshots or overlapping forward windows as independent observations.
- No inference based on calendar-day approximations where persisted market-session timestamps are available.
- No external service dependency or live-data requirement in tests.
- No claim that an IV/RV statistical difference is an executable variance-risk-premium trade.

## Validation requirements

Add deterministic unit and API tests covering:

### Cohort and provenance
- Multiple snapshots sharing one forward anchor select the latest eligible receive timestamp.
- Snapshot-ID tie-breaking is deterministic.
- One selected origin per anchor and horizon.
- Missing or inconsistent anchor timestamps are excluded with explicit reasons.
- Different forecast horizons remain separate.
- Provider, ticker, interval, and adjustment-basis mixing is rejected.
- Actual market-session indices preserve missing sessions, weekends, and exchange-holiday gaps represented by the stored bar sequence.
- Missing benchmark values do not change the selected IV origin or cause earlier snapshots to be substituted.

### Diebold-Mariano and HAC
- Absolute and squared loss differentials match hand-calculated fixtures.
- Sign convention is correct.
- HAC standard errors match independently calculated reference fixtures.
- Bartlett weights use actual session-index distance rather than row distance.
- Overlapping horizons receive the configured horizon-specific bandwidth.
- Sparse samples, zero long-run variance, invalid timestamps, and non-finite data return explicit unavailable statuses.
- Paired IV and benchmark loss calculations use identical snapshot IDs.
- Two-sided p-values and confidence intervals match known numerical references.
- Holm adjusted p-values match hand-calculated examples and preserve comparison ordering.

### Calibration regression
- OLS intercept, slope, and R-squared match hand-calculated fixtures.
- HAC robust covariance, standard errors, confidence intervals, and test statistics match independent references.
- Joint identity-reference Wald test is correct.
- Constant IV, too few observations, singular design matrices, non-finite inputs, and non-positive covariance conditions fail closed.
- Risk-neutral versus physical interpretation warning is always present.

### API
- Inference opt-in and opt-out behavior.
- Existing Phase 1N response fields remain unchanged.
- Correct selected market-session timestamps and provider isolation.
- Mixed-provider ambiguity and invalid parameters.
- Successful inference response, insufficient-history response, and explicit unavailable statuses.
- No mutation of persisted observations or price bars.

All statistical reference fixtures must be independently calculated rather than merely duplicating implementation logic. Tests must not require a live provider or external network.

Run compilation and the complete test suite locally on Python 3.14. GitHub Actions must pass on Python 3.11, 3.12, and 3.13 before the phase is eligible for squash merge.

## Acceptance gate

Phase 1O is complete only when:
- Each cohort contains no more than one forecast origin per forward anchor and exact horizon.
- Forecast comparisons are paired on identical selected snapshot IDs.
- Overlap adjustments use actual persisted market-session distances.
- DM, HAC, regression, confidence-interval, and Holm calculations pass independent numerical fixtures.
- Underpowered, singular, invalid, or non-finite samples return explicit unavailable statuses.
- Phase 1N response fields remain compatible and unchanged.
- The full local suite passes on Python 3.14.
- All GitHub CI jobs pass on Python 3.11, 3.12, and 3.13.
- The final diff and methodology limitations are reviewed before merge.


## Implemented response contract

The pure statistical implementation is in `packages/quant/vol_inference.py` and exports `build_statistical_volatility_inference()`.

The evaluation endpoint remains backward-compatible. Statistical inference is opt-in:

```text
GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&reference_dte=30&include_inference=true
```

Optional `min_inference_samples` sets the minimum sample floor from 30 through 500. For each exact horizon, the effective requirement is `max(min_inference_samples, 2 * target_sessions)`. If inference is not requested, Phase 1N response fields are returned without the new inference object.

The `statistical_inference` response contains:
- Overall status, methodology version, source identity, confidence level, significance level, and minimum sample rule.
- Coverage counts, duplicate-anchor supersession counts, data-quality exclusion reasons, and the one-origin-per-anchor selection rule.
- For each horizon, selected snapshot IDs and forward-anchor timestamps, Mincer-Zarnowitz-style calibration, and four paired DM comparisons (two benchmarks by two loss functions).
- For each eligible DM comparison, raw p-value, HAC standard error, confidence interval, test statistic, paired IDs, and Holm-adjusted p-value and rejection flag.
- Multiple-testing family size and the exact correction family.
- Dependence method, bandwidth, maximum session lag, and actual persisted market-bar session-index definition.

The HAC mean estimator uses the sample mean of the paired loss differential and estimates long-run variance as the diagonal residual sum plus pairwise cross-products weighted by the Bartlett kernel. For two observations with market-session index distance (d), the cross-product weight is (1 - d/h) when (0 < d < h), where (h) is the exact target horizon. The standard error is the square root of estimated long-run variance divided by the paired sample count.

The calibration covariance is the OLS sandwich estimator with the same session-distance Bartlett kernel. Coefficient tests use two-sided asymptotic normal inference. The joint ((alpha, beta) = (0, 1)) reference test uses a two-degree-of-freedom Wald statistic and its chi-square survival probability. No finite-sample Harvey-Leybourne-Newbold correction is applied to irregularly spaced forecast origins.

Holm correction is applied only to eligible raw DM p-values across every returned horizon, baseline, and loss combination. Ineligible comparisons retain null adjusted p-values and are excluded from the correction family.

## Implementation limits

Session indices are positions in the sorted unique timestamps of the selected provider's persisted daily bars. This preserves spacing between observed forecast origins and skips sessions represented in the stored series, but it is not an official exchange calendar and cannot identify a trading session for which no bar was persisted. Duplicate timestamps inside a forward window, missing anchor/end timestamps, and forward-window lengths inconsistent with the exact horizon are excluded.

The default minimum sample floor is 30 and the horizon requirement is at least twice the target sessions. An optional floor from 30 to 500 can be supplied as `min_inference_samples`; long horizons may require more than 500 because the horizon-based requirement takes precedence. HAC standard errors, p-values, and confidence intervals are withheld for non-positive or non-finite long-run variance. Regression inference is withheld for insufficient samples, singular implied-volatility inputs, or invalid/degenerate HAC covariance.

The one-origin-per-anchor rule is a deliberate Phase 1O inferential cohort selection. It does not modify Phase 1N's descriptive all-snapshot statistics, nor does it alter persisted option snapshots or market bars.
