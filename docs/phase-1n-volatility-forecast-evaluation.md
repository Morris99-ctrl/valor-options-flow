# Phase 1N: Forward IV/RV evaluation and historical benchmarks

## Objective

Turn the matured forward outcomes from Phase 1M into a reproducible evaluation dataset. Compare historical midpoint-derived ATM implied volatility with the subsequently realized close-to-close volatility over the same horizon, and benchmark it against simple trailing realized-volatility estimates that were observable before each option snapshot.

This phase evaluates information content and forecast error. It does not create a trading strategy, claim that implied volatility is an unbiased physical forecast, or infer executable option returns.

## Why this phase follows 1M

Phase 1M stores daily OHLC bars, builds provider-isolated realized-volatility measurements, and evaluates each historical ATM IV observation against a fully matured future return window. It intentionally stops short of aggregating those outcomes into performance statistics.

Phase 1N adds that evaluation layer and a fair baseline comparison. Each forecast and its benchmarks must be scored against the exact same forward realized-volatility target for the same snapshot and horizon.

## Scope

### 1. Point-in-time historical volatility baselines

For every historical ATM IV observation, calculate close-to-close trailing realized volatility using completed daily bars. Yahoo daily bar timestamps identify the start of the exchange-local session date, not the time its final OHLC values became observable. Therefore require `bar.timestamp_ms + 86,400,000 <= snapshot.received_timestamp_ms`. This conservative 24-hour completion guard excludes the snapshot's own daily session and may also exclude some newly completed sessions around timezone or daylight-saving transitions.

Use two fixed benchmark windows:

- 20 trading-session close-to-close realized volatility.
- 60 trading-session close-to-close realized volatility.

A window of N sessions requires N+1 prior closes and N log returns. Use the same sample standard deviation and annualization convention as Phase 1M: sample standard deviation multiplied by sqrt(252).

Baselines must:
- Require a full 24 hours after each daily bar timestamp before treating the candle as completed at the option snapshot cutoff. Never use the snapshot's own session or any forward outcome bar.
- Preserve ticker, provider, interval, and adjustment-basis isolation.
- Use the latest contiguous history segment only.
- Reject duplicate timestamps and break at the existing conservative calendar-gap boundary.
- Return an explicit unavailable or insufficient-history status rather than substituting zero or shortening a window.
- Include the exact first and last input bar timestamps, return count, and adjustment basis when available.

The cutoff is point-in-time with respect to bar timestamps. Historical auto-adjusted prices may be restated by the provider after corporate actions; document this limitation and do not claim that their stored values are a fully point-in-time vendor archive.

### 2. Forward outcome evaluation

Add a pure evaluation function over Phase 1M matured IV/RV outcomes. Keep pending and unavailable_data_quality observations visible in coverage counts, but never include them in error calculations.

Group results by exact target_sessions. Do not pool different forecast horizons into one headline score.

For every horizon, report:
- Total, matured, pending, and data-quality-excluded counts.
- Number of matured outcomes eligible for implied-volatility evaluation.
- Mean implied volatility and mean forward realized volatility.
- Signed error bias, mean absolute error (MAE), and root mean squared error (RMSE), where error is forecast minus forward realized volatility.
- The same bias, MAE, and RMSE in annualized variance space, using forecast volatility squared minus realized volatility squared.
- Median absolute volatility error.
- Decimal values and clearly labelled percentage-point representations for volatility metrics.

Use only finite positive implied and realized volatility values for ratio-free error scoring. Preserve sample counts and explicit statuses for empty or insufficient cohorts.

### 3. Paired historical benchmark comparison

Score the implied-volatility estimate and each available trailing-RV baseline against the same matured forward realized-volatility outcome.

For each 20-session and 60-session baseline, report:
- Number of paired observations and number excluded because the baseline was unavailable.
- Baseline bias, MAE, and RMSE in volatility space.
- RMSE improvement of IV over the baseline, calculated as 1 - IV_RMSE / baseline_RMSE, on the identical paired sample. Positive values mean IV has lower RMSE; negative values mean the baseline has lower RMSE.
- An explicit unavailable status when the paired sample or baseline RMSE is not usable.

Do not compare an IV score computed on one sample with a baseline score computed on a different sample. Do not silently treat missing baselines as zero.

### 4. API

Add a read-only endpoint:

GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&reference_dte=30

Reuse the provider selection, historical option snapshot, rate, dividend, spread, reference-tenor, and observation-limit validation rules from GET /api/v1/options/iv-realized-outcomes.

Return the underlying outcome coverage counts and the horizon-grouped evaluation summaries. Keep the existing outcomes endpoint compatible; additive fields are acceptable, but do not remove or reinterpret existing fields.

### 5. Documentation

Update the README and add methodology documentation for:
- Error and variance scoring equations, units, and annualization.
- The strict pre-snapshot cutoff for baseline input bars.
- Forward horizon construction inherited from Phase 1M.
- Paired-sample benchmark comparison.
- Insufficient history, pending maturity, duplicate timestamps, calendar gaps, provider isolation, and adjustment-basis behavior.
- The difference between risk-neutral implied volatility and subsequently observed realized volatility.
- Why lower historical forecast error does not establish a profitable options strategy or a live trading edge.

## Explicit non-goals

- No options execution P&L, delta hedging, transaction costs, funding, borrow, or slippage simulation.
- No trade entry or exit signals and no strategy optimization.
- No model fitting, parameter tuning, or in-sample recalibration.
- No claim that implied volatility is an unbiased forecast of physical realized volatility.
- No cross-horizon pooling or invented observations.
- No external provider dependency or live-data requirement in tests.

## Validation requirements

Add deterministic unit and API tests covering:

- Correct 20-session and 60-session baseline sample construction and annualization.
- Strict exclusion of bars timestamped at or after the option snapshot.
- No look-ahead from forward outcome bars into trailing baselines.
- Duplicate timestamps and calendar gaps in the pre-snapshot sample.
- Insufficient prior history and unavailable baseline statuses.
- Provider, ticker, and adjustment-basis isolation.
- Correct bias, MAE, RMSE, median absolute error, and variance-space scoring.
- Exact horizon grouping with no cross-horizon pooling.
- Paired IV-versus-baseline RMSE comparison using identical observation IDs.
- Missing baseline exclusions and zero or non-finite input handling.
- Pending and unavailable outcomes excluded from scoring but included in coverage.
- API parameter validation, provider ambiguity, empty history, and successful evaluation responses.

Run compilation and the complete unittest suite locally on Python 3.14. GitHub Actions must pass on Python 3.11, 3.12, and 3.13 before the phase is eligible for merge.

## Acceptance gate

Phase 1N is complete only when the evaluation metrics are independently checked against hand-calculated fixtures, every comparison is paired on identical outcomes, the full local suite passes, all three CI jobs pass, and the final diff is reviewed.

## Implemented response contract

The pure quantitative implementation is in `packages/quant/vol_evaluation.py`:

- `build_trailing_volatility_baselines()` creates per-snapshot 20-session and 60-session close-to-close baselines. Baseline bars use the conservative completed-session predicate `bar.timestamp_ms + 86,400,000 <= snapshot.received_timestamp_ms`. Yahoo daily timestamps identify the start of the exchange-local session date, not the close time, so the 24-hour guard prevents a same-session candle from leaking into an intraday snapshot baseline. Each available N-session baseline records its N+1 input bar timestamps, N return count, adjustment basis, and exclusive cutoff.
- `build_iv_realized_evaluation()` groups the Phase 1M forward outcomes by exact `target_sessions`. It retains total, matured, pending, data-quality-excluded, and other-status counts. Only matured observations with finite positive implied and realized volatility enter the IV error metrics.
- Volatility errors use forecast minus realized volatility. Bias, MAE, RMSE, and median absolute error are returned in decimal annualized volatility and percentage points. Variance-space bias, MAE, and RMSE use squared annualized volatilities and are labelled as annualized decimal variance.
- Paired comparisons include the exact `paired_snapshot_ids` and `baseline_unavailable_snapshot_ids`. IV RMSE and baseline RMSE are computed from the same paired outcomes. An improvement of `1 - IV_RMSE / baseline_RMSE` above zero means IV had lower RMSE on that historical paired sample.
- There is deliberately no pooled cross-horizon score. The API returns the original forward outcome records and the per-snapshot trailing baseline records alongside grouped evaluation metrics for auditability.

The REST endpoint uses the same provider, ticker, observation-limit, rate, dividend, spread, and tenor validation as the Phase 1M forward-outcomes route. Evaluation annualization is fixed at 252 trading sessions to match the existing Phase 1M forward outcome calculation. Requests specifying a different `annualization_factor` are rejected.

## Verification boundaries

The point-in-time cutoff is based on provider bar timestamps, not local bar receive timestamps. It excludes the snapshot's own daily session and requires the full 24-hour completion guard. It is intentionally conservative around timezone and daylight-saving transitions because the stored daily-bar schema does not retain an exchange calendar or an explicit candle-completion timestamp. It does not guarantee that adjusted historical prices have not been restated retrospectively by the provider.

The paired benchmark score is a historical descriptive comparison, not a statistical significance test. Small or selected samples can produce unstable error differences. Implied volatility is a risk-neutral quantity and future realized volatility is a physical outcome; the two are not interchangeable forecasts without additional assumptions.
