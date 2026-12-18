# Phase 1P: Walk-forward volatility forecasting

## Objective

Add independent, point-in-time realized-volatility forecasts using RiskMetrics-style EWMA and a horizon-specific Heterogeneous Autoregressive Realized Volatility (HAR-RV) regression. Score the resulting out-of-sample forecasts against midpoint-derived ATM implied volatility and the Phase 1N trailing realized-volatility baselines.

This phase creates research forecasts, not trade signals or executable pricing claims. The default Phase 1N and Phase 1O endpoint behavior remains unchanged unless model forecasting is explicitly requested.

## Models

### EWMA

The EWMA model applies the RiskMetrics daily decay factor:

`h_t = 0.94 h_{t-1} + 0.06 r_t^2`

The initial daily variance is the arithmetic mean of the first 22 completed squared daily log returns. Every later completed return updates the recursion. The one-step daily conditional variance is annualized by 252.

The standard EWMA recursion has no long-run variance term, so its conditional variance forecast is held constant across the requested multi-session horizon. The response identifies this assumption rather than presenting it as a horizon-specific mean-reversion model.

At least 22 completed daily returns are required. EWMA is not fitted from forward outcome labels and can be reported when HAR-RV has insufficient training history.

### HAR-RV

HAR-RV is fitted separately for each exact forward horizon. The dependent variable is the Phase 1M forward realized volatility squared, in annualized variance units.

The feature vector contains annualized mean squared daily log returns over:
- 1 completed session.
- 5 completed sessions.
- 22 completed sessions.

The model is:

`RV_{t,t+h}^{2} = alpha_h + beta_{1,h} RV_{1,t}^{2} + beta_{5,h} RV_{5,t}^{2} + beta_{22,h} RV_{22,t}^{2} + epsilon_{t,h}`

The labels are the realized volatility outcomes produced by Phase 1M, squared to express annualized variance. Different target horizons are never pooled. OLS is implemented with dependency-light standardized predictors and partial-pivot Gaussian elimination. Singular feature sets, singular design matrices, non-finite coefficients, and negative or non-finite predicted variances produce explicit unavailable statuses. Predictions are not clipped to zero.

The default minimum is 252 fully matured training observations for the exact horizon. The API permits a higher minimum between 252 and 5,000, but never a lower threshold.

## Strict walk-forward construction

Forecast origins are selected independently for every exact horizon:
- The candidate outcome must have a valid snapshot ID, finite positive midpoint-derived ATM IV, a valid receive timestamp, and a matured or pending status.
- The first persisted daily-bar timestamp strictly later than the option snapshot receive timestamp identifies the forward anchor. For matured outcomes, the recorded Phase 1M anchor is retained and validated.
- Only one origin is selected for each forward anchor and exact horizon. The latest receive timestamp strictly before the anchor wins; exact receive-time ties are resolved by lexicographically greatest snapshot ID.
- Distinct target horizons are evaluated independently.
- Duplicate anchor timestamps, missing anchors, invalid timestamp order, mixed tickers, providers, intervals, and adjustment bases are rejected or excluded.

For each forecast origin, feature bars are eligible only when:

`bar.timestamp_ms + 86,400,000 <= snapshot.received_timestamp_ms`

This is the same conservative 24-hour daily-bar completion guard used by Phase 1N. The feature calculation uses the latest contiguous segment of eligible provider bars. Duplicate timestamps and calendar gaps longer than four days break continuity. At least 22 completed daily returns are required.

Every historical HAR-RV training feature vector is rebuilt at its own historical option snapshot cutoff. A training label is included only when:
- The historical outcome is matured and has a finite non-negative realized volatility target.
- The outcome belongs to the same exact forecast horizon.
- Its forward end timestamp plus the 24-hour daily-bar completion guard is no later than the current forecast origin.
- Its feature vector was available at its own historical origin.

The same-anchor selection rule is applied to the training candidate set before fitting. This prevents repeated intraday option snapshots over the same forward interval from being treated as independent training labels. A label is never available to a forecast whose origin predates the complete forward outcome.

The API history loader samples the latest option snapshot per persisted forward daily-bar anchor and mapped reference-tenor horizon in SQLite before loading contract details. The mapped horizon uses the same expiry-date DTE calculation and 252/365 session mapping as the IV history builder. It retains only one latest snapshot with no future daily-bar anchor per mapped horizon, allowing current pending forecasts before the next daily bar is persisted. The configured history limit therefore caps distinct anchor/horizon samples rather than raw intraday polls.

This is a historical walk-forward reconstruction using currently persisted provider bars. Yahoo adjusted historical prices can be restated after corporate actions. The local store does not preserve immutable vendor vintages, so the time cutoff prevents use of future-dated bars but cannot reverse later provider restatements.

## Out-of-sample evaluation

The model forecast builder returns one record per selected forecast origin and exact horizon. Each record contains:
- Snapshot ID, receive time, forward anchor, and exact horizon.
- Feature cutoff, latest completed bar timestamp, feature values, and feature data-quality counts.
- EWMA and HAR-RV status and forecast variance/volatility.
- HAR-RV training count, minimum, start/end receive timestamps, first/last training snapshot IDs, coefficients, and in-sample R-squared.
- Explicit unavailable statuses for insufficient feature history, insufficient training history, singular fit, and invalid prediction.

The evaluation layer scores only matured outcomes for which that model forecast is available. Model error metrics include volatility bias, MAE, RMSE, and median absolute error. It also reports the annualized variance error. IV and each available 20-session or 60-session trailing RV benchmark are scored on the exact same snapshot IDs as the corresponding model forecast. Paired snapshot IDs and sample sizes are included in the response.

An unavailable model forecast is not imputed, and a model is not allowed to borrow a larger sample than the forecast against which it is compared.

## Statistical inference

When Phase 1O inference is also requested, each EWMA and HAR-RV forecast is compared against:
- Midpoint-derived implied volatility.
- The 20-session trailing realized-volatility baseline.
- The 60-session trailing realized-volatility baseline.

Each comparator uses absolute and squared loss differentials on exact paired snapshot IDs. Dependence adjustment retains the Phase 1O Bartlett HAC estimator using actual persisted market-session index distance and exact horizon bandwidth. The new eligible model comparisons join the same request-wide Holm step-down family as the existing IV-versus-trailing-RV tests. Ineligible comparisons retain null p-values and do not enter the family.

The inference layer continues to apply the Phase 1O minimum paired sample rule of `max(min_inference_samples, 2 * target_sessions)`. HAR-RV's 252-observation training requirement is independent of the inference sample requirement.

## API

The new functionality is opt-in:

`GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&include_models=true`

Parameters:
- `include_models`: boolean, default false.
- `model_history_limit`: 252 to 10,000 forward-anchor samples, default 2,000. SQLite selects the latest option snapshot per persisted forward daily-bar anchor and mapped reference-tenor horizon before loading contract details, so the limit is not consumed by repeated intraday polls and distinct exact horizons sharing an anchor are preserved. The newest unanchored snapshot may be retained once per mapped horizon for current pending forecasts.
- `min_model_training_observations`: 252 to 5,000, default 252.
- `include_inference`: existing Phase 1O opt-in. When true together with `include_models=true`, inference uses the expanded model history and includes EWMA and HAR-RV comparisons in the Holm family.
- `min_inference_samples`: existing Phase 1O inference floor, 30 to 500.

The response adds:
- `model_forecasts`: model definitions, forecast records, selected-origin coverage, and explicit availability statuses.
- `model_evaluation`: out-of-sample model metrics and exact-ID paired comparisons with IV and trailing RV.
- `model_history`: the requested forward-anchor/horizon sample limit, loaded anchor sample count, sampling rule, rebuilt IV observation count, minimum HAR-RV training requirement, and confirmation that training labels require completed forward outcomes.

Without `include_models=true`, these objects are absent and the existing Phase 1N/1O calculation path and default response are unchanged.

The existing API `limit` remains bounded to 1 through 200. The separate `model_history_limit` is bounded to 252 through 10,000 and measures selected forward-anchor/horizon samples, not raw snapshot rows. A small available data history can still produce EWMA forecasts while HAR-RV correctly reports insufficient training history.

## Validation requirements

Tests cover:
- Independently calculated EWMA recursion and 1/5/22-session features.
- OLS coefficient, prediction, and R-squared reference fixtures.
- Insufficient training history and singular feature rejection.
- One-origin-per-anchor and exact-horizon isolation.
- Training label maturity and feature cutoff at each historical origin.
- Future price modifications cannot change a prior forecast.
- Provider and adjustment-basis isolation.
- Model scoring uses only matured model forecast IDs and pairs each trailing benchmark on identical IDs.
- API opt-in, default response compatibility, parameter validation, insufficient HAR-RV history, and inference integration.
- Model DM comparisons use actual-session-distance HAC and join the request-wide Holm family when inference is enabled.

The complete local suite must pass on Python 3.14 and GitHub Actions must pass on Python 3.11, 3.12, and 3.13 before merge.

## Interpretation limits

- EWMA's standard multi-step forecast is held constant across the target horizon.
- HAR-RV is a linear forecast of annualized variance using daily, weekly, and monthly historical variance features.
- Minimum training coverage can make HAR-RV unavailable for a ticker or horizon. This is an explicit data result, not a reason to lower the threshold silently.
- The historical feature and target reconstruction can be affected by later provider restatements of adjusted prices.
- Yahoo option snapshots are not certified executable NBBO marks, and Yahoo daily bars are not an immutable point-in-time vendor archive.
- Forecast error comparisons and statistical significance do not establish causal information advantage, an executable volatility-risk-premium trade, or strategy profitability.
- No strategy optimization, entry or exit rules, P&L simulation, hedging, transaction cost model, GARCH model, or machine-learning model is included.
