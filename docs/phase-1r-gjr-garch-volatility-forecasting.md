# Phase 1R: Walk-forward asymmetric GJR-GARCH(1,1) volatility forecasting

## Objective

Extend the opt-in Phase 1P/1Q walk-forward forecast set with a variance-targeted asymmetric GJR-GARCH(1,1) model. The additional leverage term allows a negative return innovation to affect conditional variance differently from a positive innovation of the same magnitude.

The new forecast is named `gjr_garch` in each model record. Existing EWMA, HAR-RV, and symmetric GARCH forecasts remain available and unchanged. The default Phase 1N/1O evaluation response remains unchanged unless `include_models=true` is requested.

This is a historical research benchmark. It is not a trade signal, an option-pricing model, or evidence of strategy profitability.

## Model specification

Let the daily log return be:

\[
r_t=\mu+\epsilon_t,\qquad \epsilon_t=\sigma_t z_t
\]

The conditional variance recursion is:

\[
\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2
+\gamma I(\epsilon_{t-1}<0)\epsilon_{t-1}^2
+\beta\sigma_{t-1}^2
\]

Here \(I(\epsilon<0)\) is one for a negative innovation and zero otherwise. With \(\gamma>0\), an equally sized negative innovation contributes \((\alpha+\gamma)\epsilon^2\), while a positive innovation contributes \(\alpha\epsilon^2\).

The conditional mean is the sample mean of the estimation window. Estimation uses Gaussian quasi-maximum likelihood. Under symmetric standardized innovations with unit variance:

\[
E[I(z_t<0)z_t^2]=\frac{1}{2}
\]

The unconditional variance persistence is therefore:

\[
\rho=\alpha+\beta+\frac{\gamma}{2}
\]

Variance targeting sets:

\[
\omega=(1-\rho)\bar v
\]

where \(\bar v\) is the population variance of demeaned returns in the estimation window.

The optimizer constrains:
- \(\alpha>0\)
- \(\beta>0\)
- \(\gamma>0\)
- \(0.01<\alpha+\beta+\gamma/2<0.995\)

These constraints yield a positive variance intercept and a stationary variance process under the stated symmetric-innovation moment assumption. The persistence ceiling is a numerical model constraint, not a universal property of market volatility.

## Estimation procedure

Each fit uses only the latest completed daily log returns available at the forecast origin:
- Default estimation window: latest 1,000 returns.
- Minimum estimation sample: 500 returns.
- `min_gjr_garch_observations` can raise the floor from 500 to 1,000.
- The fit window is capped at 1,000 returns.
- No earlier observations are substituted when the latest contiguous series is shorter than the configured floor.

The initial variance is backcast from the first 22 standardized squared returns. Three unconstrained optimizer coordinates are mapped into a stationary persistence and positive ARCH, leverage, and GARCH shares. A deterministic, dependency-free Nelder-Mead optimizer minimizes the Gaussian quasi-negative log-likelihood.

The implementation reports explicit unavailable states for insufficient training history, degenerate return variance, optimizer failure or non-convergence, invalid fitted parameters, and invalid forecast variance. A failed or non-converged fit is never clipped into an available forecast.

## Multi-step horizon forecast

The one-step expected daily variance uses the final filtered variance state and the most recent observed innovation. For later horizons, symmetric standardized innovations imply:

\[
E_t[\sigma_{t+k}^2]=\omega+\rho E_t[\sigma_{t+k-1}^2],
\qquad k\geq2
\]

For exact horizon \(H\), the model takes the arithmetic mean of expected daily conditional variances and annualizes it:

\[
\widehat V_{H,t}=\frac{252}{H}
\sum_{k=1}^{H}E_t[\sigma_{t+k}^2]
\]

\[
\widehat\sigma_{H,t}=\sqrt{\widehat V_{H,t}}
\]

This is the average annualized daily variance level over the requested horizon. It is not the cumulative variance of the full multi-session return. The symmetric-innovation assumption is used for the expected future leverage contribution; the fitted one-step variance still applies the observed sign of the latest innovation.

## Point-in-time safeguards

The model builder reuses the Phase 1P/1Q forecast-origin selection and completed-bar feature preparation:
- Ticker, provider, daily interval, and adjustment basis must match.
- A price bar is eligible only after the conservative 24-hour completion guard.
- Returns are calculated from the latest contiguous completed close series.
- Duplicate timestamps and long calendar gaps are not bridged.
- Every historical origin is estimated using only returns available by its own option-snapshot receive-time cutoff.
- Forward realized-volatility labels are not used to fit GJR-GARCH parameters.
- One latest snapshot is selected per forward anchor and exact horizon. Repeated intraday snapshots do not become independent origins.
- Fits with the same latest completed bar, return count, and minimum-observation setting are reused within the request.

Historical adjusted prices may be restated by the vendor after corporate actions; immutable market-data vintages are not available in the current store.

## Out-of-sample evaluation

The model appears under `models.gjr_garch` and is evaluated only on matured outcomes with an available forecast. It is compared with midpoint-derived IV and the 20-session and 60-session trailing realized-volatility baselines using the same exact matured snapshot IDs.

When `include_inference=true` is requested with `include_models=true`, GJR-GARCH joins the Phase 1O paired Diebold-Mariano comparisons:
- GJR-GARCH versus implied volatility.
- GJR-GARCH versus trailing 20-session realized volatility.
- GJR-GARCH versus trailing 60-session realized volatility.
- Absolute and squared forecast-error loss differentials.
- Bartlett HAC dependence adjustment using actual persisted session distances.
- The request-wide Holm step-down family-wise correction.

Negative mean loss differential indicates lower loss for GJR-GARCH on the paired historical cohort. Underpowered or degenerate comparisons remain explicitly unavailable.

## API

The model remains opt-in:

`GET /api/v1/options/iv-realized-evaluation?ticker=NVDA&provider=yfinance&include_models=true`

New optional control:
- `min_gjr_garch_observations`: integer from 500 to 1,000; default 500.

The response adds:
- `model_forecasts.gjr_garch11` methodology metadata.
- `models.gjr_garch` on each forecast record.
- `gjr_garch_available_count` for each horizon.
- `model_evaluation.horizons[].models.gjr_garch` paired error metrics.
- Six additional DM comparison records per horizon when statistical inference is also enabled, with all eligible p-values joining the existing Holm family.
- Minimum and maximum GJR-GARCH estimation counts in `model_history`.

The default endpoint response remains backward compatible when model forecasts are not requested. No numerical dependency is added.

## Validation

The deterministic test suite covers:
- Stationary synthetic asymmetric GJR-GARCH returns and positive fitted leverage coefficient.
- Variance-targeting arithmetic and the \(\alpha+\beta+\gamma/2\) persistence identity.
- The 500-observation minimum, 1,000-observation cap, invalid data, and degenerate returns.
- Independently calculated multi-step expected variance recursion and long-horizon reversion.
- Invalid optimizer output, inconsistent persistence, unavailable fits, and invalid horizons.
- Walk-forward forecast integration, exact horizon preservation, and future-bar perturbation invariance.
- Paired matured-only evaluation and GJR-GARCH inclusion in the request-wide HAC/DM/Holm inference family.
- API opt-in compatibility and validation of the new minimum-observation parameter.

GitHub Actions runs on Python 3.11, 3.12, and 3.13. Local Python 3.14 compilation and full-suite validation are required before merge.
