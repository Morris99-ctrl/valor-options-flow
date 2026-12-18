# Phase 1L: Historical IV surface and volatility regime intelligence

## Objective

Turn immutable persisted option-chain snapshots into a chronological volatility history. Rebuild each raw implied-volatility surface using the snapshot's own local receive date, measure changes across observations, calculate empirical IV percentiles from prior data, and describe the latest volatility regime.

This phase is a historical measurement layer. It does not forecast volatility, generate trade signals, or alter the Phase 1J surface and Phase 1K diagnostics.

## Historical surface reconstruction

- Read complete persisted option-chain snapshots from SQLite.
- Sort them chronologically by `received_timestamp_ms`.
- Rebuild each surface with `now_ms` equal to that snapshot's receive timestamp. Expiration and DTE are therefore measured as of the observation date, not today's date.
- Continue to require valid two-sided bid/ask quotes and the canonical European BSM inversion.
- Keep provider-reported IV separate from midpoint-derived IV.
- Preserve per-snapshot source identity, expiry summaries, exclusion counts, and observation spacing.
- Deduplicate repeated snapshot IDs and report the duplicate count.
- Reject mixed ticker data and mixed providers. When multiple providers are present, API callers must specify `provider`.

No new persistence table is introduced. History is reconstructed from the existing immutable snapshots. Historical depth is limited to the snapshots already collected.

## Reference-tenor and percentile methodology

For a compact historical ATM series, choose the observed expiration whose DTE is nearest to `reference_dte`, provided it falls within `max_reference_dte_distance`. The default target is 30 DTE with a 15-day tolerance.

This is a nearest-listed-expiry observation, not a constant-maturity series. The API reports the selected expiry, observed DTE, and DTE offset for every observation. There is no interpolation between expirations.

The empirical percentile is a midrank against prior valid reference-IV observations only:

`100 * (count(prior < current) + 0.5 * count(prior = current)) / prior_count`

By default, at least 20 prior observations are required. Until that threshold is reached, the percentile is null and the status is `insufficient_history`. No future observations are used to rank an earlier observation.

The volatility classification is descriptive:

- `elevated_volatility`: historical percentile at or above 80.
- `depressed_volatility`: historical percentile at or below 20.
- `normal_volatility`: historical percentile between 20 and 80.
- `insufficient_history`: not enough comparable prior observations.

The DTE tolerance limits tenor mismatch but does not eliminate it. Reference DTE and selected expiry metadata must be considered when comparing percentiles over longer periods.

## Regime descriptors

The latest observation includes independent descriptive fields:

- `iv_trend`: rising, falling, stable, or insufficient data, based on the change in reference ATM IV. The default threshold is 0.01 absolute IV, or one volatility point.
- `skew`: downside-skew widening or narrowing based on the change in 25-delta call-minus-put risk reversal. The same absolute threshold is used.
- `term_structure`: steepening or flattening based on the change in the absolute difference between the longest- and shortest-dated observed ATM IV. The same threshold is used.
- `term_structure_shape`: upward-sloping, inverted, flat, or insufficient data, based on the signed longest-minus-shortest ATM IV spread.
- `volatility`: the historical-percentile classification above.

These labels describe observed changes. They are not probability forecasts or trade recommendations.

## Contract-level repricing

`build_contract_iv_history()` and the contract changes API compare one contract ID through persisted snapshots.

- Only observations with a valid two-sided midpoint and successful BSM inversion contain midpoint IV.
- Provider IV remains a separate field.
- Changes are calculated only between adjacent selected snapshots where the contract is included in both and expiry, strike, and option type match.
- A missing contract observation or a quote excluded from the IV surface breaks that adjacent comparison. The implementation does not skip over missing observations and imply continuity.
- Raw bid and ask changes are shown only when both values are present.

## REST API

### Historical surface history

`GET /api/v1/options/volatility-surface/history?ticker=NVDA&provider=yfinance&limit=50&reference_dte=30&max_reference_dte_distance=15&min_history_observations=20`

Returns chronological snapshot observations, raw per-expiry summaries, the selected reference expiry, historical percentile, regime descriptors, observation spacing, and snapshot exclusion/deduplication counts.

### Current volatility regime

`GET /api/v1/options/volatility-regime?ticker=NVDA&provider=yfinance&limit=50`

Returns the latest selected reference metrics, percentile status, volatility level, IV trend, skew descriptor, term-structure descriptor, and the snapshot identity used.

### Contract volatility changes

`GET /api/v1/options/volatility-changes?ticker=NVDA&provider=yfinance&contract_id=...&limit=50`

Returns one contract's chronological observed quote and midpoint-IV history plus changes between adjacent valid observations. `contract_id` is required.

### Shared query parameters

- `ticker`: ticker symbol, default `NVDA`.
- `provider`: optional exact provider filter. It is required when the selected history contains multiple providers.
- `limit`: number of snapshots, 1 to 200, default 50.
- `r`: continuously compounded annual risk-free rate, default 0.045.
- `q`: continuous dividend yield, default 0.0.
- `max_relative_spread`: quote spread threshold, default 0.50, valid from 0 to 5.

Historical surface and regime routes also accept:

- `reference_dte`: target observed DTE, default 30, valid 1 to 730.
- `max_reference_dte_distance`: maximum distance from target DTE, default 15, valid 0 to 365.
- `min_history_observations`: prior observations required for a percentile, default 20, valid 2 to 500.
- `iv_change_threshold`: absolute IV change threshold for descriptive trend labels, default 0.01.

The history response includes the per-snapshot expiry summaries without repeating every individual strike node, plus counts for unavailable, duplicate, and invalid snapshots. The history and regime routes return HTTP 404 when no matching persisted snapshots exist and HTTP 400 for invalid parameters or ambiguous provider mixes. Contract changes returns HTTP 404 when the contract was not observed in the selected snapshots.

## Validation

- Rebuild history from deliberately out-of-order snapshots and verify chronological ordering.
- Verify DTE is derived from each snapshot's receive date.
- Verify observation spacing and duplicate snapshot handling.
- Verify empirical percentile uses only prior observations and withholds values below the configured sample minimum.
- Verify provider isolation and contract identity matching.
- Verify contract changes use only adjacent valid observations and do not bridge a missing snapshot.
- Verify REST history, regime, contract changes, mixed-provider rejection, and query validation.
- Run compilation and the full suite on Python 3.11, 3.12, and 3.13 in GitHub Actions, plus local Python 3.14 validation before merge.

## Interpretation limits

- Historical availability depends entirely on the persisted snapshots collected so far. The platform cannot reconstruct observations from before ingestion began.
- Local receive time is not an exchange quote timestamp and does not establish provider quote freshness.
- Yahoo option-chain marks are not certified executable NBBO quotes or an OPRA execution tape.
- Nearest-listed-expiry percentiles are not constant-maturity percentiles. No strike or expiry interpolation is performed.
- Historical percentile and regime labels are descriptive, not forecasts, causal explanations, or trading signals.
- Provider coverage, missing/crossed/wide markets, stale quotes, contract listing changes, and changing expiry coverage can affect comparisons.
- European BSM, continuous dividend yield, caller-supplied interest rates, and ACT/365 remain assumptions.
