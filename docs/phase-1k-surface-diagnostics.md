# Phase 1K: Implied volatility surface integrity diagnostics

## Objective

Add a read-only validation layer to the raw Phase 1J implied-volatility surface. The diagnostics identify common static-arbitrage inconsistencies in the observed midpoint quotes and derived IV term structure. They do not calibrate or repair the surface.

## Implementation

- Add `packages/quant/surface_diagnostics.py` with a pure function, `analyze_surface_static_arbitrage()`.
- Attach its result to `GET /api/v1/options/volatility-surface` as `static_arbitrage_diagnostics`.
- Keep all diagnostics separate from raw contract nodes. No source quote, IV, or snapshot value is changed.
- Return per-check status, sample count, violation count, and the observed values behind each flagged comparison.
- Exclude ambiguous duplicate call strikes from call price curve checks rather than selecting one arbitrarily.
- Treat unavailable comparisons as `insufficient_data`, never as a pass.

## Diagnostics

### Call price monotonicity

For each expiration, sort unique call nodes by strike and compare adjacent observed midpoints. A call midpoint at a higher strike must not exceed the lower-strike midpoint beyond the configured price tolerance.

### Vertical spread bounds

For adjacent call strikes, calculate the observed call-price slope:

`(C(K_2) - C(K_1)) / (K_2 - K_1)`

Under the configured European BSM carry assumptions, the slope should lie between `-exp(-rT)` and zero, allowing the configured slope tolerance.

### Butterfly convexity

For each adjacent call-price slope pair, check that the slope does not decrease as strike increases. A decrease beyond the slope tolerance is reported as a convexity warning.

### Put-call parity

Where exactly one call and one put midpoint exist for the same expiry and strike, compare:

`C - P` against `S * exp(-qT) - K * exp(-rT)`

The allowed difference is the price tolerance plus half the sum of the observed call and put bid/ask spreads. Missing or ambiguous pairs are not assessed.

### Calendar total variance

Compare consecutive available expirations using observed call nodes at nearby forward log-moneyness:

`log(K / S) - (r - q) * T`

Each shorter-expiry node is paired with the nearest unused longer-expiry node within the configured tolerance. No interpolation or extrapolation is performed. Total variance, `IV² * T`, should not decrease with the longer expiry.

## API response

The existing route remains:

`GET /api/v1/options/volatility-surface?ticker=NVDA&r=0.045&q=0.0`

The response now includes:

- `static_arbitrage_diagnostics.status`: `pass`, `warning`, `partial`, or `insufficient_data`.
- `static_arbitrage_diagnostics.summary`: sample and violation counts for every diagnostic, plus counts of excluded invalid nodes and duplicate call strikes.
- `static_arbitrage_diagnostics.checks`: status, sample count, violation count, and detail records for call monotonicity, vertical spread bounds, butterfly convexity, put-call parity, and calendar total variance.
- `static_arbitrage_diagnostics.tolerances`: the exact tolerances used for the response.
- `interpolation_used` and `surface_modified`: both explicitly false.

Default tolerances are 0.01 underlying price units, 0.0001 for call-price slope, 0.000001 for total variance, and 0.02 for forward log-moneyness matching.

A check is `insufficient_data` when no valid comparisons can be made. The overall result is `partial` when some checks have data and others do not, unless any assessed check reports a warning. A warning takes precedence over partial coverage.

## Validation

- Verify a clean synthetic surface passes all assessable checks.
- Inject a call price increase and verify monotonicity and vertical spread warnings.
- Inject a concave call-price segment and verify butterfly convexity detection.
- Inject put-call parity disagreement and verify only matched expiry/strike pairs are assessed.
- Inject decreasing longer-dated total variance at matched forward log-moneyness.
- Verify duplicate call strikes are excluded and sparse surfaces remain insufficient rather than passing.
- Verify invalid tolerances and invalid spot inputs are rejected.
- Verify the existing REST surface endpoint attaches diagnostics without changing the raw nodes.
- Run compilation and the complete suite on Python 3.11, 3.12, and 3.13 in GitHub Actions, plus local Python 3.14 validation before merge.

## Interpretation limits

- These are diagnostic checks on provider midpoint observations, not proof of an executable or riskless trading opportunity.
- Yahoo option-chain quotes do not currently carry an authoritative quote timestamp and are not certified executable NBBO quotes.
- Bid/ask spreads, stale quotes, asynchronous updates, incomplete strikes, and provider rounding can produce apparent violations.
- The checks cover selected one-dimensional strike and calendar relationships. They do not establish that the entire surface is arbitrage-free.
- European BSM, continuous dividend yield, the supplied risk-free rate, and ACT/365 remain the model assumptions.
- No interpolation, smoothing, extrapolation, calibration, or automatic repair is performed.
