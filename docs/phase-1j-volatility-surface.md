# Phase 1J: Implied volatility surface and volatility intelligence

## Objective

Build a reproducible, snapshot-backed volatility view from persisted option-chain observations. The phase derives European BSM implied volatility from valid two-sided bid/ask midpoints and reports raw smile nodes, expiry summaries, skew, and term structure.

## Implementation

- Add `packages/quant/vol_surface.py` with a pure surface builder.
- Add `GET /api/v1/options/volatility-surface` using the latest persisted option-chain snapshot for the requested ticker.
- Keep the provider-reported IV field separate from midpoint-derived IV.
- Return contract-level strike, moneyness, bid, ask, midpoint, spread, midpoint IV, vendor IV, Delta, Gamma, Vega, volume, and open interest.
- Group raw nodes by expiration and report the nearest-to-ATM node, 25-delta put and call IV when available, 25-delta risk reversal, and 25-delta butterfly.
- Report ATM IV term structure and adjacent-expiry changes.
- Include exclusion counts so missing, crossed, wide, invalid, or non-invertible markets are visible rather than silently repaired.

## Quote and timestamp policy

- Midpoint IV requires both bid and ask. A last trade price is not used as a substitute.
- Crossed quotes, zero midpoints, missing sides, invalid strikes, invalid expiries, expired or same-day contracts, excessive relative spreads, and failed BSM inversions are excluded with reason counts.
- The default maximum relative spread is 0.50, meaning the quoted spread may not exceed 50% of the midpoint. The API permits an explicit override from 0 to 5.
- Yahoo snapshots currently have no authoritative top-level quote timestamp. Snapshot age is based on local `received_timestamp_ms` and does not prove that the underlying provider quote is fresh.
- Contract `last_trade_timestamp_ms` is exposed for context but is not interpreted as a bid/ask quote timestamp.
- Provider `implied_volatility` remains a separate comparison field and is never used to fill a missing midpoint IV.

## Mathematical conventions

- The canonical European Black Scholes Merton engine from Phase 1I performs every IV inversion and Greek calculation.
- Rates and volatility are decimal annual rates. The default risk-free rate is 0.045 and default continuous dividend yield is 0.0; both are caller-supplied assumptions, not observed market curves.
- Expiration is currently date-only. Time to expiry uses remaining UTC calendar dates divided by 365. Same-day contracts are excluded because the data does not identify an expiration time.
- 25-delta risk reversal is call IV minus put IV. 25-delta butterfly is the average of call and put wing IV minus the selected ATM IV.
- ATM IV is the observed node with the smallest absolute log-moneyness. No interpolation is applied.

## API

`GET /api/v1/options/volatility-surface?ticker=NVDA&r=0.045&q=0.0&max_age_seconds=300&max_relative_spread=0.50`

Query parameters:

- `ticker`: ticker symbol, default `NVDA`.
- `r`: annual continuously compounded risk-free rate as a decimal, default `0.045`.
- `q`: continuous dividend yield as a decimal, default `0.0`.
- `max_age_seconds`: maximum local snapshot receive age, default `300`, valid from 1 to 86400.
- `max_relative_spread`: maximum `(ask - bid) / midpoint`, default `0.50`, valid from 0 to 5.

Responses:

- HTTP 200 returns the surface. The body status is `available` when at least one node survives quality checks and `unavailable` when the snapshot contains no usable nodes.
- HTTP 400 indicates invalid query parameters.
- HTTP 404 indicates no persisted snapshot for the ticker.
- HTTP 422 indicates that required snapshot inputs, such as the underlying spot, are unavailable or invalid.
- HTTP 503 indicates that the latest snapshot is stale or exceeds the requested age limit.

The response includes the source snapshot ID, receive age and freshness, quote timestamp limitations, surface method, assumptions, nodes, expiry summaries, term structure, summary counts, and exclusion counts.

## Validation

- Recover a known volatility from synthetic bid/ask midpoint prices for calls and puts.
- Verify expiry ordering and ATM term structure.
- Verify 25-delta wing selection and risk reversal when both wings exist.
- Verify missing/crossed/wide quotes are excluded and that last trade price is never substituted.
- Verify same-day and expired contracts are excluded.
- Verify stale and synthetic snapshots are rejected.
- Verify duplicate contract IDs do not double-count.
- Verify the REST endpoint, parameter validation, and stale-snapshot response.
- Run compilation and the complete suite in GitHub Actions on Python 3.11, 3.12, and 3.13, plus local Python 3.14 validation before merge.

## Explicit limitations

- This is a raw, quote-derived European BSM surface, not a calibrated arbitrage-free volatility surface.
- There is no interpolation, smoothing, extrapolation, calendar-arbitrage repair, or butterfly-arbitrage repair.
- American exercise, discrete dividends, borrow costs, and early exercise are not modeled.
- Yahoo option-chain marks are not certified executable NBBO quotes. Recent local receipt time is not evidence of a fresh provider-side quote.
- The default risk-free rate and dividend yield are explicit assumptions. They should be replaced with instrument-specific curves and dividend forecasts in a later market-data phase.
- Surface completeness depends on provider chain coverage and valid two-sided markets.
