# Phase 1M: Realized volatility and IV/RV intelligence

## Objective

Add a provider-isolated daily OHLC history layer, calculate realized volatility using several documented estimators, compare current midpoint-derived ATM IV with a tenor-matched trailing realized-volatility window, and evaluate historical ATM IV against subsequently completed price-bar outcomes.

This is a measurement and research phase. It does not produce forecasts, trade recommendations, or a variance-risk-premium estimate.

## Daily price history

The SQLite repository persists daily bars in `market_price_bars`, keyed by provider, ticker, interval, and provider bar timestamp. Upserts allow a provider to restate adjusted history after corporate actions. A batch is validated before its transaction begins.

The Yahoo adapter requests daily history with `auto_adjust=True`, so OHLC values share an adjusted basis. It excludes the current exchange-local session because its daily candle may still be forming. Naive provider timestamps are excluded rather than interpreted as UTC. Each row stores the provider bar timestamp separately from its local receive timestamp.

Fetch and persist history with:

```powershell
python services/ingestor/historical_prices.py --db data/dev_flow.db --tickers NVDA,SPY,QQQ --period 2y
```

The command accepts periods `1y`, `2y`, `5y`, `10y`, and `max`. Yahoo Finance is an optional provider dependency. A non-zero exit code or per-ticker error is reported when a requested ticker cannot be retrieved.

The table is represented in the SQLite and PostgreSQL schemas and in the ClickHouse production-oriented schema. The running application currently persists to SQLite.

## Realized volatility estimators

`build_realized_volatility()` calculates rolling daily-session windows, by default 5, 10, 20, 21, 30, and 60 sessions:

- Close-to-close: sample standard deviation of N log returns, annualized by `sqrt(252)`. It requires N+1 closing prices.
- Parkinson: high-low range estimator using the Parkinson coefficient, annualized by `sqrt(252)`.
- Garman-Klass: OHLC range estimator using the open-close adjustment, annualized by `sqrt(252)`.

All estimators return decimal volatility and a percentage representation, an explicit status, and an observation count. Insufficient samples return null values rather than zero.

Windows are constructed only from the latest contiguous run of daily bars. Duplicate timestamps and calendar gaps longer than four days break continuity. This conservative gap rule may also break across unusually long exchange holidays. No missing closes or ranges are imputed. The configured annualization factor defaults to 252 trading sessions.

OHLC estimators require a consistent adjustment basis. The API does not combine auto-adjusted and unadjusted series. Corporate-action restatements can change historical adjusted prices; the local receive timestamp makes the most recent provider refresh observable.

## IV/RV comparison

`build_iv_rv_comparison()` compares the latest historical midpoint-derived ATM IV from Phase 1L with trailing close-to-close realized volatility. The observed option DTE is mapped to trading sessions using:

`round(observed_dte * 252 / 365)`

The API calculates that exact mapped window for the comparison, even when it is not one of the default display windows. The response also reports the observed DTE, mapped trading-session horizon, source snapshot, latest daily bar, IV minus trailing RV, and IV-squared minus RV-squared.

This is a backward-looking comparison of a current implied mark with past realized behaviour. It is not a forward variance risk premium, a forecast test, or a causal conclusion. Differences in option quote freshness, price-bar timestamps, maturity approximation, and provider coverage remain material.

## Forward realized outcomes

`build_iv_realized_outcomes()` evaluates each historical ATM IV observation against subsequent completed daily bars. The first daily bar with a provider timestamp strictly later than the option snapshot is used as the forward series anchor. A horizon of N trading sessions requires N+1 post-observation daily bars, from which N close-to-close returns are calculated.

An observation stays `pending` until the full horizon is available. If a duplicate future timestamp or a calendar gap longer than four days appears before maturity, the outcome is `unavailable_data_quality` instead of being calculated across the gap. The implementation does not shorten a horizon, extrapolate a partial sample, or use bars timestamped before the option snapshot. The returned outcome records the anchor and end timestamps, implied IV, realized volatility, and IV-minus-realized difference.

This is a research outcome dataset, not a strategy backtest. It does not include option execution prices, hedging, financing, slippage, or transaction costs. Historical Yahoo option marks are not certified executable quotes.

## REST API

### Historical realized volatility

`GET /api/v1/market/realized-volatility?ticker=NVDA&provider=yfinance&price_limit=1000&windows=5,10,20,21,30,60`

Returns the latest contiguous realized-volatility sample for the selected ticker and provider. Query parameters:

- `ticker`: default `NVDA`.
- `provider`: optional exact provider. Required when multiple providers are stored for the ticker.
- `price_limit`: 2 to 10,000 daily bars; default 1,000.
- `windows`: comma-separated unique session counts from 2 to 1,000.
- `annualization_factor`: finite positive number; default 252.

### Implied versus realized volatility

`GET /api/v1/options/iv-rv?ticker=NVDA&provider=yfinance&reference_dte=30`

Requires persisted option snapshots and persisted daily bars from the same ticker and provider. It reuses Phase 1L midpoint-derived historical ATM IV and compares it to the mapped trailing close-to-close RV window. It also includes all realized-volatility windows. A provider must be specified when the selected price or option history is ambiguous.

Shared option-history parameters include `limit` (1 to 200 snapshots), `r`, `q`, `max_relative_spread`, `reference_dte`, `max_reference_dte_distance`, and `min_history_observations`.

### Historical IV realized outcomes

`GET /api/v1/options/iv-realized-outcomes?ticker=NVDA&provider=yfinance&reference_dte=30`

Returns matured and pending forward realized-volatility outcomes for historical ATM IV observations. It uses the same provider-isolated option and price histories as the IV/RV comparison.

Routes return 404 when required persisted inputs are absent, 400 for invalid parameters or ambiguous/mismatched providers, and 200 with explicit insufficient-data or pending statuses when the records exist but the estimator or forward horizon is not yet complete.

## Validation

The test suite covers the close-to-close sample standard deviation, Parkinson and Garman-Klass availability, insufficient history, duplicate timestamps, calendar gap segmentation, provider and adjustment-basis isolation, malformed OHLC, parameter validation, IV/RV tenor mapping, pending and matured forward outcomes, SQLite upserts, API routes, and Yahoo daily-history adapter behaviour.

## Interpretation limits

- Historical price depth begins when daily history is first ingested; no data is invented for earlier periods.
- Yahoo historical prices are provider data and can be revised.
- Auto-adjusted OHLC reflects the provider's adjustment methodology and is not raw executable price history.
- The four-calendar-day gap threshold is conservative and is not an exchange calendar.
- Close-to-close volatility is backward-looking; Parkinson and Garman-Klass use observed daily ranges.
- Current ATM IV is inferred from option midpoint marks, whose quote freshness cannot be established by local snapshot receive time alone.
- Calendar DTE mapped to trading sessions is an approximation, not a constant-maturity transformation.
- Forward outcomes require fully matured post-snapshot bars and exclude the partial interval between the option snapshot and the first later daily bar.
- No forecast, strategy profitability, or investment conclusion is implied by the analytics.
