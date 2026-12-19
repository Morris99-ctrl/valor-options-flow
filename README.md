# Options Flow Platform

MVP options-flow platform scaffold using local SQLite for development, with PostgreSQL and ClickHouse schemas for a future production deployment.

## Repository structure

- `db/sqlite/001_core.sql`: local SQLite schema, including provider option-chain snapshots and contract rows.
- `packages/db/store.py`: SQLite repository layer for flow, analytics, and source-aware snapshots.
- `packages/quant/bsm.py`: canonical European Black Scholes Merton pricing, Greeks, and implied volatility.
- `packages/quant/realized_vol.py`: daily realized volatility estimators, IV/RV comparisons, and forward realized outcomes.
- `db/postgres/001_core.sql`: PostgreSQL schema, including the option-chain snapshot tables.
- `db/clickhouse/001_options_flow.sql`: ClickHouse schema, including snapshot tables and the one-minute net-flow materialized view.
- `infra/docker-compose.yml`: Redpanda, Redis, ClickHouse, and PostgreSQL services.
- `services/ingestor/synthetic_opra.py`: synthetic quote and trade event generator for pipeline testing.
- `services/ingestor/yfinance_adapter.py`: optional Yahoo Finance market-data adapter.
- `services/processor/classifier.py`: quote state, aggressor-side heuristic, and trade clustering.
- `services/api/`: local REST and WebSocket application server and GEX question handling.
- `tests/`: unit and integration tests.

## Local quickstart

The local SQLite pipeline does not require Docker.

```bash
# Run the automated test suite
python -m unittest discover -s tests -v

# Stream synthetic events through the classifier into SQLite
python services/ingestor/synthetic_opra.py --count 25 | python services/processor/classifier.py --db data/dev_flow.db

# Start the local REST and WebSocket server
python services/api/server.py --db data/dev_flow.db --port 8080

# Optional: install and run the Yahoo Finance adapter
python -m pip install -r requirements.txt
python services/api/server.py --feed yfinance --db data/dev_flow.db --port 8080
```

## Tests and continuous integration

Run the same checks locally that CI runs:

```bash
python -m compileall -q packages services tests
python -m unittest discover -s tests -v
```

GitHub Actions runs these checks for pull requests into `main` and pushes to `main`, on Python 3.11, 3.12, and 3.13. See `CONTRIBUTING.md` for the branch and pull-request process and `docs/phase-0-baseline.md` for the engineering audit and known limitations.

## WebSocket transport reliability

The local WebSocket transport validates client frame masking, reserved bits, opcodes, control-frame rules, and message size. Text messages may be fragmented across continuation frames and are reassembled up to a 1 MiB message limit. JSON commands are text messages; binary messages are rejected.

Client Ping frames receive a matching Pong. The server also sends a heartbeat Ping every 20 seconds and requires the matching Pong within 10 seconds. A client that stops responding is disconnected. Writes are serialized per connection and each stream drain has a two-second timeout so a stalled consumer cannot block a send indefinitely.

EOF, truncated frames, and TCP resets are handled as connection shutdowns. Disconnect cleanup removes the client and cancels its replay task. Server shutdown sends a WebSocket close frame, closes active writers, and waits briefly for connection handlers to exit.

## Event-loop performance and HTTP resource management

The async HTTP handler keeps SQLite repository access on the event-loop thread and moves potentially blocking Yahoo Finance network calls to worker threads. This applies to futures conversion ratios and live chart candles, preventing slow provider responses from pausing WebSocket traffic and unrelated HTTP requests. If a live futures ratio lookup fails, the configured instrument ratio is used as a fallback.

The /health endpoint reports:
- event_loop_lag_ms and event_loop_lag_max_ms, sampled by a 100 ms event-loop monitor.
- http_routes_total and http_slow_routes_total.
- http_last_route_duration_ms and http_max_route_duration_ms.

HTTP route duration metrics cover requests handled by the JSON API router. Static page, export, preflight, and WebSocket traffic are not included in these route counters. Routes taking at least one second increment the slow-route counter and emit a warning log.

Each accepted connection has a final cleanup path that awaits stream closure. Server shutdown stops background tasks, closes active WebSocket clients, waits for in-flight connection handlers, and only then closes the SQLite store. HTTP responses use the correct reason phrase for their status code.

## Option-chain snapshot persistence

Option-chain observations are stored separately from `enriched_options_flow`. The repository method `SQLiteFlowStore.insert_option_chain_snapshot()` validates provenance and contract data, stores snapshot metadata and normalized contract rows, and preserves missing provider values as `None`. `get_option_chain_snapshot()` restores a complete snapshot, while `list_option_chain_snapshots()` returns snapshots newest-first.

Snapshot IDs are immutable. Replaying the same ID with identical content is a no-op; reusing an ID with different content is rejected. A missing provider source timestamp remains null and is never replaced with the local receive timestamp. The live yfinance server integration and read API described below use this persistence layer. Application persistence currently targets SQLite; the PostgreSQL and ClickHouse schemas establish the corresponding production data model.

## Live Yahoo snapshot ingestion

Run the server in `yfinance` mode to poll the configured ticker universe and persist Yahoo option-chain snapshots in SQLite:

```bash
python services/api/server.py --feed yfinance --db data/dev_flow.db --port 8080
```

The poller rotates through the provider's configured tickers, uses the adapter's cache, and stores each new snapshot through `SQLiteFlowStore.insert_option_chain_snapshot()`. Repeated reads of the same cached snapshot are idempotent. Provider failures are counted separately from execution-feed health.

Yahoo option-chain snapshots do not contain a consolidated sequence of option executions. Therefore, `yfinance` mode continues to mark the WebSocket flow feed as a synthetic fallback. Snapshot ingestion never sends Yahoo records to the quote/trade classifier and never labels them as OPRA prints.

Read recent snapshots with:

```text
GET /api/v1/options/snapshots?ticker=NVDA&limit=5
GET /api/v1/options/snapshots?snapshot_id=yfinance:...
```

The `/health` response exposes snapshot poll, persistence, and error counters, along with the most recently received snapshot identity and ticker.

## Snapshot intelligence and data quality

Persisted option-chain snapshots now have a separate quality and freshness view:

```text
GET /api/v1/options/quality?ticker=NVDA
GET /api/v1/options/snapshots/compare?ticker=NVDA
```

Freshness is based on the local `received_timestamp_ms`, because Yahoo's option-chain response does not provide one reliable timestamp for the entire snapshot. The current buckets are:

- `fresh`: received within 60 seconds.
- `cached`: older than 60 seconds and no older than 300 seconds.
- `stale`: older than 300 seconds.
- `unavailable`: no persisted snapshot or no usable receive timestamp.

The quality report counts missing bid, ask, volume, open interest, implied volatility, and last price values. It also reports how many contracts have positive open interest and a positive IV, the minimum inputs used for the BSM exposure estimate. Missing provider values are never replaced with zero.

The comparison endpoint compares the latest two persisted snapshots by contract ID. It reports added and removed contracts and changes in open interest, volume, IV, last price, bid, and ask. A field is only compared when both snapshots contain a numeric value. A newly available field is not treated as a change from zero.


## Historical option contract observations

Retrieve the persisted history for one contract across the most recent option-chain snapshots:

```text
GET /api/v1/options/contracts/history?ticker=NVDA&contract_id=NVDA-C-140&provider=yfinance&limit=50
```

The endpoint returns observations in receive-time order, with snapshot IDs and provider timestamps, plus the observed bid, ask, last price, volume, open interest, and implied volatility for each point. The first-to-latest summary marks a field as comparable only when both endpoint snapshots contain finite values. Missing observations remain null and are never replaced with zero.

The query is scoped by both ticker and contract ID and accepts a limit from 1 to 100. The optional `provider` parameter isolates one data source; when omitted, mixed-provider history is rejected rather than combined. A contract with no matching persisted observations returns HTTP 404; missing contract IDs, invalid limits, and mixed-provider observations return HTTP 400.

Open interest is generally updated daily, so its change does not establish intraday opening or closing activity. Volume is provider-reported daily volume, and differences between snapshots are not verified interval execution volume. These observations are not a consolidated OPRA execution tape.

## Snapshot-backed GEX

When the API is asked for `source=yfinance`, or the server is running in `yfinance` mode, the GEX endpoint uses the latest persisted option-chain snapshot. It does not fetch a second option chain and does not fall back to the synthetic flow database.

- Fresh and cached snapshots can be used. Stale or unavailable snapshots return HTTP 503.
- A snapshot without an observed underlying spot, or without contracts having positive open interest and valid positive IV, cannot produce a GEX profile and returns HTTP 422.
- Contracts missing bid, ask, or volume remain visible in quality reporting. They do not receive invented quote or volume values.
- Premium fields are derived from last price multiplied by provider-reported daily volume and the contract multiplier. They are not execution-tape premium.
- The `/api/v1/options/volatility-surface` endpoint derives raw European BSM IV nodes from valid two-sided bid/ask midpoints in the latest persisted snapshot. It reports exclusions and does not interpolate or smooth missing strikes.
- Dealer convention is a sign convention and does not reveal actual dealer inventory or positioning.

The latest persisted profile includes the source snapshot ID, receive time, freshness classification, and field quality summary so downstream users can identify exactly which observation was used.

## European Black Scholes Merton pricing

The quantitative package provides a shared European option model for call and put prices, Delta, Gamma, Vega, Theta, Rho, Vanna, Charm, and implied volatility. The Yahoo adapter and the observed row calculations in the SQLite GEX path use the shared sensitivity implementation.

Model inputs use decimal annual rates and volatility. Time to expiry is supplied in years, with current callers converting calendar days using ACT/365. Vega and Rho are per 1.00 input change, while Theta is per year of calendar time passing. The implied volatility solver uses bracketed bisection and rejects prices outside European no arbitrage bounds.

This is a European model with continuous dividend yield. It does not model early exercise or discrete dividend cash flows. Yahoo marks remain provider observations, not verified executable prices, and dealer positioning remains an estimate based on an explicit sign convention.

## Important data limitation

The synthetic generator is for pipeline testing. The Yahoo Finance adapter is an optional snapshot-only research input and does not provide OPRA trade prints. Its option-chain fields, including last-trade price and volume, are provider observations rather than a consolidated execution tape. Do not treat current Greeks/GEX outputs as validated dealer positioning.

Quantitative calculations, data provenance, and signal performance are subject to separate validation phases. Passing CI only verifies the software checks currently in the test suite.

## Implied volatility surface intelligence

Phase 1J adds `GET /api/v1/options/volatility-surface?ticker=NVDA`. It builds raw strike and expiration nodes by inverting valid two-sided bid/ask midpoints through the canonical European BSM engine. The response reports per-expiry ATM IV, 25-delta risk reversal and butterfly when both wings are available, plus ATM IV term structure and adjacent-expiry changes.

The endpoint never substitutes last trade price or provider IV for a missing midpoint inversion. Provider IV is shown separately. Crossed, missing, wide, expired, same-day, and non-invertible observations are excluded with reason counts. The surface is not interpolated, smoothed, extrapolated, or calibrated to enforce static arbitrage constraints.

The snapshot age is measured from local receive time. Yahoo option-chain snapshots do not currently provide an authoritative bid/ask quote timestamp, so a recently received snapshot does not prove that its underlying quotes are fresh. Contract last-trade timestamps are not treated as quote timestamps. Expiration is date-only and ACT/365 uses remaining calendar dates; same-day contracts are excluded. See [docs/phase-1j-volatility-surface.md](docs/phase-1j-volatility-surface.md) for assumptions, query parameters, response fields, and limitations.

## Implied volatility surface integrity diagnostics

Phase 1K adds read-only static-arbitrage diagnostics to `GET /api/v1/options/volatility-surface`. The response includes `static_arbitrage_diagnostics`, which checks observed call midpoint monotonicity, vertical spread slope bounds, discrete butterfly convexity, matched put-call parity, and calendar total variance at nearby forward log-moneyness. Every check reports its sample count, tolerance, and any flagged comparisons.

Sparse data is reported as `insufficient_data`, and partial coverage is not silently treated as a pass. The diagnostic layer does not alter, interpolate, smooth, calibrate, or repair the Phase 1J raw surface. A warning is not proof of executable arbitrage: Yahoo option-chain quotes are not certified NBBO and do not include an authoritative quote timestamp. See [docs/phase-1k-surface-diagnostics.md](docs/phase-1k-surface-diagnostics.md) for equations, tolerances, response fields, and limitations.

## Historical volatility surface and regime intelligence

Phase 1L reconstructs chronological volatility observations from persisted option-chain snapshots. Each raw IV surface is rebuilt using its own snapshot receive date, so contract DTE is measured at the time of observation. The API exposes `GET /api/v1/options/volatility-surface/history`, `GET /api/v1/options/volatility-regime`, and `GET /api/v1/options/volatility-changes` for historical expiry summaries, prior-only ATM IV percentiles, descriptive regime changes, and one contract's adjacent-observation repricing.

History is provider-isolated. When multiple providers exist in the selected snapshots, callers must specify `provider`. Missing observations are not bridged, provider IV is kept separate from midpoint-derived IV, and insufficient history is reported instead of assigning a percentile. The reference tenor uses the nearest observed expiry within a DTE tolerance and is not constant-maturity interpolation. These outputs are descriptive research data, not volatility forecasts or trading signals. See [docs/phase-1l-historical-volatility.md](docs/phase-1l-historical-volatility.md) for methodology, endpoints, and limitations.

## Realized volatility and IV/RV intelligence

Phase 1M adds provider-isolated daily OHLC persistence and historical realized-volatility calculations. Fetch completed adjusted daily bars with the optional Yahoo Finance adapter:

```powershell
python services/ingestor/historical_prices.py --db data/dev_flow.db --tickers NVDA,SPY,QQQ --period 2y
```

The API exposes `GET /api/v1/market/realized-volatility`, `GET /api/v1/options/iv-rv`, and `GET /api/v1/options/iv-realized-outcomes`. Realized volatility includes close-to-close, Parkinson, and Garman-Klass estimators. IV/RV comparisons map the observed option DTE to a trading-session window. Historical forward outcomes remain pending until their full post-snapshot price horizon has matured.

Provider identity and OHLC adjustment basis are enforced. Missing bars are never imputed; duplicate timestamps and long calendar gaps break the contiguous sample. Yahoo's current exchange-local daily session is excluded by the ingestion adapter because it may still be incomplete. These outputs are research measurements, not forecasts, a forward variance risk premium, or trading signals. See [docs/phase-1m-realized-volatility.md](docs/phase-1m-realized-volatility.md) for methodology, ingestion, API contracts, and limitations.

## Forward IV/RV evaluation and historical benchmarks

Phase 1N adds `GET /api/v1/options/iv-realized-evaluation`. It evaluates historical midpoint-derived ATM IV against fully matured subsequent realized volatility, grouped by exact trading-session horizon. Pending and data-quality-excluded outcomes remain visible in coverage counts but do not enter error statistics.

For each eligible horizon, the evaluation reports volatility bias, mean absolute error, root mean squared error, median absolute error, and annualized variance-space errors. It also calculates point-in-time 20-session and 60-session trailing realized-volatility baselines for each option snapshot. Baseline bars must pass a conservative 24-hour completion guard after their Yahoo daily timestamp and precede the option snapshot cutoff; this excludes the snapshot's own daily session. Each N-session baseline requires N+1 prior closes. Duplicate timestamps, long calendar gaps, mixed providers, and mixed adjustment bases are not bridged or combined.

IV and each historical baseline are scored against the same matured outcome snapshot IDs. The endpoint reports paired sample sizes, unavailable-baseline exclusions, and IV RMSE improvement over each baseline. Different horizons are never pooled into a single headline score.

Implied volatility is a risk-neutral option-implied quantity, while subsequent realized volatility is a physical outcome. Lower historical forecast error does not establish a profitable options strategy, executable pricing edge, or future forecasting advantage. Historical adjusted prices may also be restated by the provider after corporate actions. See [docs/phase-1n-volatility-forecast-evaluation.md](docs/phase-1n-volatility-forecast-evaluation.md) for the scoring methodology, point-in-time cutoff, API parameters, and limitations.


## Statistical volatility forecast inference

Phase 1O adds opt-in statistical inference to `GET /api/v1/options/iv-realized-evaluation` through `include_inference=true`. It selects at most one matured forecast origin per forward anchor and exact horizon, choosing the latest eligible option snapshot before the anchor. The existing Phase 1N descriptive evaluation fields remain unchanged, and statistical inference is not performed unless requested.

The inference layer compares implied volatility with the 20-session and 60-session trailing realized-volatility baselines using paired absolute-error and squared-error Diebold-Mariano tests. Dependence is estimated with a Bartlett HAC kernel using actual session-index distances from the selected provider's persisted daily bars, not compressed observation-row positions. Mincer-Zarnowitz-style calibration reports intercept, slope, R-squared, HAC standard errors, confidence intervals, individual coefficient tests, and a joint identity-reference Wald test. Eligible forecast-comparison p-values receive Holm step-down family-wise correction.

The default minimum sample floor is 30 origins, increased to at least twice the target horizon. The optional `min_inference_samples` parameter accepts a floor from 30 to 500. Underpowered, singular, invalid, or non-positive covariance cohorts return explicit unavailable statuses instead of fabricated significance. Repeated intraday snapshots sharing one forward anchor are never counted as independent forecasts.

Implied volatility is risk-neutral while forward realized volatility is a physical outcome. Statistical significance and historical calibration do not prove causality, live forecast superiority, executable pricing, or strategy profitability. See [docs/phase-1o-statistical-volatility-inference.md](docs/phase-1o-statistical-volatility-inference.md) for formulas, cohort selection, HAC construction, correction family, API parameters, and limitations.

## Walk-forward volatility forecasting

Phase 1P adds opt-in EWMA and horizon-specific HAR-RV forecasts to `GET /api/v1/options/iv-realized-evaluation` through `include_models=true`. EWMA uses a 0.94 RiskMetrics decay factor over completed daily squared log returns. HAR-RV fits separate annualized variance regressions using 1-session, 5-session, and 22-session features, with a default minimum of 252 fully matured training outcomes per exact horizon.

Training labels are only admitted after their forward outcome end plus the conservative 24-hour daily-bar completion guard is behind the forecast origin. Each historical feature vector is rebuilt from bars completed by its own historical snapshot cutoff. One latest snapshot is selected per forward anchor and exact horizon, so repeated intraday snapshots are not counted as independent origins. Model forecasts are scored against implied volatility and trailing RV using identical matured snapshot IDs. When Phase 1O inference is also enabled, model comparisons use actual-session-distance Bartlett HAC and join the request-wide Holm correction family.

Use `model_history_limit` (252 to 10,000 forward-anchor samples, default 2,000) to load a separate, longer research history for training without changing the existing Phase 1N snapshot limit. SQLite keeps the latest option snapshot per persisted forward daily-bar anchor and mapped reference-tenor horizon, preserving distinct horizon cohorts that share an anchor. It retains one latest unanchored snapshot per horizon for current pending forecasts. `min_model_training_observations` may raise the HAR-RV threshold from 252 to 5,000. Insufficient or singular training samples and invalid predictions return explicit unavailable statuses. See [docs/phase-1p-walk-forward-volatility-forecasting.md](docs/phase-1p-walk-forward-volatility-forecasting.md) for formulas, leakage controls, API parameters, validation, and limitations.

## GARCH volatility forecasting

Phase 1Q extends the opt-in walk-forward model set with a variance-targeted Gaussian quasi-maximum-likelihood GARCH(1,1) benchmark. When include_models=true, the evaluation response now includes EWMA, HAR-RV, and GARCH forecasts. The default Phase 1N/1O response remains unchanged when model forecasting is not requested.

GARCH uses only completed daily log returns available before each option snapshot's point-in-time cutoff. The fit uses the latest 500 to 1,000 completed returns, with a 500-observation minimum and 1,000-observation default estimation window. Raise the floor with min_garch_observations (500 to 1,000). Variance targeting estimates the long-run variance from the estimation window, and the optimizer constrains positive ARCH/GARCH coefficients with persistence below 0.995.

For each exact target horizon, the model recursively forecasts expected daily conditional variance, averages those daily variances, and annualizes the average by 252 to match the annualized daily-volatility metric used by the other forecast models. This is not the cumulative variance of the full multi-session return.

GARCH is scored only on matured outcomes and is paired with IV and trailing RV using the same selected snapshot IDs. When include_inference=true is also supplied, GARCH joins the Phase 1O absolute-loss and squared-loss Diebold-Mariano comparisons, actual-session-distance Bartlett HAC adjustment, and request-wide Holm correction family. Insufficient history, degenerate variance, optimizer failure, and invalid forecasts remain explicitly unavailable. No additional numerical package is required.

See [docs/phase-1q-garch-volatility-forecasting.md](docs/phase-1q-garch-volatility-forecasting.md) for equations, estimation details, point-in-time safeguards, API controls, validation, and limitations.

## Asymmetric GJR-GARCH volatility forecasting

Phase 1R adds a variance-targeted GJR-GARCH(1,1) benchmark to the opt-in walk-forward model set. It adds a leverage coefficient so negative daily return shocks can increase conditional variance more than positive shocks of equal magnitude. Forecasts appear as `models.gjr_garch` alongside EWMA, HAR-RV, and symmetric GARCH.

The variance targeting and stationarity constraints use persistence `alpha + beta + gamma / 2`, with symmetric standardized innovations as the unconditional variance moment assumption. Estimation uses the latest 500 to 1,000 completed daily log returns and dependency-free Gaussian quasi-maximum likelihood. The `min_gjr_garch_observations` API parameter can raise the minimum from 500 to 1,000.

Multi-step forecasts recursively aggregate expected daily conditional variance under the symmetric-innovation assumption, average across the exact target horizon, and annualize by 252. GJR-GARCH is scored only on matured outcomes and paired against IV and trailing realized-volatility benchmarks on identical snapshot IDs. When statistical inference is enabled, it joins the existing DM/HAC comparisons and request-wide Holm correction family. The default evaluation response remains unchanged unless `include_models=true` is requested.

The leverage coefficient is a model asymmetry parameter, not proof of a stable market risk premium or a tradable edge. See [docs/phase-1r-gjr-garch-volatility-forecasting.md](docs/phase-1r-gjr-garch-volatility-forecasting.md) for equations, assumptions, safeguards, API controls, and limitations.


## Walk-forward forecasting performance benchmark

Phase 1S adds a deterministic, dependency-free benchmark for the complete EWMA, HAR-RV, GARCH, and GJR-GARCH model builder. It supports up to 2,000 synthetic matured forecast origins and reports wall-clock timing, throughput, model availability, optional traced memory, and optional cProfile output. Fixture creation and instrumented memory/profile runs are excluded from the timed samples. The benchmark is a computational load test, not evidence of market forecast accuracy. It does not change model equations or API behaviour and deliberately adds no machine-dependent timing thresholds to CI.

Run it from the repository root:

```powershell
python -m scripts.benchmark_volatility_models --origins 25 --repeat 1
python -m scripts.benchmark_volatility_models --origins 250 --repeat 3 --json-out reports/vol-benchmark-250.json
python -m scripts.benchmark_volatility_models --origins 2000 --repeat 1 --measure-memory --profile-out reports/vol-benchmark-2000.prof --json-out reports/vol-benchmark-2000.json
```

Start with a small workload before running 2,000 origins. See [docs/phase-1s-forecasting-performance-benchmark.md](docs/phase-1s-forecasting-performance-benchmark.md) for workload construction, measurements, profiling guidance, correctness constraints, and limitations.

## Volatility model robustness diagnostics

Phase 1T adds in-sample standardized-innovation diagnostics for GARCH and GJR-GARCH, including distributional moments and Ljung-Box checks on standardized and squared standardized residuals. It also exposes final Nelder-Mead simplex spreads and breaks optimizer iteration/evaluation summaries down by fit status. These are diagnostic measures only: they do not change forecast equations, convergence tolerances, or automatically accept/reject a model. See [docs/phase-1t-volatility-robustness-diagnostics.md](docs/phase-1t-volatility-robustness-diagnostics.md) for methodology and interpretation limits.


## Stochastic volatility model recovery

Phase 1U adds seeded Gaussian GARCH and GJR-GARCH simulation with latent conditional variance paths, plus a Monte Carlo parameter-recovery benchmark. It reports convergence, optimizer effort, parameter bias and RMSE, and out-of-sample forecast errors against the simulator's latent future variance. The GJR recovery experiment compares baseline, low-leverage, and high-leverage starting values on paired simulation paths. It does not change the default initialization, likelihood, convergence limits, or production forecast API. See [docs/phase-1u-volatility-model-validation.md](docs/phase-1u-volatility-model-validation.md) for scenarios, commands, equations, and interpretation limits.


## Optimizer robustness and paired initialization diagnostics

Phase 1V extends the stochastic GARCH/GJR-GARCH recovery benchmark with optimizer termination classifications, final simplex-spread summaries, and paired error deltas between GJR starting values. Candidate errors are compared with baseline on the same paths where both fits are available, while convergence and availability are counted across every attempt. This makes initialization comparisons more transparent without changing production fitting behavior, convergence limits, tolerances, or the baseline default. See [docs/phase-1v-optimizer-robustness.md](docs/phase-1v-optimizer-robustness.md) for methodology and interpretation limits.


## Volatility forecast calibration and prediction uncertainty

Phase 1W adds seeded Monte Carlo calibration for GARCH and GJR-GARCH point forecasts and Gaussian predictive intervals. It scores expected variance forecasts against held-out realized squared residuals, reports errors against the simulator's latent conditional variance separately, and measures calibration regression, QLIKE, prediction interval coverage with Wilson intervals, interval width, and PIT histograms. Predictive intervals condition on fitted parameters and do not include parameter-estimation uncertainty. The research benchmark does not alter production fitting or forecasting. See docs/phase-1w-volatility-forecast-calibration.md for equations, commands, and limitations.


## Parameter estimation uncertainty and robust predictive intervals

Phase 1X adds a parametric-bootstrap predictive mixture for GARCH and GJR-GARCH. It simulates training samples from each fitted model, refits the existing constrained estimator, and generates future variance paths from the successful bootstrap refits. Fixed-parameter and bootstrap-mixture intervals are compared on the same held-out paths, with paired coverage differences, interval widths, PIT diagnostics, parameter dispersion, and separate refit and simulation availability counts. Methodology 1.3 adds per-outer-fit conditional bootstrap variance and bias diagnostics plus boundary-proximity frequencies for the estimators' transformed parameter coordinates. The phase is research-only and does not change production estimators or forecasting. See [docs/phase-1x-parameter-estimation-uncertainty.md](docs/phase-1x-parameter-estimation-uncertainty.md) for the procedure, commands, and limitations.


Phase 1X also includes an independent high-persistence GARCH sampling-reference benchmark. It estimates the production estimator's finite-sample parameter distribution from independent samples with known generating parameters, reports joint parameter correlations and boundary frequencies, and probes optimizer sensitivity using four alternative starts on each same sample. The production estimator and its baseline initialization remain unchanged. See the independent sampling section in the Phase 1X methodology document for commands and interpretation limits.
