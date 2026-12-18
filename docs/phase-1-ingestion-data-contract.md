# Phase 1: Market Data Ingestion and Data Quality

Status: Planning baseline
Prepared: 2026-12-18
Baseline commit: `899c6a095f7fa5f1901d7cb6f98e636465e97a51`

## Objective

Build a source-aware, timestamp-correct, replayable ingestion layer that preserves the distinction between observed market data, derived values, and simulated events.

Phase 1 does not attempt to make the current Yahoo Finance adapter an OPRA feed. It establishes reliable data contracts and validation so future licensed market-data providers can be integrated without changing the meaning of existing records.

## Current-state audit

The current code has separate synthetic and Yahoo Finance adapter modules, but the server currently routes both through the same flow classifier.

1. `YFinanceProvider.fetch_option_events()` reads option-chain snapshots and constructs both quote and trade messages. It generates timestamps and random trade sizes, then labels those generated trades with exchange `OPRA`. These are not observed executions.
2. The Yahoo adapter fills missing bid and ask values using percentages of last price. It substitutes default implied volatility and forces some missing volume or open-interest values to at least one. This turns missing source values into plausible-looking observations.
3. The adapter cache randomly samples generated event records, which makes repeated reads non-deterministic and still does not create a true event stream.
4. `FlowServer._poll_yfinance_cluster()` sends those messages through `FlowProcessor`. When no Yahoo-derived flow is produced, the server generates synthetic flow instead.
5. The SQLite, PostgreSQL, and ClickHouse enriched-flow tables do not currently preserve provider, event provenance, source timestamp, receive timestamp, or synthetic status.
6. The command-line synthetic generator is clearly described as synthetic in its module, but the event records themselves do not carry a machine-readable synthetic origin field.
7. Existing tests exercise the Yahoo adapter with fake data, but do not establish source timestamp correctness, null preservation, or the invariant that snapshots cannot become trade prints.

These findings are from code inspection of the Phase 1 starting revision. They are not claims about the quality or availability of a future licensed data feed.

## Non-negotiable data semantics

### 1. Distinguish record types

The ingestion layer must use separate record types with no implicit conversion:

- `trade`: an observed execution from a source that actually supplies trade prints.
- `quote`: an observed quote update with source timestamp and source venue or consolidated quote identity as defined by that provider.
- `option_chain_snapshot`: a point-in-time collection of contract fields returned by a snapshot endpoint.
- `bar_snapshot`: an OHLCV bar with the provider's bar interval and timestamp semantics.
- `synthetic_event`: generated test or simulation data, explicitly marked synthetic.

An option-chain snapshot is not a quote update. A contract's last traded price is not a newly observed trade. A snapshot poll must never synthesize executions or feed the trade classifier.

### 2. Preserve source and time provenance

Normalized records should carry, as applicable:

- `provider`: stable source identifier such as `yfinance`, `synthetic_generator`, or a future licensed vendor identifier.
- `record_type`: one of the explicit types above.
- `source_event_id`: provider event identifier when one exists.
- `source_timestamp_ms`: timestamp supplied by the provider for that specific event or observation. It must remain null when the source does not supply one.
- `received_timestamp_ms`: UTC timestamp when this platform received the record.
- `snapshot_id`: stable identifier for one retrieved snapshot, when applicable.
- `is_synthetic`: explicit boolean; true for generated events.
- `quality_flags`: machine-readable validation or missing-data flags.
- `raw_payload`: retained source fields where licensing and storage policy permit.

Do not backfill a missing source timestamp with the local receive time. Keep the two timestamps separate. Never invent an exchange, venue, event identifier, execution price, or execution size.

### 3. Preserve missing and invalid values

- Missing bid, ask, last price, volume, open interest, or implied volatility remain null or explicitly unavailable.
- Do not infer a bid or ask from last price inside the ingestion adapter.
- Do not replace missing IV with a fixed volatility inside the source adapter.
- Do not promote missing volume or open interest to one.
- Reject non-finite values and impossible contract identifiers or numeric values before downstream processing.
- Crossed, locked, stale, or incomplete quotes should be retained only under a documented policy and flagged. Do not silently repair them.
- Derived values must identify their model, inputs, units, and assumptions. They must not overwrite source observations.

### 4. Keep simulation separate

Synthetic events may exercise the event processor and UI, but every synthetic message and resulting flow must retain `provider=synthetic_generator` and `is_synthetic=true` (or equivalent explicit fields).

A synthetic fallback may be used for local demonstration only when the UI and persisted record clearly identify it as simulation. It must never be presented as a Yahoo observation or an OPRA execution.

### 5. Do not overstate the Yahoo Finance source

The yfinance project describes itself as an independent tool using Yahoo's publicly available APIs, states that the API is intended for personal use, and directs users to Yahoo's terms for rights to use downloaded data. Yahoo Finance's own help material says its data must not be redistributed and is informational. Therefore, the current Yahoo adapter is limited to personal local research and development unless data-use rights are separately established. It is not a production or redistribution feed.

## Target architecture

```text
Provider adapters
  |-- Snapshot provider (Yahoo Finance for local research)
  |      |-- option-chain snapshots
  |      |-- underlying bars / quote snapshots
  |
  |-- Event provider (future licensed options feed)
  |      |-- quote updates
  |      |-- trade prints
  |
  |-- Synthetic generator (tests and local simulation only)
         |-- explicitly synthetic quotes and trades

All inputs
  -> normalized, source-aware contracts
  -> validation and quality flags
  -> type-specific storage
  -> event classifier only for genuine quote/trade event streams
  -> downstream analytics with provenance retained
```

The snapshot path and event path may share low-level validation utilities, but not event semantics. The classifier must only consume actual quote and trade events from a compatible source stream.

## Implementation sequence

### Phase 1A: Define and enforce ingestion contracts

- Add typed normalized models or equivalent strict validation for quote, trade, option-chain snapshot, bar snapshot, and synthetic event records.
- Add explicit provider, record type, source timestamp, receive timestamp, and synthetic provenance.
- Add negative tests proving that a snapshot cannot be passed to the trade classifier.
- Preserve the distinction between provider time and local receive time.

### Phase 1B: Correct the Yahoo adapter

- Replace `fetch_option_events()` with a snapshot-oriented interface, or remove the event-emitting method after its callers are migrated.
- Preserve source fields including `lastTradeDate`, bid, ask, last price, volume, open interest, and IV without fabricating missing observations.
- Record the local snapshot retrieval timestamp separately from each contract's last-trade timestamp.
- Remove random trade generation, fake OPRA exchange labels, random sampling of fabricated events, and default-value substitution from ingestion.
- Keep model-derived Greeks and GEX explicitly separate from raw snapshot fields.

### Phase 1C: Persist snapshots and provenance

- Add a dedicated option-chain snapshot representation.
- Add provenance columns to enriched flow records in SQLite, PostgreSQL, and ClickHouse.
- Make schema changes additive and provide safe migration behavior for existing local SQLite databases.
- Define stable IDs and idempotency rules for provider events and snapshots.

### Phase 1D: Separate runtime source modes

- Route Yahoo data to the snapshot path, not the trade classifier.
- Keep synthetic flow available for local demonstration only, visibly marked in API payloads, storage, and UI feed status.
- Ensure a Yahoo failure cannot cause synthetic rows to be represented as Yahoo-derived data.
- Track provider errors, stale data, polling time, and fallback status separately.

### Phase 1E: Data-quality and replay tests

- Add deterministic tests for timestamp semantics, null preservation, non-finite values, invalid quotes, duplicate event IDs, stale snapshots, provider failures, and synthetic separation.
- Test all supported Python versions in CI.
- Keep tests fully offline using fake provider responses.
- Add replay fixtures that retain raw source provenance and can reproduce normalization results.

## Phase 1 acceptance gates

Phase 1 is not complete until all of the following are true:

1. No Yahoo option-chain snapshot can create a trade print or be classified as a sweep, block, or split.
2. No code labels a Yahoo-derived or generated event as an OPRA execution.
3. Every persisted flow indicates its provider and whether it is synthetic.
4. Source timestamps and receive timestamps are distinct and correctly populated.
5. Missing source fields remain missing and are not silently imputed during ingestion.
6. Option-chain snapshots are stored separately from execution-derived flow.
7. Synthetic mode and any fallback are unmistakable in persisted data and API/UI status.
8. SQLite, PostgreSQL, and ClickHouse contracts agree on the provenance semantics.
9. Offline tests cover positive, negative, and boundary cases, and all CI matrix jobs pass.
10. Yahoo data remains restricted to permitted personal development use unless appropriate data rights are obtained.

## Explicitly out of scope

- Replacing Yahoo Finance with a paid or licensed OPRA vendor.
- Claims that dealer positions can be observed directly from open interest.
- Changes to BSM, IV solving, Greeks, GEX, dealer sign conventions, or trading signals.
- Backtesting or live-capital readiness claims.
- Public redistribution of Yahoo Finance data.

Each implementation step will be a bounded branch and pull request. Market-data semantics and data provenance take priority over convenience or apparent feed volume.


## External references

- [yfinance project README and data-use disclaimer](https://github.com/ranaroussi/yfinance#legal-stuff)
- [Yahoo Finance exchanges and data providers](https://help.yahoo.com/kb/SLN2310.html)
- [yfinance option-chain field mapping, including lastTradeDate](https://github.com/ranaroussi/yfinance/blob/main/yfinance/ticker.py)
- [yfinance package release history](https://pypi.org/project/yfinance/)
