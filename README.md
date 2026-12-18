# Options Flow Platform

MVP options-flow platform scaffold using local SQLite for development, with PostgreSQL and ClickHouse schemas for a future production deployment.

## Repository structure

- `db/sqlite/001_core.sql`: local SQLite schema, including provider option-chain snapshots and contract rows.
- `packages/db/store.py`: SQLite repository layer for flow, analytics, and source-aware snapshots.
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

## Important data limitation

The synthetic generator is for pipeline testing. The Yahoo Finance adapter is an optional snapshot-only research input and does not provide OPRA trade prints. Its option-chain fields, including last-trade price and volume, are provider observations rather than a consolidated execution tape. Do not treat current Greeks/GEX outputs as validated dealer positioning.

Quantitative calculations, data provenance, and signal performance are subject to separate validation phases. Passing CI only verifies the software checks currently in the test suite.