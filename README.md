# Options Flow Platform — Backend Scaffold

MVP backend architecture using **local SQLite** during development (zero Docker required), with 1-to-1 PostgreSQL and ClickHouse schemas ready for production migration.

## Structure
- `db/sqlite/001_core.sql` — Local SQLite schema (users, watchlists, presets, alert rules, audit logs, and `enriched_options_flow`)
- `packages/db/store.py` — `SQLiteFlowStore` repository layer (swappable to PostgreSQL/ClickHouse later)
- `db/postgres/001_core.sql` — Production PostgreSQL DDL (for post-dev migration)
- `db/clickhouse/001_options_flow.sql` — Production ClickHouse DDL + 1-minute net flow materialized view
- `infra/docker-compose.yml` — Production/staging Redpanda, Redis, ClickHouse, PostgreSQL
- `services/ingestor/synthetic_opra.py` — Synthetic OPRA quote & trade generator (sweeps, blocks, splits)
- `services/processor/classifier.py` — In-memory NBBO book, aggressor side detection, sweep/split clustering, unusual score
- `services/ws_gateway/server.mjs` — Server-side filtered WebSocket & REST gateway skeleton
- `tests/` — Unit tests for classifier and local SQLite store

## Local SQL Quickstart (No Docker Needed)
```bash
# 1. Run all unit tests (classifier + SQLite store)
python3 -m unittest discover -s tests -v

# 2. Stream synthetic OPRA prints -> classifier -> local SQLite DB (data/dev_flow.db)
python3 services/ingestor/synthetic_opra.py --count 25 | python3 services/processor/classifier.py --db data/dev_flow.db
```

# 3. Start the live local REST + WebSocket server (wired to SQLite + synthetic OPRA)
python3 services/api/server.py --db data/dev_flow.db --port 8080

# 4. Run with real free Yahoo Finance market data & option chains
pip install -r requirements.txt
python3 services/api/server.py --feed yfinance --db data/dev_flow.db --port 8080
