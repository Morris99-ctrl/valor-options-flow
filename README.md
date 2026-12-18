# Options Flow Platform

MVP options-flow platform scaffold using local SQLite for development, with PostgreSQL and ClickHouse schemas for a future production deployment.

## Repository structure

- `db/sqlite/001_core.sql`: local SQLite schema.
- `packages/db/store.py`: SQLite repository layer.
- `db/postgres/001_core.sql`: PostgreSQL schema.
- `db/clickhouse/001_options_flow.sql`: ClickHouse schema and one-minute net-flow materialized view.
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

## Important data limitation

The synthetic generator is for pipeline testing. The Yahoo Finance adapter is an optional research input and does not provide OPRA trade prints. Do not interpret its generated quote/trade-like events as a consolidated options tape or treat current Greeks/GEX outputs as validated dealer positioning.

Quantitative calculations, data provenance, and signal performance are subject to separate validation phases. Passing CI only verifies the software checks currently in the test suite.