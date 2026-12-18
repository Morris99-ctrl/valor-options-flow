#!/usr/bin/env python3
"""Fetch completed daily OHLC bars and persist them for realized-volatility research."""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from packages.db.store import SQLiteFlowStore
from services.ingestor.yfinance_adapter import YFinanceProvider


def parse_tickers(value: str) -> list[str]:
    tickers = [item.strip().upper() for item in value.split(",") if item.strip()]
    if not tickers:
        raise argparse.ArgumentTypeError("at least one ticker is required")
    if len(tickers) != len(set(tickers)):
        raise argparse.ArgumentTypeError("tickers must be unique")
    return tickers


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Persist completed, auto-adjusted daily Yahoo Finance OHLC bars."
    )
    parser.add_argument("--db", default="data/dev_flow.db", help="SQLite database path")
    parser.add_argument("--tickers", type=parse_tickers, default=parse_tickers("NVDA,SPY,QQQ"))
    parser.add_argument("--period", choices=("1y", "2y", "5y", "10y", "max"), default="2y")
    args = parser.parse_args(argv)

    store = SQLiteFlowStore(args.db)
    try:
        store.init_schema()
        provider = YFinanceProvider(tickers=args.tickers)
        summaries = []
        failures = 0
        for ticker in args.tickers:
            try:
                history = provider.fetch_historical_bars(ticker, period=args.period)
                if history is None:
                    failures += 1
                    summaries.append({"ticker": ticker, "status": "unavailable", "saved_bars": 0})
                    continue
                saved = store.upsert_market_price_bars(history["bars"])
                summaries.append({
                    "ticker": ticker,
                    "provider": history["provider"],
                    "period": history["period"],
                    "status": "available",
                    "fetched_bars": history["bar_count"],
                    "saved_bars": saved,
                    "excluded_counts": history["excluded_counts"],
                    "adjustment_basis": history["adjustment_basis"],
                })
            except Exception as exc:
                failures += 1
                summaries.append({
                    "ticker": ticker,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "saved_bars": 0,
                })
        print(json.dumps({
            "status": "partial" if failures else "success",
            "database": args.db,
            "period": args.period,
            "summaries": summaries,
        }, indent=2, sort_keys=True))
        return 1 if failures else 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
