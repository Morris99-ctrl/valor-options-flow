#!/usr/bin/env python3
"""Synthetic OPRA quote and trade generator for local pipeline testing."""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone

from packages.market_data.contracts import make_synthetic_event

UNIVERSE = [
    {"ticker": "NVDA", "spot": 138.40, "sector": "Semis"},
    {"ticker": "SPY",  "spot": 604.20, "sector": "Index"},
    {"ticker": "QQQ",  "spot": 518.75, "sector": "Index"},
    {"ticker": "TSLA", "spot": 412.50, "sector": "Consumer"},
    {"ticker": "AAPL", "spot": 246.80, "sector": "Tech"},
    {"ticker": "COIN", "spot": 312.40, "sector": "Crypto"},
    {"ticker": "GLD",  "spot": 244.50, "sector": "Gold"},
]
EXCHANGES = ["CBOE", "PHLX", "ISE", "AMEX", "ARCA", "MIAX", "NASDAQ"]
EXPIRIES = [("2026-12-18", 4), ("2026-12-26", 12), ("2027-01-16", 33)]


def emit_event(obj: dict) -> None:
    event = dict(obj)
    event_kind = event.pop("kind")
    normalized = make_synthetic_event(event_kind, event)
    sys.stdout.write(json.dumps(normalized) + "\n")
    sys.stdout.flush()


def generate_stream(count: int, delay_ms: int) -> None:
    ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    for _ in range(count):
        sym = random.choice(UNIVERSE)
        exp_date, dte = random.choice(EXPIRIES)
        cp = random.choice(["CALL", "PUT"])
        step = 5.0 if sym["spot"] > 400 else 2.5
        strike = round((sym["spot"] * (1 + random.uniform(-0.08, 0.08))) / step) * step
        contract_id = f"{sym['ticker']}_{exp_date}_{strike}_{cp[0]}"

        mid = round(max(0.40, sym["spot"] * 0.025), 2)
        bid = round(mid - 0.06, 2)
        ask = round(mid + 0.06, 2)
        oi = random.randint(250, 5000)
        day_vol = random.randint(100, oi * 3)

        # 1. Emit NBBO quote update
        ts_ms += random.randint(2, 15)
        emit_event({
            "kind": "quote",
            "ts_ms": ts_ms,
            "contract_id": contract_id,
            "ticker": sym["ticker"],
            "sector": sym["sector"],
            "spot": sym["spot"],
            "expiry": exp_date,
            "dte": dte,
            "strike": strike,
            "cp": cp,
            "bid": bid,
            "ask": ask,
            "open_interest": oi,
            "day_volume": day_vol,
        })

        # 2. Emit either a multi-exchange sweep cluster or a single block/trade
        is_sweep = random.random() < 0.45
        side_px = random.choice([ask, bid, mid])

        if is_sweep:
            legs = random.randint(2, 4)
            exchs = random.sample(EXCHANGES, legs)
            for ex in exchs:
                ts_ms += random.randint(1, 6)  # within 25ms sweep window
                emit_event({
                    "kind": "trade",
                    "ts_ms": ts_ms,
                    "contract_id": contract_id,
                    "price": side_px,
                    "size": random.randint(80, 450),
                    "exchange": ex,
                    "condition": "ISO",
                })
        else:
            ts_ms += random.randint(5, 20)
            emit_event({
                "kind": "trade",
                "ts_ms": ts_ms,
                "contract_id": contract_id,
                "price": side_px,
                "size": random.randint(100, 1200),
                "exchange": random.choice(EXCHANGES),
                "condition": "REGULAR",
            })

        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic OPRA stream generator")
    parser.add_argument("--count", type=int, default=20, help="Number of events/clusters to emit")
    parser.add_argument("--delay-ms", type=int, default=0, help="Delay between clusters in ms")
    args = parser.parse_args()
    generate_stream(args.count, args.delay_ms)
