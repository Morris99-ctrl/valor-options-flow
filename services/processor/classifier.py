#!/usr/bin/env python3
"""OPRA stream processor: NBBO enrichment, aggressor side, sweep/block/split classifier."""

import json
import sys
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from packages.market_data.contracts import (
    QUOTE,
    TRADE,
    SYNTHETIC_EVENT,
    MarketDataValidationError,
    validate_classifier_event,
)


@dataclass
class QuoteState:
    contract_id: str
    ticker: str
    sector: str
    spot: float
    expiry: str
    dte: int
    strike: float
    cp: str
    bid: float
    ask: float
    open_interest: int
    day_volume: int
    ts_ms: int
    provider: str
    is_synthetic: bool
    source_timestamp_ms: int
    received_timestamp_ms: int
    quality_flags: List[str] = field(default_factory=list)


@dataclass
class PendingCluster:
    contract_id: str
    quote: QuoteState
    start_ts_ms: int
    last_ts_ms: int
    price: float
    total_size: int
    exchanges: List[str] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    fill_count: int = 0
    provider: str = ""
    is_synthetic: bool = False
    source_timestamp_ms: int = 0
    received_timestamp_ms: int = 0
    quality_flags: List[str] = field(default_factory=list)


def infer_aggressor_side(price: float, bid: float, ask: float) -> str:
    if ask <= bid:
        return "MID"
    mid = (bid + ask) / 2.0
    tol = max(0.01, (ask - bid) * 0.15)
    if price >= ask - tol:
        return "ASK"
    if price <= bid + tol:
        return "BID"
    if abs(price - mid) <= tol:
        return "MID"
    return "ASK" if price > mid else "BID"


def infer_sentiment(cp: str, side: str) -> str:
    if side == "ASK":
        return "BULL" if cp == "CALL" else "BEAR"
    if side == "BID":
        return "BEAR" if cp == "CALL" else "BULL"
    return "NEUT"


def compute_unusual_score(trade_type: str, premium: float, vol_oi: float, side: str) -> int:
    type_pts = 26 if trade_type == "SWEEP" else 22 if trade_type == "BLOCK" else 16 if trade_type == "SPLIT" else 10
    prem_pts = min(35.0, (min(premium, 1_000_000.0) / 1_000_000.0) * 35.0)
    voi_pts = min(29.0, (min(vol_oi, 5.0) / 5.0) * 29.0)
    side_pts = 10 if side in ("ASK", "BID") else 2
    return min(99, round(type_pts + prem_pts + voi_pts + side_pts))


class FlowProcessor:
    def __init__(self, sweep_window_ms: int = 25, block_min_size: int = 250, block_min_prem: float = 100_000.0):
        self.sweep_window_ms = sweep_window_ms
        self.block_min_size = block_min_size
        self.block_min_prem = block_min_prem
        self.quotes: Dict[str, QuoteState] = {}
        self.pending: Dict[str, PendingCluster] = {}

    def update_quote(self, msg: dict) -> None:
        record = validate_classifier_event(msg, QUOTE)
        q = QuoteState(
            contract_id=record["contract_id"],
            ticker=record["ticker"],
            sector=record.get("sector", "Unknown"),
            spot=float(record["spot"]),
            expiry=record["expiry"],
            dte=int(record["dte"]),
            strike=float(record["strike"]),
            cp="CALL" if str(record["cp"]).upper() in {"CALL", "C"} else "PUT",
            bid=float(record["bid"]),
            ask=float(record["ask"]),
            open_interest=int(record["open_interest"]),
            day_volume=int(record["day_volume"]),
            ts_ms=int(record["source_timestamp_ms"]),
            provider=record["provider"],
            is_synthetic=record["is_synthetic"],
            source_timestamp_ms=int(record["source_timestamp_ms"]),
            received_timestamp_ms=int(record["received_timestamp_ms"]),
            quality_flags=list(record["quality_flags"]),
        )
        self.quotes[q.contract_id] = q

    def process_trade(self, msg: dict) -> List[dict]:
        record = validate_classifier_event(msg, TRADE)
        emitted: List[dict] = []
        cid = record["contract_id"]
        ts_ms = int(record["source_timestamp_ms"])
        price = float(record["price"])
        size = int(record["size"])
        exch = record["exchange"]
        cond = record.get("condition", "REGULAR")

        quote = self.quotes.get(cid)
        if not quote:
            return emitted
        if quote.provider != record["provider"] or quote.is_synthetic != record["is_synthetic"]:
            raise MarketDataValidationError("quote and trade provenance must match before classification")
        if ts_ms < quote.source_timestamp_ms:
            raise MarketDataValidationError("trade source timestamp cannot precede its reference quote")

        # Flush any expired clusters across contracts
        for k in list(self.pending.keys()):
            if ts_ms - self.pending[k].last_ts_ms > self.sweep_window_ms:
                emitted.append(self._finalize_cluster(self.pending.pop(k)))

        cluster = self.pending.get(cid)
        if (
            cluster
            and cluster.provider == record["provider"]
            and cluster.is_synthetic == record["is_synthetic"]
            and 0 <= ts_ms - cluster.last_ts_ms <= self.sweep_window_ms
            and abs(cluster.price - price) <= 0.05
        ):
            cluster.last_ts_ms = ts_ms
            cluster.total_size += size
            cluster.provider = record["provider"]
            cluster.is_synthetic = record["is_synthetic"]
            cluster.source_timestamp_ms = ts_ms
            cluster.received_timestamp_ms = int(record["received_timestamp_ms"])
            cluster.quality_flags = list(dict.fromkeys(cluster.quality_flags + list(record["quality_flags"])))
            cluster.exchanges.append(exch)
            cluster.conditions.append(cond)
            cluster.fill_count += 1
        else:
            if cluster:
                emitted.append(self._finalize_cluster(self.pending.pop(cid)))
            self.pending[cid] = PendingCluster(
                contract_id=cid,
                quote=quote,
                start_ts_ms=ts_ms,
                last_ts_ms=ts_ms,
                price=price,
                total_size=size,
                exchanges=[exch],
                conditions=[cond],
                fill_count=1,
                provider=record["provider"],
                is_synthetic=record["is_synthetic"],
                source_timestamp_ms=ts_ms,
                received_timestamp_ms=int(record["received_timestamp_ms"]),
                quality_flags=list(dict.fromkeys(quote.quality_flags + list(record["quality_flags"]))),
            )

        return emitted

    def flush_all(self) -> List[dict]:
        out = [self._finalize_cluster(c) for c in self.pending.values()]
        self.pending.clear()
        return out

    def _finalize_cluster(self, c: PendingCluster) -> dict:
        q = c.quote
        premium = round(c.total_size * c.price * 100.0, 2)
        side = infer_aggressor_side(c.price, q.bid, q.ask)
        sentiment = infer_sentiment(q.cp, side)
        unique_exch = set(c.exchanges)

        if "MULTI_LEG" in c.conditions:
            trade_type = "MULTI"
        elif c.fill_count > 1 and len(unique_exch) > 1:
            trade_type = "SWEEP"
        elif c.fill_count > 1:
            trade_type = "SPLIT"
        elif c.total_size >= self.block_min_size or premium >= self.block_min_prem:
            trade_type = "BLOCK"
        else:
            trade_type = "STD"

        new_vol = q.day_volume + c.total_size
        q.day_volume = new_vol
        vol_oi = round(new_vol / max(1, q.open_interest), 2)
        intent = "OPEN" if (c.total_size > q.open_interest or vol_oi >= 1.5) else "CLOSE"
        score = compute_unusual_score(trade_type, premium, vol_oi, side)

        return {
            "flow_id": str(uuid.uuid4()),
            "ts_ms": c.last_ts_ms,
            "provider": c.provider,
            "record_type": "derived_flow",
            "source_timestamp_ms": c.source_timestamp_ms,
            "received_timestamp_ms": c.received_timestamp_ms,
            "is_synthetic": c.is_synthetic,
            "quality_flags": list(c.quality_flags),
            "ticker": q.ticker,
            "sector": q.sector,
            "contract_id": q.contract_id,
            "expiry": q.expiry,
            "dte": q.dte,
            "strike": q.strike,
            "cp": q.cp,
            "spot": q.spot,
            "bid": q.bid,
            "ask": q.ask,
            "price": c.price,
            "size": c.total_size,
            "premium": premium,
            "side": side,
            "trade_type": trade_type,
            "intent": intent,
            "sentiment": sentiment,
            "exchange": c.exchanges[0] if len(unique_exch) == 1 else "MULTI",
            "day_volume": new_vol,
            "open_interest": q.open_interest,
            "vol_oi_ratio": vol_oi,
            "unusual_score": score,
            "fill_count": c.fill_count,
        }


def run_stdin(db_path: Optional[str] = None) -> None:
    store = None
    if db_path:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from packages.db.store import SQLiteFlowStore
        store = SQLiteFlowStore(db_path)
        store.init_schema()

    proc = FlowProcessor()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            record_type = msg.get("record_type")
            event_kind = msg.get("event_kind", record_type)
            if record_type == SYNTHETIC_EVENT:
                if event_kind == QUOTE:
                    proc.update_quote(msg)
                elif event_kind == TRADE:
                    for flow in proc.process_trade(msg):
                        if store:
                            store.insert_flow(flow)
                        sys.stdout.write(json.dumps(flow) + "\n")
            elif record_type == QUOTE:
                proc.update_quote(msg)
            elif record_type == TRADE:
                for flow in proc.process_trade(msg):
                    if store:
                        store.insert_flow(flow)
                    sys.stdout.write(json.dumps(flow) + "\n")
        for flow in proc.flush_all():
            if store:
                store.insert_flow(flow)
            sys.stdout.write(json.dumps(flow) + "\n")
        sys.stdout.flush()
    finally:
        if store:
            store.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OPRA stream processor")
    parser.add_argument("--db", type=str, default=None, help="Optional local SQLite DB path (e.g. data/dev_flow.db)")
    args = parser.parse_args()
    run_stdin(db_path=args.db)
