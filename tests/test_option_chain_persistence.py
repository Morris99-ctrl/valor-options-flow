import unittest
from datetime import datetime, timezone

from packages.db.store import SQLiteFlowStore
from packages.market_data.contracts import MarketDataValidationError


class TestOptionChainSnapshotPersistence(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteFlowStore(":memory:")
        self.store.init_schema()

    def tearDown(self):
        self.store.close()

    @staticmethod
    def make_snapshot(snapshot_id="yfinance:NVDA:1000:test", received_timestamp_ms=1000):
        symbol = "NVDA261218C00140000"
        return {
            "provider": "yfinance",
            "record_type": "option_chain_snapshot",
            "source_timestamp_ms": None,
            "received_timestamp_ms": received_timestamp_ms,
            "snapshot_id": snapshot_id,
            "ticker": "NVDA",
            "expirations": ["2026-12-18"],
            "contracts": [
                {
                    "contract_id": symbol,
                    "contract_symbol": symbol,
                    "expiry": "2026-12-18",
                    "dte": 4,
                    "strike": 140.0,
                    "cp": "CALL",
                    "last_trade_timestamp_ms": None,
                    "last_price": None,
                    "bid": 1.2,
                    "ask": 1.4,
                    "change": None,
                    "percent_change": None,
                    "volume": None,
                    "open_interest": 120,
                    "implied_volatility": 0.42,
                    "in_the_money": None,
                    "contract_size": "REGULAR",
                    "currency": "USD",
                    "quality_flags": [
                        "last_trade_timestamp_missing",
                        "missing_last_price",
                        "missing_volume",
                    ],
                    "raw_payload": {
                        "contractSymbol": symbol,
                        "lastTradeDate": None,
                        "lastPrice": None,
                    },
                }
            ],
            "underlying": {
                "spot": 138.4,
                "source_timestamp_ms": 1797266000000,
                "currency": "USD",
                "source": "option_chain_underlying",
            },
            "is_synthetic": False,
            "quality_flags": [],
        }

    def test_snapshot_round_trip_preserves_provenance_and_missing_values(self):
        snapshot = self.make_snapshot()

        inserted = self.store.insert_option_chain_snapshot(snapshot)
        restored = self.store.get_option_chain_snapshot(snapshot["snapshot_id"])

        self.assertTrue(inserted)
        self.assertEqual(restored, snapshot)
        self.assertEqual(restored["provider"], "yfinance")
        self.assertIsNone(restored["source_timestamp_ms"])
        self.assertEqual(restored["received_timestamp_ms"], 1000)
        self.assertFalse(restored["is_synthetic"])
        self.assertIsNone(restored["contracts"][0]["last_trade_timestamp_ms"])
        self.assertIsNone(restored["contracts"][0]["last_price"])
        self.assertIsNone(restored["contracts"][0]["volume"])

    def test_replaying_same_snapshot_id_is_idempotent(self):
        snapshot = self.make_snapshot()

        self.assertTrue(self.store.insert_option_chain_snapshot(snapshot))
        self.assertFalse(self.store.insert_option_chain_snapshot(snapshot))

        parent_count = self.store.conn.execute(
            "SELECT COUNT(*) FROM option_chain_snapshots"
        ).fetchone()[0]
        contract_count = self.store.conn.execute(
            "SELECT COUNT(*) FROM option_chain_contracts"
        ).fetchone()[0]
        self.assertEqual(parent_count, 1)
        self.assertEqual(contract_count, 1)

    def test_snapshot_id_cannot_be_reused_for_different_content(self):
        snapshot = self.make_snapshot()
        changed = self.make_snapshot()
        changed["contracts"][0]["bid"] = 9.99

        self.assertTrue(self.store.insert_option_chain_snapshot(snapshot))
        with self.assertRaisesRegex(ValueError, "snapshot_id already exists"):
            self.store.insert_option_chain_snapshot(changed)

        restored = self.store.get_option_chain_snapshot(snapshot["snapshot_id"])
        self.assertEqual(restored, snapshot)
        self.assertEqual(
            self.store.conn.execute(
                "SELECT COUNT(*) FROM option_chain_contracts"
            ).fetchone()[0],
            1,
        )

    def test_snapshot_listing_filters_ticker_and_orders_newest_first(self):
        older = self.make_snapshot("yfinance:NVDA:1000:old", 1000)
        newer = self.make_snapshot("yfinance:NVDA:2000:new", 2000)
        other = self.make_snapshot("yfinance:SPY:3000:other", 3000)
        other["ticker"] = "SPY"
        other["contracts"][0]["contract_id"] = "SPY261218C00600000"
        other["contracts"][0]["contract_symbol"] = "SPY261218C00600000"

        self.store.insert_option_chain_snapshot(older)
        self.store.insert_option_chain_snapshot(newer)
        self.store.insert_option_chain_snapshot(other)

        rows = self.store.list_option_chain_snapshots("NVDA", limit=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["snapshot_id"], newer["snapshot_id"])

    def test_snapshot_listing_can_isolate_provider(self):
        yahoo = self.make_snapshot(
            "yfinance:NVDA:1000:yahoo", 1000
        )
        other = self.make_snapshot(
            "other:NVDA:2000:other", 2000
        )
        other["provider"] = "other"

        self.store.insert_option_chain_snapshot(yahoo)
        self.store.insert_option_chain_snapshot(other)

        yahoo_rows = self.store.list_option_chain_snapshots(
            ticker="NVDA", limit=10, provider="yfinance"
        )
        other_rows = self.store.list_option_chain_snapshots(
            ticker="NVDA", limit=10, provider="other"
        )

        self.assertEqual([item["snapshot_id"] for item in yahoo_rows], [yahoo["snapshot_id"]])
        self.assertEqual([item["snapshot_id"] for item in other_rows], [other["snapshot_id"]])

    def test_forward_anchor_snapshot_listing_collapses_intraday_duplicates(self):
        bars = []
        for index in range(1, 4):
            bars.append({
                "provider": "yfinance",
                "ticker": "NVDA",
                "interval": "1d",
                "timestamp_ms": 2_000 + index * 1_000,
                "received_timestamp_ms": 6_000 + index * 1_000,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0 + index,
                "volume": 1000,
                "adjustment_basis": "auto_adjusted",
            })
        self.store.upsert_market_price_bars(bars)

        snapshots = [
            self.make_snapshot("snap-a", 1_000),
            self.make_snapshot("snap-b", 1_500),
            self.make_snapshot("snap-c", 3_500),
            self.make_snapshot("snap-d", 3_750),
            self.make_snapshot("snap-pending-old", 10_000),
            self.make_snapshot("snap-pending-new", 11_000),
        ]
        for snapshot in snapshots:
            self.store.insert_option_chain_snapshot(snapshot)

        selected = self.store.list_option_chain_snapshots_by_forward_anchor(
            "NVDA", "yfinance", limit=10
        )
        selected_ids = {item["snapshot_id"] for item in selected}
        self.assertIn("snap-b", selected_ids)
        self.assertNotIn("snap-a", selected_ids)
        self.assertIn("snap-d", selected_ids)
        self.assertNotIn("snap-c", selected_ids)
        self.assertIn("snap-pending-new", selected_ids)
        self.assertNotIn("snap-pending-old", selected_ids)
        self.assertEqual(len(selected), 3)

    def test_forward_anchor_sampling_preserves_distinct_exact_horizons(self):
        anchor_ms = int(
            datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
        )
        bars = [{
            "provider": "yfinance",
            "ticker": "NVDA",
            "interval": "1d",
            "timestamp_ms": anchor_ms,
            "received_timestamp_ms": anchor_ms + 1000,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
            "adjustment_basis": "auto_adjusted",
        }]
        self.store.upsert_market_price_bars(bars)

        thirty_dte = int(
            datetime(2026, 11, 18, 22, 0, tzinfo=timezone.utc).timestamp() * 1000
        )
        twenty_nine_dte = int(
            datetime(2026, 11, 19, 22, 0, tzinfo=timezone.utc).timestamp() * 1000
        )
        first = self.make_snapshot("same-anchor-30d", thirty_dte)
        second = self.make_snapshot("same-anchor-29d", twenty_nine_dte)
        self.store.insert_option_chain_snapshot(first)
        self.store.insert_option_chain_snapshot(second)

        selected = self.store.list_option_chain_snapshots_by_forward_anchor(
            "NVDA",
            "yfinance",
            limit=10,
            reference_dte=30,
            max_reference_dte_distance=15,
        )
        self.assertEqual(
            {item["snapshot_id"] for item in selected},
            {"same-anchor-30d", "same-anchor-29d"},
        )

    def test_forward_anchor_snapshot_listing_enforces_provider_and_limit(self):
        with self.assertRaisesRegex(ValueError, "provider must be a non-empty string"):
            self.store.list_option_chain_snapshots_by_forward_anchor("NVDA", " ")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.store.list_option_chain_snapshots_by_forward_anchor("NVDA", "yfinance", 0)

    def test_empty_snapshot_is_preserved(self):
        snapshot = self.make_snapshot("yfinance:NVDA:4000:empty", 4000)
        snapshot["contracts"] = []
        snapshot["underlying"] = None

        self.assertTrue(self.store.insert_option_chain_snapshot(snapshot))
        restored = self.store.get_option_chain_snapshot(snapshot["snapshot_id"])

        self.assertEqual(restored, snapshot)
        self.assertEqual(restored["contracts"], [])

    def test_invalid_snapshot_is_rejected_before_persistence(self):
        snapshot = self.make_snapshot()
        snapshot["record_type"] = "quote"

        with self.assertRaises(MarketDataValidationError):
            self.store.insert_option_chain_snapshot(snapshot)

        count = self.store.conn.execute(
            "SELECT COUNT(*) FROM option_chain_snapshots"
        ).fetchone()[0]
        self.assertEqual(count, 0)

    def test_duplicate_contract_ids_are_rejected(self):
        snapshot = self.make_snapshot()
        snapshot["contracts"].append(dict(snapshot["contracts"][0]))

        with self.assertRaisesRegex(ValueError, "duplicate contract_id"):
            self.store.insert_option_chain_snapshot(snapshot)

        count = self.store.conn.execute(
            "SELECT COUNT(*) FROM option_chain_snapshots"
        ).fetchone()[0]
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
