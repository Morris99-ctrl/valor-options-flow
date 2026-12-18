import unittest

from packages.market_data.contracts import (
    OPTION_CHAIN_SNAPSHOT,
    MarketDataValidationError,
    make_synthetic_event,
)
from services.processor.classifier import FlowProcessor, infer_aggressor_side


class TestFlowClassifier(unittest.TestCase):
    def setUp(self):
        self.proc = FlowProcessor(sweep_window_ms=25, block_min_size=250, block_min_prem=100_000.0)
        self.proc.update_quote(make_synthetic_event("quote", {
            "ts_ms": 1000,
            "contract_id": "NVDA_2026-12-18_140_C",
            "ticker": "NVDA",
            "sector": "Semis",
            "spot": 138.40,
            "expiry": "2026-12-18",
            "dte": 4,
            "strike": 140.0,
            "cp": "CALL",
            "bid": 4.00,
            "ask": 4.20,
            "open_interest": 300,
            "day_volume": 100,
        }, received_timestamp_ms=5000))

    @staticmethod
    def synthetic_trade(ts_ms, size, exchange, price=4.20):
        return make_synthetic_event("trade", {
            "ts_ms": ts_ms,
            "contract_id": "NVDA_2026-12-18_140_C",
            "price": price,
            "size": size,
            "exchange": exchange,
            "condition": "REGULAR",
        }, received_timestamp_ms=5000 + ts_ms)

    def test_aggressor_side_detection(self):
        self.assertEqual(infer_aggressor_side(4.20, 4.00, 4.20), "ASK")
        self.assertEqual(infer_aggressor_side(4.00, 4.00, 4.20), "BID")
        self.assertEqual(infer_aggressor_side(4.10, 4.00, 4.20), "MID")

    def test_multi_exchange_sweep_clustering(self):
        self.proc.process_trade(self.synthetic_trade(1005, 150, "CBOE"))
        self.proc.process_trade(self.synthetic_trade(1012, 250, "PHLX"))
        out = self.proc.flush_all()
        self.assertEqual(len(out), 1)
        flow = out[0]
        self.assertEqual(flow["trade_type"], "SWEEP")
        self.assertEqual(flow["size"], 400)
        self.assertEqual(flow["side"], "ASK")
        self.assertEqual(flow["sentiment"], "BULL")
        self.assertEqual(flow["intent"], "OPEN")
        self.assertEqual(flow["fill_count"], 2)
        self.assertEqual(flow["provider"], "synthetic_generator")
        self.assertTrue(flow["is_synthetic"])
        self.assertEqual(flow["source_timestamp_ms"], 1012)
        self.assertEqual(flow["received_timestamp_ms"], 6012)

    def test_single_large_block(self):
        self.proc.process_trade(self.synthetic_trade(2000, 500, "ISE", price=4.00))
        out = self.proc.flush_all()
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["trade_type"], "BLOCK")
        self.assertEqual(out[0]["side"], "BID")
        self.assertEqual(out[0]["sentiment"], "BEAR")

    def test_option_chain_snapshot_cannot_enter_quote_classifier(self):
        snapshot = {
            "provider": "yfinance",
            "record_type": OPTION_CHAIN_SNAPSHOT,
            "source_timestamp_ms": None,
            "received_timestamp_ms": 9000,
            "snapshot_id": "snapshot-1",
            "ticker": "NVDA",
            "contracts": [{
                "contract_id": "NVDA_2026-12-18_140_C",
                "expiry": "2026-12-18",
                "strike": 140.0,
                "cp": "CALL",
                "bid": 4.0,
                "ask": 4.2,
            }],
            "is_synthetic": False,
            "quality_flags": [],
        }
        with self.assertRaises(MarketDataValidationError):
            self.proc.update_quote(snapshot)

    def test_yfinance_cannot_impersonate_an_execution_event(self):
        yfinance_trade = {
            "provider": "yfinance",
            "record_type": "trade",
            "source_timestamp_ms": 1005,
            "received_timestamp_ms": 6005,
            "is_synthetic": False,
            "quality_flags": [],
            "contract_id": "NVDA_2026-12-18_140_C",
            "price": 4.2,
            "size": 100,
            "exchange": "CBOE",
        }
        with self.assertRaises(MarketDataValidationError):
            self.proc.process_trade(yfinance_trade)

    def test_classifier_rejects_missing_source_timestamp(self):
        trade = make_synthetic_event(
            "trade",
            {
                "contract_id": "NVDA_2026-12-18_140_C",
                "price": 4.2,
                "size": 100,
                "exchange": "CBOE",
                "ts_ms": None,
            },
            received_timestamp_ms=7000,
        )
        with self.assertRaises(MarketDataValidationError):
            self.proc.process_trade(trade)

    def test_quote_and_trade_provenance_must_match(self):
        observed_trade = {
            "provider": "licensed_vendor",
            "record_type": "trade",
            "source_timestamp_ms": 1005,
            "received_timestamp_ms": 6005,
            "is_synthetic": False,
            "quality_flags": [],
            "contract_id": "NVDA_2026-12-18_140_C",
            "price": 4.2,
            "size": 100,
            "exchange": "CBOE",
        }
        with self.assertRaises(ValueError):
            self.proc.process_trade(observed_trade)


    def test_observed_vendor_event_keeps_provider_and_separate_timestamps(self):
        proc = FlowProcessor()
        proc.update_quote({
            "provider": "licensed_options_feed",
            "record_type": "quote",
            "source_timestamp_ms": 2000,
            "received_timestamp_ms": 7000,
            "is_synthetic": False,
            "quality_flags": [],
            "contract_id": "SPY_2027-01-15_600_C",
            "ticker": "SPY",
            "sector": "Index",
            "spot": 601.0,
            "expiry": "2027-01-15",
            "dte": 28,
            "strike": 600.0,
            "cp": "CALL",
            "bid": 5.0,
            "ask": 5.2,
            "open_interest": 1000,
            "day_volume": 500,
        })
        proc.process_trade({
            "provider": "licensed_options_feed",
            "record_type": "trade",
            "source_timestamp_ms": 2005,
            "received_timestamp_ms": 7005,
            "is_synthetic": False,
            "quality_flags": [],
            "contract_id": "SPY_2027-01-15_600_C",
            "price": 5.2,
            "size": 100,
            "exchange": "CBOE",
        })
        flow = proc.flush_all()[0]
        self.assertEqual(flow["provider"], "licensed_options_feed")
        self.assertFalse(flow["is_synthetic"])
        self.assertEqual(flow["source_timestamp_ms"], 2005)
        self.assertEqual(flow["received_timestamp_ms"], 7005)




    def test_trade_timestamp_cannot_precede_reference_quote(self):
        with self.assertRaises(MarketDataValidationError):
            self.proc.process_trade(self.synthetic_trade(999, 100, "CBOE"))

if __name__ == "__main__":
    unittest.main()
