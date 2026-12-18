import unittest
from services.processor.classifier import FlowProcessor, infer_aggressor_side


class TestFlowClassifier(unittest.TestCase):
    def setUp(self):
        self.proc = FlowProcessor(sweep_window_ms=25, block_min_size=250, block_min_prem=100_000.0)
        self.proc.update_quote({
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
        })

    def test_aggressor_side_detection(self):
        self.assertEqual(infer_aggressor_side(4.20, 4.00, 4.20), "ASK")
        self.assertEqual(infer_aggressor_side(4.00, 4.00, 4.20), "BID")
        self.assertEqual(infer_aggressor_side(4.10, 4.00, 4.20), "MID")

    def test_multi_exchange_sweep_clustering(self):
        self.proc.process_trade({"ts_ms": 1005, "contract_id": "NVDA_2026-12-18_140_C", "price": 4.20, "size": 150, "exchange": "CBOE"})
        self.proc.process_trade({"ts_ms": 1012, "contract_id": "NVDA_2026-12-18_140_C", "price": 4.20, "size": 250, "exchange": "PHLX"})
        out = self.proc.flush_all()
        self.assertEqual(len(out), 1)
        flow = out[0]
        self.assertEqual(flow["trade_type"], "SWEEP")
        self.assertEqual(flow["size"], 400)
        self.assertEqual(flow["side"], "ASK")
        self.assertEqual(flow["sentiment"], "BULL")
        self.assertEqual(flow["intent"], "OPEN")
        self.assertEqual(flow["fill_count"], 2)

    def test_single_large_block(self):
        self.proc.process_trade({"ts_ms": 2000, "contract_id": "NVDA_2026-12-18_140_C", "price": 4.00, "size": 500, "exchange": "ISE"})
        out = self.proc.flush_all()
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["trade_type"], "BLOCK")
        self.assertEqual(out[0]["side"], "BID")
        self.assertEqual(out[0]["sentiment"], "BEAR")


if __name__ == "__main__":
    unittest.main()
