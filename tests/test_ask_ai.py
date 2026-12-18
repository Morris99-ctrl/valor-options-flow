import unittest
from packages.db.store import SQLiteFlowStore
from services.api.ask_ai import answer_gex_question


class TestAskAI(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteFlowStore(":memory:")
        self.store.init_schema()
        self.store.insert_flow({
            "flow_id": "ai1", "ts_ms": 1797266069830, "ticker": "QQQ", "sector": "Index",
            "contract_id": "QQQ_1", "expiry": "2026-12-18", "dte": 4, "strike": 520.0,
            "cp": "CALL", "spot": 518.75, "bid": 4.0, "ask": 4.2, "price": 4.2,
            "size": 1000, "premium": 420000.0, "side": "ASK", "trade_type": "SWEEP",
            "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
            "day_volume": 2000, "open_interest": 1200, "vol_oi_ratio": 1.67,
            "unusual_score": 85, "fill_count": 3,
        })

    def tearDown(self):
        self.store.close()

    def test_price_target_scenario(self):
        res = answer_gex_question(self.store, "What happens if QQQ tests $525 before close?", ticker="NVDA")
        self.assertEqual(res["ticker"], "QQQ")
        self.assertIn("$525.00", res["answer"])
        self.assertIn("Gamma Flip", res["answer"])

    def test_walls_and_flow_summary(self):
        res = answer_gex_question(self.store, "Summarize recent whale sweeps and major walls", ticker="QQQ")
        self.assertIn("Call Wall", res["answer"])
        self.assertIn("$420K", res["answer"])



    def test_watchlist_scan_question(self):
        self.store.ensure_dev_defaults()
        res = answer_gex_question(self.store, "Scan watchlist for best setups", ticker="QQQ")
        self.assertIn("Watchlist GEX & Flow Scan", res["answer"])
        self.assertIn("watchlist_scan", res)
        self.assertGreaterEqual(len(res["watchlist_scan"]), 1)


if __name__ == "__main__":
    unittest.main()
