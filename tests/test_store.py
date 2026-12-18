import unittest
from packages.db.store import SQLiteFlowStore


class TestSQLiteFlowStore(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteFlowStore(":memory:")
        self.store.init_schema()

    def tearDown(self):
        self.store.close()

    def test_insert_and_query_flow(self):
        self.store.insert_flow({
            "flow_id": "flow-1",
            "ts_ms": 1797266069830,
            "ticker": "NVDA",
            "sector": "Semis",
            "contract_id": "NVDA_2026-12-18_140.0_C",
            "expiry": "2026-12-18",
            "dte": 4,
            "strike": 140.0,
            "cp": "CALL",
            "spot": 138.4,
            "bid": 4.0,
            "ask": 4.2,
            "price": 4.2,
            "size": 1000,
            "premium": 420000.0,
            "side": "ASK",
            "trade_type": "SWEEP",
            "intent": "OPEN",
            "sentiment": "BULL",
            "exchange": "MULTI",
            "day_volume": 1500,
            "open_interest": 400,
            "vol_oi_ratio": 3.75,
            "unusual_score": 88,
            "fill_count": 3,
        })
        rows = self.store.query_flow(ticker="NVDA", min_prem=250000)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["trade_type"], "SWEEP")
        self.assertEqual(rows[0]["premium"], 420000.0)

    def test_user_watchlist_preset_and_alert(self):
        uid = self.store.create_user("trader@example.com", "hashed_pw", "non_pro")
        wid = self.store.create_watchlist(uid, "Core Tech", ["AAPL", "NVDA", "TSLA"])
        self.assertEqual(self.store.get_watchlist_tickers(wid), ["AAPL", "NVDA", "TSLA"])

        pid = self.store.save_preset(uid, "Whale Sweeps", {"minPrem": 250000, "tradeType": "SWEEP"})
        aid = self.store.create_alert_rule(uid, "NVDA Whale", {"ticker": "NVDA", "minPrem": 500000}, ["push", "discord"])
        self.assertTrue(pid)
        self.assertTrue(aid)


    def test_default_watchlist_and_preset_crud(self):
        tickers = self.store.get_user_watchlist_tickers()
        self.assertEqual(tickers, ["COIN", "NVDA", "SPY", "TSLA"])
        tickers = self.store.add_watchlist_ticker("AMD")
        self.assertIn("AMD", tickers)
        tickers = self.store.remove_watchlist_ticker("SPY")
        self.assertNotIn("SPY", tickers)

        pid = self.store.save_preset("dev-user", "Ask Sweeps", {"side": "ASK", "type": "SWEEP"})
        presets = self.store.list_presets("dev-user")
        self.assertEqual(len(presets), 1)
        self.assertEqual(presets[0]["name"], "Ask Sweeps")
        self.assertTrue(self.store.delete_preset(pid, "dev-user"))
        self.assertEqual(self.store.list_presets("dev-user"), [])


    def test_ticker_analytics(self):
        self.store.insert_flow({
            "flow_id": "a1", "ts_ms": 1000, "ticker": "NVDA", "sector": "Semis",
            "contract_id": "NVDA_1", "expiry": "2026-12-18", "dte": 4, "strike": 140.0,
            "cp": "CALL", "spot": 138.4, "bid": 4.0, "ask": 4.2, "price": 4.2,
            "size": 500, "premium": 210000.0, "side": "ASK", "trade_type": "SWEEP",
            "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
            "day_volume": 1000, "open_interest": 400, "vol_oi_ratio": 2.5,
            "unusual_score": 82, "fill_count": 2,
        })
        analytics = self.store.get_ticker_analytics("NVDA")
        self.assertEqual(analytics["ticker"], "NVDA")
        self.assertEqual(analytics["summary"]["call_premium"], 210000.0)
        self.assertEqual(analytics["key_levels"]["call_wall"], 140.0)
        self.assertEqual(len(analytics["gex_by_strike"]), 1)


    def test_query_flow_replay_chronological(self):
        for i, ts_ms in enumerate([3000, 1000, 2000]):
            self.store.insert_flow({
                "flow_id": f"r{i}", "ts_ms": ts_ms, "ticker": "SPY", "sector": "Index",
                "contract_id": "SPY_1", "expiry": "2026-12-18", "dte": 4, "strike": 600.0,
                "cp": "CALL", "spot": 604.0, "bid": 5.0, "ask": 5.2, "price": 5.2,
                "size": 100, "premium": 52000.0, "side": "ASK", "trade_type": "STD",
                "intent": "OPEN", "sentiment": "BULL", "exchange": "CBOE",
                "day_volume": 200, "open_interest": 100, "vol_oi_ratio": 2.0,
                "unusual_score": 60, "fill_count": 1,
            })
        rows = self.store.query_flow_replay("SPY", limit=10)
        self.assertEqual([r["ts_ms"] for r in rows], [1000, 2000, 3000])


    def test_price_with_flow_markers(self):
        self.store.insert_flow({
            "flow_id": "m1", "ts_ms": 1797266069830, "ticker": "NVDA", "sector": "Semis",
            "contract_id": "NVDA_1", "expiry": "2026-12-18", "dte": 4, "strike": 140.0,
            "cp": "CALL", "spot": 138.4, "bid": 4.0, "ask": 4.2, "price": 4.2,
            "size": 500, "premium": 210000.0, "side": "ASK", "trade_type": "SWEEP",
            "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
            "day_volume": 1000, "open_interest": 400, "vol_oi_ratio": 2.5,
            "unusual_score": 82, "fill_count": 2,
        })
        chart = self.store.get_price_with_flow_markers("NVDA")
        self.assertEqual(chart["ticker"], "NVDA")
        self.assertEqual(len(chart["candles"]), 40)
        self.assertGreaterEqual(len(chart["markers"]), 1)
        self.assertEqual(chart["markers"][0]["shape"], "arrowUp")


    def test_journal_lifecycle_and_stats(self):
        j1 = self.store.create_journal_entry("NVDA", "140C 12/18", "LONG", 2, 4.00, "Ask Sweep")
        j2 = self.store.create_journal_entry("SPY", "600P 12/18", "LONG", 1, 3.00, "Block Follow")
        self.assertTrue(self.store.close_journal_entry(j1, 5.50))  # +$300
        self.assertTrue(self.store.close_journal_entry(j2, 2.00))  # -$100
        stats = self.store.get_journal_stats()
        self.assertEqual(stats["closed_trades"], 2)
        self.assertEqual(stats["win_rate"], 50.0)
        self.assertEqual(stats["total_pnl"], 200.0)
        self.assertEqual(stats["profit_factor"], 3.0)


    def test_dark_pool_insert_and_query(self):
        self.store.insert_dark_pool_print({
            "print_id": "dp-1", "ts_ms": 1797266069900, "ticker": "NVDA", "sector": "Semis",
            "price": 138.45, "size": 50000, "notional": 6922500.0,
            "venue": "FINRA ADF", "print_type": "DARK_POOL", "side": "ASK", "pct_adv": 0.42,
        })
        rows = self.store.query_dark_pool_prints(ticker="NVDA", min_notional=1000000)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["venue"], "FINRA ADF")


    def test_saved_layouts_crud(self):
        lid = self.store.save_layout("Morning Desk", {"panels": [{"type": "tape", "span": 1}]})
        layouts = self.store.list_layouts()
        self.assertEqual(len(layouts), 1)
        self.assertEqual(layouts[0]["name"], "Morning Desk")
        self.assertTrue(self.store.delete_layout(lid))
        self.assertEqual(self.store.list_layouts(), [])


    def test_gex_profile_computation(self):
        self.store.insert_flow({
            "flow_id": "g1", "ts_ms": 1797266069830, "ticker": "QQQ", "sector": "Index",
            "contract_id": "QQQ_1", "expiry": "2026-12-18", "dte": 4, "strike": 520.0,
            "cp": "CALL", "spot": 518.75, "bid": 4.0, "ask": 4.2, "price": 4.2,
            "size": 500, "premium": 210000.0, "side": "ASK", "trade_type": "SWEEP",
            "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
            "day_volume": 1000, "open_interest": 2500, "vol_oi_ratio": 0.4,
            "unusual_score": 78, "fill_count": 2,
        })
        prof = self.store.get_gex_profile("QQQ")
        self.assertEqual(prof["ticker"], "QQQ")
        self.assertIn("gamma_flip", prof)
        self.assertIn("max_pain", prof)
        self.assertGreaterEqual(len(prof["ladder"]), 5)
        self.assertIn("z", prof["surface"])



    def test_gex_snapshots_record_and_list(self):
        prof1 = self.store.get_gex_profile("NVDA")
        sid1 = self.store.record_gex_snapshot(prof1, ts_ms=1000)
        prof2 = {**prof1, "spot": prof1["spot"] + 2.0}
        sid2 = self.store.record_gex_snapshot(prof2, ts_ms=2000)
        self.assertNotEqual(sid1, sid2)
        snaps = self.store.list_gex_snapshots("NVDA", limit=10)
        self.assertEqual(len(snaps), 2)
        self.assertEqual(snaps[0]["ts_ms"], 1000)
        self.assertEqual(snaps[1]["ts_ms"], 2000)
        self.assertEqual(snaps[1]["profile"]["spot"], prof2["spot"])



    def test_repeat_hitters_and_expected_move(self):
        prof = self.store.get_gex_profile("NVDA")
        self.assertIn("expected_move_1sd", prof)
        self.assertGreater(prof["expected_move_1sd"], 0.0)

        for i in range(3):
            self.store.insert_flow({
                "flow_id": f"rep_{i}", "ts_ms": 1797266069830 + i * 1000, "ticker": "NVDA", "sector": "Semis",
                "contract_id": "NVDA_2026-12-18_145.0_C", "expiry": "2026-12-18", "dte": 4, "strike": 145.0,
                "cp": "CALL", "spot": 138.4, "bid": 2.0, "ask": 2.1, "price": 2.1,
                "size": 500, "premium": 105000.0, "side": "ASK", "trade_type": "SWEEP",
                "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
                "day_volume": 2000, "open_interest": 500, "vol_oi_ratio": 4.0,
                "unusual_score": 86, "fill_count": 3,
            })
        reps = self.store.get_repeat_hitters("NVDA", limit=10)
        self.assertGreaterEqual(len(reps), 1)
        self.assertEqual(reps[0]["hit_count"], 3)



    def test_wal_mode_webhook_masking_and_flow_pruning(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            db_file = f"{td}/wal_test.db"
            disk_store = SQLiteFlowStore(db_file)
            disk_store.init_schema()
            self.assertEqual(disk_store.journal_mode, "wal")
            disk_store.close()

        self.store.create_alert_rule(
            "dev-user", "Secret Rule", {"minPrem": 1000},
            channels=["webhook"], webhook_url="https://discord.com/api/webhooks/123456/secret9999"
        )
        masked = self.store.list_alert_rules("dev-user")
        self.assertTrue(masked[0]["webhook_configured"])
        self.assertNotIn("secret9999", masked[0]["webhook_url"])
        self.assertIn("9999", masked[0]["webhook_url"])

        raw = self.store.list_alert_rules("dev-user", include_secrets=True)
        self.assertEqual(raw[0]["webhook_url"], "https://discord.com/api/webhooks/123456/secret9999")

        for i in range(5):
            self.store.insert_flow({
                "flow_id": f"pr_{i}", "ts_ms": 1797266000000 + i * 1000, "ticker": "NVDA", "sector": "Semis",
                "contract_id": f"NVDA_C_{i}", "expiry": "2026-12-18", "dte": 4, "strike": 140.0,
                "cp": "CALL", "spot": 138.4, "bid": 4.0, "ask": 4.2, "price": 4.2,
                "size": 100, "premium": 42000.0, "side": "ASK", "trade_type": "SWEEP",
                "intent": "OPEN", "sentiment": "BULL", "exchange": "MULTI",
                "day_volume": 500, "open_interest": 200, "vol_oi_ratio": 2.5,
                "unusual_score": 80, "fill_count": 2,
            })
        deleted = self.store.prune_old_flow(max_rows=2)
        self.assertEqual(deleted, 3)
        self.assertEqual(len(self.store.query_flow(limit=10)), 2)


if __name__ == "__main__":
    unittest.main()
