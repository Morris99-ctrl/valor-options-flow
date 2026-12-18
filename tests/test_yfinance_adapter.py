import unittest
from datetime import datetime, timedelta, timezone
from services.ingestor.yfinance_adapter import YFinanceProvider, compute_bs_greeks, convert_gold_profile_to_futures, convert_profile_to_futures


class _FakeRow(dict):
    def __getattr__(self, k):
        return self[k]


class _FakeDF:
    def __init__(self, rows):
        self._rows = rows
        self.empty = len(rows) == 0

    def __getitem__(self, mask):
        if isinstance(mask, list):
            return _FakeDF([r for r, keep in zip(self._rows, mask) if keep])
        return _FakeCol([r[mask] for r in self._rows])

    def iterrows(self):
        for i, r in enumerate(self._rows):
            yield r.get("_idx", i), r


class _FakeCol(list):
    def __ge__(self, other):
        return [x >= other for x in self]

    def __le__(self, other):
        return [x <= other for x in self]

    def __and__(self, other):
        return [a and b for a, b in zip(self, other)]


class _FakeChain:
    def __init__(self, calls, puts):
        self.calls = calls
        self.puts = puts


class _FakeTicker:
    def __init__(self, symbol):
        self.symbol = symbol
        exp = (datetime.now(timezone.utc).date() + timedelta(days=7)).strftime("%Y-%m-%d")
        self.options = [exp]

    def history(self, period="1d", interval="5m"):
        now = datetime.now(timezone.utc)
        return _FakeDF([
            {"_idx": now - timedelta(minutes=5), "Open": 137.5, "High": 138.2, "Low": 137.2, "Close": 138.0},
            {"_idx": now, "Open": 138.0, "High": 138.8, "Low": 137.9, "Close": 138.4},
        ])

    def option_chain(self, exp):
        calls = _FakeDF([
            {"strike": 140.0, "bid": 4.0, "ask": 4.2, "lastPrice": 4.2, "volume": 1200, "openInterest": 500}
        ])
        puts = _FakeDF([
            {"strike": 135.0, "bid": 2.8, "ask": 3.0, "lastPrice": 2.9, "volume": 800, "openInterest": 600}
        ])
        return _FakeChain(calls, puts)


class _FakeYF:
    Ticker = _FakeTicker


class _DailyHistoryTicker:
    calls = []

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, **kwargs):
        self.calls.append(kwargs)
        now = datetime.now(timezone.utc)
        return _FakeDF([
            {
                "_idx": now - timedelta(days=3),
                "Open": 100.0, "High": 103.0, "Low": 99.0, "Close": 102.0, "Volume": 1000,
            },
            {
                "_idx": now - timedelta(days=2),
                "Open": 102.0, "High": 104.0, "Low": 101.0, "Close": 103.0, "Volume": 1200,
            },
            {
                # The current session is deliberately omitted as potentially incomplete.
                "_idx": now,
                "Open": 103.0, "High": 105.0, "Low": 102.0, "Close": 104.0, "Volume": 1400,
            },
        ])


class _DailyHistoryYF:
    Ticker = _DailyHistoryTicker


class TestYFinanceAdapter(unittest.TestCase):
    def test_fetch_historical_bars_requests_adjusted_daily_data_and_excludes_current_session(self):
        _DailyHistoryTicker.calls = []
        provider = YFinanceProvider(tickers=["NVDA"], yf_module=_DailyHistoryYF)
        history = provider.fetch_historical_bars("nvda", period="2y")

        self.assertEqual(_DailyHistoryTicker.calls[0], {
            "period": "2y",
            "interval": "1d",
            "auto_adjust": True,
            "actions": False,
        })
        self.assertEqual(history["provider"], "yfinance")
        self.assertEqual(history["adjustment_basis"], "auto_adjusted")
        self.assertEqual(history["bar_count"], 2)
        self.assertEqual(history["excluded_counts"]["current_or_future_session"], 1)
        self.assertTrue(all(item["ticker"] == "NVDA" for item in history["bars"]))
        self.assertTrue(all(item["interval"] == "1d" for item in history["bars"]))
        self.assertTrue(all(item["adjustment_basis"] == "auto_adjusted" for item in history["bars"]))

    def test_fetch_historical_bars_rejects_unsupported_periods(self):
        provider = YFinanceProvider(yf_module=_DailyHistoryYF)
        with self.assertRaisesRegex(ValueError, "period must be one of"):
            provider.fetch_historical_bars("NVDA", period="3mo")

    def test_fetch_option_chain_snapshot_preserves_provider_fields(self):
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=7)).strftime("%Y-%m-%d")
        last_trade_date = datetime(2026, 12, 18, 14, 30, tzinfo=timezone.utc)
        underlying_time = int(datetime(2026, 12, 18, 14, 31, tzinfo=timezone.utc).timestamp())

        class _SnapshotTicker:
            def __init__(self, symbol):
                self.symbol = symbol
                self.options = [expiry]

            def option_chain(self, exp):
                calls = _FakeDF([
                    {
                        "contractSymbol": "NVDA271225C00140000",
                        "lastTradeDate": last_trade_date,
                        "strike": 140.0,
                        "lastPrice": 4.2,
                        "bid": 4.0,
                        "ask": 4.2,
                        "change": 0.3,
                        "percentChange": 7.69,
                        "volume": 1200.0,
                        "openInterest": 500.0,
                        "impliedVolatility": 0.31,
                        "inTheMoney": False,
                        "contractSize": "REGULAR",
                        "currency": "USD",
                    },
                    {
                        # Deliberately outside the old near-spot filter.
                        "contractSymbol": "NVDA271225C00170000",
                        "lastTradeDate": None,
                        "strike": 170.0,
                        "lastPrice": None,
                        "bid": None,
                        "ask": None,
                        "change": None,
                        "percentChange": None,
                        "volume": None,
                        "openInterest": None,
                        "impliedVolatility": None,
                        "inTheMoney": None,
                        "contractSize": "REGULAR",
                        "currency": "USD",
                    },
                ])
                puts = _FakeDF([
                    {
                        "contractSymbol": "NVDA271225P00135000",
                        "lastTradeDate": last_trade_date,
                        "strike": 135.0,
                        "lastPrice": 2.9,
                        "bid": 2.8,
                        "ask": 3.0,
                        "volume": 800.0,
                        "openInterest": 600.0,
                        "impliedVolatility": 0.28,
                        "inTheMoney": True,
                        "contractSize": "REGULAR",
                        "currency": "USD",
                    }
                ])
                result = _FakeChain(calls, puts)
                result.underlying = {
                    "regularMarketPrice": 138.4,
                    "regularMarketTime": underlying_time,
                    "currency": "USD",
                }
                return result

        class _SnapshotYF:
            Ticker = _SnapshotTicker

        provider = YFinanceProvider(
            tickers=["NVDA"],
            cache_ttl_sec=60.0,
            yf_module=_SnapshotYF(),
        )
        snapshot = provider.fetch_option_chain_snapshot("NVDA", max_expiries=1)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["provider"], "yfinance")
        self.assertEqual(snapshot["record_type"], "option_chain_snapshot")
        self.assertIsNone(snapshot["source_timestamp_ms"])
        self.assertGreater(snapshot["received_timestamp_ms"], 0)
        self.assertFalse(snapshot["is_synthetic"])
        self.assertEqual(snapshot["ticker"], "NVDA")
        self.assertEqual(len(snapshot["contracts"]), 3)

        call = snapshot["contracts"][0]
        self.assertEqual(call["contract_id"], "NVDA271225C00140000")
        self.assertEqual(call["bid"], 4.0)
        self.assertEqual(call["ask"], 4.2)
        self.assertEqual(call["last_price"], 4.2)
        self.assertEqual(call["volume"], 1200)
        self.assertEqual(call["open_interest"], 500)
        self.assertEqual(call["implied_volatility"], 0.31)
        self.assertEqual(
            call["last_trade_timestamp_ms"],
            int(last_trade_date.timestamp() * 1000),
        )

        missing = snapshot["contracts"][1]
        self.assertIsNone(missing["last_trade_timestamp_ms"])
        self.assertIsNone(missing["last_price"])
        self.assertIsNone(missing["bid"])
        self.assertIsNone(missing["ask"])
        self.assertIsNone(missing["volume"])
        self.assertIsNone(missing["open_interest"])
        self.assertIsNone(missing["implied_volatility"])
        self.assertIn("missing_bid", missing["quality_flags"])
        self.assertIn("missing_implied_volatility", missing["quality_flags"])
        self.assertEqual(missing["strike"], 170.0)

        self.assertEqual(snapshot["underlying"]["spot"], 138.4)
        self.assertEqual(
            snapshot["underlying"]["source_timestamp_ms"],
            underlying_time * 1000,
        )
        self.assertNotIn("kind", call)
        self.assertNotIn("size", call)
        self.assertNotIn("exchange", call)
        self.assertFalse(hasattr(provider, "fetch_option_events"))

        # A cached snapshot is deterministic and isolated from caller mutation.
        snapshot["contracts"].clear()
        cached = provider.fetch_option_chain_snapshot("NVDA", max_expiries=1)
        self.assertEqual(len(cached["contracts"]), 3)
        self.assertEqual(cached["snapshot_id"], snapshot["snapshot_id"])

    def test_snapshot_does_not_assume_timezone_for_naive_last_trade_date(self):
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=7)).strftime("%Y-%m-%d")

        class _NaiveTicker:
            options = [expiry]

            def __init__(self, symbol):
                self.symbol = symbol

            def option_chain(self, exp):
                calls = _FakeDF([{
                    "contractSymbol": "SPY271225C00600000",
                    "lastTradeDate": datetime(2026, 12, 18, 14, 30),
                    "strike": 600.0,
                    "lastPrice": 5.0,
                    "bid": 4.9,
                    "ask": 5.1,
                    "volume": 100,
                    "openInterest": 200,
                    "impliedVolatility": 0.2,
                }])
                return _FakeChain(calls, _FakeDF([]))

        class _NaiveYF:
            Ticker = _NaiveTicker

        snapshot = YFinanceProvider(yf_module=_NaiveYF()).fetch_option_chain_snapshot("SPY")
        self.assertIsNone(snapshot["contracts"][0]["last_trade_timestamp_ms"])
        self.assertIn(
            "last_trade_timestamp_timezone_naive",
            snapshot["contracts"][0]["quality_flags"],
        )

    def test_snapshot_validates_expiration_limit(self):
        provider = YFinanceProvider(yf_module=_FakeYF())
        with self.assertRaises(ValueError):
            provider.fetch_option_chain_snapshot("NVDA", max_expiries=0)
        with self.assertRaises(ValueError):
            provider.fetch_option_chain_snapshot("NVDA", max_expiries=1.5)

    def test_gex_does_not_relabel_same_day_expiry_as_one_day(self):
        today_expiry = datetime.now(timezone.utc).date().strftime("%Y-%m-%d")

        class _SameDayTicker:
            def __init__(self, symbol):
                self.symbol = symbol
                self.options = [today_expiry]

            def history(self, period="1d", interval="5m"):
                now = datetime.now(timezone.utc)
                return _FakeDF([{
                    "_idx": now,
                    "Open": 100.0,
                    "High": 101.0,
                    "Low": 99.0,
                    "Close": 100.0,
                }])

            def option_chain(self, exp):
                calls = _FakeDF([{
                    "strike": 100.0,
                    "bid": 1.0,
                    "ask": 1.2,
                    "lastPrice": 1.1,
                    "volume": 100,
                    "openInterest": 200,
                    "impliedVolatility": 0.2,
                }])
                return _FakeChain(calls, _FakeDF([]))

        class _SameDayYF:
            Ticker = _SameDayTicker

        profile = YFinanceProvider(yf_module=_SameDayYF()).fetch_option_chain_greeks(
            "SPY",
            dte_scope="0DTE",
        )
        self.assertIsNone(profile)

    def test_gold_options_greeks_delta_gamma_gex(self):
        class _GoldTicker:
            def __init__(self, symbol):
                self.symbol = symbol
                exp = (datetime.now(timezone.utc).date() + timedelta(days=10)).strftime("%Y-%m-%d")
                self.options = [exp]

            def history(self, period="1d", interval="5m"):
                now = datetime.now(timezone.utc)
                return _FakeDF([
                    {"_idx": now, "Open": 244.0, "High": 245.1, "Low": 243.8, "Close": 244.50},
                ])

            def option_chain(self, exp):
                calls = _FakeDF([
                    {"strike": 245.0, "bid": 3.1, "ask": 3.3, "lastPrice": 3.2, "volume": 900, "openInterest": 4500, "impliedVolatility": 0.19},
                    {"strike": 250.0, "bid": 1.4, "ask": 1.6, "lastPrice": 1.5, "volume": 600, "openInterest": 6200, "impliedVolatility": 0.18},
                ])
                puts = _FakeDF([
                    {"strike": 240.0, "bid": 1.9, "ask": 2.1, "lastPrice": 2.0, "volume": 750, "openInterest": 3800, "impliedVolatility": 0.21},
                ])
                return _FakeChain(calls, puts)

        class _GoldYF:
            Ticker = _GoldTicker

        g = compute_bs_greeks(spot=244.50, strike=245.0, dte=10, sigma=0.19, cp="CALL", open_interest=4500)
        self.assertGreater(g["delta"], 0.4)
        self.assertLess(g["delta"], 0.65)
        self.assertGreater(g["gamma"], 0.0)
        self.assertGreater(g["gex"], 0.0)

        provider = YFinanceProvider(tickers=["GLD"], yf_module=_GoldYF())
        prof = provider.fetch_option_chain_greeks("GLD")
        self.assertIsNotNone(prof)
        self.assertEqual(prof["ticker"], "GLD")
        self.assertEqual(prof["asset_class"], "Gold")
        self.assertEqual(prof["source"], "yfinance")
        self.assertEqual(prof["spot"], 244.5)
        self.assertGreater(prof["total_call_gex"], 0.0)
        self.assertLess(prof["total_put_gex"], 0.0)
        self.assertGreater(prof["net_gamma"], 0.0)
        self.assertGreaterEqual(len(prof["contracts"]), 3)



    def test_gex_skips_contracts_with_missing_iv_or_open_interest(self):
        class _QualityTicker:
            def __init__(self, symbol):
                self.symbol = symbol
                exp = (datetime.now(timezone.utc).date() + timedelta(days=10)).strftime("%Y-%m-%d")
                self.options = [exp]

            def history(self, period="1d", interval="5m"):
                now = datetime.now(timezone.utc)
                return _FakeDF([{
                    "_idx": now,
                    "Open": 244.0,
                    "High": 245.0,
                    "Low": 243.0,
                    "Close": 244.5,
                }])

            def option_chain(self, exp):
                calls = _FakeDF([
                    {
                        "strike": 245.0, "bid": 3.1, "ask": 3.3, "lastPrice": 3.2,
                        "volume": 100, "openInterest": 500, "impliedVolatility": 0.20,
                    },
                    {
                        "strike": 250.0, "bid": 1.4, "ask": 1.6, "lastPrice": 1.5,
                        "volume": 200, "openInterest": 600, "impliedVolatility": None,
                    },
                ])
                puts = _FakeDF([
                    {
                        "strike": 240.0, "bid": 1.9, "ask": 2.1, "lastPrice": 2.0,
                        "volume": 150, "openInterest": None, "impliedVolatility": 0.22,
                    },
                    {
                        "strike": 235.0, "bid": 1.2, "ask": 1.4, "lastPrice": 1.3,
                        "volume": 120, "openInterest": 300, "impliedVolatility": 0.25,
                    },
                ])
                return _FakeChain(calls, puts)

        class _QualityYF:
            Ticker = _QualityTicker

        profile = YFinanceProvider(
            tickers=["GLD"],
            yf_module=_QualityYF(),
        ).fetch_option_chain_greeks("GLD")

        self.assertIsNotNone(profile)
        self.assertEqual(len(profile["contracts"]), 2)
        self.assertEqual(
            {row["iv"] for row in profile["contracts"]},
            {20.0, 25.0},
        )
        self.assertEqual(
            {(row["cp"], row["strike"]) for row in profile["contracts"]},
            {("CALL", 245.0), ("PUT", 235.0)},
        )

    def test_gold_futures_conversion(self):
        sample = {
            "ticker": "GLD", "spot": 340.0, "gamma_flip": 338.0, "max_pain": 340.0,
            "call_wall": 343.0, "put_wall": 335.0, "net_gex": 12.5, "net_gamma": 0.05,
            "ladder": [{"strike": 340.0, "call_delta": 0.52, "put_delta": -0.48, "call_gamma": 0.04, "put_gamma": 0.04, "net_gex": 12.5}],
            "call_walls": [{"strike": 343.0, "call_gex": 18.0}],
            "put_walls": [{"strike": 335.0, "put_gex": -10.0}],
            "surface": {"strikes": [335.0, 340.0, 343.0], "dtes": [1, 7], "z": [[20, 19], [18, 17], [19, 18]]},
        }
        conv = convert_gold_profile_to_futures(sample, ratio=10.86)
        self.assertTrue(conv["futures_converted"])
        self.assertEqual(conv["futures_symbol"], "GC=F")
        self.assertEqual(conv["etf_spot"], 340.0)
        self.assertAlmostEqual(conv["spot"], 3692.4, places=1)
        self.assertAlmostEqual(conv["call_wall"], 3724.98, places=1)
        self.assertEqual(conv["ladder"][0]["call_delta"], 0.52)
        self.assertAlmostEqual(conv["ladder"][0]["call_gamma"], 0.04 / 10.86, places=5)
        self.assertEqual(conv["net_gex"], 12.5)



    def test_spy_and_qqq_futures_conversion(self):
        spy_conv = convert_profile_to_futures({"ticker": "SPY", "spot": 600.0, "call_wall": 610.0, "ladder": []}, ratio=10.02)
        self.assertEqual(spy_conv["futures_symbol"], "ES=F")
        self.assertAlmostEqual(spy_conv["spot"], 6012.0, places=1)

        qqq_conv = convert_profile_to_futures({"ticker": "QQQ", "spot": 520.0, "call_wall": 530.0, "ladder": []}, ratio=41.25)
        self.assertEqual(qqq_conv["futures_symbol"], "NQ=F")
        self.assertAlmostEqual(qqq_conv["spot"], 21450.0, places=1)



    def test_bsm_numerical_reference_and_edge_cases(self):
        import math
        g_std = compute_bs_greeks(spot=100.0, strike=100.0, dte=30, sigma=0.20, cp="CALL", open_interest=1000, r=0.05, q=0.02, dealer_convention="standard")
        self.assertAlmostEqual(g_std["delta"], 0.5277, places=3)
        self.assertAlmostEqual(g_std["gamma"], 0.0694, places=3)
        self.assertGreater(g_std["gex"], 0.0)

        g_inv = compute_bs_greeks(spot=100.0, strike=100.0, dte=30, sigma=0.20, cp="CALL", open_interest=1000, r=0.05, q=0.02, dealer_convention="inverse")
        self.assertEqual(g_inv["delta"], g_std["delta"])
        self.assertEqual(g_inv["gex"], -g_std["gex"])

        # Zero open interest is valid; missing/invalid volatility and
        # non-positive time-to-expiry must not be replaced with defaults.
        g_zero_oi = compute_bs_greeks(
            spot=100.0, strike=100.0, dte=30, sigma=0.20,
            cp="PUT", open_interest=0,
        )
        self.assertEqual(g_zero_oi["gex"], 0.0)
        with self.assertRaises(ValueError):
            compute_bs_greeks(
                spot=100.0, strike=100.0, dte=30, sigma=float("nan"),
                cp="PUT", open_interest=0,
            )
        with self.assertRaises(ValueError):
            compute_bs_greeks(
                spot=100.0, strike=100.0, dte=0, sigma=0.20,
                cp="PUT", open_interest=0,
            )


if __name__ == "__main__":
    unittest.main()
