import unittest
from datetime import datetime, timedelta, timezone
from services.ingestor.yfinance_adapter import YFinanceProvider, compute_bs_greeks, convert_gold_profile_to_futures, convert_profile_to_futures
from services.processor.classifier import FlowProcessor
from packages.market_data.contracts import MarketDataValidationError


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


class TestYFinanceAdapter(unittest.TestCase):
    def test_fetch_candles_and_legacy_yfinance_events_are_rejected(self):
        provider = YFinanceProvider(tickers=["NVDA"], yf_module=_FakeYF())
        candles = provider.fetch_candles("NVDA")
        self.assertIsNotNone(candles)
        self.assertEqual(candles["spot"], 138.4)
        self.assertEqual(len(candles["candles"]), 2)

        # The legacy adapter output is not a normalized market-data event.
        # It must fail closed rather than entering the execution classifier.
        events = provider.fetch_option_events("NVDA")
        self.assertGreaterEqual(len(events), 1)
        proc = FlowProcessor()
        with self.assertRaises(MarketDataValidationError):
            proc.update_quote(events[0])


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

        # Edge cases: 0 OI, 0 DTE, NaN sigma
        g_edge = compute_bs_greeks(spot=100.0, strike=100.0, dte=0, sigma=float("nan"), cp="PUT", open_interest=0)
        self.assertFalse(math.isnan(g_edge["delta"]))
        self.assertFalse(math.isnan(g_edge["gamma"]))
        self.assertEqual(g_edge["gex"], 0.0)


if __name__ == "__main__":
    unittest.main()
