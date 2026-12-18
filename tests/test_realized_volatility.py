import math
import statistics
import unittest

from packages.db.store import SQLiteFlowStore
from packages.quant.realized_vol import (
    build_iv_realized_outcomes,
    build_iv_rv_comparison,
    build_realized_volatility,
)


BASE_MS = 1_704_067_200_000


def make_bars(closes, *, provider="yfinance", ticker="NVDA", start_ms=BASE_MS):
    bars = []
    previous = float(closes[0])
    for index, raw_close in enumerate(closes):
        close = float(raw_close)
        opening = previous
        high = max(opening, close) * 1.02
        low = min(opening, close) * 0.98
        bars.append({
            "provider": provider,
            "ticker": ticker,
            "interval": "1d",
            "timestamp_ms": start_ms + index * 86_400_000,
            "received_timestamp_ms": start_ms + (index + 1) * 86_400_000,
            "open": opening,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000 + index,
            "adjustment_basis": "auto_adjusted",
        })
        previous = close
    return bars


class TestRealizedVolatility(unittest.TestCase):
    def test_close_to_close_matches_sample_standard_deviation(self):
        closes = [100.0, 101.0, 99.0, 102.0, 103.0]
        result = build_realized_volatility(make_bars(closes), windows=(4,))
        returns = [
            math.log(closes[index] / closes[index - 1])
            for index in range(1, len(closes))
        ]
        expected = statistics.stdev(returns) * math.sqrt(252.0)
        metric = result["windows"][0]["close_to_close"]
        self.assertEqual(result["status"], "available")
        self.assertEqual(metric["status"], "available")
        self.assertAlmostEqual(metric["value"], expected, places=12)
        self.assertEqual(metric["observations"], 4)

    def test_parkinson_and_garman_klass_are_reported_with_method_metadata(self):
        result = build_realized_volatility(make_bars([100, 102, 101, 103, 105]), windows=(4,))
        window = result["windows"][0]
        self.assertEqual(window["parkinson"]["status"], "available")
        self.assertEqual(window["garman_klass"]["status"], "available")
        self.assertGreater(window["parkinson"]["value"], 0.0)
        self.assertGreater(window["garman_klass"]["value"], 0.0)
        self.assertEqual(result["adjustment_basis"], "auto_adjusted")

    def test_insufficient_history_is_not_filled_or_annualized_as_zero(self):
        result = build_realized_volatility(make_bars([100, 101, 102]), windows=(5,))
        window = result["windows"][0]
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(window["close_to_close"]["value"])
        self.assertEqual(window["close_to_close"]["status"], "insufficient_data")
        self.assertIsNone(window["parkinson"]["value"])

    def test_duplicate_timestamps_break_contiguous_history(self):
        bars = make_bars([100, 101, 102, 103, 104])
        duplicate = dict(bars[2])
        duplicate["close"] = 999.0
        result = build_realized_volatility(bars + [duplicate], windows=(2,))
        self.assertEqual(result["duplicate_timestamp_count"], 1)
        self.assertEqual(result["bar_count"], 2)
        self.assertEqual(result["return_count"], 1)
        self.assertEqual(result["windows"][0]["close_to_close"]["status"], "insufficient_data")

    def test_large_calendar_gap_breaks_the_return_series(self):
        bars = make_bars([100, 101, 102])
        later = make_bars([104, 105], start_ms=BASE_MS + 12 * 86_400_000)
        result = build_realized_volatility(bars + later, windows=(2,))
        self.assertEqual(result["calendar_gap_count"], 1)
        self.assertEqual(result["bar_count"], 2)
        self.assertEqual(result["return_count"], 1)
        self.assertEqual(result["status"], "insufficient_data")

    def test_provider_and_adjustment_basis_mixing_is_rejected(self):
        bars = make_bars([100, 101, 102])
        mixed = dict(bars[-1])
        mixed["timestamp_ms"] += 86_400_000
        mixed["provider"] = "another-provider"
        with self.assertRaisesRegex(ValueError, "mixed ticker, provider, or adjustment basis"):
            build_realized_volatility(bars + [mixed])

        mixed_basis = dict(bars[-1])
        mixed_basis["timestamp_ms"] += 2 * 86_400_000
        mixed_basis["adjustment_basis"] = "unadjusted"
        with self.assertRaisesRegex(ValueError, "mixed ticker, provider, or adjustment basis"):
            build_realized_volatility(bars + [mixed_basis])

    def test_invalid_ohlc_is_rejected(self):
        bars = make_bars([100, 101, 102])
        bars[1]["high"] = 1.0
        with self.assertRaisesRegex(ValueError, "valid price bar"):
            build_realized_volatility(bars)

    def test_invalid_windows_and_annualization_fail_closed(self):
        bars = make_bars([100, 101, 102])
        with self.assertRaises(ValueError):
            build_realized_volatility(bars, windows=(1,))
        with self.assertRaises(ValueError):
            build_realized_volatility(bars, annualization_factor=float("nan"))

    def test_iv_rv_comparison_matches_calendar_dte_to_trading_sessions(self):
        windows = [{
            "window_sessions": 21,
            "close_to_close": {"value": 0.29, "status": "available"},
        }]
        iv_history = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "latest": {
                "snapshot_id": "snapshot-latest",
                "received_timestamp_ms": BASE_MS,
                "reference": {"atm_iv": 0.38, "observed_dte": 30},
            },
        }
        rv = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "latest_bar_timestamp_ms": BASE_MS + 1000,
            "windows": windows,
        }
        result = build_iv_rv_comparison(iv_history, rv)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["horizon"]["mapped_trading_sessions"], 21)
        self.assertAlmostEqual(result["iv_minus_trailing_rv"], 0.09)
        self.assertAlmostEqual(result["iv_squared_minus_rv_squared"], 0.38**2 - 0.29**2)

    def test_iv_rv_provider_mismatch_is_rejected(self):
        iv_history = {
            "ticker": "NVDA", "provider": "yfinance",
            "latest": {"reference": {"atm_iv": 0.3, "observed_dte": 30}},
        }
        rv = {"ticker": "NVDA", "provider": "other", "windows": []}
        with self.assertRaisesRegex(ValueError, "same ticker and provider"):
            build_iv_rv_comparison(iv_history, rv)

    def test_forward_outcome_does_not_cross_a_calendar_gap(self):
        first_segment = make_bars(
            [100, 101],
            start_ms=BASE_MS + 86_400_000,
        )
        second_segment = make_bars(
            [103, 104],
            start_ms=BASE_MS + 12 * 86_400_000,
        )
        iv_history = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "observations": [{
                "snapshot_id": "gap-observation",
                "received_timestamp_ms": BASE_MS,
                "reference": {"atm_iv": 0.32, "observed_dte": 3},
            }],
        }
        result = build_iv_realized_outcomes(iv_history, first_segment + second_segment)
        self.assertEqual(result["matured_count"], 0)
        self.assertEqual(result["pending_count"], 0)
        self.assertEqual(result["unavailable_data_quality_count"], 1)
        self.assertEqual(
            result["outcomes"][0]["data_quality_issue"],
            "future_calendar_gap",
        )

    def test_forward_outcome_ignores_gaps_after_its_maturity_window(self):
        required = make_bars(
            [100, 101, 102],
            start_ms=BASE_MS + 86_400_000,
        )
        later_gap = make_bars(
            [105, 106],
            start_ms=BASE_MS + 12 * 86_400_000,
        )
        iv_history = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "observations": [{
                "snapshot_id": "already-matured",
                "received_timestamp_ms": BASE_MS,
                "reference": {"atm_iv": 0.32, "observed_dte": 3},
            }],
        }
        result = build_iv_realized_outcomes(iv_history, required + later_gap)
        self.assertEqual(result["matured_count"], 1)
        self.assertEqual(result["unavailable_data_quality_count"], 0)
        self.assertEqual(result["outcomes"][0]["status"], "matured")

    def test_forward_outcomes_separate_matured_and_pending_horizons(self):
        received = BASE_MS
        bars = make_bars(
            [100, 101, 99, 102],
            start_ms=received + 86_400_000,
        )
        iv_history = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "observations": [
                {
                    "snapshot_id": "matured",
                    "received_timestamp_ms": received,
                    "reference": {"atm_iv": 0.32, "observed_dte": 3},
                },
                {
                    "snapshot_id": "pending",
                    "received_timestamp_ms": received + 2 * 86_400_000,
                    "reference": {"atm_iv": 0.35, "observed_dte": 30},
                },
            ],
        }
        result = build_iv_realized_outcomes(iv_history, bars)
        self.assertEqual(result["matured_count"], 1)
        self.assertEqual(result["pending_count"], 1)
        self.assertEqual(result["outcomes"][0]["status"], "matured")
        self.assertIsNotNone(result["outcomes"][0]["realized_volatility"])
        self.assertEqual(result["outcomes"][1]["status"], "pending")
        self.assertIsNone(result["outcomes"][1]["realized_volatility"])


class TestMarketPriceBarPersistence(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteFlowStore(":memory:")
        self.store.init_schema()

    def tearDown(self):
        self.store.close()

    def test_upsert_and_list_daily_bars_in_chronological_order(self):
        bars = make_bars([100, 101, 99])
        self.assertEqual(self.store.upsert_market_price_bars(bars), 3)
        self.assertEqual(self.store.upsert_market_price_bars(bars), 3)
        rows = self.store.list_market_price_bars("nvda", provider="yfinance")
        self.assertEqual(len(rows), 3)
        self.assertEqual([item["close"] for item in rows], [100.0, 101.0, 99.0])
        self.assertEqual(self.store.list_market_price_providers("NVDA"), ["yfinance"])

    def test_price_bar_upsert_accepts_provider_restated_values(self):
        bars = make_bars([100, 101])
        self.store.upsert_market_price_bars(bars)
        updated = dict(bars[-1])
        updated["close"] = 102.0
        updated["high"] = 104.0
        updated["received_timestamp_ms"] += 1000
        self.store.upsert_market_price_bars([updated])
        rows = self.store.list_market_price_bars("NVDA", provider="yfinance")
        self.assertEqual(rows[-1]["close"], 102.0)
        self.assertEqual(rows[-1]["received_timestamp_ms"], updated["received_timestamp_ms"])

    def test_invalid_batches_are_rejected_before_persistence(self):
        bars = make_bars([100, 101])
        duplicate = dict(bars[0])
        with self.assertRaisesRegex(ValueError, "duplicate provider/ticker"):
            self.store.upsert_market_price_bars([bars[0], duplicate])
        invalid = dict(bars[0])
        invalid["close"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            self.store.upsert_market_price_bars([invalid])
        self.assertEqual(self.store.list_market_price_bars("NVDA"), [])


if __name__ == "__main__":
    unittest.main()
