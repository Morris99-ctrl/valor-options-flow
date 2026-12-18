import math
import statistics
import unittest

from packages.quant.vol_evaluation import (
    build_iv_realized_evaluation,
    build_trailing_volatility_baselines,
)


BASE_MS = 1_704_067_200_000
DAY_MS = 86_400_000


def make_bars(closes, *, provider="yfinance", ticker="NVDA", start_ms=BASE_MS):
    bars = []
    previous = float(closes[0])
    for index, raw_close in enumerate(closes):
        close = float(raw_close)
        opening = previous
        bars.append({
            "provider": provider,
            "ticker": ticker,
            "interval": "1d",
            "timestamp_ms": start_ms + index * DAY_MS,
            "received_timestamp_ms": start_ms + index * DAY_MS + 1000,
            "open": opening,
            "high": max(opening, close) * 1.01,
            "low": min(opening, close) * 0.99,
            "close": close,
            "volume": 1000 + index,
            "adjustment_basis": "auto_adjusted",
        })
        previous = close
    return bars


def make_iv_history(observations):
    return {
        "ticker": "NVDA",
        "provider": "yfinance",
        "observations": observations,
    }


class TestTrailingVolatilityBaselines(unittest.TestCase):
    def test_20_and_60_session_baselines_use_n_plus_one_prior_closes(self):
        closes = [100.0 + index * 0.25 + (index % 5) * 0.1 for index in range(61)]
        bars = make_bars(closes)
        snapshot_ms = BASE_MS + 61 * DAY_MS
        history = make_iv_history([{
            "snapshot_id": "snapshot-1",
            "received_timestamp_ms": snapshot_ms,
            "reference": {"atm_iv": 0.30, "observed_dte": 30},
        }])

        result = build_trailing_volatility_baselines(history, bars)
        item = result["baselines"][0]
        self.assertEqual(result["baseline_windows"], [20, 60])
        self.assertEqual(item["status"], "available")

        returns = [
            math.log(closes[index] / closes[index - 1])
            for index in range(1, len(closes))
        ]
        for window in (20, 60):
            selected_returns = returns[-window:]
            expected = statistics.stdev(selected_returns) * math.sqrt(252.0)
            baseline = item["windows"][str(window)]
            self.assertEqual(baseline["status"], "available")
            self.assertEqual(baseline["return_count"], window)
            self.assertEqual(baseline["required_bars"], window + 1)
            self.assertAlmostEqual(baseline["value"], expected, places=12)
            self.assertEqual(
                baseline["last_bar_timestamp_ms"],
                bars[-1]["timestamp_ms"],
            )
            self.assertLess(
                baseline["last_bar_timestamp_ms"],
                snapshot_ms,
            )

    def test_same_session_daily_bar_is_excluded_before_candle_completion(self):
        bars = make_bars([100, 101, 103, 150])
        snapshot_ms = BASE_MS + 3 * DAY_MS + 12 * 60 * 60 * 1000
        history = make_iv_history([{
            "snapshot_id": "same-session",
            "received_timestamp_ms": snapshot_ms,
            "reference": {"atm_iv": 0.3, "observed_dte": 3},
        }])

        result = build_trailing_volatility_baselines(history, bars, windows=(2,))
        baseline = result["baselines"][0]["windows"]["2"]
        expected = statistics.stdev([
            math.log(101 / 100),
            math.log(103 / 101),
        ]) * math.sqrt(252.0)

        self.assertEqual(baseline["status"], "available")
        self.assertEqual(baseline["last_bar_timestamp_ms"], bars[2]["timestamp_ms"])
        self.assertLessEqual(
            baseline["last_bar_timestamp_ms"] + DAY_MS,
            snapshot_ms,
        )
        self.assertAlmostEqual(baseline["value"], expected, places=12)

    def test_snapshot_timestamp_is_an_exclusive_cutoff(self):
        bars = make_bars([100, 101, 103, 150])
        snapshot_ms = BASE_MS + 3 * DAY_MS
        history = make_iv_history([{
            "snapshot_id": "cutoff",
            "received_timestamp_ms": snapshot_ms,
            "reference": {"atm_iv": 0.3, "observed_dte": 3},
        }])

        result = build_trailing_volatility_baselines(history, bars, windows=(2,))
        baseline = result["baselines"][0]["windows"]["2"]
        expected = statistics.stdev([
            math.log(101 / 100),
            math.log(103 / 101),
        ]) * math.sqrt(252.0)

        self.assertEqual(baseline["status"], "available")
        self.assertEqual(baseline["last_bar_timestamp_ms"], BASE_MS + 2 * DAY_MS)
        self.assertEqual(baseline["timestamp_cutoff_exclusive_ms"], snapshot_ms)
        self.assertAlmostEqual(baseline["value"], expected, places=12)

    def test_duplicate_timestamp_breaks_pre_snapshot_history(self):
        bars = make_bars([100, 101, 102, 103, 104])
        duplicate = dict(bars[2])
        snapshot_ms = BASE_MS + 5 * DAY_MS

        result = build_trailing_volatility_baselines(
            make_iv_history([{
                "snapshot_id": "duplicate",
                "received_timestamp_ms": snapshot_ms,
                "reference": {"atm_iv": 0.3, "observed_dte": 3},
            }]),
            bars + [duplicate],
            windows=(2,),
        )
        baseline = result["baselines"][0]["windows"]["2"]
        self.assertEqual(baseline["status"], "insufficient_history")
        self.assertEqual(baseline["duplicate_timestamp_count"], 1)
        self.assertEqual(baseline["available_contiguous_bars"], 2)
        self.assertIsNone(baseline["value"])

    def test_calendar_gap_breaks_pre_snapshot_history(self):
        first = make_bars([100, 101])
        later = make_bars([103, 104], start_ms=BASE_MS + 12 * DAY_MS)
        snapshot_ms = BASE_MS + 15 * DAY_MS

        result = build_trailing_volatility_baselines(
            make_iv_history([{
                "snapshot_id": "gap",
                "received_timestamp_ms": snapshot_ms,
                "reference": {"atm_iv": 0.3, "observed_dte": 3},
            }]),
            first + later,
            windows=(2,),
        )
        baseline = result["baselines"][0]["windows"]["2"]
        self.assertEqual(baseline["status"], "insufficient_history")
        self.assertEqual(baseline["calendar_gap_count"], 1)
        self.assertEqual(baseline["available_contiguous_bars"], 2)

    def test_provider_and_adjustment_basis_mixing_are_rejected(self):
        bars = make_bars([100, 101, 102])
        mixed_provider = dict(bars[-1])
        mixed_provider["timestamp_ms"] += DAY_MS
        mixed_provider["provider"] = "another-provider"
        history = make_iv_history([{
            "snapshot_id": "mixed",
            "received_timestamp_ms": BASE_MS + 5 * DAY_MS,
            "reference": {"atm_iv": 0.3, "observed_dte": 3},
        }])
        with self.assertRaisesRegex(ValueError, "different provider"):
            build_trailing_volatility_baselines(history, bars + [mixed_provider])

        wrong_ticker = [dict(item, ticker="SPY") for item in bars]
        with self.assertRaisesRegex(ValueError, "different ticker"):
            build_trailing_volatility_baselines(history, wrong_ticker)

        mixed_basis = dict(bars[-1])
        mixed_basis["timestamp_ms"] += 2 * DAY_MS
        mixed_basis["adjustment_basis"] = "unadjusted"
        with self.assertRaisesRegex(ValueError, "mixed ticker, provider, or adjustment basis"):
            build_trailing_volatility_baselines(history, bars + [mixed_basis])

    def test_insufficient_history_is_null_not_zero(self):
        history = make_iv_history([{
            "snapshot_id": "short",
            "received_timestamp_ms": BASE_MS + 3 * DAY_MS,
            "reference": {"atm_iv": 0.3, "observed_dte": 3},
        }])
        result = build_trailing_volatility_baselines(
            history,
            make_bars([100, 101, 102]),
            windows=(20, 60),
        )
        item = result["baselines"][0]
        self.assertEqual(item["status"], "insufficient_history")
        self.assertIsNone(item["windows"]["20"]["value"])
        self.assertIsNone(item["windows"]["60"]["value"])


class TestForwardVolatilityEvaluation(unittest.TestCase):
    def setUp(self):
        self.outcomes = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "outcomes": [
                {
                    "snapshot_id": "a",
                    "target_sessions": 5,
                    "status": "matured",
                    "implied_volatility": 0.30,
                    "realized_volatility": 0.20,
                },
                {
                    "snapshot_id": "b",
                    "target_sessions": 5,
                    "status": "matured",
                    "implied_volatility": 0.40,
                    "realized_volatility": 0.30,
                },
                {
                    "snapshot_id": "c",
                    "target_sessions": 5,
                    "status": "pending",
                    "implied_volatility": 0.35,
                    "realized_volatility": None,
                },
                {
                    "snapshot_id": "d",
                    "target_sessions": 5,
                    "status": "unavailable_data_quality",
                    "implied_volatility": 0.35,
                    "realized_volatility": None,
                },
                {
                    "snapshot_id": "e",
                    "target_sessions": 10,
                    "status": "matured",
                    "implied_volatility": 0.50,
                    "realized_volatility": 0.40,
                },
            ],
        }
        self.baselines = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "baselines": [
                {
                    "snapshot_id": "a",
                    "windows": {
                        "20": {"status": "available", "value": 0.25},
                        "60": {"status": "available", "value": 0.21},
                    },
                },
                {
                    "snapshot_id": "b",
                    "windows": {
                        "20": {"status": "insufficient_history", "value": None},
                        "60": {"status": "available", "value": 0.31},
                    },
                },
                {
                    "snapshot_id": "e",
                    "windows": {
                        "20": {"status": "available", "value": 0.45},
                        "60": {"status": "available", "value": 0.38},
                    },
                },
            ],
        }

    def test_metrics_are_correct_and_horizons_are_never_pooled(self):
        result = build_iv_realized_evaluation(self.outcomes, self.baselines)
        self.assertEqual(result["status"], "available")
        self.assertIsNone(result["pooled_metrics"])
        self.assertEqual([item["target_sessions"] for item in result["horizons"]], [5, 10])

        five = result["horizons"][0]
        metrics = five["iv_metrics"]
        self.assertEqual(five["total_count"], 4)
        self.assertEqual(five["matured_count"], 2)
        self.assertEqual(five["pending_count"], 1)
        self.assertEqual(five["unavailable_data_quality_count"], 1)
        self.assertEqual(five["eligible_matured_count"], 2)
        self.assertAlmostEqual(metrics["bias"], 0.10)
        self.assertAlmostEqual(metrics["mae"], 0.10)
        self.assertAlmostEqual(metrics["rmse"], 0.10)
        self.assertAlmostEqual(metrics["median_absolute_error"], 0.10)
        self.assertAlmostEqual(metrics["bias_pct_points"], 10.0)
        self.assertAlmostEqual(
            metrics["annualized_variance_error"]["bias"],
            0.06,
        )

        ten = result["horizons"][1]
        self.assertEqual(ten["total_count"], 1)
        self.assertEqual(ten["eligible_matured_count"], 1)
        self.assertAlmostEqual(ten["iv_metrics"]["bias"], 0.10)

    def test_benchmark_comparisons_use_identical_paired_samples(self):
        result = build_iv_realized_evaluation(self.outcomes, self.baselines)
        five = result["horizons"][0]
        twenty = five["paired_benchmarks"]["20"]
        sixty = five["paired_benchmarks"]["60"]

        self.assertEqual(twenty["paired_count"], 1)
        self.assertEqual(twenty["paired_snapshot_ids"], ["a"])
        self.assertEqual(twenty["baseline_unavailable_count"], 1)
        self.assertEqual(twenty["baseline_unavailable_snapshot_ids"], ["b"])
        self.assertAlmostEqual(twenty["iv_metrics_on_paired_sample"]["rmse"], 0.10)
        self.assertAlmostEqual(twenty["baseline_metrics_on_paired_sample"]["rmse"], 0.05)
        self.assertAlmostEqual(twenty["iv_rmse_improvement_over_baseline"], -1.0)

        self.assertEqual(sixty["paired_count"], 2)
        self.assertEqual(sixty["paired_snapshot_ids"], ["a", "b"])
        self.assertEqual(sixty["baseline_unavailable_count"], 0)
        self.assertAlmostEqual(sixty["iv_metrics_on_paired_sample"]["rmse"], 0.10)
        self.assertAlmostEqual(sixty["baseline_metrics_on_paired_sample"]["rmse"], 0.01)
        self.assertAlmostEqual(sixty["iv_rmse_improvement_over_baseline"], -9.0)

    def test_pending_and_data_quality_outcomes_never_enter_error_metrics(self):
        result = build_iv_realized_evaluation(self.outcomes, self.baselines)
        five = result["horizons"][0]
        self.assertEqual(five["iv_metrics"]["sample_count"], 2)
        self.assertEqual(five["scoring_excluded_matured_count"], 0)

    def test_provider_mismatch_is_rejected(self):
        mismatched = dict(self.baselines)
        mismatched["provider"] = "another-provider"
        with self.assertRaisesRegex(ValueError, "same ticker and provider"):
            build_iv_realized_evaluation(self.outcomes, mismatched)

    def test_non_finite_matured_values_are_counted_but_not_scored(self):
        outcomes = {
            **self.outcomes,
            "outcomes": self.outcomes["outcomes"] + [{
                "snapshot_id": "invalid",
                "target_sessions": 5,
                "status": "matured",
                "implied_volatility": float("nan"),
                "realized_volatility": 0.25,
            }],
        }
        result = build_iv_realized_evaluation(outcomes, self.baselines)
        five = result["horizons"][0]
        self.assertEqual(five["matured_count"], 3)
        self.assertEqual(five["eligible_matured_count"], 2)
        self.assertEqual(five["scoring_excluded_matured_count"], 1)
        self.assertEqual(result["coverage"]["matured_count"], 4)
        self.assertEqual(result["coverage"]["pending_count"], 1)
        self.assertEqual(result["coverage"]["unavailable_data_quality_count"], 1)
        self.assertEqual(five["paired_benchmarks"]["20"]["paired_count"], 1)

    def test_zero_baseline_rmse_does_not_produce_infinite_improvement(self):
        outcomes = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "outcomes": [{
                "snapshot_id": "zero",
                "target_sessions": 5,
                "status": "matured",
                "implied_volatility": 0.30,
                "realized_volatility": 0.20,
            }],
        }
        baselines = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "baselines": [{
                "snapshot_id": "zero",
                "windows": {
                    "20": {"status": "available", "value": 0.20},
                    "60": {"status": "available", "value": 0.20},
                },
            }],
        }
        result = build_iv_realized_evaluation(outcomes, baselines)
        benchmark = result["horizons"][0]["paired_benchmarks"]["20"]
        self.assertEqual(benchmark["status"], "zero_baseline_rmse")
        self.assertIsNone(benchmark["iv_rmse_improvement_over_baseline"])


if __name__ == "__main__":
    unittest.main()
