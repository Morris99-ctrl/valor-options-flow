import math
import statistics
import unittest

from packages.quant.vol_models import (
    DEFAULT_EWMA_LAMBDA,
    _features_at_origin,
    _fit_har_rv,
    build_model_forecast_evaluation,
    build_walk_forward_volatility_models,
)


BASE_MS = 1_704_067_200_000
DAY_MS = 86_400_000


def make_bars(count):
    bars = []
    close = 100.0
    for index in range(count):
        if index:
            daily_return = (
                0.0012 * math.sin(index * 0.37)
                + 0.0007 * math.cos(index * 0.13)
                + 0.0003 * ((index % 7) - 3)
            )
            close *= math.exp(daily_return)
        opening = close / 1.001
        bars.append({
            "provider": "yfinance",
            "ticker": "NVDA",
            "interval": "1d",
            "timestamp_ms": BASE_MS + index * DAY_MS,
            "received_timestamp_ms": BASE_MS + index * DAY_MS + 1000,
            "open": opening,
            "high": max(opening, close) * 1.01,
            "low": min(opening, close) * 0.99,
            "close": close,
            "volume": 1000 + index,
            "adjustment_basis": "auto_adjusted",
        })
    return bars


def make_walk_forward_outcomes(bars, *, horizon=5, first_origin=30, last_origin=380):
    outcomes = []
    for index in range(first_origin, last_origin + 1):
        # This timestamp is after the close-completion guard for bar[index],
        # and before the forward anchor at index + 2.
        received = bars[index]["timestamp_ms"] + DAY_MS + DAY_MS // 2
        anchor_index = index + 2
        end_index = anchor_index + horizon
        selected = bars[anchor_index:end_index + 1]
        returns = [
            math.log(selected[offset]["close"] / selected[offset - 1]["close"])
            for offset in range(1, len(selected))
        ]
        realized = statistics.stdev(returns) * math.sqrt(252.0)
        outcomes.append({
            "snapshot_id": f"snap-{index:04d}",
            "received_timestamp_ms": received,
            "forward_anchor_timestamp_ms": bars[anchor_index]["timestamp_ms"],
            "forward_end_timestamp_ms": bars[end_index]["timestamp_ms"],
            "target_sessions": horizon,
            "implied_volatility": 0.20 + (index % 13) * 0.002,
            "realized_volatility": realized,
            "status": "matured",
        })
    return {
        "ticker": "NVDA",
        "provider": "yfinance",
        "adjustment_basis": "auto_adjusted",
        "outcomes": outcomes,
    }


class TestEWMAFeatures(unittest.TestCase):
    def test_features_and_ewma_match_independent_calculation(self):
        bars = make_bars(40)
        origin = BASE_MS + 39 * DAY_MS + DAY_MS // 2
        result = _features_at_origin(bars, origin, 252.0)
        self.assertEqual(result["status"], "available")

        completed = [
            item for item in bars
            if item["timestamp_ms"] + DAY_MS <= origin
        ]
        returns = [
            math.log(completed[index]["close"] / completed[index - 1]["close"])
            for index in range(1, len(completed))
        ]
        squares = [value * value for value in returns]
        self.assertAlmostEqual(
            result["features"]["rv_1d_variance"],
            squares[-1] * 252.0,
            places=12,
        )
        self.assertAlmostEqual(
            result["features"]["rv_5d_variance"],
            statistics.fmean(squares[-5:]) * 252.0,
            places=12,
        )
        self.assertAlmostEqual(
            result["features"]["rv_22d_variance"],
            statistics.fmean(squares[-22:]) * 252.0,
            places=12,
        )

        expected_daily = statistics.fmean(squares[:22])
        for value in squares[22:]:
            expected_daily = (
                DEFAULT_EWMA_LAMBDA * expected_daily
                + (1.0 - DEFAULT_EWMA_LAMBDA) * value
            )
        self.assertAlmostEqual(
            result["ewma_annualized_variance"],
            expected_daily * 252.0,
            places=12,
        )

    def test_incomplete_daily_bar_is_excluded(self):
        bars = make_bars(30)
        origin = bars[-1]["timestamp_ms"] + DAY_MS - 1
        result = _features_at_origin(bars, origin, 252.0)
        completed_count = sum(
            item["timestamp_ms"] + DAY_MS <= origin for item in bars
        )
        self.assertEqual(
            result["latest_completed_bar_timestamp_ms"],
            bars[completed_count - 1]["timestamp_ms"],
        )


class TestHARRVFit(unittest.TestCase):
    def test_coefficients_and_prediction_match_known_linear_fixture(self):
        rows = []
        for index in range(300):
            x1 = 0.01 + (index % 17) * 0.001 + (index // 17) * 0.0001
            x5 = 0.02 + (index % 13) * 0.0017 + (index // 13) * 0.0002
            x22 = 0.03 + (index % 11) * 0.0023 + (index // 11) * 0.0003
            target = 0.2 + 0.5 * x1 + 0.3 * x5 + 0.2 * x22
            rows.append({
                "snapshot_id": f"train-{index}",
                "received_timestamp_ms": index,
                "features": {
                    "rv_1d_variance": x1,
                    "rv_5d_variance": x5,
                    "rv_22d_variance": x22,
                },
                "target_variance": target,
            })
        current = {
            "rv_1d_variance": 0.04,
            "rv_5d_variance": 0.05,
            "rv_22d_variance": 0.06,
        }
        result = _fit_har_rv(
            rows,
            minimum_training_observations=252,
            features=current,
        )
        expected = 0.2 + 0.5 * 0.04 + 0.3 * 0.05 + 0.2 * 0.06
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["training_sample_count"], 300)
        self.assertAlmostEqual(result["coefficients"]["intercept"], 0.2, places=8)
        self.assertAlmostEqual(result["coefficients"]["rv_1d_variance"], 0.5, places=7)
        self.assertAlmostEqual(result["coefficients"]["rv_5d_variance"], 0.3, places=7)
        self.assertAlmostEqual(result["coefficients"]["rv_22d_variance"], 0.2, places=7)
        self.assertAlmostEqual(result["forecast_variance"], expected, places=8)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=10)

    def test_insufficient_training_history_does_not_fit(self):
        result = _fit_har_rv(
            [],
            minimum_training_observations=252,
            features={
                "rv_1d_variance": 0.02,
                "rv_5d_variance": 0.03,
                "rv_22d_variance": 0.04,
            },
        )
        self.assertEqual(result["status"], "insufficient_training_history")
        self.assertIsNone(result["forecast_variance"])

    def test_constant_feature_is_rejected_as_singular(self):
        rows = [{
            "snapshot_id": str(index),
            "received_timestamp_ms": index,
            "features": {
                "rv_1d_variance": 0.01,
                "rv_5d_variance": 0.02,
                "rv_22d_variance": 0.03,
            },
            "target_variance": 0.04 + index * 1e-5,
        } for index in range(260)]
        result = _fit_har_rv(
            rows,
            minimum_training_observations=252,
            features={
                "rv_1d_variance": 0.01,
                "rv_5d_variance": 0.02,
                "rv_22d_variance": 0.03,
            },
        )
        self.assertEqual(result["status"], "singular_training_features")
        self.assertIsNone(result["forecast_variance"])


class TestWalkForwardForecasts(unittest.TestCase):
    def setUp(self):
        self.bars = make_bars(420)
        self.outcomes = make_walk_forward_outcomes(self.bars)

    def test_har_models_become_available_only_after_252_matured_labels(self):
        result = build_walk_forward_volatility_models(self.outcomes, self.bars)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["har_rv"]["minimum_training_observations"], 252)
        horizon = result["horizons"][0]
        available = [
            item for item in horizon["forecast_records"]
            if item["models"]["har_rv"]["status"] == "available"
        ]
        self.assertGreater(len(available), 0)
        for item in available:
            har = item["models"]["har_rv"]
            self.assertGreaterEqual(har["training_sample_count"], 252)
            self.assertLessEqual(
                har["training_latest_label_available_timestamp_ms"],
                item["received_timestamp_ms"],
            )
            self.assertGreaterEqual(
                item["feature_cutoff_timestamp_ms"],
                item["latest_completed_bar_timestamp_ms"] + DAY_MS,
            )
            self.assertGreaterEqual(har["forecast_variance"], 0.0)

    def test_future_price_changes_do_not_change_prior_forecasts(self):
        baseline = build_walk_forward_volatility_models(self.outcomes, self.bars)
        target_id = next(
            item["snapshot_id"]
            for item in baseline["horizons"][0]["forecast_records"]
            if item["models"]["har_rv"]["status"] == "available"
        )
        target_record = next(
            item for item in baseline["horizons"][0]["forecast_records"]
            if item["snapshot_id"] == target_id
        )

        changed_bars = [dict(item) for item in self.bars]
        cutoff = target_record["received_timestamp_ms"]
        for item in changed_bars:
            if item["timestamp_ms"] > cutoff:
                item["open"] *= 1.7
                item["high"] *= 1.7
                item["low"] *= 1.7
                item["close"] *= 1.7

        changed = build_walk_forward_volatility_models(self.outcomes, changed_bars)
        changed_record = next(
            item for item in changed["horizons"][0]["forecast_records"]
            if item["snapshot_id"] == target_id
        )
        self.assertAlmostEqual(
            target_record["models"]["ewma"]["forecast_variance"],
            changed_record["models"]["ewma"]["forecast_variance"],
            places=12,
        )
        self.assertAlmostEqual(
            target_record["models"]["har_rv"]["forecast_variance"],
            changed_record["models"]["har_rv"]["forecast_variance"],
            places=10,
        )

    def test_same_anchor_candidates_select_latest_snapshot(self):
        outcomes = dict(self.outcomes)
        first = dict(outcomes["outcomes"][100])
        later = dict(first)
        later["snapshot_id"] = "later-snapshot"
        later["received_timestamp_ms"] += 1000
        outcomes["outcomes"] = outcomes["outcomes"][:101] + [later] + outcomes["outcomes"][101:]
        result = build_walk_forward_volatility_models(outcomes, self.bars)
        records = result["horizons"][0]["forecast_records"]
        self.assertNotIn(first["snapshot_id"], [item["snapshot_id"] for item in records])
        self.assertIn("later-snapshot", [item["snapshot_id"] for item in records])
        self.assertEqual(result["coverage"]["superseded_same_anchor_count"], 1)

    def test_distinct_horizons_are_kept_separate(self):
        other = []
        for row in self.outcomes["outcomes"]:
            other_row = dict(row)
            other_row["snapshot_id"] = "h21-" + row["snapshot_id"]
            other_row["target_sessions"] = 10
            other_row["forward_end_timestamp_ms"] = (
                other_row["forward_anchor_timestamp_ms"] + 10 * DAY_MS
            )
            other_row["realized_volatility"] *= 1.05
            other.append(other_row)
        outcomes = dict(self.outcomes)
        outcomes["outcomes"] = self.outcomes["outcomes"] + other
        result = build_walk_forward_volatility_models(outcomes, self.bars)
        self.assertEqual(
            [item["target_sessions"] for item in result["horizons"]],
            [5, 10],
        )

    def test_current_pending_origin_without_forward_bar_still_gets_forecasts(self):
        outcomes = dict(self.outcomes)
        received = self.bars[-1]["timestamp_ms"] + 2 * DAY_MS
        outcomes["outcomes"] = outcomes["outcomes"] + [{
            "snapshot_id": "current-pending",
            "received_timestamp_ms": received,
            "forward_anchor_timestamp_ms": None,
            "forward_end_timestamp_ms": None,
            "target_sessions": 5,
            "implied_volatility": 0.28,
            "realized_volatility": None,
            "status": "pending",
        }]
        result = build_walk_forward_volatility_models(outcomes, self.bars)
        pending = next(
            item for item in result["horizons"][0]["forecast_records"]
            if item["snapshot_id"] == "current-pending"
        )
        self.assertIsNone(pending["forward_anchor_timestamp_ms"])
        self.assertEqual(pending["outcome_status"], "pending")
        self.assertEqual(pending["models"]["ewma"]["status"], "available")
        self.assertEqual(pending["models"]["har_rv"]["status"], "available")
        self.assertGreaterEqual(
            pending["models"]["har_rv"]["training_sample_count"],
            252,
        )

    def test_garch_walk_forward_forecasts_use_completed_returns_and_exact_horizon(self):
        bars = make_bars(530)
        outcomes = make_walk_forward_outcomes(
            bars,
            first_origin=500,
            last_origin=505,
        )

        result = build_walk_forward_volatility_models(outcomes, bars)
        horizon = result["horizons"][0]
        self.assertEqual(horizon["garch_available_count"], 6)
        self.assertEqual(result["garch11"]["minimum_observations"], 500)
        self.assertEqual(horizon["gjr_garch_available_count"], 6)
        self.assertEqual(result["gjr_garch11"]["minimum_observations"], 500)

        for record in horizon["forecast_records"]:
            garch = record["models"]["garch"]
            self.assertEqual(garch["status"], "available")
            self.assertEqual(
                garch["forecast_horizon_sessions"],
                record["target_sessions"],
            )
            self.assertGreaterEqual(garch["estimation_sample_count"], 500)
            self.assertLessEqual(
                garch["estimation_sample_count"],
                garch["maximum_estimation_observations"],
            )
            self.assertLess(garch["persistence"], 1.0)
            self.assertGreater(garch["forecast_variance"], 0.0)
            self.assertGreater(garch["forecast_volatility"], 0.0)

            gjr = record["models"]["gjr_garch"]
            self.assertEqual(gjr["status"], "available")
            self.assertEqual(gjr["forecast_horizon_sessions"], record["target_sessions"])
            self.assertGreaterEqual(gjr["estimation_sample_count"], 500)
            self.assertLessEqual(
                gjr["estimation_sample_count"],
                gjr["maximum_estimation_observations"],
            )
            self.assertGreater(gjr["gamma"], 0.0)
            self.assertAlmostEqual(
                gjr["persistence"],
                gjr["alpha"] + gjr["beta"] + 0.5 * gjr["gamma"],
                places=12,
            )
            self.assertGreater(gjr["forecast_variance"], 0.0)

        baselines = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "adjustment_basis": "auto_adjusted",
            "baselines": [{
                "snapshot_id": item["snapshot_id"],
                "windows": {
                    "20": {"status": "available", "value": 0.25},
                    "60": {"status": "available", "value": 0.30},
                },
            } for item in outcomes["outcomes"]],
        }
        evaluation = build_model_forecast_evaluation(outcomes, baselines, result)
        gjr_metrics = evaluation["horizons"][0]["models"]["gjr_garch"]
        self.assertEqual(gjr_metrics["matured_forecast_count"], 6)
        self.assertEqual(
            gjr_metrics["paired_snapshot_ids"],
            [item["snapshot_id"] for item in outcomes["outcomes"]],
        )

    def test_future_price_changes_do_not_change_prior_garch_forecasts(self):
        bars = make_bars(530)
        outcomes = make_walk_forward_outcomes(
            bars,
            first_origin=500,
            last_origin=500,
        )
        baseline = build_walk_forward_volatility_models(outcomes, bars)
        baseline_garch = baseline["horizons"][0]["forecast_records"][0]["models"]["garch"]
        baseline_gjr = baseline["horizons"][0]["forecast_records"][0]["models"]["gjr_garch"]
        self.assertEqual(baseline_garch["status"], "available")
        self.assertEqual(baseline_gjr["status"], "available")

        changed_bars = [dict(item) for item in bars]
        cutoff = outcomes["outcomes"][0]["received_timestamp_ms"]
        for item in changed_bars:
            if item["timestamp_ms"] > cutoff:
                item["open"] *= 1.7
                item["high"] *= 1.7
                item["low"] *= 1.7
                item["close"] *= 1.7

        changed = build_walk_forward_volatility_models(outcomes, changed_bars)
        changed_garch = changed["horizons"][0]["forecast_records"][0]["models"]["garch"]
        changed_gjr = changed["horizons"][0]["forecast_records"][0]["models"]["gjr_garch"]
        self.assertEqual(changed_garch["status"], "available")
        self.assertEqual(changed_gjr["status"], "available")
        for field in (
            "alpha",
            "beta",
            "persistence",
            "one_step_conditional_daily_variance",
            "forecast_variance",
            "forecast_volatility",
        ):
            self.assertAlmostEqual(
                baseline_garch[field],
                changed_garch[field],
                places=12,
            )
        for field in (
            "alpha",
            "gamma",
            "beta",
            "persistence",
            "one_step_conditional_daily_variance",
            "forecast_variance",
            "forecast_volatility",
        ):
            self.assertAlmostEqual(
                baseline_gjr[field],
                changed_gjr[field],
                places=12,
            )

    def test_provider_mismatch_is_rejected(self):
        bad_bars = [dict(item, provider="other") for item in self.bars]
        with self.assertRaisesRegex(ValueError, "different provider than requested"):
            build_walk_forward_volatility_models(self.outcomes, bad_bars)

    def test_adjustment_basis_mixing_is_rejected(self):
        bad_bars = [dict(item) for item in self.bars]
        bad_bars[-1]["adjustment_basis"] = "unadjusted"
        with self.assertRaisesRegex(ValueError, "mixed ticker, provider, or adjustment basis"):
            build_walk_forward_volatility_models(self.outcomes, bad_bars)

    def test_model_evaluation_uses_only_matured_forecast_ids(self):
        forecasts = build_walk_forward_volatility_models(self.outcomes, self.bars)
        baselines = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "adjustment_basis": "auto_adjusted",
            "baselines": [{
                "snapshot_id": item["snapshot_id"],
                "windows": {
                    "20": {"status": "available", "value": 0.25},
                    "60": {"status": "available", "value": 0.30},
                },
            } for item in self.outcomes["outcomes"]],
        }
        result = build_model_forecast_evaluation(self.outcomes, baselines, forecasts)
        self.assertEqual(result["status"], "available")
        har = result["horizons"][0]["models"]["har_rv"]
        self.assertEqual(
            har["out_of_sample_metrics"]["annualized_variance_error"]["sample_count"],
            har["matured_forecast_count"],
        )
        self.assertEqual(
            har["matured_forecast_count"],
            len(har["paired_snapshot_ids"]),
        )
        self.assertEqual(
            har["trailing_rv_comparisons"]["20"]["paired_snapshot_ids"],
            har["paired_snapshot_ids"],
        )


if __name__ == "__main__":
    unittest.main()
