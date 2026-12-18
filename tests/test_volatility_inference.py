import math
import unittest

from packages.quant.vol_inference import (
    _hac_mean_inference,
    _holm_adjust,
    _mincer_zarnowitz_diagnostics,
    _model_diebold_mariano_comparison,
    _normal_quantile,
    _normal_two_sided_p,
    build_statistical_volatility_inference,
)


BASE_MS = 1_735_689_600_000
DAY_MS = 86_400_000


def make_bars(count=130, *, provider="yfinance", ticker="NVDA"):
    bars = []
    previous = 100.0
    for index in range(count):
        close = 100.0 + index * 0.07 + (index % 5) * 0.13
        opening = previous
        bars.append({
            "provider": provider,
            "ticker": ticker,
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
        previous = close
    return bars


def make_research_inputs(*, count=40, horizon=3):
    bars = make_bars()
    outcomes = []
    baseline_items = []
    for index in range(count):
        bar_index = 5 + index * 2
        anchor = bars[bar_index]["timestamp_ms"]
        end = bars[bar_index + horizon]["timestamp_ms"]
        snapshot_id = f"snapshot-{index:03d}"
        implied = 0.22 + (index % 9) * 0.003
        realized = 0.18 + (index % 7) * 0.004
        outcomes.append({
            "snapshot_id": snapshot_id,
            "received_timestamp_ms": anchor - 60_000,
            "target_sessions": horizon,
            "status": "matured",
            "forward_anchor_timestamp_ms": anchor,
            "forward_end_timestamp_ms": end,
            "implied_volatility": implied,
            "realized_volatility": realized,
        })
        baseline_items.append({
            "snapshot_id": snapshot_id,
            "windows": {
                "20": {
                    "status": "available",
                    "value": 0.205 + (index % 5) * 0.006,
                },
                "60": {
                    "status": "available",
                    "value": 0.235 + (index % 6) * 0.004,
                },
            },
        })
    outcomes_data = {
        "ticker": "NVDA",
        "provider": "yfinance",
        "adjustment_basis": "auto_adjusted",
        "outcomes": outcomes,
    }
    baselines_data = {
        "ticker": "NVDA",
        "provider": "yfinance",
        "adjustment_basis": "auto_adjusted",
        "baselines": baseline_items,
    }
    return outcomes_data, baselines_data, bars


class TestNormalAndMultipleTestingUtilities(unittest.TestCase):
    def test_inverse_normal_and_two_sided_p_reference_values(self):
        self.assertAlmostEqual(_normal_quantile(0.975), 1.959963984540054, places=8)
        self.assertAlmostEqual(_normal_quantile(0.025), -1.959963984540054, places=8)
        self.assertAlmostEqual(_normal_two_sided_p(1.959963984540054), 0.05, places=8)

    def test_holm_step_down_matches_hand_calculation(self):
        raw = [0.01, 0.04, 0.03]
        adjusted = _holm_adjust(raw)
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_holm_preserves_original_order_and_caps_at_one(self):
        raw = [0.8, 0.001, 0.02, 0.4]
        adjusted = _holm_adjust(raw)
        self.assertEqual(len(adjusted), len(raw))
        self.assertAlmostEqual(adjusted[0], 0.8)
        self.assertAlmostEqual(adjusted[1], 0.004)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[3], 0.8)

    def test_normal_quantile_rejects_probability_boundaries(self):
        for value in (0.0, 1.0, -0.1, 1.1):
            with self.assertRaises(ValueError):
                _normal_quantile(value)


class TestHACReferenceCalculations(unittest.TestCase):
    def test_irregular_session_distance_hac_matches_hand_calculation(self):
        # Values [1, 2, 4] have mean 7/3 and centered values [-4/3, -1/3, 5/3].
        # At bandwidth 3, session distances are 1 and 2 with weights 2/3 and 1/3.
        # The resulting long-run variance is exactly 44/27.
        result = _hac_mean_inference(
            [1.0, 2.0, 4.0],
            [0, 1, 3],
            bandwidth_sessions=3,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(result["mean"], 7.0 / 3.0, places=12)
        self.assertAlmostEqual(result["long_run_variance"], 44.0 / 27.0, places=12)
        self.assertAlmostEqual(result["standard_error"], math.sqrt(44.0) / 9.0, places=12)
        self.assertAlmostEqual(
            result["statistic"],
            (7.0 / 3.0) / (math.sqrt(44.0) / 9.0),
            places=12,
        )
        self.assertEqual(len(result["confidence_interval"]), 2)

    def test_irregular_session_gap_is_not_compressed_to_row_distance(self):
        values = [1.0, 2.0, 4.0]
        observed = _hac_mean_inference(
            values, [0, 1, 3], bandwidth_sessions=3, confidence_level=0.95
        )
        compressed = _hac_mean_inference(
            values, [0, 1, 2], bandwidth_sessions=3, confidence_level=0.95
        )
        self.assertNotAlmostEqual(
            observed["long_run_variance"],
            compressed["long_run_variance"],
        )

    def test_zero_long_run_variance_is_unavailable(self):
        result = _hac_mean_inference(
            [2.0, 2.0, 2.0],
            [0, 1, 2],
            bandwidth_sessions=2,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "non_positive_hac_variance")
        self.assertIsNone(result.get("p_value"))

    def test_duplicate_or_invalid_session_origins_fail_closed(self):
        duplicate = _hac_mean_inference(
            [1.0, 2.0], [0, 0], bandwidth_sessions=2, confidence_level=0.95
        )
        invalid = _hac_mean_inference(
            [1.0, 2.0], [0, -1], bandwidth_sessions=2, confidence_level=0.95
        )
        self.assertEqual(duplicate["status"], "duplicate_session_origin")
        self.assertEqual(invalid["status"], "invalid_session_indices")


class TestMincerZarnowitzDiagnostics(unittest.TestCase):
    def test_ols_calibration_matches_hand_calculated_fixture(self):
        # x=[1,2,3,4], y=[4,4,8,8] gives alpha=2, beta=1.6 and R-squared=0.8.
        cohort = [
            {
                "implied_volatility": x,
                "realized_volatility": y,
                "market_session_index": index,
            }
            for index, (x, y) in enumerate(zip([1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 8.0, 8.0]))
        ]
        result = _mincer_zarnowitz_diagnostics(
            cohort,
            target_sessions=2,
            minimum_sample_count=4,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(result["alpha"], 2.0, places=12)
        self.assertAlmostEqual(result["beta"], 1.6, places=12)
        self.assertAlmostEqual(result["r_squared"], 0.8, places=12)
        self.assertAlmostEqual(result["covariance_matrix"][0][0], 0.32, places=10)
        self.assertAlmostEqual(result["covariance_matrix"][0][1], -0.108, places=10)
        self.assertAlmostEqual(result["covariance_matrix"][1][1], 0.0432, places=10)
        self.assertIsNotNone(result["coefficient_tests"]["alpha_equals_zero"]["p_value"])
        self.assertIsNotNone(result["joint_identity_test"]["p_value"])

    def test_constant_iv_is_reported_as_singular(self):
        cohort = [
            {
                "implied_volatility": 0.25,
                "realized_volatility": 0.20 + index * 0.001,
                "market_session_index": index,
            }
            for index in range(30)
        ]
        result = _mincer_zarnowitz_diagnostics(
            cohort,
            target_sessions=2,
            minimum_sample_count=30,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "singular_implied_volatility")
        self.assertIsNone(result["beta"])

    def test_underpowered_regression_is_unavailable(self):
        result = _mincer_zarnowitz_diagnostics(
            [{
                "implied_volatility": 0.2,
                "realized_volatility": 0.18,
                "market_session_index": 0,
            }],
            target_sessions=5,
            minimum_sample_count=30,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "insufficient_sample")


class TestStatisticalVolatilityInference(unittest.TestCase):
    def setUp(self):
        self.outcomes, self.baselines, self.bars = make_research_inputs()

    def test_builds_horizon_specific_calibration_and_dm_tests(self):
        result = build_statistical_volatility_inference(
            self.outcomes, self.baselines, self.bars
        )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["methodology_version"], "1.0")
        self.assertEqual(result["horizon_count"], 1)
        self.assertEqual(result["coverage"]["eligible_matured_candidate_count"], 40)
        self.assertEqual(result["coverage"]["excluded_outcome_count"], 0)
        horizon = result["horizons"][0]
        self.assertEqual(horizon["target_sessions"], 3)
        self.assertEqual(horizon["selected_origin_count"], 40)
        self.assertEqual(len(set(horizon["selected_forward_anchor_timestamps_ms"])), 40)
        self.assertEqual(horizon["calibration"]["status"], "available")
        self.assertEqual(len(horizon["forecast_comparisons"]), 4)
        for comparison in horizon["forecast_comparisons"]:
            self.assertEqual(comparison["status"], "available")
            self.assertEqual(comparison["sample_count"], 40)
            self.assertEqual(len(comparison["paired_snapshot_ids"]), 40)
            self.assertIsNotNone(comparison["holm_adjusted_p_value"])
        self.assertEqual(result["multiple_testing"]["family_size"], 4)

    def test_latest_snapshot_per_anchor_is_selected_without_baseline_substitution(self):
        outcomes = dict(self.outcomes)
        outcomes["outcomes"] = list(self.outcomes["outcomes"])
        baselines = dict(self.baselines)
        baselines["baselines"] = list(self.baselines["baselines"])
        original = outcomes["outcomes"][0]
        newer_id = "snapshot-newer-same-anchor"
        newer = dict(original)
        newer["snapshot_id"] = newer_id
        newer["received_timestamp_ms"] = original["received_timestamp_ms"] + 1
        outcomes["outcomes"].append(newer)
        baselines["baselines"].append({
            "snapshot_id": newer_id,
            "windows": {
                "20": {"status": "insufficient_history", "value": None},
                "60": {"status": "available", "value": 0.24},
            },
        })

        result = build_statistical_volatility_inference(outcomes, baselines, self.bars)
        horizon = result["horizons"][0]
        self.assertEqual(horizon["selected_origin_count"], 40)
        self.assertIn(newer_id, horizon["selected_snapshot_ids"])
        self.assertNotIn(original["snapshot_id"], horizon["selected_snapshot_ids"])
        self.assertEqual(result["coverage"]["eligible_matured_candidate_count"], 41)
        self.assertEqual(result["coverage"]["selected_origin_count"], 40)
        self.assertEqual(result["coverage"]["superseded_same_anchor_count"], 1)

        by_window = {
            item["benchmark_window_sessions"]: item
            for item in horizon["forecast_comparisons"]
            if item["loss"] == "absolute"
        }
        self.assertNotIn(newer_id, by_window[20]["paired_snapshot_ids"])
        self.assertIn(newer_id, by_window[20]["baseline_unavailable_snapshot_ids"])
        self.assertIn(newer_id, by_window[60]["paired_snapshot_ids"])

    def test_duplicate_forward_bar_timestamp_is_excluded(self):
        outcomes = dict(self.outcomes)
        outcomes["outcomes"] = [dict(item) for item in self.outcomes["outcomes"]]
        duplicated = self.bars[5]
        self.bars.append(dict(duplicated))
        result = build_statistical_volatility_inference(outcomes, self.baselines, self.bars)
        self.assertGreaterEqual(
            result["coverage"]["exclusions_by_reason"].get(
                "duplicate_forward_anchor_timestamp", 0
            ),
            1,
        )

    def test_forward_horizon_mismatch_is_excluded(self):
        outcomes = dict(self.outcomes)
        outcomes["outcomes"] = [dict(item) for item in self.outcomes["outcomes"]]
        outcomes["outcomes"][0]["forward_end_timestamp_ms"] += DAY_MS
        result = build_statistical_volatility_inference(outcomes, self.baselines, self.bars)
        self.assertEqual(
            result["coverage"]["exclusions_by_reason"]["forward_session_horizon_mismatch"],
            1,
        )

    def test_underpowered_cohort_returns_explicit_unavailable_statuses(self):
        outcomes = dict(self.outcomes)
        baselines = dict(self.baselines)
        outcomes["outcomes"] = self.outcomes["outcomes"][:5]
        baselines["baselines"] = self.baselines["baselines"][:5]
        result = build_statistical_volatility_inference(outcomes, baselines, self.bars)
        self.assertEqual(result["status"], "insufficient_data")
        horizon = result["horizons"][0]
        self.assertEqual(horizon["calibration"]["status"], "insufficient_sample")
        self.assertTrue(all(
            item["status"] == "insufficient_paired_sample"
            for item in horizon["forecast_comparisons"]
        ))

    def test_provider_and_adjustment_basis_mismatch_are_rejected(self):
        wrong_provider = [dict(item, provider="other") for item in self.bars]
        with self.assertRaisesRegex(ValueError, "different provider"):
            build_statistical_volatility_inference(
                self.outcomes, self.baselines, wrong_provider
            )
        wrong_basis = [dict(item, adjustment_basis="unadjusted") for item in self.bars]
        with self.assertRaisesRegex(ValueError, "adjustment basis"):
            build_statistical_volatility_inference(
                self.outcomes, self.baselines, wrong_basis
            )

    def test_invalid_configuration_fails_closed(self):
        for kwargs in (
            {"confidence_level": 0.5},
            {"significance_level": 0.0},
            {"min_sample_size": 10},
        ):
            with self.assertRaises(ValueError):
                build_statistical_volatility_inference(
                    self.outcomes, self.baselines, self.bars, **kwargs
                )


    def test_distinct_horizons_remain_separate_and_share_holm_family(self):
        outcomes = dict(self.outcomes)
        outcomes["outcomes"] = list(self.outcomes["outcomes"])
        baselines = dict(self.baselines)
        baselines["baselines"] = list(self.baselines["baselines"])
        for index in range(35):
            bar_index = 6 + index * 2
            anchor = self.bars[bar_index]["timestamp_ms"]
            end = self.bars[bar_index + 4]["timestamp_ms"]
            snapshot_id = f"long-horizon-{index:03d}"
            outcomes["outcomes"].append({
                "snapshot_id": snapshot_id,
                "received_timestamp_ms": anchor - 60_000,
                "target_sessions": 4,
                "status": "matured",
                "forward_anchor_timestamp_ms": anchor,
                "forward_end_timestamp_ms": end,
                "implied_volatility": 0.23 + (index % 8) * 0.003,
                "realized_volatility": 0.19 + (index % 6) * 0.004,
            })
            baselines["baselines"].append({
                "snapshot_id": snapshot_id,
                "windows": {
                    "20": {"status": "available", "value": 0.21 + (index % 5) * 0.005},
                    "60": {"status": "available", "value": 0.24 + (index % 7) * 0.003},
                },
            })

        result = build_statistical_volatility_inference(outcomes, baselines, self.bars)
        self.assertEqual(result["horizon_count"], 2)
        self.assertEqual(
            [item["target_sessions"] for item in result["horizons"]],
            [3, 4],
        )
        self.assertEqual(
            [item["selected_origin_count"] for item in result["horizons"]],
            [40, 35],
        )
        self.assertEqual(result["multiple_testing"]["family_size"], 8)


class TestModelForecastInference(unittest.TestCase):
    def test_model_dm_comparison_uses_paired_ids_and_model_minus_comparator_sign(self):
        cohort = [
            {
                "snapshot_id": f"pair-{index}",
                "market_session_index": session,
                "realized_volatility": target,
                "implied_volatility": implied,
                "baseline_windows": {
                    "20": {"status": "available", "value": baseline},
                    "60": {"status": "available", "value": baseline + 0.02},
                },
            }
            for index, (session, target, implied, baseline) in enumerate([
                (0, 0.20, 0.35, 0.30),
                (1, 0.25, 0.31, 0.29),
                (3, 0.22, 0.40, 0.34),
                (5, 0.30, 0.20, 0.25),
                (8, 0.24, 0.36, 0.32),
            ])
        ]
        model_records = {
            item["snapshot_id"]: {
                "models": {
                    "ewma": {
                        "status": "available",
                        "forecast_volatility": [0.21, 0.24, 0.23, 0.29, 0.25][index],
                    }
                }
            }
            for index, item in enumerate(cohort)
        }
        result = _model_diebold_mariano_comparison(
            cohort,
            model_records,
            model_name="ewma",
            comparison_against="implied_volatility",
            target_sessions=2,
            loss="absolute",
            minimum_sample_count=5,
            confidence_level=0.95,
        )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["paired_snapshot_ids"], [item["snapshot_id"] for item in cohort])
        self.assertLess(result["mean_loss_differential"], 0.0)
        self.assertIsNotNone(result["p_value"])
        self.assertEqual(result["hac_bandwidth_sessions"], 2)

    def test_model_tests_join_request_wide_holm_family(self):
        outcomes, baselines, bars = make_research_inputs(count=40, horizon=3)
        records = []
        for index, item in enumerate(outcomes["outcomes"]):
            ewma = 0.19 + (index % 9) * 0.002
            har = 0.21 + (index % 8) * 0.0025
            garch = 0.20 + (index % 10) * 0.0018
            gjr_garch = 0.205 + (index % 7) * 0.0021
            records.append({
                "snapshot_id": item["snapshot_id"],
                "models": {
                    "ewma": {
                        "status": "available",
                        "forecast_volatility": ewma,
                    },
                    "har_rv": {
                        "status": "available",
                        "forecast_volatility": har,
                    },
                    "garch": {
                        "status": "available",
                        "forecast_volatility": garch,
                    },
                    "gjr_garch": {
                        "status": "available",
                        "forecast_volatility": gjr_garch,
                    },
                },
            })
        model_forecasts = {
            "ticker": "NVDA",
            "provider": "yfinance",
            "adjustment_basis": "auto_adjusted",
            "horizons": [{
                "target_sessions": 3,
                "forecast_records": records,
            }],
        }
        result = build_statistical_volatility_inference(
            outcomes,
            baselines,
            bars,
            model_forecasts=model_forecasts,
        )
        horizon = result["horizons"][0]
        self.assertEqual(len(horizon["forecast_comparisons"]), 4)
        self.assertEqual(len(horizon["model_forecast_comparisons"]), 24)
        self.assertTrue(all(
            item["sample_count"] == 40
            for item in horizon["model_forecast_comparisons"]
        ))
        eligible = [
            item for item in (
                horizon["forecast_comparisons"]
                + horizon["model_forecast_comparisons"]
            )
            if item["status"] == "available"
        ]
        self.assertGreater(len(eligible), 0)
        self.assertTrue(all(item["holm_adjusted_p_value"] is not None for item in eligible))
        self.assertTrue(result["multiple_testing"]["includes_model_forecasts"])
        self.assertEqual(
            result["multiple_testing"]["family_size"],
            sum(item["status"] == "available" for item in (
                horizon["forecast_comparisons"]
                + horizon["model_forecast_comparisons"]
            )),
        )


if __name__ == "__main__":
    unittest.main()
