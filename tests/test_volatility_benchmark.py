import unittest

from scripts.benchmark_volatility_models import (
    build_synthetic_inputs,
    summarize_model_result,
)


class TestSyntheticBenchmarkInputs(unittest.TestCase):
    def test_generated_workload_has_complete_point_in_time_origins(self):
        outcomes, bars = build_synthetic_inputs(
            3,
            horizon=5,
            history_prefix=1000,
        )
        rows = outcomes["outcomes"]

        self.assertEqual(len(rows), 3)
        self.assertEqual(len(bars), 1000 + 3 + 5 + 2)
        self.assertEqual(outcomes["provider"], "benchmark_synthetic")
        self.assertEqual(outcomes["adjustment_basis"], "unadjusted")

        for row in rows:
            self.assertEqual(row["status"], "matured")
            self.assertLess(
                row["received_timestamp_ms"],
                row["forward_anchor_timestamp_ms"],
            )
            self.assertEqual(
                (row["forward_end_timestamp_ms"] - row["forward_anchor_timestamp_ms"])
                // 86_400_000,
                5,
            )
            self.assertGreater(row["realized_volatility"], 0.0)

    def test_generation_is_deterministic(self):
        first = build_synthetic_inputs(2, horizon=7, history_prefix=1000)
        second = build_synthetic_inputs(2, horizon=7, history_prefix=1000)
        self.assertEqual(first, second)

    def test_origin_horizon_and_history_bounds_are_validated(self):
        invalid_calls = (
            lambda: build_synthetic_inputs(0),
            lambda: build_synthetic_inputs(2001),
            lambda: build_synthetic_inputs(True),
            lambda: build_synthetic_inputs(1, horizon=1),
            lambda: build_synthetic_inputs(1, horizon=253),
            lambda: build_synthetic_inputs(1, history_prefix=999),
        )
        for call in invalid_calls:
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()


class TestBenchmarkSummary(unittest.TestCase):
    def test_summary_counts_each_model_status_without_timing_thresholds(self):
        result = {
            "status": "available",
            "methodology_version": "1.2",
            "horizons": [{
                "candidate_origin_count": 3,
                "selected_origin_count": 2,
                "forecast_records": [
                    {"models": {
                        "ewma": {"status": "available"},
                        "har_rv": {"status": "insufficient_training_history"},
                        "garch": {
                            "status": "available",
                            "optimizer_iterations": 100,
                            "optimizer_evaluations": 300,
                            "residual_diagnostics": {
                                "status": "available",
                                "sample_count": 1000,
                                "moments": {
                                    "mean": 0.01,
                                    "variance": 0.99,
                                    "skewness": -0.1,
                                    "excess_kurtosis": 0.2,
                                },
                                "ljung_box_standardized": {
                                    "status": "available",
                                    "q_statistic": 12.0,
                                    "p_value": 0.28,
                                    "lag_count": 10,
                                },
                                "ljung_box_squared": {
                                    "status": "available",
                                    "q_statistic": 31.0,
                                    "p_value": 0.0006,
                                    "lag_count": 10,
                                },
                            },
                        },
                        "gjr_garch": {
                            "status": "optimizer_not_converged",
                            "optimizer_iterations": 200,
                            "optimizer_evaluations": 800,
                            "optimizer_final_coordinate_spread": 0.01,
                            "optimizer_final_objective_spread": 0.003,
                            "optimizer_final_spreads_within_tolerance": False,
                        },
                    }},
                    {"models": {
                        "ewma": {"status": "available"},
                        "har_rv": {"status": "available"},
                        "garch": {
                            "status": "available",
                            "optimizer_iterations": 120,
                            "optimizer_evaluations": 400,
                            "residual_diagnostics": {
                                "status": "available",
                                "sample_count": 1000,
                                "moments": {
                                    "mean": -0.02,
                                    "variance": 1.01,
                                    "skewness": 0.15,
                                    "excess_kurtosis": 0.4,
                                },
                                "ljung_box_standardized": {
                                    "status": "available",
                                    "q_statistic": 22.0,
                                    "p_value": 0.015,
                                    "lag_count": 10,
                                },
                                "ljung_box_squared": {
                                    "status": "available",
                                    "q_statistic": 9.0,
                                    "p_value": 0.53,
                                    "lag_count": 10,
                                },
                            },
                        },
                        "gjr_garch": {
                            "status": "available",
                            "optimizer_iterations": 150,
                            "optimizer_evaluations": 600,
                            "optimizer_final_coordinate_spread": 0.000001,
                            "optimizer_final_objective_spread": 0.00000001,
                            "optimizer_final_spreads_within_tolerance": True,
                        },
                    }},
                ],
            }],
        }

        summary = summarize_model_result(result)

        self.assertEqual(summary["candidate_origin_count"], 3)
        self.assertEqual(summary["selected_origin_count"], 2)
        self.assertEqual(summary["forecast_record_count"], 2)
        self.assertEqual(summary["models"]["ewma"]["available_count"], 2)
        self.assertEqual(summary["models"]["har_rv"]["available_count"], 1)
        self.assertEqual(summary["models"]["garch"]["available_count"], 2)
        self.assertEqual(summary["models"]["gjr_garch"]["available_count"], 1)
        self.assertEqual(
            summary["models"]["gjr_garch"]["status_counts"]["optimizer_not_converged"],
            1,
        )
        self.assertEqual(summary["models"]["garch"]["optimizer_iterations"]["median"], 110)
        self.assertEqual(summary["models"]["garch"]["optimizer_evaluations"]["median"], 350)
        residual = summary["models"]["garch"]["residual_diagnostics"]
        self.assertEqual(residual["fit_count"], 2)
        self.assertEqual(residual["sample_count"]["median"], 1000)
        self.assertAlmostEqual(residual["moments"]["variance"]["median"], 1.0)
        self.assertEqual(
            residual["ljung_box_standardized"]["p_value_below_0_05_count"],
            1,
        )
        self.assertEqual(
            residual["ljung_box_squared"]["p_value_below_0_05_count"],
            1,
        )
        self.assertAlmostEqual(
            residual["ljung_box_squared"]["p_value"]["minimum"],
            0.0006,
        )
        self.assertEqual(summary["models"]["gjr_garch"]["optimizer_iterations"]["p95"], 200)
        self.assertEqual(summary["models"]["gjr_garch"]["optimizer_evaluations"]["p95"], 800)
        failed = summary["models"]["gjr_garch"][
            "optimizer_diagnostics_by_status"
        ]["optimizer_not_converged"]
        self.assertEqual(failed["fit_count"], 1)
        self.assertEqual(failed["final_spreads_within_tolerance_count"], 0)
        self.assertEqual(failed["final_spreads_outside_tolerance_count"], 1)
        self.assertEqual(failed["optimizer_iterations"]["maximum"], 200)
        self.assertAlmostEqual(
            failed["final_coordinate_spread"]["maximum"],
            0.01,
        )
        available = summary["models"]["gjr_garch"][
            "optimizer_diagnostics_by_status"
        ]["available"]
        self.assertEqual(available["fit_count"], 1)
        self.assertEqual(available["final_spreads_within_tolerance_count"], 1)
        self.assertEqual(available["final_spreads_outside_tolerance_count"], 0)
        self.assertAlmostEqual(
            available["final_objective_spread"]["maximum"],
            0.00000001,
        )


if __name__ == "__main__":
    unittest.main()
