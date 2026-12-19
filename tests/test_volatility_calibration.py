import unittest

from packages.quant.vol_calibration import (
    _calibration_regression,
    _quantile,
    _wilson_interval,
    run_volatility_calibration_benchmark,
    simulate_predictive_realized_variance,
)


class TestVolatilityForecastCalibration(unittest.TestCase):
    def test_quantile_uses_linear_interpolation(self):
        self.assertAlmostEqual(_quantile([1.0, 2.0, 3.0, 4.0], 0.25), 1.75)
        self.assertEqual(_quantile([], 0.5), None)

    def test_wilson_interval_is_bounded_and_ordered(self):
        interval = _wilson_interval(90, 100)
        self.assertLessEqual(0.0, interval["lower"])
        self.assertLessEqual(interval["lower"], 0.9)
        self.assertLessEqual(0.9, interval["upper"])
        self.assertLessEqual(interval["upper"], 1.0)
        self.assertEqual(_wilson_interval(0, 0), {"lower": None, "upper": None})

    def test_calibration_regression_recovers_linear_relationship(self):
        result = _calibration_regression(
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 4.0, 6.0, 8.0],
        )
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(result["intercept"], 0.0)
        self.assertAlmostEqual(result["slope"], 2.0)
        self.assertAlmostEqual(result["r_squared"], 1.0)

    def test_garch_predictive_simulation_is_seeded_and_nested(self):
        fitted = {
            "status": "available",
            "one_step_conditional_daily_variance": 0.0001,
            "omega_daily_variance": 0.00001,
            "alpha": 0.10,
            "beta": 0.80,
        }
        first = simulate_predictive_realized_variance(
            fitted,
            model="garch11",
            horizons=(1, 5, 10),
            simulation_count=40,
            seed=123,
        )
        second = simulate_predictive_realized_variance(
            fitted,
            model="garch11",
            horizons=(1, 5, 10),
            simulation_count=40,
            seed=123,
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first), {1, 5, 10})
        self.assertEqual(len(first[1]), 40)
        self.assertTrue(all(value > 0.0 for value in first[10]))

    def test_predictive_simulation_applies_mean_offset_only_to_scored_residual(self):
        fitted = {
            "status": "available",
            "one_step_conditional_daily_variance": 0.0001,
            "omega_daily_variance": 0.00001,
            "alpha": 0.10,
            "beta": 0.80,
        }
        baseline = simulate_predictive_realized_variance(
            fitted,
            model="garch11",
            horizons=(1, 5),
            simulation_count=40,
            seed=678,
        )
        shifted = simulate_predictive_realized_variance(
            fitted,
            model="garch11",
            horizons=(1, 5),
            simulation_count=40,
            seed=678,
            residual_mean_offset=0.001,
        )
        self.assertNotEqual(baseline[1], shifted[1])
        self.assertNotEqual(baseline[5], shifted[5])

    def test_gjr_predictive_simulation_uses_negative_shock_term(self):
        base = {
            "status": "available",
            "one_step_conditional_daily_variance": 0.0001,
            "omega_daily_variance": 0.00001,
            "alpha": 0.10,
            "beta": 0.80,
        }
        gjr = {
            **base,
            "gamma": 0.10,
        }
        symmetric_draws = simulate_predictive_realized_variance(
            base,
            model="garch11",
            horizons=(10,),
            simulation_count=100,
            seed=55,
        )
        asymmetric_draws = simulate_predictive_realized_variance(
            gjr,
            model="gjr_garch11",
            horizons=(10,),
            simulation_count=100,
            seed=55,
        )
        self.assertNotEqual(symmetric_draws[10], asymmetric_draws[10])

    def test_smoke_benchmark_reports_calibration_and_intervals(self):
        report = run_volatility_calibration_benchmark(
            replications=1,
            sample_sizes=(500,),
            horizons=(1, 2),
            predictive_simulations=40,
            confidence_levels=(0.80, 0.90),
            seed=20261219,
            scenario_names=("garch_moderate",),
        )
        self.assertEqual(
            report["benchmark"], "stochastic_volatility_forecast_calibration"
        )
        self.assertEqual(report["methodology_version"], "1.0")
        self.assertEqual(report["result_count"], 1)
        horizons = report["results"][0]["horizon_results"]
        self.assertEqual([item["forecast_horizon_sessions"] for item in horizons], [1, 2])
        self.assertIn("point_forecast_calibration", horizons[0])
        self.assertIn("prediction_interval_calibration", horizons[0])
        self.assertIn("probability_integral_transform", horizons[0])
        self.assertEqual(
            [item["nominal_coverage"] for item in horizons[0]["prediction_interval_calibration"]],
            [0.80, 0.90],
        )

    def test_invalid_calibration_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_sizes"):
            run_volatility_calibration_benchmark(sample_sizes=())
        with self.assertRaisesRegex(ValueError, "horizons"):
            run_volatility_calibration_benchmark(horizons=(0,))
        with self.assertRaisesRegex(ValueError, "confidence_levels"):
            run_volatility_calibration_benchmark(confidence_levels=(1.0,))
        with self.assertRaisesRegex(ValueError, "predictive_simulations"):
            run_volatility_calibration_benchmark(predictive_simulations=10)
        with self.assertRaisesRegex(ValueError, "unknown calibration scenarios"):
            run_volatility_calibration_benchmark(
                scenario_names=("not_a_scenario",)
            )


if __name__ == "__main__":
    unittest.main()
