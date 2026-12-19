import math
import random
import unittest

from packages.quant.vol_garch import (
    DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    DEFAULT_GARCH_MIN_OBSERVATIONS,
    _nelder_mead,
    fit_garch11,
    forecast_garch11,
)


def make_garch_returns(count=1200):
    rng = random.Random(7)
    alpha = 0.08
    beta = 0.90
    long_run_variance = 0.0001
    omega = (1.0 - alpha - beta) * long_run_variance
    conditional_variance = long_run_variance
    returns = []
    for _ in range(count):
        value = rng.gauss(0.0, math.sqrt(conditional_variance))
        returns.append(value)
        conditional_variance = (
            omega + alpha * value * value + beta * conditional_variance
        )
    return returns


class TestGARCH11Fit(unittest.TestCase):
    def test_optimizer_checks_convergence_after_final_allowed_iteration(self):
        point, objective, iterations, converged, coordinate_spread, objective_spread = (
            _nelder_mead(lambda candidate: 0.0, [0.0, 0.0], max_iterations=15)
        )

        self.assertEqual(iterations, 15)
        self.assertTrue(converged)
        self.assertLessEqual(coordinate_spread, 1e-5)
        self.assertEqual(objective_spread, 0.0)
        self.assertEqual(objective, 0.0)
        self.assertEqual(len(point), 2)

    def test_synthetic_garch_returns_produce_stationary_finite_fit(self):
        returns = make_garch_returns()
        result = fit_garch11(returns)

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["source_return_count"], len(returns))
        self.assertEqual(
            result["estimation_sample_count"],
            DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
        )
        self.assertGreaterEqual(
            result["estimation_sample_count"],
            DEFAULT_GARCH_MIN_OBSERVATIONS,
        )
        self.assertGreater(result["alpha"], 0.0)
        self.assertGreater(result["beta"], 0.0)
        self.assertLess(result["persistence"], 1.0)
        self.assertAlmostEqual(
            result["persistence"],
            result["alpha"] + result["beta"],
            places=12,
        )
        self.assertLessEqual(result["persistence"], 0.995)
        self.assertGreater(result["omega_daily_variance"], 0.0)
        self.assertGreater(result["one_step_conditional_daily_variance"], 0.0)
        self.assertTrue(math.isfinite(result["log_likelihood"]))
        self.assertTrue(result["optimizer_converged"])
        self.assertGreater(result["optimizer_iterations"], 0)
        self.assertGreater(result["optimizer_evaluations"], result["optimizer_iterations"])
        self.assertEqual(result["optimizer_iteration_limit"], 200)
        self.assertGreaterEqual(result["optimizer_final_coordinate_spread"], 0.0)
        self.assertIsNotNone(result["optimizer_final_objective_spread"])
        self.assertEqual(result["residual_diagnostics"]["status"], "available")
        self.assertEqual(
            result["residual_diagnostics"]["sample_count"],
            DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
        )
        self.assertEqual(
            result["residual_diagnostics"]["ljung_box_standardized"]["lag_count"],
            10,
        )
        self.assertEqual(
            result["parameters"]["alpha"],
            result["alpha"],
        )

    def test_insufficient_history_is_explicit_and_not_fitted(self):
        result = fit_garch11([0.001 * math.sin(index) for index in range(499)])

        self.assertEqual(result["status"], "insufficient_training_history")
        self.assertEqual(result["estimation_sample_count"], 499)
        self.assertIsNone(result["forecast_variance"])
        self.assertIsNone(result["parameters"])

    def test_degenerate_returns_do_not_create_zero_variance_forecast(self):
        result = fit_garch11([0.001] * 600)

        self.assertEqual(result["status"], "degenerate_return_variance")
        self.assertIsNone(result["forecast_variance"])

    def test_non_finite_or_boolean_returns_are_rejected(self):
        for values in (
            [0.001] * 499 + [float("nan")],
            [0.001] * 499 + [float("inf")],
            [0.001] * 499 + [True],
        ):
            with self.subTest(value=values[-1]):
                with self.assertRaisesRegex(ValueError, "finite numeric"):
                    fit_garch11(values)

    def test_invalid_estimation_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "minimum_observations"):
            fit_garch11(make_garch_returns(), minimum_observations=499)
        with self.assertRaisesRegex(ValueError, "maximum_estimation_observations"):
            fit_garch11(
                make_garch_returns(),
                minimum_observations=700,
                maximum_estimation_observations=600,
            )


class TestGARCH11Forecast(unittest.TestCase):
    def test_multi_step_forecast_matches_independent_variance_recursion(self):
        fitted = {
            "status": "available",
            "omega_daily_variance": 0.0001,
            "alpha": 0.1,
            "beta": 0.8,
            "persistence": 0.9,
            "long_run_daily_variance": 0.001,
            "one_step_conditional_daily_variance": 0.0002,
        }

        result = forecast_garch11(fitted, 3, annualization_factor=252.0)

        expected_daily = (0.0002, 0.00028, 0.000352)
        expected_average = sum(expected_daily) / 3.0
        expected_annualized_variance = expected_average * 252.0
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(
            result["expected_daily_variance_mean"],
            expected_average,
            places=14,
        )
        self.assertAlmostEqual(
            result["forecast_variance"],
            expected_annualized_variance,
            places=14,
        )
        self.assertAlmostEqual(
            result["forecast_volatility"],
            math.sqrt(expected_annualized_variance),
            places=14,
        )

    def test_long_horizon_variance_converges_toward_long_run_level(self):
        fitted = {
            "status": "available",
            "omega_daily_variance": 0.00001,
            "alpha": 0.05,
            "beta": 0.94,
            "persistence": 0.99,
            "long_run_daily_variance": 0.001,
            "one_step_conditional_daily_variance": 0.0002,
        }

        short = forecast_garch11(fitted, 1)
        long = forecast_garch11(fitted, 250)

        self.assertGreater(short["forecast_variance"], 0.0)
        self.assertGreater(long["forecast_variance"], short["forecast_variance"])
        self.assertLess(long["expected_daily_variance_mean"], 0.001)

    def test_unavailable_fit_stays_unavailable(self):
        result = forecast_garch11(
            {"status": "insufficient_training_history", "forecast_variance": None},
            5,
        )

        self.assertEqual(result["status"], "insufficient_training_history")
        self.assertIsNone(result["forecast_variance"])
        self.assertIsNone(result["forecast_volatility"])

    def test_invalid_horizon_and_annualization_are_rejected(self):
        fitted = {"status": "insufficient_training_history"}
        with self.assertRaisesRegex(ValueError, "horizon_sessions"):
            forecast_garch11(fitted, True)
        with self.assertRaisesRegex(ValueError, "annualization_factor"):
            forecast_garch11(fitted, 5, annualization_factor=float("nan"))


if __name__ == "__main__":
    unittest.main()
