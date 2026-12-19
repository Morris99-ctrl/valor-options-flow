import math
import random
import unittest

from packages.quant.vol_gjr_garch import (
    DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
    _nelder_mead,
    fit_gjr_garch11,
    forecast_gjr_garch11,
)


def make_gjr_returns(count=1200):
    rng = random.Random(17)
    alpha = 0.05
    gamma = 0.10
    beta = 0.85
    long_run_variance = 0.0001
    persistence = alpha + beta + 0.5 * gamma
    omega = (1.0 - persistence) * long_run_variance
    conditional_variance = long_run_variance
    returns = []
    for _ in range(count):
        value = rng.gauss(0.0, math.sqrt(conditional_variance))
        returns.append(value)
        negative_shock = value * value if value < 0.0 else 0.0
        conditional_variance = (
            omega + alpha * value * value
            + gamma * negative_shock
            + beta * conditional_variance
        )
    return returns


class TestGJRGARCH11Fit(unittest.TestCase):
    def test_optimizer_checks_convergence_after_final_allowed_iteration(self):
        point, objective, iterations, converged, coordinate_spread, objective_spread = (
            _nelder_mead(lambda candidate: 0.0, [0.0, 0.0, 0.0], max_iterations=15)
        )

        self.assertEqual(iterations, 15)
        self.assertTrue(converged)
        self.assertLessEqual(coordinate_spread, 1e-5)
        self.assertEqual(objective_spread, 0.0)
        self.assertEqual(objective, 0.0)
        self.assertEqual(len(point), 3)

    def test_synthetic_asymmetric_returns_produce_stationary_finite_fit(self):
        returns = make_gjr_returns()
        result = fit_gjr_garch11(returns)

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["source_return_count"], len(returns))
        self.assertEqual(
            result["estimation_sample_count"],
            DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
        )
        self.assertGreaterEqual(
            result["estimation_sample_count"],
            DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
        )
        self.assertGreater(result["alpha"], 0.0)
        self.assertGreater(result["gamma"], 0.0)
        self.assertGreater(result["beta"], 0.0)
        self.assertAlmostEqual(
            result["persistence"],
            result["alpha"] + result["beta"] + 0.5 * result["gamma"],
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
            DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
        )
        self.assertEqual(
            result["residual_diagnostics"]["ljung_box_squared"]["lag_count"],
            10,
        )
        self.assertGreater(
            result["alpha"] + result["gamma"],
            result["alpha"],
        )
        self.assertEqual(
            result["parameters"]["gamma"],
            result["gamma"],
        )

    def test_one_step_filter_matches_signed_residual_recursion(self):
        returns = make_gjr_returns()
        result = fit_gjr_garch11(returns)
        self.assertEqual(result["status"], "available")

        standardized = [
            (value - result["mean_daily_return"])
            / math.sqrt(result["variance_target_daily"])
            for value in returns[-result["maximum_estimation_observations"]:]
        ]
        expected = sum(value * value for value in standardized[:22]) / 22
        omega_standardized = (
            result["omega_daily_variance"] / result["variance_target_daily"]
        )
        for value in standardized:
            squared = value * value
            expected = (
                omega_standardized
                + result["alpha"] * squared
                + result["gamma"] * (squared if value < 0.0 else 0.0)
                + result["beta"] * expected
            )
        self.assertAlmostEqual(
            result["one_step_conditional_daily_variance"],
            expected * result["variance_target_daily"],
            places=15,
        )

    def test_variance_target_matches_symmetric_innovation_stationarity_moment(self):
        result = fit_gjr_garch11(make_gjr_returns())
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(
            result["omega_daily_variance"],
            (
                1.0 - result["alpha"] - result["beta"]
                - 0.5 * result["gamma"]
            ) * result["variance_target_daily"],
            places=15,
        )

    def test_insufficient_history_is_explicit_and_not_fitted(self):
        result = fit_gjr_garch11([0.001 * math.sin(index) for index in range(499)])
        self.assertEqual(result["status"], "insufficient_training_history")
        self.assertEqual(result["estimation_sample_count"], 499)
        self.assertIsNone(result["forecast_variance"])
        self.assertIsNone(result["parameters"])

    def test_degenerate_returns_do_not_create_zero_variance_forecast(self):
        result = fit_gjr_garch11([0.001] * 600)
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
                    fit_gjr_garch11(values)

    def test_invalid_estimation_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "minimum_observations"):
            fit_gjr_garch11(make_gjr_returns(), minimum_observations=499)
        with self.assertRaisesRegex(ValueError, "maximum_estimation_observations"):
            fit_gjr_garch11(
                make_gjr_returns(),
                minimum_observations=700,
                maximum_estimation_observations=699,
            )


class TestGJRGARCH11Forecast(unittest.TestCase):
    def setUp(self):
        self.fitted = fit_gjr_garch11(make_gjr_returns())
        self.assertEqual(self.fitted["status"], "available")

    def test_multi_step_forecast_matches_independent_variance_recursion(self):
        horizon = 9
        annualization = 252.0
        current = self.fitted["one_step_conditional_daily_variance"]
        expected = []
        for _ in range(horizon):
            expected.append(current)
            current = (
                self.fitted["omega_daily_variance"]
                + self.fitted["persistence"] * current
            )
        expected_average = sum(expected) / horizon

        forecast = forecast_gjr_garch11(
            self.fitted,
            horizon,
            annualization_factor=annualization,
        )
        self.assertEqual(forecast["status"], "available")
        self.assertAlmostEqual(
            forecast["expected_daily_variance_mean"],
            expected_average,
            places=15,
        )
        self.assertAlmostEqual(
            forecast["forecast_variance"],
            expected_average * annualization,
            places=14,
        )
        self.assertAlmostEqual(
            forecast["forecast_volatility"],
            math.sqrt(expected_average * annualization),
            places=14,
        )

    def test_long_horizon_variance_converges_toward_long_run_level(self):
        forecast = forecast_gjr_garch11(self.fitted, 10000)
        self.assertEqual(forecast["status"], "available")
        self.assertAlmostEqual(
            forecast["expected_daily_variance_mean"],
            self.fitted["long_run_daily_variance"],
            delta=self.fitted["long_run_daily_variance"] * 0.001,
        )

    def test_unavailable_fit_stays_unavailable(self):
        unavailable = fit_gjr_garch11([0.001] * 100)
        forecast = forecast_gjr_garch11(unavailable, 5)
        self.assertEqual(forecast["status"], "insufficient_training_history")
        self.assertIsNone(forecast["forecast_variance"])

    def test_invalid_horizon_and_annualization_are_rejected(self):
        for horizon in (0, -1, True, 1.5):
            with self.subTest(horizon=horizon):
                with self.assertRaises(ValueError):
                    forecast_gjr_garch11(self.fitted, horizon)
        for annualization in (0.0, -252.0, float("nan"), float("inf")):
            with self.subTest(annualization=annualization):
                with self.assertRaises(ValueError):
                    forecast_gjr_garch11(
                        self.fitted,
                        5,
                        annualization_factor=annualization,
                    )

    def test_inconsistent_or_nonstationary_parameters_are_unavailable(self):
        malformed = dict(self.fitted)
        malformed["persistence"] = 0.5
        forecast = forecast_gjr_garch11(malformed, 5)
        self.assertEqual(forecast["status"], "invalid_fitted_parameters")
        self.assertIsNone(forecast["forecast_variance"])

        nonstationary = dict(self.fitted)
        nonstationary.update({
            "alpha": 0.1,
            "gamma": 0.2,
            "beta": 0.797,
            "persistence": 0.997,
        })
        forecast = forecast_gjr_garch11(nonstationary, 5)
        self.assertEqual(forecast["status"], "invalid_fitted_parameters")
        self.assertIsNone(forecast["forecast_variance"])


if __name__ == "__main__":
    unittest.main()
