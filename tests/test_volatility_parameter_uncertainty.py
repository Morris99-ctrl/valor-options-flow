import unittest

from packages.quant.vol_parameter_uncertainty import (
    _filter_one_step_conditional_variance,
    run_parameter_uncertainty_benchmark,
)


class TestVolatilityParameterUncertainty(unittest.TestCase):
    def test_filter_reproduces_outer_fit_state_on_the_same_training_history(self):
        from packages.quant.vol_garch import fit_garch11
        from packages.quant.vol_simulation import simulate_garch11

        training = simulate_garch11(500, seed=20261219)["returns"]
        fitted = fit_garch11(training)
        self.assertEqual(fitted["status"], "available")
        filtered = _filter_one_step_conditional_variance(
            training, fitted, "garch11"
        )
        self.assertAlmostEqual(
            filtered,
            fitted["one_step_conditional_daily_variance"],
            delta=abs(fitted["one_step_conditional_daily_variance"]) * 1e-10,
        )

    def test_filter_reproduces_gjr_recursion_on_training_history(self):
        import statistics
        from packages.quant.vol_simulation import simulate_gjr_garch11

        training = simulate_gjr_garch11(500, seed=20261221)
        parameters = training["parameters"]
        fitted = {
            "status": "available",
            "mean_daily_return": parameters["mean_return"],
            "omega_daily_variance": parameters["omega"],
            "alpha": parameters["alpha"],
            "gamma": parameters["gamma"],
            "beta": parameters["beta"],
        }
        residuals = [value - parameters["mean_return"] for value in training["returns"]]
        expected = statistics.fmean(value * value for value in residuals[:22])
        for residual in residuals:
            squared = residual * residual
            expected = (
                parameters["omega"]
                + parameters["alpha"] * squared
                + parameters["gamma"] * (squared if residual < 0.0 else 0.0)
                + parameters["beta"] * expected
            )

        actual = _filter_one_step_conditional_variance(
            training["returns"], fitted, "gjr_garch11"
        )
        self.assertAlmostEqual(actual, expected, delta=abs(expected) * 1e-12)

    def test_filter_uses_bootstrap_parameters_on_outer_history_not_bootstrap_state(self):
        from packages.quant.vol_garch import fit_garch11
        from packages.quant.vol_simulation import simulate_garch11
        from packages.quant.vol_parameter_uncertainty import _simulate_training_sample

        outer_training = simulate_garch11(500, seed=20261219)["returns"]
        outer_fit = fit_garch11(outer_training)
        bootstrap_training = _simulate_training_sample(
            outer_fit, model="garch11", observation_count=500, seed=456
        )
        bootstrap_fit = fit_garch11(bootstrap_training)
        self.assertEqual(bootstrap_fit["status"], "available")
        filtered_outer_state = _filter_one_step_conditional_variance(
            outer_training, bootstrap_fit, "garch11"
        )
        self.assertNotAlmostEqual(
            filtered_outer_state,
            bootstrap_fit["one_step_conditional_daily_variance"],
            delta=abs(bootstrap_fit["one_step_conditional_daily_variance"]) * 1e-5,
        )

    def test_garch_bootstrap_benchmark_is_reproducible_and_reports_paired_intervals(self):
        arguments = {
            "replications": 1,
            "sample_sizes": (500,),
            "horizons": (1, 5),
            "parameter_bootstrap_replicates": 2,
            "future_simulations_per_bootstrap": 20,
            "confidence_levels": (0.80, 0.90),
            "seed": 20261219,
            "scenario_names": ("garch_moderate",),
        }
        first = run_parameter_uncertainty_benchmark(**arguments)
        second = run_parameter_uncertainty_benchmark(**arguments)

        self.assertEqual(first, second)
        self.assertEqual(
            first["benchmark"], "stochastic_volatility_parameter_uncertainty"
        )
        self.assertEqual(first["methodology_version"], "1.1")
        self.assertEqual(first["result_count"], 1)

        result = first["results"][0]
        self.assertEqual(result["parameter_bootstrap_fit_attempt_count"], 2)
        self.assertEqual(
            result["fixed_parameter_simulations_per_available_outer_fit"], 40
        )
        self.assertIn("alpha", result["parameter_distributions"])
        self.assertEqual(len(result["horizon_results"]), 2)

        horizon = result["horizon_results"][0]
        self.assertIn("fixed_parameter_predictive_distribution", horizon)
        self.assertIn("parameter_bootstrap_predictive_distribution", horizon)
        self.assertEqual(len(horizon["paired_coverage_comparison"]), 2)
        self.assertEqual(
            horizon["fixed_parameter_predictive_distribution"][
                "prediction_interval_calibration"
            ][0]["nominal_coverage"],
            0.80,
        )

    def test_gjr_bootstrap_uses_the_asymmetric_estimator_path(self):
        report = run_parameter_uncertainty_benchmark(
            replications=1,
            sample_sizes=(500,),
            horizons=(1,),
            parameter_bootstrap_replicates=1,
            future_simulations_per_bootstrap=20,
            confidence_levels=(0.80,),
            seed=20261220,
            scenario_names=("gjr_moderate",),
        )
        result = report["results"][0]
        self.assertEqual(result["data_generating_model"], "gjr_garch11")
        self.assertIn("gamma", result["parameter_distributions"])
        self.assertEqual(result["parameter_bootstrap_fit_attempt_count"], 1)

    def test_invalid_configuration_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "parameter_bootstrap_replicates"):
            run_parameter_uncertainty_benchmark(parameter_bootstrap_replicates=0)
        with self.assertRaisesRegex(ValueError, "future_simulations_per_bootstrap"):
            run_parameter_uncertainty_benchmark(
                future_simulations_per_bootstrap=10
            )
        with self.assertRaisesRegex(ValueError, "confidence_levels"):
            run_parameter_uncertainty_benchmark(confidence_levels=(1.0,))
        with self.assertRaisesRegex(ValueError, "confidence_levels"):
            run_parameter_uncertainty_benchmark(confidence_levels=None)
        with self.assertRaisesRegex(ValueError, "unknown parameter uncertainty scenarios"):
            run_parameter_uncertainty_benchmark(
                scenario_names=("unknown_scenario",)
            )
        with self.assertRaisesRegex(ValueError, "sample_sizes"):
            run_parameter_uncertainty_benchmark(sample_sizes=())


if __name__ == "__main__":
    unittest.main()
