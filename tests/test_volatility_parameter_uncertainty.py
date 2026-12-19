import unittest

from packages.quant.vol_parameter_uncertainty import (
    run_parameter_uncertainty_benchmark,
)


class TestVolatilityParameterUncertainty(unittest.TestCase):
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
        self.assertEqual(first["methodology_version"], "1.0")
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
