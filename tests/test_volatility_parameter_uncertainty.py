import unittest

from packages.quant.vol_parameter_uncertainty import (
    _boundary_proximity_summary,
    _filter_one_step_conditional_variance,
    _parameter_uncertainty_diagnostics,
    _parameterization_coordinates,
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
        self.assertEqual(first["methodology_version"], "1.3")
        self.assertEqual(first["result_count"], 1)

        result = first["results"][0]
        self.assertEqual(result["parameter_bootstrap_fit_attempt_count"], 2)
        self.assertEqual(
            result["fixed_parameter_simulations_per_available_outer_fit"], 40
        )
        self.assertIn("alpha", result["parameter_distributions"])
        diagnostics = result["parameter_uncertainty_diagnostics"]
        self.assertIn("alpha", diagnostics["parameters"])
        self.assertEqual(
            diagnostics["parameters"]["alpha"]["conditional_bootstrap"][
                "eligible_outer_fit_count"
            ],
            1,
        )
        self.assertEqual(
            diagnostics["boundary_proximity"]["outer_fit_estimates"][
                "coordinates"
            ]["persistence"]["sample_count"],
            1,
        )
        self.assertEqual(
            len(diagnostics["parameters"]["alpha"]["outer_replication_diagnostics"]),
            1,
        )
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


    def test_garch_parameterization_coordinates_and_boundary_proximity(self):
        near_boundary = {
            "persistence": 0.9949,
            "alpha": 0.9949 * 0.0055,
        }
        coordinates = _parameterization_coordinates(near_boundary, "garch11")
        self.assertAlmostEqual(coordinates["shock_share"], 0.0055)

        summary = _boundary_proximity_summary(
            [near_boundary, {"persistence": 0.8, "alpha": 0.4}],
            "garch11",
        )
        self.assertEqual(
            summary["coordinates"]["persistence"]["near_upper_boundary_count"], 1
        )
        self.assertEqual(
            summary["coordinates"]["shock_share"]["near_lower_boundary_count"], 1
        )
        self.assertEqual(summary["coordinates"]["persistence"]["sample_count"], 2)

    def test_gjr_parameterization_recovers_alpha_and_leverage_shares(self):
        persistence = 0.96
        alpha_share = 0.06
        leverage_fraction = 0.20
        alpha = persistence * alpha_share
        gamma = 2.0 * (persistence - alpha) * leverage_fraction
        coordinates = _parameterization_coordinates(
            {
                "persistence": persistence,
                "alpha": alpha,
                "gamma": gamma,
            },
            "gjr_garch11",
        )
        self.assertAlmostEqual(coordinates["alpha_share"], alpha_share)
        self.assertAlmostEqual(coordinates["leverage_fraction"], leverage_fraction)

    def test_conditional_bootstrap_variance_is_separated_from_pooled_variance(self):
        records = []
        outer_values = (0.08, 0.16, 0.24)
        bootstrap_groups = (
            (0.04, 0.12),
            (0.12, 0.20),
            (0.20, 0.28),
        )
        for index, (outer_alpha, bootstrap_values) in enumerate(
            zip(outer_values, bootstrap_groups)
        ):
            records.append({
                "replication_index": index,
                "outer_fit_status": "available",
                "outer_parameter_estimates": {
                    "alpha": outer_alpha,
                    "persistence": 0.80,
                },
                "bootstrap_parameter_estimates": {
                    "alpha": list(bootstrap_values),
                    "persistence": [0.80, 0.80],
                },
            })

        result = _parameter_uncertainty_diagnostics(
            records, ("alpha",), "garch11"
        )
        alpha = result["parameters"]["alpha"]
        conditional = alpha["conditional_bootstrap"]

        self.assertAlmostEqual(alpha["outer_estimate_sample_variance"], 0.0064)
        self.assertAlmostEqual(
            conditional["mean_within_outer_bootstrap_variance"], 0.0032
        )
        self.assertAlmostEqual(
            conditional["mean_within_to_outer_variance_ratio"], 0.5
        )
        self.assertAlmostEqual(
            conditional["signed_conditional_bias_distribution"]["mean"], 0.0
        )
        self.assertEqual(conditional["eligible_outer_fit_count"], 3)
        self.assertEqual(len(alpha["outer_replication_diagnostics"]), 3)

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


from packages.quant.vol_garch_sampling import (  # noqa: E402
    _correlation,
    run_garch_sampling_distribution_benchmark,
)


class TestGarchSamplingDistribution(unittest.TestCase):
    def test_small_sampling_benchmark_is_reproducible_and_reports_joint_diagnostics(self):
        arguments = {"replications": 2, "sample_size": 500, "seed": 20261219}
        first = run_garch_sampling_distribution_benchmark(**arguments)
        second = run_garch_sampling_distribution_benchmark(**arguments)
        self.assertEqual(first, second)
        self.assertEqual(first["methodology_version"], "1.0")
        self.assertEqual(first["replication_count"], 2)
        self.assertEqual(first["sample_size"], 500)
        self.assertEqual(len(first["replications"]), 2)
        self.assertIn("shock_share", first["parameter_estimates"])
        self.assertIn("beta", first["joint_parameter_correlations"]["matrix"])
        self.assertIn("persistence", first["boundary_proximity"]["coordinates"])
        self.assertEqual(len(first["optimizer_stability"]["per_start"]), 5)
        for replication in first["replications"]:
            self.assertEqual(len(replication["optimizer_starts"]), 5)
            self.assertIn("near_best_objective_start_count", replication["multi_start_diagnostics"])

    def test_correlation_returns_none_for_constant_or_short_samples(self):
        self.assertIsNone(_correlation((1.0,), (2.0,)))
        self.assertIsNone(_correlation((1.0, 1.0), (2.0, 3.0)))
        self.assertAlmostEqual(_correlation((1.0, 2.0, 3.0), (2.0, 4.0, 6.0)), 1.0)

    def test_invalid_sampling_configuration_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "replications"):
            run_garch_sampling_distribution_benchmark(replications=0)
        with self.assertRaisesRegex(ValueError, "sample_size"):
            run_garch_sampling_distribution_benchmark(sample_size=499)
        with self.assertRaisesRegex(ValueError, "seed"):
            run_garch_sampling_distribution_benchmark(seed=-1)


if __name__ == "__main__":
    unittest.main()
