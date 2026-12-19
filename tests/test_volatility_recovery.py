import unittest
from unittest.mock import patch

from packages.quant.vol_gjr_garch import _initial_point
from packages.quant.vol_recovery import run_volatility_recovery_benchmark


class TestVolatilityRecoveryBenchmark(unittest.TestCase):
    def test_gjr_initializations_are_distinct(self):
        baseline = _initial_point("baseline")
        low = _initial_point("low_leverage")
        high = _initial_point("high_leverage")
        self.assertEqual(baseline, _initial_point("baseline"))
        self.assertNotEqual(baseline, low)
        self.assertNotEqual(baseline, high)
        self.assertNotEqual(low, high)
        self.assertEqual(len(baseline), 3)

    def test_unknown_gjr_initialization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "optimizer_initialization"):
            _initial_point("automatic_multi_start")

    def test_small_garch_recovery_experiment_returns_metrics(self):
        report = run_volatility_recovery_benchmark(
            replications=1, sample_sizes=(500,), horizon_sessions=2,
            seed=101, scenario_names=("garch_moderate",),
        )
        self.assertEqual(report["benchmark"], "stochastic_volatility_parameter_recovery")
        self.assertEqual(report["scenario_count"], 1)
        self.assertEqual(report["result_count"], 1)
        result = report["results"][0]
        self.assertEqual(result["sample_size"], 500)
        self.assertEqual(result["replication_count"], 1)
        self.assertEqual(len(result["initialization_results"]), 1)
        summary = result["initialization_results"][0]
        self.assertEqual(summary["fit_count"], 1)
        self.assertIn("fit_availability_rate", summary)
        self.assertIn("optimizer_convergence_rate", summary)
        self.assertIn("alpha", summary["parameter_recovery"])
        self.assertIn(
            "root_mean_squared_error",
            summary["latent_conditional_variance_forecast_error"],
        )


    def test_sample_sizes_use_nested_simulation_paths(self):
        simulation_calls = []

        def fake_simulator(observation_count, *, seed, **kwargs):
            simulation_calls.append((observation_count, seed))
            return {
                "returns": [0.01] * observation_count,
                "conditional_variances": [0.0001] * observation_count,
            }

        fitted = {
            "status": "available",
            "optimizer_converged": True,
            "optimizer_iterations": 1,
            "optimizer_evaluations": 4,
            "alpha": 0.08,
            "beta": 0.88,
            "omega": 0.000004,
        }
        forecast = {
            "status": "available",
            "expected_daily_variance_mean": 0.0001,
        }
        with (
            patch("packages.quant.vol_recovery.simulate_garch11", side_effect=fake_simulator),
            patch("packages.quant.vol_recovery.fit_garch11", return_value=fitted),
            patch("packages.quant.vol_recovery.forecast_garch11", return_value=forecast),
        ):
            run_volatility_recovery_benchmark(
                replications=1,
                sample_sizes=(500, 1000),
                horizon_sessions=2,
                seed=77,
                scenario_names=("garch_moderate",),
            )

        self.assertEqual(simulation_calls, [(502, 77), (1002, 77)])

    def test_paired_initialization_diagnostics_use_common_paths(self):
        fit_calls = {"baseline": 0, "low_leverage": 0, "high_leverage": 0}

        def fake_simulator(observation_count, *, seed, **kwargs):
            return {
                "returns": [0.01 * ((index % 7) - 3) for index in range(observation_count)],
                "conditional_variances": [0.0001] * observation_count,
            }

        def fake_fit(returns, *, optimizer_initialization):
            replication = fit_calls[optimizer_initialization]
            fit_calls[optimizer_initialization] += 1

            failed = (
                (optimizer_initialization == "baseline" and replication == 1)
                or (optimizer_initialization == "high_leverage" and replication == 0)
            )
            if failed:
                return {
                    "status": "optimizer_not_converged",
                    "optimizer_converged": False,
                    "optimizer_iterations": 200,
                    "optimizer_evaluations": 450,
                    "optimizer_iteration_limit": 200,
                    "optimizer_final_coordinate_spread": 0.01,
                    "optimizer_final_objective_spread": 0.001,
                    "optimizer_final_spreads_within_tolerance": False,
                }

            estimates = {
                "baseline": {
                    "alpha": 0.06, "gamma": 0.09, "beta": 0.84,
                    "omega_daily_variance": 0.000006, "persistence": 0.95,
                    "test_forecast": 0.00011,
                },
                "low_leverage": {
                    "alpha": 0.04, "gamma": 0.11, "beta": 0.86,
                    "omega_daily_variance": 0.000007, "persistence": 0.96,
                    "test_forecast": 0.00009,
                },
                "high_leverage": {
                    "alpha": 0.045, "gamma": 0.12, "beta": 0.85,
                    "omega_daily_variance": 0.000006, "persistence": 0.95,
                    "test_forecast": 0.00010,
                },
            }[optimizer_initialization]
            return {
                "status": "available",
                "optimizer_converged": True,
                "optimizer_iterations": 70,
                "optimizer_evaluations": 140,
                "optimizer_iteration_limit": 200,
                "optimizer_final_coordinate_spread": 1e-6,
                "optimizer_final_objective_spread": 1e-10,
                "optimizer_final_spreads_within_tolerance": True,
                **estimates,
            }

        def fake_forecast(fitted, horizon):
            return {
                "status": "available",
                "expected_daily_variance_mean": fitted["test_forecast"],
            }

        with (
            patch("packages.quant.vol_recovery.simulate_gjr_garch11", side_effect=fake_simulator),
            patch("packages.quant.vol_recovery.fit_gjr_garch11", side_effect=fake_fit),
            patch("packages.quant.vol_recovery.forecast_gjr_garch11", side_effect=fake_forecast),
        ):
            report = run_volatility_recovery_benchmark(
                replications=2,
                sample_sizes=(500,),
                horizon_sessions=2,
                seed=303,
                scenario_names=("gjr_moderate",),
            )

        result = report["results"][0]
        self.assertEqual(report["methodology_version"], "2.0")
        self.assertEqual(len(result["paired_initialization_comparisons"]), 2)

        summaries = {
            item["initialization"]: item
            for item in result["initialization_results"]
        }
        baseline = summaries["baseline"]
        self.assertEqual(
            baseline["optimizer_termination_counts"]["iteration_limit_reached"],
            1,
        )
        self.assertEqual(baseline["optimizer_iteration_limit_hit_rate"], 0.5)

        comparisons = {
            item["candidate_initialization"]: item
            for item in result["paired_initialization_comparisons"]
        }
        baseline_vs_low = comparisons["low_leverage"]
        self.assertEqual(baseline_vs_low["jointly_available_count"], 1)
        self.assertEqual(baseline_vs_low["candidate_only_available_count"], 1)
        self.assertEqual(
            baseline_vs_low["paired_parameter_absolute_error_delta"]["alpha"]["sample_count"],
            1,
        )
        self.assertAlmostEqual(
            baseline_vs_low["paired_parameter_absolute_error_delta"]["alpha"]["mean_error"],
            0.0,
        )
        self.assertAlmostEqual(
            baseline_vs_low["paired_variance_forecast_absolute_error_delta"]["mean_error"],
            0.0,
        )

        baseline_vs_high = comparisons["high_leverage"]
        self.assertEqual(baseline_vs_high["jointly_available_count"], 0)
        self.assertEqual(baseline_vs_high["baseline_only_available_count"], 1)
        self.assertEqual(baseline_vs_high["candidate_only_available_count"], 1)
        self.assertEqual(
            baseline_vs_high["paired_variance_forecast_absolute_error_delta"]["sample_count"],
            0,
        )

    def test_invalid_recovery_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_size"):
            run_volatility_recovery_benchmark(sample_sizes=(499,))
        with self.assertRaisesRegex(ValueError, "sample_sizes"):
            run_volatility_recovery_benchmark(sample_sizes=())
        with self.assertRaisesRegex(ValueError, "unknown recovery scenarios"):
            run_volatility_recovery_benchmark(scenario_names=("not_a_scenario",))


if __name__ == "__main__":
    unittest.main()
