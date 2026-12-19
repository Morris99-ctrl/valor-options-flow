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

    def test_invalid_recovery_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_size"):
            run_volatility_recovery_benchmark(sample_sizes=(499,))
        with self.assertRaisesRegex(ValueError, "sample_sizes"):
            run_volatility_recovery_benchmark(sample_sizes=())
        with self.assertRaisesRegex(ValueError, "unknown recovery scenarios"):
            run_volatility_recovery_benchmark(scenario_names=("not_a_scenario",))


if __name__ == "__main__":
    unittest.main()
