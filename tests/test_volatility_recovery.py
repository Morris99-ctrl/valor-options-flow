import unittest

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

    def test_invalid_recovery_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_size"):
            run_volatility_recovery_benchmark(sample_sizes=(499,))
        with self.assertRaisesRegex(ValueError, "sample_sizes"):
            run_volatility_recovery_benchmark(sample_sizes=())
        with self.assertRaisesRegex(ValueError, "unknown recovery scenarios"):
            run_volatility_recovery_benchmark(scenario_names=("not_a_scenario",))


if __name__ == "__main__":
    unittest.main()
