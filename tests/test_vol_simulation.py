import unittest

from packages.quant.vol_simulation import simulate_garch11, simulate_gjr_garch11


class TestStochasticVolatilitySimulation(unittest.TestCase):
    def test_garch_simulation_is_reproducible_and_aligned(self):
        first = simulate_garch11(80, seed=17, burn_in=100)
        second = simulate_garch11(80, seed=17, burn_in=100)
        self.assertEqual(first, second)
        self.assertEqual(len(first["returns"]), 80)
        self.assertEqual(len(first["conditional_variances"]), 80)
        self.assertEqual(len(first["innovations"]), 80)
        self.assertEqual(first["model"], "garch11")
        self.assertEqual(first["parameters"]["gamma"], 0.0)

    def test_gjr_simulation_uses_signed_shock_recursion(self):
        result = simulate_gjr_garch11(
            20, seed=23, alpha=0.05, gamma=0.10, beta=0.85, burn_in=50
        )
        parameters = result["parameters"]
        for index in range(len(result["returns"]) - 1):
            innovation = result["innovations"][index]
            squared = innovation * innovation
            expected = (
                parameters["omega"] + parameters["alpha"] * squared
                + parameters["gamma"] * (squared if innovation < 0.0 else 0.0)
                + parameters["beta"] * result["conditional_variances"][index]
            )
            self.assertAlmostEqual(
                result["conditional_variances"][index + 1], expected, places=15
            )

    def test_gjr_persistence_and_variance_target_are_consistent(self):
        result = simulate_gjr_garch11(
            10, alpha=0.04, gamma=0.12, beta=0.86,
            long_run_variance=0.0002,
        )
        parameters = result["parameters"]
        self.assertAlmostEqual(
            parameters["persistence"],
            parameters["alpha"] + parameters["beta"] + parameters["gamma"] / 2.0,
        )
        self.assertAlmostEqual(
            parameters["omega"],
            (1.0 - parameters["persistence"]) * parameters["long_run_variance"],
        )

    def test_invalid_simulation_inputs_fail_closed(self):
        calls = (
            lambda: simulate_garch11(0),
            lambda: simulate_garch11(True),
            lambda: simulate_garch11(10, seed=-1),
            lambda: simulate_garch11(10, alpha=0.0),
            lambda: simulate_garch11(10, alpha=0.1, beta=0.9),
            lambda: simulate_gjr_garch11(10, gamma=0.0),
            lambda: simulate_gjr_garch11(10, alpha=0.1, gamma=0.2, beta=0.8),
            lambda: simulate_gjr_garch11(10, long_run_variance=float("nan")),
        )
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()


if __name__ == "__main__":
    unittest.main()
