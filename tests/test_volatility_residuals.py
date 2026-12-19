import math
import random
import unittest

from packages.quant.vol_residuals import (
    _regularized_gamma_q,
    diagnose_standardized_residuals,
)


class TestStandardizedResidualDiagnostics(unittest.TestCase):
    def test_gamma_tail_matches_exponential_reference(self):
        statistic = -math.log(0.05)
        self.assertAlmostEqual(
            _regularized_gamma_q(1.0, statistic),
            0.05,
            places=13,
        )

    def test_gamma_tail_matches_integer_shape_reference_values(self):
        self.assertAlmostEqual(
            _regularized_gamma_q(5.0, 2.0),
            0.9473469826562889,
            places=13,
        )
        self.assertAlmostEqual(
            _regularized_gamma_q(5.0, 9.1535190265),
            0.05,
            delta=1e-9,
        )

    def test_detects_strong_serial_dependence_in_innovations(self):
        residuals = [1.0 if index % 2 == 0 else -1.0 for index in range(200)]
        result = diagnose_standardized_residuals(residuals, lags=10)

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["sample_count"], 200)
        self.assertGreater(
            result["ljung_box_standardized"]["q_statistic"],
            100.0,
        )
        self.assertLess(
            result["ljung_box_standardized"]["p_value"],
            1e-10,
        )
        self.assertEqual(
            result["ljung_box_squared"]["status"],
            "degenerate_series",
        )

    def test_reports_squared_residual_dependence(self):
        high = math.sqrt(1.8)
        low = math.sqrt(0.2)
        residuals = [
            (high if (index // 20) % 2 == 0 else low)
            * (1.0 if index % 2 == 0 else -1.0)
            for index in range(240)
        ]
        result = diagnose_standardized_residuals(residuals, lags=10)

        self.assertEqual(result["status"], "available")
        self.assertLess(
            result["ljung_box_squared"]["p_value"],
            0.01,
        )

    def test_white_noise_diagnostics_are_finite_and_bounded(self):
        rng = random.Random(91)
        result = diagnose_standardized_residuals(
            [rng.gauss(0.0, 1.0) for _ in range(500)]
        )

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["sample_count"], 500)
        self.assertTrue(math.isfinite(result["moments"]["mean"]))
        self.assertGreater(result["moments"]["variance"], 0.0)
        for name in ("ljung_box_standardized", "ljung_box_squared"):
            self.assertEqual(result[name]["status"], "available")
            self.assertGreaterEqual(result[name]["p_value"], 0.0)
            self.assertLessEqual(result[name]["p_value"], 1.0)

    def test_short_or_degenerate_samples_are_explicit(self):
        short = diagnose_standardized_residuals([0.1, -0.1], lags=10)
        self.assertEqual(short["status"], "available")
        self.assertEqual(short["ljung_box_standardized"]["status"], "insufficient_data")

        degenerate = diagnose_standardized_residuals([0.5] * 30)
        self.assertEqual(degenerate["status"], "degenerate_series")

    def test_invalid_values_and_lag_configuration_are_rejected(self):
        for values in ([0.1, float("nan")], [0.1, float("inf")], [0.1, True], []):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "finite numeric"):
                    diagnose_standardized_residuals(values)

        for lags in (0, -1, True, 51, 1.5):
            with self.subTest(lags=lags):
                with self.assertRaises(ValueError):
                    diagnose_standardized_residuals([0.1, -0.1] * 20, lags=lags)


if __name__ == "__main__":
    unittest.main()
