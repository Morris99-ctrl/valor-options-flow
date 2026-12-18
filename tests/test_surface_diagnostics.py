import unittest

from packages.quant.surface_diagnostics import analyze_surface_static_arbitrage


def make_surface():
    points = []
    expiry_specs = [
        ("2027-01-17", 30, 0.20),
        ("2027-02-16", 60, 0.20),
    ]
    call_prices = {90.0: 15.0, 100.0: 8.0, 110.0: 4.0}
    for expiry, dte, volatility in expiry_specs:
        for strike, call_mid in call_prices.items():
            put_mid = call_mid - (100.0 - strike)
            for cp, midpoint in (("CALL", call_mid), ("PUT", put_mid)):
                points.append({
                    "contract_id": f"{expiry}:{strike}:{cp}",
                    "expiry": expiry,
                    "dte": dte,
                    "strike": strike,
                    "cp": cp,
                    "bid": midpoint - 0.05,
                    "ask": midpoint + 0.05,
                    "midpoint": midpoint,
                    "spread": 0.10,
                    "midpoint_iv": volatility,
                })
    return {
        "status": "available",
        "ticker": "SPY",
        "spot": 100.0,
        "risk_free_rate": 0.0,
        "dividend_yield": 0.0,
        "points": points,
    }


class TestSurfaceStaticArbitrageDiagnostics(unittest.TestCase):
    def test_clean_surface_passes_all_available_checks(self):
        result = analyze_surface_static_arbitrage(make_surface())

        self.assertEqual(result["status"], "pass")
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["interpolation_used"])
        self.assertFalse(result["surface_modified"])
        for name in (
            "call_price_monotonicity",
            "vertical_spread_bounds",
            "butterfly_convexity",
            "put_call_parity",
            "calendar_total_variance",
        ):
            self.assertEqual(result["checks"][name]["status"], "pass", name)
            self.assertEqual(result["checks"][name]["violation_count"], 0, name)

    def test_call_price_increase_flags_monotonicity_and_vertical_spread(self):
        surface = make_surface()
        for point in surface["points"]:
            if point["expiry"] == "2027-01-17" and point["cp"] == "CALL" and point["strike"] == 100.0:
                point["midpoint"] = 16.0

        result = analyze_surface_static_arbitrage(surface)

        self.assertEqual(result["checks"]["call_price_monotonicity"]["status"], "warning")
        self.assertEqual(result["checks"]["call_price_monotonicity"]["violation_count"], 1)
        self.assertGreater(
            result["checks"]["vertical_spread_bounds"]["violation_count"], 0
        )

    def test_steepening_call_price_slope_flags_butterfly_convexity(self):
        surface = make_surface()
        for point in surface["points"]:
            if point["expiry"] == "2027-01-17" and point["cp"] == "CALL" and point["strike"] == 110.0:
                point["midpoint"] = 0.0

        result = analyze_surface_static_arbitrage(surface)

        check = result["checks"]["butterfly_convexity"]
        self.assertEqual(check["status"], "warning")
        self.assertEqual(check["violation_count"], 1)
        self.assertAlmostEqual(check["violations"][0]["left_slope"], -0.7)
        self.assertAlmostEqual(check["violations"][0]["right_slope"], -0.8)

    def test_put_call_parity_violation_is_flagged_only_for_matched_sides(self):
        surface = make_surface()
        for point in surface["points"]:
            if point["expiry"] == "2027-01-17" and point["cp"] == "PUT" and point["strike"] == 100.0:
                point["midpoint"] = 10.0

        result = analyze_surface_static_arbitrage(surface)

        check = result["checks"]["put_call_parity"]
        self.assertEqual(check["status"], "warning")
        self.assertEqual(check["violation_count"], 1)
        self.assertEqual(check["violations"][0]["strike"], 100.0)

    def test_calendar_check_flags_decreasing_total_variance(self):
        surface = make_surface()
        for point in surface["points"]:
            if point["expiry"] == "2027-02-16" and point["cp"] == "CALL":
                point["midpoint_iv"] = 0.10
            elif point["expiry"] == "2027-01-17" and point["cp"] == "CALL":
                point["midpoint_iv"] = 0.30

        result = analyze_surface_static_arbitrage(surface)

        check = result["checks"]["calendar_total_variance"]
        self.assertEqual(check["status"], "warning")
        self.assertEqual(check["violation_count"], 3)
        self.assertTrue(
            all(item["longer_total_variance"] < item["shorter_total_variance"]
                for item in check["violations"])
        )

    def test_duplicate_call_strikes_are_excluded_from_call_curve(self):
        surface = make_surface()
        duplicate = dict(surface["points"][0])
        duplicate["contract_id"] = "duplicate-call-at-90"
        surface["points"].append(duplicate)

        result = analyze_surface_static_arbitrage(surface)

        self.assertEqual(result["summary"]["duplicate_call_strikes_excluded"], 1)

    def test_sparse_surface_reports_insufficient_data_instead_of_pass(self):
        surface = make_surface()
        surface["points"] = [
            point for point in surface["points"]
            if point["expiry"] == "2027-01-17"
            and point["strike"] == 100.0
            and point["cp"] == "CALL"
        ]

        result = analyze_surface_static_arbitrage(surface)

        self.assertEqual(result["checks"]["call_price_monotonicity"]["status"], "insufficient_data")
        self.assertEqual(result["checks"]["butterfly_convexity"]["status"], "insufficient_data")
        self.assertEqual(result["checks"]["put_call_parity"]["status"], "insufficient_data")
        self.assertEqual(result["checks"]["calendar_total_variance"]["status"], "insufficient_data")

    def test_rejects_invalid_tolerances(self):
        with self.assertRaisesRegex(ValueError, "price_tolerance"):
            analyze_surface_static_arbitrage(make_surface(), price_tolerance=-0.01)
        with self.assertRaisesRegex(ValueError, "forward_moneyness_tolerance"):
            analyze_surface_static_arbitrage(
                make_surface(), forward_moneyness_tolerance=1.1
            )

    def test_rejects_surface_without_valid_spot(self):
        surface = make_surface()
        surface["spot"] = 0.0
        with self.assertRaisesRegex(ValueError, "spot"):
            analyze_surface_static_arbitrage(surface)


if __name__ == "__main__":
    unittest.main()
