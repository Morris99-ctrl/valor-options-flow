import math
import unittest

from packages.quant.bsm import calculate_greeks, implied_volatility, price_option


class TestBlackScholesMerton(unittest.TestCase):
    def test_classic_atm_call_and_put_reference_values(self):
        call = price_option(
            100.0, 100.0, 1.0, 0.20, "CALL",
            risk_free_rate=0.05, dividend_yield=0.0,
        )
        put = price_option(
            100.0, 100.0, 1.0, 0.20, "PUT",
            risk_free_rate=0.05, dividend_yield=0.0,
        )

        self.assertAlmostEqual(call, 10.4505835722, places=9)
        self.assertAlmostEqual(put, 5.5735260223, places=9)

    def test_put_call_parity_with_continuous_dividend_yield(self):
        spot = 125.0
        strike = 130.0
        expiry = 0.65
        rate = 0.037
        dividend_yield = 0.014
        volatility = 0.31
        call = price_option(
            spot, strike, expiry, volatility, "CALL", rate, dividend_yield
        )
        put = price_option(
            spot, strike, expiry, volatility, "PUT", rate, dividend_yield
        )
        expected = (
            spot * math.exp(-dividend_yield * expiry)
            - strike * math.exp(-rate * expiry)
        )
        self.assertAlmostEqual(call - put, expected, places=11)

    def test_reference_greeks_match_known_values(self):
        call = calculate_greeks(
            100.0, 100.0, 1.0, 0.20, "CALL",
            risk_free_rate=0.05, dividend_yield=0.0,
        )
        put = calculate_greeks(
            100.0, 100.0, 1.0, 0.20, "PUT",
            risk_free_rate=0.05, dividend_yield=0.0,
        )

        self.assertAlmostEqual(call["delta"], 0.6368306512, places=9)
        self.assertAlmostEqual(put["delta"], -0.3631693488, places=9)
        self.assertAlmostEqual(call["gamma"], 0.01876201735, places=10)
        self.assertAlmostEqual(call["vega"], 37.52403469, places=7)
        self.assertAlmostEqual(call["theta"], -6.4140275464, places=8)
        self.assertAlmostEqual(put["theta"], -1.6578804239, places=8)
        self.assertAlmostEqual(call["rho"], 53.2324815454, places=8)
        self.assertAlmostEqual(put["rho"], -41.8904609047, places=8)

    def test_greeks_match_finite_difference_sensitivities(self):
        spot = 102.0
        strike = 100.0
        expiry = 0.8
        volatility = 0.27
        rate = 0.04
        dividend_yield = 0.012
        h_spot = 1e-3
        h_vol = 1e-5
        h_rate = 1e-5
        h_time = 1e-5

        greeks = calculate_greeks(
            spot, strike, expiry, volatility, "CALL", rate, dividend_yield
        )
        up_spot = price_option(
            spot + h_spot, strike, expiry, volatility, "CALL", rate, dividend_yield
        )
        down_spot = price_option(
            spot - h_spot, strike, expiry, volatility, "CALL", rate, dividend_yield
        )
        base = price_option(
            spot, strike, expiry, volatility, "CALL", rate, dividend_yield
        )
        up_vol = price_option(
            spot, strike, expiry, volatility + h_vol, "CALL", rate, dividend_yield
        )
        down_vol = price_option(
            spot, strike, expiry, volatility - h_vol, "CALL", rate, dividend_yield
        )
        up_rate = price_option(
            spot, strike, expiry, volatility, "CALL", rate + h_rate, dividend_yield
        )
        down_rate = price_option(
            spot, strike, expiry, volatility, "CALL", rate - h_rate, dividend_yield
        )
        less_time = price_option(
            spot, strike, expiry - h_time, volatility, "CALL", rate, dividend_yield
        )
        more_time = price_option(
            spot, strike, expiry + h_time, volatility, "CALL", rate, dividend_yield
        )

        finite_delta = (up_spot - down_spot) / (2.0 * h_spot)
        finite_gamma = (up_spot - 2.0 * base + down_spot) / (h_spot * h_spot)
        finite_vega = (up_vol - down_vol) / (2.0 * h_vol)
        finite_rho = (up_rate - down_rate) / (2.0 * h_rate)
        finite_theta = (less_time - more_time) / (2.0 * h_time)

        self.assertAlmostEqual(greeks["delta"], finite_delta, places=7)
        self.assertAlmostEqual(greeks["gamma"], finite_gamma, places=6)
        self.assertAlmostEqual(greeks["vega"], finite_vega, places=6)
        self.assertAlmostEqual(greeks["rho"], finite_rho, places=6)
        self.assertAlmostEqual(greeks["theta"], finite_theta, places=6)

        up_vol_delta = calculate_greeks(
            spot, strike, expiry, volatility + h_vol, "CALL", rate, dividend_yield
        )["delta"]
        down_vol_delta = calculate_greeks(
            spot, strike, expiry, volatility - h_vol, "CALL", rate, dividend_yield
        )["delta"]
        less_time_delta = calculate_greeks(
            spot, strike, expiry - h_time, volatility, "CALL", rate, dividend_yield
        )["delta"]
        more_time_delta = calculate_greeks(
            spot, strike, expiry + h_time, volatility, "CALL", rate, dividend_yield
        )["delta"]
        finite_vanna = (up_vol_delta - down_vol_delta) / (2.0 * h_vol)
        finite_charm = (less_time_delta - more_time_delta) / (2.0 * h_time)
        self.assertAlmostEqual(greeks["vanna"], finite_vanna, places=6)
        self.assertAlmostEqual(greeks["charm"], finite_charm, places=6)

    def test_implied_volatility_round_trips_calls_and_puts(self):
        for option_type in ("CALL", "PUT"):
            market_price = price_option(
                145.0, 150.0, 0.72, 0.37, option_type,
                risk_free_rate=0.035, dividend_yield=0.015,
            )
            recovered = implied_volatility(
                market_price, 145.0, 150.0, 0.72, option_type,
                risk_free_rate=0.035, dividend_yield=0.015,
            )
            self.assertAlmostEqual(recovered, 0.37, places=8)

    def test_implied_volatility_rejects_prices_outside_no_arbitrage_bounds(self):
        with self.assertRaises(ValueError):
            implied_volatility(
                200.0, 100.0, 100.0, 1.0, "CALL",
                risk_free_rate=0.05,
            )
        with self.assertRaises(ValueError):
            implied_volatility(
                -0.01, 100.0, 100.0, 1.0, "PUT",
                risk_free_rate=0.05,
            )

    def test_implied_volatility_rejects_infinite_volatility_boundary(self):
        with self.assertRaisesRegex(ValueError, "no finite implied volatility"):
            implied_volatility(
                100.0, 100.0, 100.0, 1.0, "CALL",
                risk_free_rate=0.0,
            )

    def test_zero_volatility_pricing_uses_discounted_deterministic_payoff(self):
        call = price_option(
            100.0, 95.0, 1.0, 0.0, "CALL",
            risk_free_rate=0.05, dividend_yield=0.02,
        )
        expected = max(
            100.0 * math.exp(-0.02) - 95.0 * math.exp(-0.05), 0.0
        )
        self.assertAlmostEqual(call, expected, places=12)
        with self.assertRaises(ValueError):
            calculate_greeks(100.0, 95.0, 1.0, 0.0, "CALL")

    def test_invalid_inputs_fail_closed(self):
        invalid_cases = [
            {"spot": 0.0, "strike": 100.0, "time_to_expiry_years": 1.0, "volatility": 0.2},
            {"spot": 100.0, "strike": -1.0, "time_to_expiry_years": 1.0, "volatility": 0.2},
            {"spot": 100.0, "strike": 100.0, "time_to_expiry_years": 0.0, "volatility": 0.2},
            {"spot": 100.0, "strike": 100.0, "time_to_expiry_years": 1.0, "volatility": float("nan")},
            {"spot": 100.0, "strike": 100.0, "time_to_expiry_years": 1.0, "volatility": 0.2, "risk_free_rate": float("inf")},
        ]
        for case in invalid_cases:
            args = {
                "spot": case.get("spot", 100.0),
                "strike": case.get("strike", 100.0),
                "time_to_expiry_years": case.get("time_to_expiry_years", 1.0),
                "volatility": case.get("volatility", 0.2),
                "option_type": "CALL",
                "risk_free_rate": case.get("risk_free_rate", 0.0),
            }
            with self.subTest(case=case), self.assertRaises(ValueError):
                price_option(**args)

    def test_solver_rejects_invalid_tolerances_and_iteration_limits(self):
        with self.assertRaises(ValueError):
            implied_volatility(
                10.0, 100.0, 100.0, 1.0, "CALL", price_tolerance=0.0
            )
        with self.assertRaises(ValueError):
            implied_volatility(
                10.0, 100.0, 100.0, 1.0, "CALL", max_iterations=0
            )


if __name__ == "__main__":
    unittest.main()
