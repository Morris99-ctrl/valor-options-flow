import unittest
from datetime import date, datetime, timedelta, timezone

from packages.quant.bsm import price_option
from packages.quant.vol_surface import build_implied_volatility_surface


FIXED_NOW = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
FIXED_NOW_MS = int(FIXED_NOW.timestamp() * 1000)


def make_snapshot(*, expiries=(30, 60), strikes=(90, 95, 100, 105, 110), volatility=0.24):
    contracts = []
    for days in expiries:
        expiry = (FIXED_NOW.date() + timedelta(days=days)).isoformat()
        time_years = days / 365.0
        for strike in strikes:
            for cp in ("CALL", "PUT"):
                mid = price_option(
                    100.0,
                    float(strike),
                    time_years,
                    volatility,
                    cp,
                    risk_free_rate=0.04,
                    dividend_yield=0.0,
                )
                contracts.append({
                    "contract_id": f"{expiry}:{strike}:{cp}",
                    "expiry": expiry,
                    "dte": days,
                    "strike": float(strike),
                    "cp": cp,
                    "bid": mid * 0.99,
                    "ask": mid * 1.01,
                    "last_price": mid,
                    "last_trade_timestamp_ms": FIXED_NOW_MS - 60_000,
                    "implied_volatility": volatility + 0.03,
                    "volume": 100,
                    "open_interest": 500,
                    "quality_flags": [],
                })
    return {
        "provider": "yfinance",
        "record_type": "option_chain_snapshot",
        "source_timestamp_ms": None,
        "received_timestamp_ms": FIXED_NOW_MS,
        "snapshot_id": "test-snapshot",
        "ticker": "SPY",
        "contracts": contracts,
        "underlying": {
            "spot": 100.0,
            "source_timestamp_ms": FIXED_NOW_MS - 30_000,
            "source": "test",
        },
        "is_synthetic": False,
        "quality_flags": [],
    }


class TestImpliedVolatilitySurface(unittest.TestCase):
    def setUp(self):
        self.snapshot = make_snapshot()

    def test_recovers_midpoint_iv_from_two_sided_quotes(self):
        result = build_implied_volatility_surface(
            self.snapshot,
            risk_free_rate=0.04,
            now_ms=FIXED_NOW_MS,
        )

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["summary"]["included_contract_count"], 20)
        for point in result["points"]:
            self.assertAlmostEqual(point["midpoint_iv"], 0.24, places=6)
            self.assertAlmostEqual(point["vendor_iv"], 0.27, places=8)
            self.assertAlmostEqual(point["vendor_minus_midpoint_iv"], 0.03, places=6)
            self.assertFalse(point["quote_timestamp_available"])

    def test_builds_expiry_slices_and_term_structure_in_ascending_order(self):
        result = build_implied_volatility_surface(
            self.snapshot,
            risk_free_rate=0.04,
            now_ms=FIXED_NOW_MS,
        )

        self.assertEqual([item["dte"] for item in result["expiries"]], [30, 60])
        self.assertEqual(len(result["term_structure"]), 2)
        self.assertIsNone(result["term_structure"][0]["change_from_previous_expiry"])
        self.assertAlmostEqual(
            result["term_structure"][1]["change_from_previous_expiry"], 0.0, places=6
        )

    def test_reports_25_delta_skew_only_when_both_wings_exist(self):
        result = build_implied_volatility_surface(
            self.snapshot,
            risk_free_rate=0.04,
            now_ms=FIXED_NOW_MS,
        )
        first = result["expiries"][0]
        self.assertIsNotNone(first["put_25d_iv"])
        self.assertIsNotNone(first["call_25d_iv"])
        self.assertAlmostEqual(first["risk_reversal_25d"], 0.0, places=5)

    def test_missing_and_crossed_quotes_are_excluded_without_last_price_fallback(self):
        snapshot = make_snapshot(expiries=(30,), strikes=(100,))
        snapshot["contracts"][0]["bid"] = None
        snapshot["contracts"][1]["bid"] = 5.0
        snapshot["contracts"][1]["ask"] = 4.0

        result = build_implied_volatility_surface(
            snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
        )

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["summary"]["included_contract_count"], 0)
        self.assertEqual(result["exclusions"]["missing_two_sided_quote"], 1)
        self.assertEqual(result["exclusions"]["crossed_market"], 1)

    def test_wide_spreads_are_excluded(self):
        snapshot = make_snapshot(expiries=(30,), strikes=(100,))
        snapshot["contracts"][0]["bid"] = 1.0
        snapshot["contracts"][0]["ask"] = 3.0

        result = build_implied_volatility_surface(
            snapshot,
            risk_free_rate=0.04,
            now_ms=FIXED_NOW_MS,
            max_relative_spread=0.5,
        )

        self.assertEqual(result["exclusions"]["spread_too_wide"], 1)

    def test_same_day_and_expired_contracts_are_excluded(self):
        snapshot = make_snapshot(expiries=(30,), strikes=(100,))
        today = FIXED_NOW.date().isoformat()
        snapshot["contracts"][0]["expiry"] = today
        snapshot["contracts"][1]["expiry"] = (
            FIXED_NOW.date() - timedelta(days=1)
        ).isoformat()

        result = build_implied_volatility_surface(
            snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
        )

        self.assertEqual(result["summary"]["included_contract_count"], 0)
        self.assertEqual(result["exclusions"]["same_day_or_expired"], 2)

    def test_stale_snapshots_are_rejected(self):
        snapshot = make_snapshot(expiries=(30,), strikes=(100,))
        snapshot["received_timestamp_ms"] = FIXED_NOW_MS - 301_000
        with self.assertRaisesRegex(ValueError, "older than max_age_seconds"):
            build_implied_volatility_surface(
                snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
            )

    def test_synthetic_snapshot_is_rejected(self):
        snapshot = make_snapshot()
        snapshot["is_synthetic"] = True
        with self.assertRaisesRegex(ValueError, "synthetic snapshots"):
            build_implied_volatility_surface(
                snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
            )

    def test_invalid_spot_and_spread_thresholds_fail_closed(self):
        snapshot = make_snapshot()
        snapshot["underlying"]["spot"] = 0.0
        with self.assertRaisesRegex(ValueError, "spot must be positive"):
            build_implied_volatility_surface(
                snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
            )

        snapshot = make_snapshot()
        with self.assertRaisesRegex(ValueError, "max_relative_spread"):
            build_implied_volatility_surface(
                snapshot,
                risk_free_rate=0.04,
                now_ms=FIXED_NOW_MS,
                max_relative_spread=5.1,
            )

    def test_duplicate_contract_ids_are_counted_and_not_double_used(self):
        snapshot = make_snapshot(expiries=(30,), strikes=(100,))
        snapshot["contracts"].append(dict(snapshot["contracts"][0]))
        result = build_implied_volatility_surface(
            snapshot, risk_free_rate=0.04, now_ms=FIXED_NOW_MS
        )
        self.assertEqual(result["summary"]["included_contract_count"], 2)
        self.assertEqual(result["exclusions"]["duplicate_contract_id"], 1)


if __name__ == "__main__":
    unittest.main()
