import unittest
from datetime import datetime, timedelta, timezone

from packages.quant.bsm import price_option
from packages.quant.vol_history import (
    build_contract_iv_history,
    build_historical_volatility_intelligence,
)


BASE_TIME = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
BASE_MS = int(BASE_TIME.timestamp() * 1000)


def make_snapshot(index, volatility=0.25, provider="yfinance"):
    observed_at = BASE_TIME + timedelta(days=index)
    received_ms = int(observed_at.timestamp() * 1000)
    contracts = []
    expiries = (
        BASE_TIME.date() + timedelta(days=60),
        BASE_TIME.date() + timedelta(days=90),
    )
    for expiry_index, expiry_date in enumerate(expiries):
        expiry = expiry_date.isoformat()
        dte = (expiry_date - observed_at.date()).days
        expiry_volatility = volatility + expiry_index * 0.01
        for strike in (90.0, 100.0, 110.0):
            for cp in ("CALL", "PUT"):
                midpoint = price_option(
                    100.0,
                    strike,
                    dte / 365.0,
                    expiry_volatility,
                    cp,
                    risk_free_rate=0.045,
                    dividend_yield=0.0,
                )
                contracts.append({
                    "contract_id": f"SPY:{expiry}:{strike}:{cp}",
                    "expiry": expiry,
                    "dte": dte,
                    "strike": strike,
                    "cp": cp,
                    "bid": max(0.001, midpoint - 0.01),
                    "ask": midpoint + 0.01,
                    "last_price": midpoint,
                    "last_trade_timestamp_ms": received_ms - 30_000,
                    "implied_volatility": expiry_volatility + 0.02,
                    "volume": 100,
                    "open_interest": 500,
                })
    return {
        "provider": provider,
        "record_type": "option_chain_snapshot",
        "source_timestamp_ms": None,
        "received_timestamp_ms": received_ms,
        "snapshot_id": f"{provider}:SPY:{received_ms}",
        "ticker": "SPY",
        "expirations": [item.isoformat() for item in expiries],
        "contracts": contracts,
        "underlying": {
            "spot": 100.0,
            "source_timestamp_ms": received_ms - 30_000,
            "source": "test",
        },
        "is_synthetic": False,
        "quality_flags": [],
    }


class TestHistoricalVolatilityIntelligence(unittest.TestCase):
    def test_rebuilds_snapshots_chronologically_using_each_receive_date(self):
        newest = make_snapshot(2, 0.27)
        oldest = make_snapshot(0, 0.25)
        middle = make_snapshot(1, 0.26)

        result = build_historical_volatility_intelligence(
            [newest, middle, oldest],
            reference_dte=60,
            max_reference_dte_distance=5,
        )

        self.assertEqual(
            [item["snapshot_id"] for item in result["observations"]],
            [oldest["snapshot_id"], middle["snapshot_id"], newest["snapshot_id"]],
        )
        self.assertEqual([item["observation_gap_seconds"] for item in result["observations"]], [None, 86400.0, 86400.0])
        self.assertEqual(
            [item["reference"]["observed_dte"] for item in result["observations"]],
            [60, 59, 58],
        )
        self.assertEqual(result["assumptions"]["timestamp_basis"], "local received_timestamp_ms; not an exchange quote timestamp")

    def test_historical_percentile_uses_prior_observations_only(self):
        snapshots = [make_snapshot(index, 0.15 + index * 0.01) for index in range(21)]

        result = build_historical_volatility_intelligence(
            snapshots,
            reference_dte=60,
            max_reference_dte_distance=25,
            min_history_observations=20,
            iv_change_threshold=0.005,
        )

        first = result["observations"][0]["reference"]
        latest = result["latest"]["reference"]
        self.assertEqual(first["historical_percentile_status"], "insufficient_history")
        self.assertIsNone(first["historical_percentile"])
        self.assertEqual(latest["historical_percentile_status"], "available")
        self.assertEqual(latest["historical_observations_used"], 20)
        self.assertEqual(latest["historical_percentile"], 100.0)
        self.assertEqual(result["latest"]["regime"]["volatility"], "elevated_volatility")
        self.assertEqual(result["latest"]["regime"]["iv_trend"], "rising")

    def test_percentile_is_withheld_when_history_is_too_short(self):
        result = build_historical_volatility_intelligence(
            [make_snapshot(0), make_snapshot(1)],
            reference_dte=60,
            max_reference_dte_distance=5,
            min_history_observations=20,
        )

        self.assertEqual(result["latest"]["regime"]["volatility"], "insufficient_history")
        self.assertEqual(
            result["latest"]["reference"]["historical_percentile_status"],
            "insufficient_history",
        )

    def test_duplicate_snapshot_ids_are_deduplicated(self):
        snapshot = make_snapshot(0)
        result = build_historical_volatility_intelligence(
            [snapshot, dict(snapshot)],
            reference_dte=60,
            max_reference_dte_distance=5,
        )

        self.assertEqual(result["observation_count"], 1)
        self.assertEqual(result["duplicate_snapshot_count"], 1)

    def test_provider_mixing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "multiple providers"):
            build_historical_volatility_intelligence(
                [make_snapshot(0), make_snapshot(1, provider="other")],
                reference_dte=60,
                max_reference_dte_distance=5,
            )

    def test_contract_changes_compare_only_adjacent_valid_observations(self):
        snapshots = [make_snapshot(0, 0.24), make_snapshot(1, 0.28), make_snapshot(2, 0.31)]
        contract_id = snapshots[0]["contracts"][0]["contract_id"]

        result = build_contract_iv_history(
            snapshots,
            contract_id,
            risk_free_rate=0.045,
        )

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["included_observation_count"], 3)
        self.assertEqual(len(result["changes"]), 2)
        self.assertAlmostEqual(result["changes"][0]["midpoint_iv_change"], 0.04, places=5)
        self.assertAlmostEqual(result["changes"][1]["midpoint_iv_change"], 0.03, places=5)
        self.assertAlmostEqual(result["changes"][0]["provider_iv_change"], 0.04, places=5)
        self.assertAlmostEqual(result["changes"][0]["current_midpoint_iv"], 0.28, places=5)
        self.assertAlmostEqual(result["observations"][1]["vendor_iv"], 0.30, places=5)
        self.assertNotEqual(
            result["changes"][0]["current_midpoint_iv"],
            result["observations"][1]["vendor_iv"],
        )

    def test_missing_contract_observation_breaks_adjacent_comparison(self):
        first = make_snapshot(0, 0.24)
        middle = make_snapshot(1, 0.26)
        last = make_snapshot(2, 0.28)
        contract_id = first["contracts"][0]["contract_id"]
        middle["contracts"] = [
            item for item in middle["contracts"] if item["contract_id"] != contract_id
        ]

        result = build_contract_iv_history([first, middle, last], contract_id)

        self.assertEqual(result["not_observed_count"], 1)
        self.assertEqual(len(result["changes"]), 0)
        self.assertEqual(result["status"], "insufficient_comparisons")

    def test_unknown_contract_is_reported(self):
        with self.assertRaisesRegex(LookupError, "not observed"):
            build_contract_iv_history([make_snapshot(0)], "missing-contract")

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "reference_dte"):
            build_historical_volatility_intelligence(
                [make_snapshot(0)], reference_dte=0
            )
        with self.assertRaisesRegex(ValueError, "min_history_observations"):
            build_historical_volatility_intelligence(
                [make_snapshot(0)], min_history_observations=1
            )


if __name__ == "__main__":
    unittest.main()
