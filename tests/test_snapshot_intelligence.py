import unittest
from datetime import date

from packages.market_data.snapshot_intelligence import (
    build_gex_profile_from_snapshot,
    build_option_contract_history,
    classify_snapshot_freshness,
    compare_option_chain_snapshots,
    summarize_snapshot_quality,
)


def make_snapshot(
    *,
    ticker="NVDA",
    snapshot_id="yfinance:NVDA:test",
    received_timestamp_ms=1_000_000,
    contracts=None,
    spot=100.0,
):
    underlying = {"spot": spot, "source_timestamp_ms": None} if spot is not None else None
    return {
        "provider": "yfinance",
        "record_type": "option_chain_snapshot",
        "source_timestamp_ms": None,
        "received_timestamp_ms": received_timestamp_ms,
        "snapshot_id": snapshot_id,
        "ticker": ticker,
        "expirations": ["2026-12-28"],
        "contracts": list(contracts or []),
        "underlying": underlying,
        "is_synthetic": False,
        "quality_flags": [],
    }


def make_contract(
    contract_id="NVDA-C-100",
    *,
    cp="CALL",
    strike=100.0,
    bid=4.9,
    ask=5.1,
    last_price=5.0,
    volume=200,
    open_interest=1000,
    implied_volatility=0.20,
):
    return {
        "contract_id": contract_id,
        "expiry": "2026-12-28",
        "strike": strike,
        "cp": cp,
        "bid": bid,
        "ask": ask,
        "last_price": last_price,
        "volume": volume,
        "open_interest": open_interest,
        "implied_volatility": implied_volatility,
    }


class TestSnapshotFreshness(unittest.TestCase):
    def test_fresh_cached_stale_and_unavailable_buckets(self):
        now_ms = 2_000_000
        self.assertEqual(
            classify_snapshot_freshness(None, now_ms=now_ms)["status"],
            "unavailable",
        )
        self.assertEqual(
            classify_snapshot_freshness(
                {"received_timestamp_ms": now_ms - 60_000},
                now_ms=now_ms,
            )["status"],
            "fresh",
        )
        cached = classify_snapshot_freshness(
            {"received_timestamp_ms": now_ms - 61_000},
            now_ms=now_ms,
        )
        self.assertEqual(cached["status"], "cached")
        self.assertEqual(cached["age_seconds"], 61.0)
        self.assertEqual(
            classify_snapshot_freshness(
                {"received_timestamp_ms": now_ms - 300_001},
                now_ms=now_ms,
            )["status"],
            "stale",
        )

    def test_future_timestamp_is_flagged_without_negative_age(self):
        result = classify_snapshot_freshness(
            {"received_timestamp_ms": 2_000_001},
            now_ms=2_000_000,
        )
        self.assertEqual(result["status"], "fresh")
        self.assertEqual(result["age_seconds"], 0.0)
        self.assertTrue(result["clock_skew"])

    def test_invalid_timestamp_is_unavailable(self):
        result = classify_snapshot_freshness(
            {"received_timestamp_ms": None},
            now_ms=2_000_000,
        )
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "received_timestamp_unavailable")


class TestSnapshotQuality(unittest.TestCase):
    def test_reports_missing_fields_without_imputing_them(self):
        snapshot = make_snapshot(contracts=[
            make_contract(),
            make_contract(
                "NVDA-P-95",
                cp="PUT",
                strike=95.0,
                bid=None,
                ask=None,
                last_price=None,
                volume=None,
                open_interest=None,
                implied_volatility=None,
            ),
        ])
        result = summarize_snapshot_quality(snapshot)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["contract_count"], 2)
        self.assertEqual(result["missing_counts"]["bid"], 1)
        self.assertEqual(result["missing_counts"]["ask"], 1)
        self.assertEqual(result["missing_counts"]["volume"], 1)
        self.assertEqual(result["missing_counts"]["open_interest"], 1)
        self.assertEqual(result["missing_counts"]["implied_volatility"], 1)
        self.assertEqual(result["missing_counts"]["last_price"], 1)
        self.assertEqual(result["greeks_eligible_contracts"], 1)
        self.assertEqual(result["coverage_pct"], 50.0)

    def test_empty_snapshot_is_unavailable(self):
        result = summarize_snapshot_quality(make_snapshot())
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["contract_count"], 0)
        self.assertEqual(result["coverage_pct"], 0.0)


class TestSnapshotComparison(unittest.TestCase):
    def test_compares_observed_values_and_leaves_missing_values_uncompared(self):
        previous_contract = make_contract(
            bid=4.0,
            ask=4.2,
            last_price=4.1,
            volume=None,
            open_interest=500,
            implied_volatility=0.30,
        )
        current_contract = make_contract(
            bid=4.1,
            ask=4.3,
            last_price=None,
            volume=120,
            open_interest=550,
            implied_volatility=0.32,
        )
        previous = make_snapshot(
            snapshot_id="previous",
            contracts=[previous_contract, make_contract("REMOVED")],
        )
        current = make_snapshot(
            snapshot_id="current",
            contracts=[current_contract, make_contract("ADDED")],
        )

        result = compare_option_chain_snapshots(previous, current)
        self.assertEqual(result["matched_contracts"], 1)
        self.assertEqual(result["added_contract_ids"], ["ADDED"])
        self.assertEqual(result["removed_contract_ids"], ["REMOVED"])
        self.assertEqual(result["changed_contract_count"], 1)
        fields = result["changes"][0]["fields"]
        self.assertEqual(fields["open_interest"]["change"], 50.0)
        self.assertAlmostEqual(fields["implied_volatility"]["change"], 0.02)
        self.assertFalse(fields["volume"]["comparable"])
        self.assertIsNone(fields["volume"]["change"])
        self.assertFalse(fields["last_price"]["comparable"])
        self.assertIsNone(fields["last_price"]["change"])

    def test_rejects_cross_ticker_comparison(self):
        with self.assertRaises(ValueError):
            compare_option_chain_snapshots(
                make_snapshot(ticker="NVDA"),
                make_snapshot(ticker="SPY"),
            )


class TestOptionContractHistory(unittest.TestCase):
    @staticmethod
    def observation(snapshot_id, received_timestamp_ms, contract):
        row = {
            "snapshot_id": snapshot_id,
            "ticker": "NVDA",
            "provider": "yfinance",
            "source_timestamp_ms": None,
            "received_timestamp_ms": received_timestamp_ms,
            "contract_id": "NVDA-C-100",
            "contract_symbol": "NVDA271217C00100000",
            "expiry": "2027-12-17",
            "dte": 364,
            "strike": 100.0,
            "cp": "CALL",
        }
        row.update(contract)
        return row

    def test_builds_chronological_history_and_observed_endpoint_changes(self):
        older = self.observation(
            "snapshot-old",
            1_000,
            make_contract(
                open_interest=100,
                volume=20,
                implied_volatility=0.20,
                last_price=4.0,
            ),
        )
        newer = self.observation(
            "snapshot-new",
            3_000,
            make_contract(
                open_interest=150,
                volume=35,
                implied_volatility=0.25,
                last_price=4.5,
            ),
        )

        # Repository queries are newest-first, but the history response is chronological.
        result = build_option_contract_history([newer, older])

        self.assertEqual(result["ticker"], "NVDA")
        self.assertEqual(result["contract_id"], "NVDA-C-100")
        self.assertEqual(result["observation_count"], 2)
        self.assertEqual(result["first_snapshot_id"], "snapshot-old")
        self.assertEqual(result["latest_snapshot_id"], "snapshot-new")
        self.assertEqual(
            [point["snapshot_id"] for point in result["observations"]],
            ["snapshot-old", "snapshot-new"],
        )
        self.assertEqual(result["fields"]["open_interest"]["change"], 50.0)
        self.assertEqual(result["fields"]["volume"]["change"], 15.0)
        self.assertAlmostEqual(result["fields"]["implied_volatility"]["change"], 0.05)
        self.assertEqual(result["fields"]["last_price"]["percent_change"], 12.5)
        self.assertTrue(result["fields"]["open_interest"]["comparable"])
        self.assertTrue(any("not verified interval execution volume" in warning
                            for warning in result["interpretation_warnings"]))

    def test_missing_endpoint_values_are_not_imputed_or_compared(self):
        older = self.observation(
            "snapshot-old",
            1_000,
            make_contract(open_interest=None, implied_volatility=0.20),
        )
        newer = self.observation(
            "snapshot-new",
            2_000,
            make_contract(open_interest=150, implied_volatility=None),
        )

        result = build_option_contract_history([older, newer])

        self.assertFalse(result["fields"]["open_interest"]["comparable"])
        self.assertIsNone(result["fields"]["open_interest"]["change"])
        self.assertFalse(result["fields"]["implied_volatility"]["comparable"])
        self.assertIsNone(result["fields"]["implied_volatility"]["change"])
        self.assertIsNone(result["observations"][0]["open_interest"])
        self.assertIsNone(result["observations"][1]["implied_volatility"])

    def test_rejects_mixed_contracts_and_invalid_receive_timestamps(self):
        first = self.observation(
            "snapshot-old",
            1_000,
            make_contract(),
        )
        other = dict(first)
        other["snapshot_id"] = "snapshot-other-contract"
        other["contract_id"] = "NVDA-P-100"
        with self.assertRaises(ValueError):
            build_option_contract_history([first, other])

        other_provider = dict(first)
        other_provider["snapshot_id"] = "snapshot-other-provider"
        other_provider["provider"] = "another-provider"
        with self.assertRaises(ValueError):
            build_option_contract_history([first, other_provider])

        invalid_timestamp = dict(first)
        invalid_timestamp["snapshot_id"] = "snapshot-invalid"
        invalid_timestamp["received_timestamp_ms"] = True
        with self.assertRaises(ValueError):
            build_option_contract_history([invalid_timestamp])



class TestSnapshotGexProfile(unittest.TestCase):
    def test_builds_profile_from_snapshot_fields(self):
        snapshot = make_snapshot(contracts=[
            make_contract(),
            make_contract(
                "NVDA-P-100",
                cp="PUT",
                bid=4.8,
                ask=5.2,
                last_price=5.0,
                volume=300,
                open_interest=1200,
                implied_volatility=0.25,
            ),
        ])
        profile = build_gex_profile_from_snapshot(
            snapshot,
            as_of_date=date(2026, 12, 18),
        )
        self.assertIsNotNone(profile)
        self.assertEqual(profile["source_snapshot_id"], snapshot["snapshot_id"])
        self.assertEqual(profile["source_timestamp_ms"], None)
        self.assertEqual(profile["eligible_contract_count"], 2)
        self.assertGreater(profile["total_call_gex"], 0.0)
        self.assertLess(profile["total_put_gex"], 0.0)
        self.assertEqual(profile["surface"]["is_modelled"], True)
        self.assertIn("not observed dealer inventory", profile["interpretation_warning"])

    def test_missing_spot_or_required_iv_and_oi_withholds_gex(self):
        no_spot = make_snapshot(spot=None, contracts=[make_contract()])
        self.assertIsNone(
            build_gex_profile_from_snapshot(
                no_spot,
                as_of_date=date(2026, 12, 18),
            )
        )

        missing_inputs = make_snapshot(contracts=[
            make_contract(open_interest=None, implied_volatility=0.20),
            make_contract("NVDA-P-95", cp="PUT", open_interest=500, implied_volatility=None),
        ])
        self.assertIsNone(
            build_gex_profile_from_snapshot(
                missing_inputs,
                as_of_date=date(2026, 12, 18),
            )
        )

    def test_missing_quote_and_volume_fields_do_not_become_premium(self):
        snapshot = make_snapshot(contracts=[
            make_contract(bid=None, ask=None, last_price=None, volume=None),
        ])
        profile = build_gex_profile_from_snapshot(
            snapshot,
            as_of_date=date(2026, 12, 18),
        )
        self.assertIsNotNone(profile)
        self.assertEqual(profile["call_prem"], 0.0)
        self.assertEqual(profile["call_prem_observations"], 0)
        self.assertEqual(profile["bias"], "UNAVAILABLE")
        self.assertIn("not execution-tape premium", profile["premium_basis"])

    def test_zero_open_interest_does_not_create_exposure_profile(self):
        snapshot = make_snapshot(contracts=[
            make_contract(open_interest=0, volume=500),
        ])
        self.assertIsNone(
            build_gex_profile_from_snapshot(
                snapshot,
                as_of_date=date(2026, 12, 18),
            )
        )


if __name__ == "__main__":
    unittest.main()
