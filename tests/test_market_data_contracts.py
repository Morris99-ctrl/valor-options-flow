import math
import unittest

from packages.market_data.contracts import (
    BAR_SNAPSHOT,
    OPTION_CHAIN_SNAPSHOT,
    MarketDataValidationError,
    make_synthetic_event,
    validate_record,
)


class TestMarketDataContracts(unittest.TestCase):
    def test_snapshot_preserves_missing_source_values_and_timestamp(self):
        snapshot = {
            "provider": "yfinance",
            "record_type": OPTION_CHAIN_SNAPSHOT,
            "source_timestamp_ms": None,
            "received_timestamp_ms": 1_800_000_000_000,
            "snapshot_id": "yfinance:NVDA:1800000000000",
            "ticker": "NVDA",
            "contracts": [{
                "contract_id": "NVDA_2027-01-15_150_C",
                "expiry": "2027-01-15",
                "strike": 150.0,
                "cp": "CALL",
                "bid": None,
                "ask": None,
                "last_price": None,
                "volume": None,
                "open_interest": None,
                "implied_volatility": None,
            }],
            "is_synthetic": False,
            "quality_flags": ["missing_bid", "missing_ask"],
        }

        normalized = validate_record(snapshot)

        self.assertIsNone(normalized["source_timestamp_ms"])
        self.assertEqual(normalized["received_timestamp_ms"], 1_800_000_000_000)
        contract = normalized["contracts"][0]
        self.assertIsNone(contract["bid"])
        self.assertIsNone(contract["ask"])
        self.assertIsNone(contract["last_price"])
        self.assertIsNone(contract["volume"])
        self.assertIsNone(contract["open_interest"])
        self.assertIsNone(contract["implied_volatility"])

    def test_missing_source_timestamp_is_not_silently_backfilled(self):
        record = {
            "provider": "yfinance",
            "record_type": OPTION_CHAIN_SNAPSHOT,
            "received_timestamp_ms": 1_800_000_000_000,
            "snapshot_id": "snapshot-2",
            "ticker": "SPY",
            "contracts": [],
            "is_synthetic": False,
            "quality_flags": [],
        }
        with self.assertRaisesRegex(MarketDataValidationError, "source_timestamp_ms must be present"):
            validate_record(record)

    def test_rejects_non_finite_snapshot_values(self):
        snapshot = {
            "provider": "yfinance",
            "record_type": OPTION_CHAIN_SNAPSHOT,
            "source_timestamp_ms": None,
            "received_timestamp_ms": 1_800_000_000_000,
            "snapshot_id": "snapshot-3",
            "ticker": "SPY",
            "contracts": [{
                "contract_id": "SPY_2027-01-15_600_P",
                "expiry": "2027-01-15",
                "strike": 600.0,
                "cp": "PUT",
                "bid": math.nan,
            }],
            "is_synthetic": False,
            "quality_flags": [],
        }
        with self.assertRaises(MarketDataValidationError):
            validate_record(snapshot)

    def test_bar_snapshot_requires_provider_timestamp_and_valid_ohlc(self):
        bar = {
            "provider": "market_vendor",
            "record_type": BAR_SNAPSHOT,
            "source_timestamp_ms": 1_800_000_000_000,
            "received_timestamp_ms": 1_800_000_000_100,
            "ticker": "SPY",
            "interval": "1m",
            "open": 600.0,
            "high": 602.0,
            "low": 599.5,
            "close": 601.0,
            "volume": 1000,
            "is_synthetic": False,
            "quality_flags": [],
        }
        self.assertEqual(validate_record(bar)["close"], 601.0)

        invalid_bar = {**bar, "high": 598.0}
        with self.assertRaises(MarketDataValidationError):
            validate_record(invalid_bar)

    def test_synthetic_event_requires_explicit_synthetic_provenance(self):
        event = make_synthetic_event(
            "trade",
            {
                "ts_ms": 1234,
                "contract_id": "SPY_2027-01-15_600_P",
                "price": 2.5,
                "size": 10,
                "exchange": "CBOE",
            },
            received_timestamp_ms=5678,
        )
        self.assertEqual(event["provider"], "synthetic_generator")
        self.assertEqual(event["record_type"], "synthetic_event")
        self.assertEqual(event["event_kind"], "trade")
        self.assertTrue(event["is_synthetic"])
        self.assertEqual(event["source_timestamp_ms"], 1234)
        self.assertEqual(event["received_timestamp_ms"], 5678)

    def test_opra_is_not_accepted_as_an_execution_venue(self):
        with self.assertRaisesRegex(MarketDataValidationError, "not an execution venue"):
            make_synthetic_event(
                "trade",
                {
                    "ts_ms": 1234,
                    "contract_id": "SPY_2027-01-15_600_P",
                    "price": 2.5,
                    "size": 10,
                    "exchange": "OPRA",
                },
                received_timestamp_ms=5678,
            )


if __name__ == "__main__":
    unittest.main()
