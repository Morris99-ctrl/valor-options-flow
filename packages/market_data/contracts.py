"""Strict, source-aware contracts for normalized market-data records.

These contracts intentionally keep provider observations separate from simulated
events and derived flow. They use only the Python standard library.
"""

from collections.abc import Mapping
from typing import Any
import math
import time


TRADE = "trade"
QUOTE = "quote"
OPTION_CHAIN_SNAPSHOT = "option_chain_snapshot"
BAR_SNAPSHOT = "bar_snapshot"
SYNTHETIC_EVENT = "synthetic_event"

RECORD_TYPES = frozenset({
    TRADE,
    QUOTE,
    OPTION_CHAIN_SNAPSHOT,
    BAR_SNAPSHOT,
    SYNTHETIC_EVENT,
})
SYNTHETIC_PROVIDER = "synthetic_generator"
SNAPSHOT_ONLY_PROVIDERS = frozenset({"yfinance"})


class MarketDataValidationError(ValueError):
    """Raised when a market-data record violates its normalized contract."""


def _require_non_empty_string(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise MarketDataValidationError(f"{field} must be a non-empty string")
    return value.strip()


def _require_integer(value: Any, field: str, *, nullable: bool = False) -> int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise MarketDataValidationError(f"{field} must be an integer" + (" or None" if nullable else ""))
    if value < 0:
        raise MarketDataValidationError(f"{field} must be non-negative")
    return value


def _require_finite_number(
    value: Any,
    field: str,
    *,
    nullable: bool = False,
    minimum: float | None = None,
) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MarketDataValidationError(f"{field} must be numeric" + (" or None" if nullable else ""))
    number = float(value)
    if not math.isfinite(number):
        raise MarketDataValidationError(f"{field} must be finite")
    if minimum is not None and number < minimum:
        raise MarketDataValidationError(f"{field} must be >= {minimum}")
    return number


def _validate_contract_snapshot(contract: Any, index: int) -> None:
    if not isinstance(contract, Mapping):
        raise MarketDataValidationError(f"contracts[{index}] must be a mapping")
    _require_non_empty_string(contract, "contract_id")
    _require_non_empty_string(contract, "expiry")
    _require_non_empty_string(contract, "cp")
    cp = str(contract["cp"]).upper()
    if cp not in {"CALL", "PUT", "C", "P"}:
        raise MarketDataValidationError(f"contracts[{index}].cp must identify a call or put")
    strike = _require_finite_number(contract.get("strike"), f"contracts[{index}].strike", minimum=0.0)
    if strike == 0:
        raise MarketDataValidationError(f"contracts[{index}].strike must be positive")
    if "last_trade_timestamp_ms" in contract:
        _require_integer(
            contract["last_trade_timestamp_ms"],
            f"contracts[{index}].last_trade_timestamp_ms",
            nullable=True,
        )
    if "dte" in contract:
        _require_integer(contract["dte"], f"contracts[{index}].dte")
    for field in ("bid", "ask", "last_price", "implied_volatility", "change", "percent_change"):
        if field in contract:
            minimum = 0.0 if field in {"bid", "ask", "last_price", "implied_volatility"} else None
            _require_finite_number(
                contract[field],
                f"contracts[{index}].{field}",
                nullable=True,
                minimum=minimum,
            )
    for field in ("volume", "open_interest"):
        if field in contract:
            _require_integer(contract[field], f"contracts[{index}].{field}", nullable=True)
    for field in ("contract_symbol", "currency"):
        if field in contract and contract[field] is not None and not isinstance(contract[field], str):
            raise MarketDataValidationError(f"contracts[{index}].{field} must be a string or None")
    if "in_the_money" in contract and contract["in_the_money"] is not None:
        if not isinstance(contract["in_the_money"], bool):
            raise MarketDataValidationError(f"contracts[{index}].in_the_money must be a boolean or None")
    if "quality_flags" in contract:
        flags = contract["quality_flags"]
        if not isinstance(flags, (list, tuple)) or any(
            not isinstance(flag, str) or not flag.strip() for flag in flags
        ):
            raise MarketDataValidationError(f"contracts[{index}].quality_flags must be a list of strings")
    if "raw_payload" in contract and contract["raw_payload"] is not None:
        if not isinstance(contract["raw_payload"], Mapping):
            raise MarketDataValidationError(f"contracts[{index}].raw_payload must be a mapping or None")


def validate_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate common provenance plus the shape of one normalized record.

    Missing source timestamps are represented explicitly as None. They must not
    be replaced with local receive time.
    """
    if not isinstance(record, Mapping):
        raise MarketDataValidationError("record must be a mapping")

    normalized = dict(record)
    provider = _require_non_empty_string(normalized, "provider")
    record_type = _require_non_empty_string(normalized, "record_type")
    if record_type not in RECORD_TYPES:
        raise MarketDataValidationError(f"unsupported record_type: {record_type}")

    if "source_timestamp_ms" not in normalized:
        raise MarketDataValidationError("source_timestamp_ms must be present; use None when unavailable")
    _require_integer(normalized["source_timestamp_ms"], "source_timestamp_ms", nullable=True)
    _require_integer(normalized.get("received_timestamp_ms"), "received_timestamp_ms")

    if not isinstance(normalized.get("is_synthetic"), bool):
        raise MarketDataValidationError("is_synthetic must be a boolean")

    quality_flags = normalized.get("quality_flags")
    if not isinstance(quality_flags, (list, tuple)) or any(
        not isinstance(flag, str) or not flag.strip() for flag in quality_flags
    ):
        raise MarketDataValidationError("quality_flags must be a list of non-empty strings")
    normalized["quality_flags"] = list(quality_flags)

    if normalized["is_synthetic"]:
        if provider != SYNTHETIC_PROVIDER or record_type != SYNTHETIC_EVENT:
            raise MarketDataValidationError(
                "synthetic records must use provider=synthetic_generator and record_type=synthetic_event"
            )
    elif provider == SYNTHETIC_PROVIDER or record_type == SYNTHETIC_EVENT:
        raise MarketDataValidationError("synthetic_generator records must be explicitly marked synthetic")

    if record_type in {QUOTE, TRADE} and provider in SNAPSHOT_ONLY_PROVIDERS:
        raise MarketDataValidationError(
            f"{provider} is snapshot-only and cannot publish {record_type} events"
        )

    if record_type == OPTION_CHAIN_SNAPSHOT:
        _require_non_empty_string(normalized, "ticker")
        _require_non_empty_string(normalized, "snapshot_id")
        expirations = normalized.get("expirations", [])
        if not isinstance(expirations, (list, tuple)) or any(
            not isinstance(expiry, str) or not expiry.strip() for expiry in expirations
        ):
            raise MarketDataValidationError("expirations must be a list of non-empty strings")
        underlying = normalized.get("underlying")
        if underlying is not None:
            if not isinstance(underlying, Mapping):
                raise MarketDataValidationError("underlying must be a mapping or None")
            if "spot" in underlying:
                _require_finite_number(underlying["spot"], "underlying.spot", nullable=True, minimum=0.0)
            if "source_timestamp_ms" in underlying:
                _require_integer(underlying["source_timestamp_ms"], "underlying.source_timestamp_ms", nullable=True)
        contracts = normalized.get("contracts")
        if not isinstance(contracts, (list, tuple)):
            raise MarketDataValidationError("contracts must be a list or tuple")
        for index, contract in enumerate(contracts):
            _validate_contract_snapshot(contract, index)

    elif record_type == BAR_SNAPSHOT:
        _require_non_empty_string(normalized, "ticker")
        _require_non_empty_string(normalized, "interval")
        if normalized["source_timestamp_ms"] is None:
            raise MarketDataValidationError("bar_snapshot requires a provider source timestamp")
        values = {
            field: _require_finite_number(normalized.get(field), field, minimum=0.0)
            for field in ("open", "high", "low", "close")
        }
        if values["high"] < max(values["open"], values["close"], values["low"]):
            raise MarketDataValidationError("bar high cannot be below open, low, or close")
        if values["low"] > min(values["open"], values["close"], values["high"]):
            raise MarketDataValidationError("bar low cannot be above open, high, or close")
        if "volume" in normalized:
            _require_integer(normalized["volume"], "volume", nullable=True)

    elif record_type == QUOTE:
        _validate_quote_payload(normalized)

    elif record_type == TRADE:
        _validate_trade_payload(normalized)

    elif record_type == SYNTHETIC_EVENT:
        event_kind = _require_non_empty_string(normalized, "event_kind")
        if event_kind == QUOTE:
            _validate_quote_payload(normalized)
        elif event_kind == TRADE:
            _validate_trade_payload(normalized)
        else:
            raise MarketDataValidationError("synthetic event_kind must be quote or trade")

    if "snapshot_id" in normalized and normalized["snapshot_id"] is not None:
        _require_non_empty_string(normalized, "snapshot_id")
    if "raw_payload" in normalized and normalized["raw_payload"] is not None:
        if not isinstance(normalized["raw_payload"], Mapping):
            raise MarketDataValidationError("raw_payload must be a mapping or None")

    return normalized


def _validate_quote_payload(record: Mapping[str, Any]) -> None:
    for field in ("contract_id", "ticker", "expiry", "cp"):
        _require_non_empty_string(record, field)
    if str(record["cp"]).upper() not in {"CALL", "PUT", "C", "P"}:
        raise MarketDataValidationError("cp must identify a call or put")
    _require_integer(record.get("dte"), "dte")
    strike = _require_finite_number(record.get("strike"), "strike", minimum=0.0)
    if strike == 0:
        raise MarketDataValidationError("strike must be positive")
    spot = _require_finite_number(record.get("spot"), "spot", nullable=True, minimum=0.0)
    if spot == 0:
        raise MarketDataValidationError("spot must be positive when supplied")
    for field in ("bid", "ask"):
        _require_finite_number(record.get(field), field, nullable=True, minimum=0.0)
    for field in ("open_interest", "day_volume"):
        _require_integer(record.get(field), field, nullable=True)


def _validate_trade_payload(record: Mapping[str, Any]) -> None:
    _require_non_empty_string(record, "contract_id")
    price = _require_finite_number(record.get("price"), "price", minimum=0.0)
    if price == 0:
        raise MarketDataValidationError("price must be positive")
    size = record.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise MarketDataValidationError("size must be a positive integer")
    exchange = _require_non_empty_string(record, "exchange")
    if exchange.upper() == "OPRA":
        raise MarketDataValidationError("OPRA is a reporting facility, not an execution venue")


def make_synthetic_event(
    event_kind: str,
    payload: Mapping[str, Any],
    *,
    received_timestamp_ms: int | None = None,
) -> dict[str, Any]:
    """Wrap generated quote/trade payloads with explicit simulation provenance."""
    if event_kind not in {QUOTE, TRADE}:
        raise MarketDataValidationError("event_kind must be quote or trade")
    if not isinstance(payload, Mapping):
        raise MarketDataValidationError("payload must be a mapping")

    event = dict(payload)
    legacy_timestamp = event.get("ts_ms")
    source_timestamp = event.pop("source_timestamp_ms", legacy_timestamp)
    event.update({
        "provider": SYNTHETIC_PROVIDER,
        "record_type": SYNTHETIC_EVENT,
        "event_kind": event_kind,
        "source_timestamp_ms": source_timestamp,
        "received_timestamp_ms": (
            int(time.time() * 1000) if received_timestamp_ms is None else received_timestamp_ms
        ),
        "is_synthetic": True,
        "quality_flags": list(event.get("quality_flags", [])),
    })
    return validate_record(event)


def validate_classifier_event(record: Mapping[str, Any], expected_kind: str) -> dict[str, Any]:
    """Validate and return a genuine or explicitly synthetic quote/trade event."""
    if expected_kind not in {QUOTE, TRADE}:
        raise MarketDataValidationError("expected_kind must be quote or trade")
    normalized = validate_record(record)

    if normalized["provider"] in SNAPSHOT_ONLY_PROVIDERS:
        raise MarketDataValidationError(
            f"{normalized['provider']} snapshots cannot enter the trade classifier"
        )
    if normalized["record_type"] == SYNTHETIC_EVENT:
        actual_kind = normalized["event_kind"]
    else:
        actual_kind = normalized["record_type"]

    if actual_kind != expected_kind:
        raise MarketDataValidationError(
            f"classifier expected {expected_kind}, received {normalized['record_type']}"
        )
    if normalized["source_timestamp_ms"] is None:
        raise MarketDataValidationError("classifier events require a source event timestamp")

    legacy_timestamp = normalized.get("ts_ms")
    if legacy_timestamp is not None and legacy_timestamp != normalized["source_timestamp_ms"]:
        raise MarketDataValidationError("ts_ms must match source_timestamp_ms when both are present")

    if expected_kind == QUOTE:
        for field in ("spot", "bid", "ask", "open_interest", "day_volume"):
            if normalized.get(field) is None:
                raise MarketDataValidationError(
                    f"classifier quote requires {field}; incomplete snapshots belong on the snapshot path"
                )

    return normalized
