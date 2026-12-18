"""Observed quote based implied volatility surface analytics.

The module deliberately builds raw smile nodes rather than fitting or smoothing
a surface. It uses only valid two-sided bid/ask markets for BSM inversion.
Provider supplied IV is returned separately and is never substituted for a
failed midpoint inversion.
"""

from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import math
from statistics import median
from typing import Any, Dict, Mapping, Optional

from packages.quant.bsm import calculate_greeks, implied_volatility


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _required_finite(name: str, value: Any) -> float:
    number = _finite_number(value)
    if number is None:
        raise ValueError(f"{name} must be a finite number")
    return number


def _expiry_date(value: Any) -> Optional[date]:
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def _rounded(value: Optional[float], digits: int = 8) -> Optional[float]:
    return round(value, digits) if value is not None else None


def _nearest_delta(points: list[dict[str, Any]], target: float, *, option_type: str, spot: float):
    candidates = []
    for point in points:
        if point["cp"] != option_type:
            continue
        if option_type == "CALL" and point["strike"] < spot:
            continue
        if option_type == "PUT" and point["strike"] > spot:
            continue
        candidates.append(point)
    if not candidates:
        return None
    return min(candidates, key=lambda point: abs(abs(point["delta"]) - target))


def build_implied_volatility_surface(
    snapshot: Mapping[str, Any],
    *,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    now_ms: Optional[int] = None,
    max_age_seconds: int = 300,
    max_relative_spread: float = 0.50,
) -> Dict[str, Any]:
    """Build raw IV smile nodes from one persisted option-chain snapshot.

    midpoint_iv is inverted from (bid + ask) / 2. Last trade prices are
    intentionally excluded because their timestamps do not establish a quote.
    vendor_iv is retained as a separate provider field for comparison.

    Expiration is date-only in the current provider contract. ACT/365 uses the
    number of calendar dates remaining, so same-day expiries are excluded
    rather than assigned an invented intraday expiry time.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("snapshot must be a mapping")
    if snapshot.get("record_type") != "option_chain_snapshot":
        raise ValueError("snapshot must be an option_chain_snapshot record")
    if snapshot.get("is_synthetic") is not False:
        raise ValueError("synthetic snapshots cannot be used for an observed IV surface")

    ticker = snapshot.get("ticker")
    if not isinstance(ticker, str) or not ticker.strip():
        raise ValueError("snapshot ticker must be a non-empty string")
    ticker = ticker.strip().upper()

    underlying = snapshot.get("underlying")
    underlying = underlying if isinstance(underlying, Mapping) else {}
    spot = _required_finite("underlying.spot", underlying.get("spot"))
    if spot <= 0.0:
        raise ValueError("underlying spot must be positive")
    rate = _required_finite("risk_free_rate", risk_free_rate)
    div_yield = _required_finite("dividend_yield", dividend_yield)

    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or not 1 <= max_age_seconds <= 86400:
        raise ValueError("max_age_seconds must be an integer between 1 and 86400")
    spread_limit = _required_finite("max_relative_spread", max_relative_spread)
    if not 0.0 <= spread_limit <= 5.0:
        raise ValueError("max_relative_spread must be between 0 and 5")

    received_ms = snapshot.get("received_timestamp_ms")
    if isinstance(received_ms, bool) or not isinstance(received_ms, int) or received_ms < 0:
        raise ValueError("snapshot received_timestamp_ms must be a non-negative integer")
    current_ms = (
        int(datetime.now(timezone.utc).timestamp() * 1000)
        if now_ms is None else now_ms
    )
    if isinstance(current_ms, bool) or not isinstance(current_ms, int) or current_ms < 0:
        raise ValueError("now_ms must be a non-negative integer")
    age_seconds = max(0.0, (current_ms - received_ms) / 1000.0)
    if age_seconds > max_age_seconds:
        raise ValueError("snapshot is older than max_age_seconds")

    current_date = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc).date()
    contracts = snapshot.get("contracts")
    if not isinstance(contracts, (list, tuple)):
        raise ValueError("snapshot contracts must be a list or tuple")

    points: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    seen_contract_ids: set[str] = set()

    for contract in contracts:
        if not isinstance(contract, Mapping):
            exclusions["invalid_contract"] += 1
            continue

        contract_id = contract.get("contract_id")
        if not isinstance(contract_id, str) or not contract_id.strip():
            exclusions["missing_contract_id"] += 1
            continue
        contract_id = contract_id.strip()
        if contract_id in seen_contract_ids:
            exclusions["duplicate_contract_id"] += 1
            continue
        seen_contract_ids.add(contract_id)

        expiry_text = contract.get("expiry")
        expiry = _expiry_date(expiry_text)
        if expiry is None:
            exclusions["invalid_expiry"] += 1
            continue
        dte = (expiry - current_date).days
        if dte <= 0:
            exclusions["same_day_or_expired"] += 1
            continue
        time_years = dte / 365.0

        option_value = contract.get("cp")
        normalized_cp = option_value.strip().upper() if isinstance(option_value, str) else ""
        if normalized_cp in {"C", "CALL"}:
            cp = "CALL"
        elif normalized_cp in {"P", "PUT"}:
            cp = "PUT"
        else:
            exclusions["invalid_option_type"] += 1
            continue

        strike = _finite_number(contract.get("strike"))
        if strike is None or strike <= 0.0:
            exclusions["invalid_strike"] += 1
            continue

        bid = _finite_number(contract.get("bid"))
        ask = _finite_number(contract.get("ask"))
        if bid is None or ask is None:
            exclusions["missing_two_sided_quote"] += 1
            continue
        if bid < 0.0 or ask <= 0.0:
            exclusions["non_positive_quote"] += 1
            continue
        if ask < bid:
            exclusions["crossed_market"] += 1
            continue

        midpoint = (bid + ask) / 2.0
        if midpoint <= 0.0:
            exclusions["zero_midpoint"] += 1
            continue
        spread = ask - bid
        relative_spread = spread / midpoint
        if relative_spread > spread_limit:
            exclusions["spread_too_wide"] += 1
            continue

        try:
            midpoint_iv = implied_volatility(
                market_price=midpoint,
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_years,
                option_type=cp,
                risk_free_rate=rate,
                dividend_yield=div_yield,
            )
            if midpoint_iv <= 0.0:
                exclusions["zero_implied_volatility"] += 1
                continue
            greeks = calculate_greeks(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_years,
                volatility=midpoint_iv,
                option_type=cp,
                risk_free_rate=rate,
                dividend_yield=div_yield,
            )
        except (ValueError, RuntimeError, OverflowError):
            exclusions["iv_inversion_failed"] += 1
            continue

        vendor_iv = _finite_number(contract.get("implied_volatility"))
        if vendor_iv is not None and vendor_iv <= 0.0:
            vendor_iv = None

        log_moneyness = math.log(strike / spot)
        points.append({
            "contract_id": contract_id,
            "expiry": expiry.isoformat(),
            "dte": dte,
            "cp": cp,
            "strike": round(strike, 8),
            "spot": round(spot, 8),
            "moneyness": round(strike / spot, 8),
            "log_moneyness": round(log_moneyness, 8),
            "bid": round(bid, 8),
            "ask": round(ask, 8),
            "midpoint": round(midpoint, 8),
            "spread": round(spread, 8),
            "relative_spread": round(relative_spread, 8),
            "midpoint_iv": _rounded(midpoint_iv),
            "midpoint_iv_pct": _rounded(midpoint_iv * 100.0, 6),
            "vendor_iv": _rounded(vendor_iv),
            "vendor_iv_pct": _rounded(vendor_iv * 100.0, 6) if vendor_iv is not None else None,
            "vendor_minus_midpoint_iv": _rounded(vendor_iv - midpoint_iv) if vendor_iv is not None else None,
            "delta": _rounded(greeks["delta"]),
            "gamma": _rounded(greeks["gamma"]),
            "vega": _rounded(greeks["vega"]),
            "volume": contract.get("volume"),
            "open_interest": contract.get("open_interest"),
            "last_trade_timestamp_ms": contract.get("last_trade_timestamp_ms"),
            "quote_timestamp_available": False,
        })

    points.sort(key=lambda point: (point["dte"], point["strike"], point["cp"]))
    by_expiry: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        by_expiry[point["expiry"]].append(point)

    expiry_slices = []
    for expiry_text, expiry_points in sorted(
        by_expiry.items(), key=lambda item: item[1][0]["dte"]
    ):
        calls = [point for point in expiry_points if point["cp"] == "CALL"]
        puts = [point for point in expiry_points if point["cp"] == "PUT"]
        atm_point = min(expiry_points, key=lambda point: abs(point["log_moneyness"]))
        put_25d = _nearest_delta(expiry_points, 0.25, option_type="PUT", spot=spot)
        call_25d = _nearest_delta(expiry_points, 0.25, option_type="CALL", spot=spot)
        put_25d_iv = put_25d["midpoint_iv"] if put_25d else None
        call_25d_iv = call_25d["midpoint_iv"] if call_25d else None
        risk_reversal = (
            call_25d_iv - put_25d_iv
            if call_25d_iv is not None and put_25d_iv is not None else None
        )
        fly_25d = (
            (call_25d_iv + put_25d_iv) / 2.0 - atm_point["midpoint_iv"]
            if call_25d_iv is not None and put_25d_iv is not None else None
        )
        expiry_slices.append({
            "expiry": expiry_text,
            "dte": expiry_points[0]["dte"],
            "atm_iv": atm_point["midpoint_iv"],
            "atm_iv_pct": atm_point["midpoint_iv_pct"],
            "atm_reference": {
                "contract_id": atm_point["contract_id"],
                "cp": atm_point["cp"],
                "strike": atm_point["strike"],
                "moneyness": atm_point["moneyness"],
            },
            "put_25d_iv": _rounded(put_25d_iv),
            "call_25d_iv": _rounded(call_25d_iv),
            "risk_reversal_25d": _rounded(risk_reversal),
            "risk_reversal_25d_pct_points": _rounded(risk_reversal * 100.0, 6) if risk_reversal is not None else None,
            "butterfly_25d": _rounded(fly_25d),
            "butterfly_25d_pct_points": _rounded(fly_25d * 100.0, 6) if fly_25d is not None else None,
            "call_count": len(calls),
            "put_count": len(puts),
            "nodes": [
                {
                    "contract_id": point["contract_id"],
                    "strike": point["strike"],
                    "moneyness": point["moneyness"],
                    "log_moneyness": point["log_moneyness"],
                    "iv": point["midpoint_iv"],
                    "iv_pct": point["midpoint_iv_pct"],
                    "delta": point["delta"],
                    "cp": point["cp"],
                }
                for point in expiry_points
            ],
        })

    term_structure = []
    previous_atm = None
    for item in expiry_slices:
        change = item["atm_iv"] - previous_atm if previous_atm is not None else None
        term_structure.append({
            "expiry": item["expiry"],
            "dte": item["dte"],
            "atm_iv": item["atm_iv"],
            "atm_iv_pct": item["atm_iv_pct"],
            "change_from_previous_expiry": _rounded(change),
            "change_from_previous_expiry_pct_points": _rounded(change * 100.0, 6) if change is not None else None,
        })
        previous_atm = item["atm_iv"]

    iv_values = [point["midpoint_iv"] for point in points]
    spread_values = [point["relative_spread"] for point in points]
    call_count = sum(1 for point in points if point["cp"] == "CALL")
    put_count = len(points) - call_count
    return {
        "schema_version": 1,
        "status": "available" if points else "unavailable",
        "ticker": ticker,
        "provider": snapshot.get("provider"),
        "snapshot_id": snapshot.get("snapshot_id"),
        "snapshot_received_timestamp_ms": received_ms,
        "snapshot_age_seconds": round(age_seconds, 3),
        "snapshot_timestamp_basis": "received_timestamp_ms; not an exchange quote timestamp",
        "source_quote_timestamp_available": False,
        "spot": round(spot, 8),
        "risk_free_rate": rate,
        "dividend_yield": div_yield,
        "day_count": "ACT/365 calendar dates; date-only expiry; same-day contracts excluded",
        "iv_method": "European BSM inversion of valid bid/ask midpoint",
        "vendor_iv_policy": "reported separately; never substituted for midpoint inversion",
        "surface_method": "raw observed nodes; no interpolation, smoothing, or extrapolation",
        "max_relative_spread": spread_limit,
        "summary": {
            "snapshot_contract_count": len(contracts),
            "included_contract_count": len(points),
            "excluded_contract_count": sum(exclusions.values()),
            "expiry_count": len(expiry_slices),
            "call_count": call_count,
            "put_count": put_count,
            "median_midpoint_iv": _rounded(median(iv_values)) if iv_values else None,
            "median_midpoint_iv_pct": _rounded(median(iv_values) * 100.0, 6) if iv_values else None,
            "median_relative_spread": _rounded(median(spread_values)) if spread_values else None,
        },
        "exclusions": dict(sorted(exclusions.items())),
        "points": points,
        "expiries": expiry_slices,
        "term_structure": term_structure,
    }
