"""Freshness, quality, comparison, and analytics helpers for persisted option-chain snapshots.

These helpers deliberately keep provider observations separate from execution events.
They fail closed when required fields are absent instead of filling them with defaults.
"""

import math
from datetime import date, datetime, timezone
from typing import Any, Dict, Mapping, Optional

from packages.market_data.contracts import OPTION_CHAIN_SNAPSHOT, validate_record
from services.ingestor.yfinance_adapter import SECTOR_MAP, compute_bs_greeks


FRESH_MAX_AGE_SECONDS = 60
CACHED_MAX_AGE_SECONDS = 300
QUALITY_FIELDS = (
    "bid",
    "ask",
    "volume",
    "open_interest",
    "implied_volatility",
    "last_price",
)
COMPARISON_FIELDS = (
    "open_interest",
    "volume",
    "implied_volatility",
    "last_price",
    "bid",
    "ask",
)


def classify_snapshot_freshness(
    snapshot: Optional[Mapping[str, Any]],
    *,
    now_ms: Optional[int] = None,
    fresh_max_age_seconds: int = FRESH_MAX_AGE_SECONDS,
    cached_max_age_seconds: int = CACHED_MAX_AGE_SECONDS,
) -> Dict[str, Any]:
    """Classify a snapshot using its local receive timestamp, never its source timestamp."""
    if snapshot is None:
        return {
            "status": "unavailable",
            "age_seconds": None,
            "received_timestamp_ms": None,
            "timestamp_basis": "received_timestamp_ms",
            "reason": "no_persisted_snapshot",
        }
    received_ms = snapshot.get("received_timestamp_ms")
    if isinstance(received_ms, bool) or not isinstance(received_ms, int) or received_ms < 0:
        return {
            "status": "unavailable",
            "age_seconds": None,
            "received_timestamp_ms": None,
            "timestamp_basis": "received_timestamp_ms",
            "reason": "received_timestamp_unavailable",
        }
    if (
        isinstance(fresh_max_age_seconds, bool)
        or not isinstance(fresh_max_age_seconds, int)
        or fresh_max_age_seconds < 0
        or isinstance(cached_max_age_seconds, bool)
        or not isinstance(cached_max_age_seconds, int)
        or cached_max_age_seconds < fresh_max_age_seconds
    ):
        raise ValueError("freshness thresholds must be non-negative integers in ascending order")
    current_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else now_ms
    if isinstance(current_ms, bool) or not isinstance(current_ms, int) or current_ms < 0:
        raise ValueError("now_ms must be a non-negative integer")
    clock_skew = received_ms > current_ms
    age_seconds = max(0.0, (current_ms - received_ms) / 1000.0)
    if age_seconds <= fresh_max_age_seconds:
        status = "fresh"
    elif age_seconds <= cached_max_age_seconds:
        status = "cached"
    else:
        status = "stale"
    return {
        "status": status,
        "age_seconds": round(age_seconds, 3),
        "received_timestamp_ms": received_ms,
        "timestamp_basis": "received_timestamp_ms",
        "fresh_max_age_seconds": fresh_max_age_seconds,
        "cached_max_age_seconds": cached_max_age_seconds,
        "clock_skew": clock_skew,
    }


def summarize_snapshot_quality(snapshot: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Count missing provider fields and contracts with usable positive OI and IV."""
    if snapshot is None:
        return {
            "status": "unavailable",
            "contract_count": 0,
            "missing_counts": {field: 0 for field in QUALITY_FIELDS},
            "coverage_pct": 0.0,
            "greeks_eligible_contracts": 0,
            "positive_open_interest_contracts": 0,
            "crossed_market_contracts": 0,
        }
    contracts = snapshot.get("contracts")
    if not isinstance(contracts, (list, tuple)):
        contracts = []
    missing_counts = {
        field: sum(
            1
            for contract in contracts
            if not isinstance(contract, Mapping) or contract.get(field) is None
        )
        for field in QUALITY_FIELDS
    }
    total_cells = len(contracts) * len(QUALITY_FIELDS)
    present_cells = total_cells - sum(missing_counts.values())
    eligible = 0
    positive_oi = 0
    crossed = 0
    for contract in contracts:
        if not isinstance(contract, Mapping):
            continue
        oi = _finite_number(contract.get("open_interest"))
        iv = _finite_number(contract.get("implied_volatility"))
        if oi is not None and oi > 0:
            positive_oi += 1
        if oi is not None and oi > 0 and iv is not None and iv > 0:
            eligible += 1
        bid = _finite_number(contract.get("bid"))
        ask = _finite_number(contract.get("ask"))
        if bid is not None and ask is not None and bid > ask:
            crossed += 1
    if not contracts:
        status = "unavailable"
    elif sum(missing_counts.values()) == 0:
        status = "complete"
    else:
        status = "partial"
    return {
        "status": status,
        "contract_count": len(contracts),
        "missing_counts": missing_counts,
        "coverage_pct": round((present_cells / total_cells) * 100.0, 2) if total_cells else 0.0,
        "greeks_eligible_contracts": eligible,
        "positive_open_interest_contracts": positive_oi,
        "crossed_market_contracts": crossed,
    }


def compare_option_chain_snapshots(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare two snapshots by contract ID without treating missing values as zero."""
    previous_ticker = str(previous.get("ticker") or "").strip().upper()
    current_ticker = str(current.get("ticker") or "").strip().upper()
    if not previous_ticker or previous_ticker != current_ticker:
        raise ValueError("snapshots must belong to the same non-empty ticker")
    previous_contracts = {
        str(item["contract_id"]): item
        for item in previous.get("contracts", [])
        if isinstance(item, Mapping) and isinstance(item.get("contract_id"), str)
    }
    current_contracts = {
        str(item["contract_id"]): item
        for item in current.get("contracts", [])
        if isinstance(item, Mapping) and isinstance(item.get("contract_id"), str)
    }
    previous_ids = set(previous_contracts)
    current_ids = set(current_contracts)
    matched_ids = previous_ids & current_ids
    changes = []
    for contract_id in sorted(matched_ids):
        before = previous_contracts[contract_id]
        after = current_contracts[contract_id]
        field_changes: Dict[str, Any] = {}
        has_change = False
        for field in COMPARISON_FIELDS:
            old_value = _finite_number(before.get(field))
            new_value = _finite_number(after.get(field))
            if old_value is None or new_value is None:
                field_changes[field] = {
                    "previous": old_value,
                    "current": new_value,
                    "change": None,
                    "percent_change": None,
                    "comparable": False,
                }
                continue
            delta = new_value - old_value
            changed = not math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=1e-12)
            has_change = has_change or changed
            field_changes[field] = {
                "previous": old_value,
                "current": new_value,
                "change": round(delta, 8),
                "percent_change": (
                    round((delta / old_value) * 100.0, 6) if old_value != 0 else None
                ),
                "comparable": True,
            }
        if has_change:
            changes.append({
                "contract_id": contract_id,
                "expiry": after.get("expiry"),
                "strike": after.get("strike"),
                "cp": after.get("cp"),
                "fields": field_changes,
            })
    return {
        "ticker": current_ticker,
        "previous_snapshot_id": previous.get("snapshot_id"),
        "current_snapshot_id": current.get("snapshot_id"),
        "previous_received_timestamp_ms": previous.get("received_timestamp_ms"),
        "current_received_timestamp_ms": current.get("received_timestamp_ms"),
        "matched_contracts": len(matched_ids),
        "added_contract_ids": sorted(current_ids - previous_ids),
        "removed_contract_ids": sorted(previous_ids - current_ids),
        "changed_contract_count": len(changes),
        "changes": changes,
        "comparison_fields": list(COMPARISON_FIELDS),
    }


def build_option_contract_history(
    observations: Any,
) -> Optional[Dict[str, Any]]:
    """Build a chronological, null-safe history for one option contract.

    Input observations are rows returned by the snapshot repository. Values are
    provider observations, not execution events. A first-to-latest change is
    comparable only when both endpoint observations contain finite values.
    """
    if not isinstance(observations, (list, tuple)):
        raise ValueError("observations must be a list or tuple")
    if not observations:
        return None

    normalized = []
    expected_ticker = None
    expected_contract_id = None
    expected_provider = None
    seen_snapshot_ids = set()

    for item in observations:
        if not isinstance(item, Mapping):
            raise ValueError("each contract history observation must be a mapping")

        ticker = item.get("ticker")
        contract_id = item.get("contract_id")
        provider = item.get("provider")
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("each observation must include a non-empty ticker")
        if not isinstance(contract_id, str) or not contract_id.strip():
            raise ValueError("each observation must include a non-empty contract_id")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("each observation must include a non-empty provider")

        ticker = ticker.strip().upper()
        contract_id = contract_id.strip()
        provider = provider.strip()
        if expected_ticker is None:
            expected_ticker = ticker
            expected_contract_id = contract_id
            expected_provider = provider
        elif (
            ticker != expected_ticker
            or contract_id != expected_contract_id
            or provider != expected_provider
        ):
            raise ValueError("all observations must belong to the same ticker, contract, and provider")

        snapshot_id = item.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("each observation must include a non-empty snapshot_id")
        if snapshot_id in seen_snapshot_ids:
            raise ValueError("contract history contains a duplicate snapshot_id")
        seen_snapshot_ids.add(snapshot_id)

        received_ms = item.get("received_timestamp_ms")
        if isinstance(received_ms, bool) or not isinstance(received_ms, int) or received_ms < 0:
            raise ValueError("each observation must include a non-negative receive timestamp")

        normalized.append(item)

    normalized.sort(
        key=lambda item: (item["received_timestamp_ms"], item["snapshot_id"])
    )
    first = normalized[0]
    latest = normalized[-1]

    history_fields = {}
    for field in COMPARISON_FIELDS:
        first_value = _finite_number(first.get(field))
        latest_value = _finite_number(latest.get(field))
        comparable = first_value is not None and latest_value is not None
        change = latest_value - first_value if comparable else None
        history_fields[field] = {
            "first_value": first_value,
            "latest_value": latest_value,
            "change": round(change, 8) if change is not None else None,
            "percent_change": (
                round((change / first_value) * 100.0, 6)
                if comparable and first_value != 0
                else None
            ),
            "comparable": comparable,
        }

    contract = {
        "contract_id": expected_contract_id,
        "contract_symbol": latest.get("contract_symbol"),
        "expiry": latest.get("expiry"),
        "dte": latest.get("dte"),
        "strike": latest.get("strike"),
        "cp": latest.get("cp"),
    }
    history_observations = []
    for item in normalized:
        point = {
            "snapshot_id": item["snapshot_id"],
            "provider": item.get("provider"),
            "source_timestamp_ms": item.get("source_timestamp_ms"),
            "received_timestamp_ms": item["received_timestamp_ms"],
        }
        for field in COMPARISON_FIELDS:
            point[field] = _finite_number(item.get(field))
        history_observations.append(point)

    return {
        "ticker": expected_ticker,
        "provider": expected_provider,
        "contract_id": expected_contract_id,
        "contract": contract,
        "observation_count": len(history_observations),
        "first_snapshot_id": first["snapshot_id"],
        "latest_snapshot_id": latest["snapshot_id"],
        "first_received_timestamp_ms": first["received_timestamp_ms"],
        "latest_received_timestamp_ms": latest["received_timestamp_ms"],
        "fields": history_fields,
        "observations": history_observations,
        "interpretation_warnings": [
            "Open interest is a provider observation with typically daily update cadence; changes do not establish intraday position opening or closing.",
            "Volume is provider-reported daily volume; snapshot-to-snapshot differences are not verified interval execution volume.",
            "Quotes, last price, and implied volatility are provider observations, not a consolidated OPRA execution tape.",
        ],
    }


def build_gex_profile_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    dte_scope: str = "ALL",
    strike_limit: int = 25,
    r: float = 0.045,
    q: float = 0.0,
    dealer_convention: str = "standard",
    as_of_date: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """Build a BSM exposure profile only from fields in one persisted snapshot.

    No provider calls, fixed spot defaults, or missing-IV/OI substitutions occur here.
    """
    record = validate_record(snapshot)
    if record.get("record_type") != OPTION_CHAIN_SNAPSHOT:
        raise ValueError("build_gex_profile_from_snapshot requires an option_chain_snapshot")
    if isinstance(strike_limit, bool) or not isinstance(strike_limit, int) or strike_limit <= 0:
        raise ValueError("strike_limit must be a positive integer")
    if dealer_convention not in {"standard", "inverse"}:
        raise ValueError("dealer_convention must be standard or inverse")
    scope = str(dte_scope or "ALL").upper()
    max_dte_map = {"0DTE": 0, "1W": 7, "2W": 14, "1M": 35, "ALL": None}
    if scope not in max_dte_map:
        raise ValueError("dte_scope must be ALL, 0DTE, 1W, 2W, or 1M")

    ticker = str(record["ticker"]).strip().upper()
    underlying = record.get("underlying") or {}
    spot = _finite_number(underlying.get("spot"))
    if spot is None or spot <= 0:
        return None

    today = as_of_date or datetime.now(timezone.utc).date()
    max_dte = max_dte_map[scope]
    step = 5.0 if spot > 400 else 2.5 if spot > 150 else 1.0
    atm = round(spot / step) * step
    strikes: Dict[float, Dict[str, Any]] = {}
    detail_contracts = []
    all_ivs = []
    call_premium = 0.0
    put_premium = 0.0
    call_premium_count = 0
    put_premium_count = 0
    positive_oi_contracts = 0
    excluded_contracts = 0

    for contract in record.get("contracts", []):
        try:
            expiry = datetime.strptime(str(contract.get("expiry")), "%Y-%m-%d").date()
        except (TypeError, ValueError):
            excluded_contracts += 1
            continue
        dte = (expiry - today).days
        if dte <= 0 or (max_dte is not None and dte > max_dte):
            excluded_contracts += 1
            continue
        strike = _finite_number(contract.get("strike"))
        oi = _finite_number(contract.get("open_interest"))
        iv = _finite_number(contract.get("implied_volatility"))
        volume = _finite_number(contract.get("volume"))
        last_price = _finite_number(contract.get("last_price"))
        cp = str(contract.get("cp") or "").upper()
        if cp in {"C"}:
            cp = "CALL"
        elif cp in {"P"}:
            cp = "PUT"
        if (
            strike is None
            or strike <= 0
            or not (spot * 0.85 <= strike <= spot * 1.15)
            or cp not in {"CALL", "PUT"}
            or oi is None
            or oi <= 0
            or iv is None
            or iv <= 0
        ):
            excluded_contracts += 1
            continue

        greeks = compute_bs_greeks(
            spot,
            strike,
            dte,
            iv,
            cp,
            oi,
            r=r,
            q=q,
            dealer_convention=dealer_convention,
        )
        positive_oi_contracts += 1
        all_ivs.append(iv * 100.0)
        notional = (
            round(last_price * volume * 100.0, 2)
            if last_price is not None and volume is not None
            else None
        )
        if notional is not None:
            if cp == "CALL":
                call_premium += notional
                call_premium_count += 1
            else:
                put_premium += notional
                put_premium_count += 1

        if strike not in strikes:
            strikes[strike] = {
                "strike": strike,
                "call_gex": 0.0,
                "put_gex": 0.0,
                "net_gex": 0.0,
                "call_dex": 0.0,
                "put_dex": 0.0,
                "net_dex": 0.0,
                "call_delta": 0.0,
                "put_delta": 0.0,
                "call_gamma": 0.0,
                "put_gamma": 0.0,
                "vex": 0.0,
                "chex": 0.0,
                "call_oi": 0,
                "put_oi": 0,
                "call_vol": 0,
                "put_vol": 0,
                "call_notional": 0.0,
                "put_notional": 0.0,
                "_iv_total": 0.0,
                "_iv_count": 0,
            }
        entry = strikes[strike]
        if cp == "CALL":
            entry["call_gex"] += greeks["gex"]
            entry["call_dex"] += greeks["dex"]
            entry["call_delta"] = greeks["delta"]
            entry["call_gamma"] = max(entry["call_gamma"], greeks["gamma"])
            entry["call_oi"] += oi
            entry["call_vol"] += volume if volume is not None else 0
            entry["call_notional"] += notional if notional is not None else 0.0
        else:
            entry["put_gex"] += greeks["gex"]
            entry["put_dex"] += greeks["dex"]
            entry["put_delta"] = greeks["delta"]
            entry["put_gamma"] = max(entry["put_gamma"], greeks["gamma"])
            entry["put_oi"] += oi
            entry["put_vol"] += volume if volume is not None else 0
            entry["put_notional"] += notional if notional is not None else 0.0
        entry["vex"] += greeks["vex"]
        entry["chex"] += greeks["chex"]
        entry["_iv_total"] += iv * 100.0
        entry["_iv_count"] += 1

        detail_contracts.append({
            "ticker": ticker,
            "contract_id": contract["contract_id"],
            "expiry": contract["expiry"],
            "dte": dte,
            "strike": strike,
            "cp": cp,
            "bid": contract.get("bid"),
            "ask": contract.get("ask"),
            "last": last_price,
            "iv": round(iv * 100.0, 1),
            "oi": oi,
            "volume": volume,
            "notional": notional,
            "delta": greeks["delta"],
            "gamma": greeks["gamma"],
            "gex": greeks["gex"],
            "dex": greeks["dex"],
        })

    if not strikes or positive_oi_contracts == 0:
        return None

    ladder = sorted(strikes.values(), key=lambda item: abs(item["strike"] - spot))[:strike_limit]
    ladder.sort(key=lambda item: item["strike"])
    for item in ladder:
        item["call_gex"] = round(item["call_gex"], 2)
        item["put_gex"] = round(item["put_gex"], 2)
        item["net_gex"] = round(item["call_gex"] + item["put_gex"], 2)
        item["call_dex"] = round(item["call_dex"], 2)
        item["put_dex"] = round(item["put_dex"], 2)
        item["net_dex"] = round(item["call_dex"] + item["put_dex"], 2)
        item["vex"] = round(item["vex"], 2)
        item["chex"] = round(item["chex"], 2)
        item["iv"] = round(item.pop("_iv_total") / max(1, item.pop("_iv_count")), 1)

    total_call_gex = round(sum(item["call_gex"] for item in ladder), 2)
    total_put_gex = round(sum(item["put_gex"] for item in ladder), 2)
    net_gex = round(total_call_gex + total_put_gex, 2)
    net_dex = round(sum(item["net_dex"] for item in ladder), 2)
    net_gamma = round(sum(item["call_gamma"] + item["put_gamma"] for item in ladder), 4)
    call_walls = sorted(
        [item for item in ladder if item["call_gex"] > 0],
        key=lambda item: item["call_gex"],
        reverse=True,
    )[:3]
    put_walls = sorted(
        [item for item in ladder if item["put_gex"] < 0],
        key=lambda item: item["put_gex"],
    )[:3]

    gamma_flip = None
    for index in range(1, len(ladder)):
        left = ladder[index - 1]
        right = ladder[index]
        if (
            left["net_gex"] <= 0 <= right["net_gex"]
            or left["net_gex"] >= 0 >= right["net_gex"]
        ):
            gamma_flip = right["strike"]
            break

    max_pain = None
    best_pain = float("inf")
    for candidate in ladder:
        candidate_strike = candidate["strike"]
        pain = sum(
            max(0.0, candidate_strike - item["strike"]) * item["call_oi"]
            + max(0.0, item["strike"] - candidate_strike) * item["put_oi"]
            for item in ladder
        )
        if pain < best_pain:
            best_pain = pain
            max_pain = candidate_strike

    avg_iv = round(sum(all_ivs) / len(all_ivs), 1)
    dte_buckets = [1, 7, 14, 30, 60]
    surface_strikes = [item["strike"] for item in ladder[::max(1, len(ladder) // 8)]][:8]
    surface_z = [
        [
            round(
                avg_iv
                * (
                    1.0
                    + 1.8 * ((strike - spot) / max(spot, 1.0)) ** 2
                    - 0.35 * ((strike - spot) / max(spot, 1.0))
                )
                * (1.0 + 0.08 * math.sqrt(14.0 / dte_value)),
                2,
            )
            for dte_value in dte_buckets
        ]
        for strike in surface_strikes
    ]
    detail_contracts.sort(key=lambda item: abs(item["gex"]), reverse=True)
    premium_observations = call_premium_count + put_premium_count
    bias = (
        "BULLISH BIAS" if call_premium >= put_premium else "BEARISH BIAS"
    ) if premium_observations else "UNAVAILABLE"

    return {
        "ticker": ticker,
        "asset_class": SECTOR_MAP.get(ticker, "Equity"),
        "source": "persisted_yfinance_snapshot",
        "source_snapshot_id": record["snapshot_id"],
        "source_timestamp_ms": record.get("source_timestamp_ms"),
        "source_received_timestamp_ms": record["received_timestamp_ms"],
        "methodology": {
            "model": "Black-Scholes-Merton (European approx.)",
            "r": r,
            "q": q,
            "dealer_convention": dealer_convention,
            "oi_cadence": "daily",
            "surface": "illustrative interpolation from snapshot average IV, not an observed IV surface",
        },
        "spot": round(spot, 2),
        "regime": "LONG GAMMA" if net_gex > 0 else "SHORT GAMMA" if net_gex < 0 else "UNAVAILABLE",
        "bias": bias,
        "net_gex": net_gex,
        "net_dex": net_dex,
        "net_gamma": net_gamma,
        "total_call_gex": total_call_gex,
        "total_put_gex": total_put_gex,
        "gamma_flip": gamma_flip,
        "max_pain": max_pain,
        "avg_iv": avg_iv,
        "vol_regime": "SUPPRESSED" if avg_iv < 28 else "ELEVATED",
        "call_prem": round(call_premium, 2),
        "put_prem": round(put_premium, 2),
        "call_prem_observations": call_premium_count,
        "put_prem_observations": put_premium_count,
        "premium_basis": "last_price multiplied by provider-reported daily volume and contract multiplier; not execution-tape premium",
        "call_wall": call_walls[0]["strike"] if call_walls else None,
        "put_wall": put_walls[0]["strike"] if put_walls else None,
        "momentum_trigger": round(atm + step * 0.5, 2) if gamma_flip is not None else None,
        "vol_trigger": round(gamma_flip - step * 0.5, 2) if gamma_flip is not None else None,
        "call_walls": call_walls,
        "put_walls": put_walls,
        "ladder": ladder,
        "contracts": detail_contracts[:40],
        "surface": {
            "strikes": surface_strikes,
            "dtes": dte_buckets,
            "z": surface_z,
            "is_modelled": True,
        },
        "eligible_contract_count": positive_oi_contracts,
        "excluded_contract_count": excluded_contracts,
        "interpretation_warning": "Dealer convention is a sign convention, not observed dealer inventory or positioning.",
    }


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
