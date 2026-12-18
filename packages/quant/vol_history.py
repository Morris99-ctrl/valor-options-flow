"""Historical volatility-surface and regime analytics over persisted snapshots.

Every snapshot is repriced using its own local receive timestamp as the
observation date. The module never fills missing quote fields, mixes providers,
or interpolates a constant-maturity surface.
"""

from datetime import datetime, timezone
import math
from typing import Any, Dict, Mapping, Optional

from packages.quant.vol_surface import build_implied_volatility_surface


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _normalized_nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _prepare_snapshots(
    snapshots: Any,
    *,
    ticker: Optional[str] = None,
    provider: Optional[str] = None,
) -> tuple[list[dict[str, Any]], int, int]:
    if not isinstance(snapshots, (list, tuple)):
        raise ValueError("snapshots must be a list or tuple")

    requested_ticker = (
        _normalized_nonempty(ticker, "ticker").upper() if ticker is not None else None
    )
    requested_provider = (
        _normalized_nonempty(provider, "provider") if provider is not None else None
    )
    prepared = []
    seen_ids = set()
    duplicate_count = 0
    excluded_count = 0
    resolved_ticker = requested_ticker
    resolved_provider = requested_provider

    for snapshot in snapshots:
        if not isinstance(snapshot, Mapping):
            excluded_count += 1
            continue
        snapshot_id = snapshot.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            excluded_count += 1
            continue
        snapshot_id = snapshot_id.strip()
        if snapshot_id in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(snapshot_id)

        received_ms = snapshot.get("received_timestamp_ms")
        if isinstance(received_ms, bool) or not isinstance(received_ms, int) or received_ms < 0:
            excluded_count += 1
            continue
        try:
            datetime.fromtimestamp(received_ms / 1000.0, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            excluded_count += 1
            continue

        snapshot_ticker = snapshot.get("ticker")
        snapshot_provider = snapshot.get("provider")
        if not isinstance(snapshot_ticker, str) or not snapshot_ticker.strip():
            excluded_count += 1
            continue
        if not isinstance(snapshot_provider, str) or not snapshot_provider.strip():
            excluded_count += 1
            continue
        snapshot_ticker = snapshot_ticker.strip().upper()
        snapshot_provider = snapshot_provider.strip()

        if resolved_ticker is None:
            resolved_ticker = snapshot_ticker
        if resolved_provider is None:
            resolved_provider = snapshot_provider
        if snapshot_ticker != resolved_ticker:
            raise ValueError("historical snapshots must belong to one ticker")
        if snapshot_provider != resolved_provider:
            raise ValueError("historical snapshots contain multiple providers; specify provider")

        prepared.append(dict(snapshot))

    prepared.sort(
        key=lambda item: (
            item["received_timestamp_ms"],
            item["snapshot_id"],
        )
    )
    return prepared, duplicate_count, excluded_count


def _surface_at_observation(
    snapshot: Mapping[str, Any],
    *,
    risk_free_rate: float,
    dividend_yield: float,
    max_relative_spread: float,
) -> dict[str, Any]:
    received_ms = snapshot["received_timestamp_ms"]
    return build_implied_volatility_surface(
        snapshot,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        now_ms=received_ms,
        max_age_seconds=1,
        max_relative_spread=max_relative_spread,
    )


def _reference_expiry(
    surface: Mapping[str, Any],
    *,
    reference_dte: int,
    max_reference_dte_distance: int,
) -> Optional[dict[str, Any]]:
    expiries = surface.get("expiries")
    if not isinstance(expiries, list) or not expiries:
        return None
    candidates = []
    for expiry in expiries:
        dte = expiry.get("dte") if isinstance(expiry, Mapping) else None
        if isinstance(dte, bool) or not isinstance(dte, int) or dte <= 0:
            continue
        distance = abs(dte - reference_dte)
        if distance <= max_reference_dte_distance:
            candidates.append((distance, dte, expiry.get("expiry", ""), expiry))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1], item[2]))[3]


def _compact_expiry_summary(expiry: Mapping[str, Any]) -> dict[str, Any]:
    """Keep expiry-level analytics without duplicating every contract node in history."""
    return {key: value for key, value in expiry.items() if key != "nodes"}


def _empirical_percentile(current: float, history: list[float]) -> float:
    less = sum(1 for value in history if value < current)
    equal = sum(1 for value in history if value == current)
    return 100.0 * (less + 0.5 * equal) / len(history)


def _volatility_regime(percentile: Optional[float]) -> str:
    if percentile is None:
        return "insufficient_history"
    if percentile >= 80.0:
        return "elevated_volatility"
    if percentile <= 20.0:
        return "depressed_volatility"
    return "normal_volatility"


def _trend(current: Optional[float], previous: Optional[float], threshold: float) -> str:
    if current is None or previous is None:
        return "insufficient_data"
    change = current - previous
    if change > threshold:
        return "rising"
    if change < -threshold:
        return "falling"
    return "stable"


def _skew_regime(current: Optional[float], previous: Optional[float], threshold: float) -> str:
    if current is None or previous is None:
        return "insufficient_data"
    change = current - previous
    if change < -threshold:
        return "downside_skew_widening"
    if change > threshold:
        return "downside_skew_narrowing"
    return "stable"


def _term_structure_regime(current: Optional[float], previous: Optional[float], threshold: float) -> str:
    if current is None or previous is None:
        return "insufficient_data"
    change_in_magnitude = abs(current) - abs(previous)
    if change_in_magnitude > threshold:
        return "steepening"
    if change_in_magnitude < -threshold:
        return "flattening"
    return "stable"


def _term_structure_shape(spread: Optional[float], threshold: float) -> str:
    if spread is None:
        return "insufficient_data"
    if spread > threshold:
        return "upward_sloping"
    if spread < -threshold:
        return "inverted"
    return "flat"


def _build_observations(
    snapshots: list[dict[str, Any]],
    *,
    risk_free_rate: float,
    dividend_yield: float,
    max_relative_spread: float,
    reference_dte: int,
    max_reference_dte_distance: int,
    min_history_observations: int,
    iv_change_threshold: float,
) -> list[dict[str, Any]]:
    observations = []
    prior_reference_ivs = []
    previous_snapshot = None
    previous_reference = None

    for snapshot in snapshots:
        received_ms = snapshot["received_timestamp_ms"]
        identity = {
            "snapshot_id": snapshot["snapshot_id"],
            "ticker": snapshot["ticker"].strip().upper(),
            "provider": snapshot["provider"].strip(),
            "received_timestamp_ms": received_ms,
            "timestamp_basis": "local_received_timestamp_ms",
            "received_at_utc": datetime.fromtimestamp(
                received_ms / 1000.0, tz=timezone.utc
            ).isoformat(),
            "observation_gap_seconds": (
                round((received_ms - previous_snapshot["received_timestamp_ms"]) / 1000.0, 3)
                if previous_snapshot is not None else None
            ),
        }

        try:
            surface = _surface_at_observation(
                snapshot,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                max_relative_spread=max_relative_spread,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            observations.append({
                **identity,
                "status": "unavailable",
                "error": str(exc),
                "surface_summary": None,
                "surface_exclusions": {},
                "expiry_count": 0,
                "expiries": [],
                "reference": None,
                "regime": {
                    "volatility": "insufficient_history",
                    "iv_trend": "insufficient_data",
                    "skew": "insufficient_data",
                    "term_structure": "insufficient_data",
                    "term_structure_shape": "insufficient_data",
                },
            })
            previous_snapshot = snapshot
            continue

        expiry_summaries = [
            _compact_expiry_summary(item)
            for item in surface.get("expiries", [])
            if isinstance(item, Mapping)
        ]
        reference = _reference_expiry(
            {"expiries": expiry_summaries},
            reference_dte=reference_dte,
            max_reference_dte_distance=max_reference_dte_distance,
        )
        ref_iv = _finite_number(reference.get("atm_iv")) if reference else None
        ref_rr = _finite_number(reference.get("risk_reversal_25d")) if reference else None
        ref_fly = _finite_number(reference.get("butterfly_25d")) if reference else None

        term_structure = surface.get("term_structure") or []
        term_spread = None
        if len(term_structure) >= 2:
            front_iv = _finite_number(term_structure[0].get("atm_iv"))
            back_iv = _finite_number(term_structure[-1].get("atm_iv"))
            if front_iv is not None and back_iv is not None:
                term_spread = back_iv - front_iv

        percentile = None
        percentile_status = "insufficient_history"
        if ref_iv is not None and len(prior_reference_ivs) >= min_history_observations:
            percentile = round(_empirical_percentile(ref_iv, prior_reference_ivs), 4)
            percentile_status = "available"

        previous_iv = previous_reference.get("atm_iv") if previous_reference else None
        previous_rr = previous_reference.get("risk_reversal_25d") if previous_reference else None
        previous_term_spread = (
            previous_reference.get("term_structure_spread") if previous_reference else None
        )
        change_from_snapshot_id = (
            previous_reference.get("snapshot_id") if previous_reference else None
        )
        change_gap_seconds = (
            round((received_ms - previous_reference.get("received_timestamp_ms")) / 1000.0, 3)
            if previous_reference else None
        )
        iv_change = ref_iv - previous_iv if ref_iv is not None and previous_iv is not None else None
        rr_change = ref_rr - previous_rr if ref_rr is not None and previous_rr is not None else None
        term_change = (
            term_spread - previous_term_spread
            if term_spread is not None and previous_term_spread is not None
            else None
        )

        reference_record = None
        if reference is not None:
            reference_record = {
                "target_dte": reference_dte,
                "max_dte_distance": max_reference_dte_distance,
                "expiry": reference.get("expiry"),
                "observed_dte": reference.get("dte"),
                "dte_offset": reference.get("dte") - reference_dte,
                "atm_iv": ref_iv,
                "atm_iv_pct": round(ref_iv * 100.0, 6) if ref_iv is not None else None,
                "risk_reversal_25d": ref_rr,
                "butterfly_25d": ref_fly,
                "term_structure_spread_back_minus_front": term_spread,
                "term_structure_shape": _term_structure_shape(
                    term_spread, iv_change_threshold
                ),
                "atm_iv_change": round(iv_change, 8) if iv_change is not None else None,
                "atm_iv_change_pct_points": round(iv_change * 100.0, 6) if iv_change is not None else None,
                "risk_reversal_change": round(rr_change, 8) if rr_change is not None else None,
                "risk_reversal_change_pct_points": round(rr_change * 100.0, 6) if rr_change is not None else None,
                "term_structure_spread_change": round(term_change, 8) if term_change is not None else None,
                "change_from_snapshot_id": change_from_snapshot_id,
                "change_observation_gap_seconds": change_gap_seconds,
                "historical_percentile": percentile,
                "historical_observations_used": len(prior_reference_ivs) if ref_iv is not None else 0,
                "historical_minimum_observations": min_history_observations,
                "historical_percentile_status": percentile_status,
            }

        observation = {
            **identity,
            "status": surface.get("status", "unavailable"),
            "surface_summary": surface.get("summary"),
            "surface_exclusions": surface.get("exclusions", {}),
            "expiry_count": len(expiry_summaries),
            "expiries": expiry_summaries,
            "reference": reference_record,
            "regime": {
                "volatility": _volatility_regime(percentile),
                "iv_trend": _trend(ref_iv, previous_iv, iv_change_threshold),
                "skew": _skew_regime(ref_rr, previous_rr, iv_change_threshold),
                "term_structure": _term_structure_regime(
                    term_spread, previous_term_spread, iv_change_threshold
                ),
                "term_structure_shape": _term_structure_shape(
                    term_spread, iv_change_threshold
                ),
            },
        }
        observations.append(observation)

        if ref_iv is not None:
            prior_reference_ivs.append(ref_iv)
            previous_reference = {
                "snapshot_id": snapshot["snapshot_id"],
                "received_timestamp_ms": received_ms,
                "atm_iv": ref_iv,
                "risk_reversal_25d": ref_rr,
                "term_structure_spread": term_spread,
            }
        previous_snapshot = snapshot

    return observations


def build_historical_volatility_intelligence(
    snapshots: Any,
    *,
    ticker: Optional[str] = None,
    provider: Optional[str] = None,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    reference_dte: int = 30,
    max_reference_dte_distance: int = 15,
    min_history_observations: int = 20,
    max_relative_spread: float = 0.50,
    iv_change_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Rebuild chronological IV observations and describe the latest regime.

    Percentiles compare the current nearest observed expiry (within the
    configured DTE band) only with prior observations in the same selected
    tenor band. They are not constant-maturity percentiles.
    """
    risk = _finite_number(risk_free_rate)
    dividend = _finite_number(dividend_yield)
    spread_limit = _finite_number(max_relative_spread)
    change_threshold = _finite_number(iv_change_threshold)
    if risk is None:
        raise ValueError("risk_free_rate must be finite")
    if dividend is None:
        raise ValueError("dividend_yield must be finite")
    if spread_limit is None or not 0.0 <= spread_limit <= 5.0:
        raise ValueError("max_relative_spread must be between 0 and 5")
    if change_threshold is None or change_threshold < 0.0:
        raise ValueError("iv_change_threshold must be finite and non-negative")
    reference_dte = _positive_int("reference_dte", reference_dte, 1, 730)
    max_reference_dte_distance = _positive_int(
        "max_reference_dte_distance", max_reference_dte_distance, 0, 365
    )
    min_history_observations = _positive_int(
        "min_history_observations", min_history_observations, 2, 500
    )

    prepared, duplicate_count, excluded_count = _prepare_snapshots(
        snapshots, ticker=ticker, provider=provider
    )
    if not prepared:
        raise ValueError("no valid persisted snapshots are available")

    observations = _build_observations(
        prepared,
        risk_free_rate=risk,
        dividend_yield=dividend,
        max_relative_spread=spread_limit,
        reference_dte=reference_dte,
        max_reference_dte_distance=max_reference_dte_distance,
        min_history_observations=min_history_observations,
        iv_change_threshold=change_threshold,
    )
    valid_references = [
        item for item in observations
        if item.get("reference") is not None and item.get("reference", {}).get("atm_iv") is not None
    ]
    latest = observations[-1]
    return {
        "schema_version": 1,
        "status": "available" if valid_references else "insufficient_data",
        "ticker": prepared[0]["ticker"].strip().upper(),
        "provider": prepared[0]["provider"].strip(),
        "observation_count": len(observations),
        "valid_reference_observation_count": len(valid_references),
        "unavailable_observation_count": sum(
            1 for item in observations if item.get("status") == "unavailable"
        ),
        "duplicate_snapshot_count": duplicate_count,
        "excluded_snapshot_count": excluded_count,
        "reference_tenor": {
            "target_dte": reference_dte,
            "max_dte_distance": max_reference_dte_distance,
            "method": "nearest observed expiry within DTE band; no constant-maturity interpolation",
        },
        "percentile_method": "empirical midrank against prior observations only",
        "min_history_observations": min_history_observations,
        "assumptions": {
            "risk_free_rate": risk,
            "dividend_yield": dividend,
            "max_relative_spread": spread_limit,
            "iv_change_threshold": change_threshold,
            "timestamp_basis": "local received_timestamp_ms; not an exchange quote timestamp",
            "iv_source": "European BSM inversion of valid two-sided bid/ask midpoints",
        },
        "latest": latest,
        "observations": observations,
        "interpretation_warning": (
            "Historical regimes are descriptive measurements, not forecasts or trading signals. "
            "Percentiles use only prior observed snapshots in the selected DTE band; "
            "the nearest listed expiry is not a constant-maturity series."
        ),
    }


def build_contract_iv_history(
    snapshots: Any,
    contract_id: str,
    *,
    ticker: Optional[str] = None,
    provider: Optional[str] = None,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    max_relative_spread: float = 0.50,
) -> Dict[str, Any]:
    """Return observed quote and midpoint-IV changes for one stable contract ID."""
    contract_id = _normalized_nonempty(contract_id, "contract_id")
    risk = _finite_number(risk_free_rate)
    dividend = _finite_number(dividend_yield)
    spread_limit = _finite_number(max_relative_spread)
    if risk is None:
        raise ValueError("risk_free_rate must be finite")
    if dividend is None:
        raise ValueError("dividend_yield must be finite")
    if spread_limit is None or not 0.0 <= spread_limit <= 5.0:
        raise ValueError("max_relative_spread must be between 0 and 5")

    prepared, duplicate_count, excluded_count = _prepare_snapshots(
        snapshots, ticker=ticker, provider=provider
    )
    if not prepared:
        raise ValueError("no valid persisted snapshots are available")

    observations = []
    for snapshot in prepared:
        received_ms = snapshot["received_timestamp_ms"]
        contracts = snapshot.get("contracts")
        contracts = contracts if isinstance(contracts, (list, tuple)) else []
        raw_matches = [
            item for item in contracts
            if isinstance(item, Mapping) and item.get("contract_id") == contract_id
        ]
        raw = raw_matches[0] if len(raw_matches) == 1 else None
        base = {
            "snapshot_id": snapshot["snapshot_id"],
            "ticker": snapshot["ticker"].strip().upper(),
            "provider": snapshot["provider"].strip(),
            "received_timestamp_ms": received_ms,
            "received_at_utc": datetime.fromtimestamp(
                received_ms / 1000.0, tz=timezone.utc
            ).isoformat(),
            "timestamp_basis": "local_received_timestamp_ms",
            "observed": raw is not None,
            "contract_status": "not_observed" if raw is None else "excluded_from_iv_surface",
        }
        point = None
        try:
            surface = _surface_at_observation(
                snapshot,
                risk_free_rate=risk,
                dividend_yield=dividend,
                max_relative_spread=spread_limit,
            )
            point = next(
                (item for item in surface.get("points", []) if item.get("contract_id") == contract_id),
                None,
            )
        except (TypeError, ValueError, OverflowError):
            point = None

        if raw is not None:
            vendor_iv = _finite_number(raw.get("implied_volatility"))
            if vendor_iv is not None and vendor_iv <= 0.0:
                vendor_iv = None
            base.update({
                "expiry": raw.get("expiry"),
                "strike": raw.get("strike"),
                "cp": raw.get("cp"),
                "bid": _finite_number(raw.get("bid")),
                "ask": _finite_number(raw.get("ask")),
                "vendor_iv": vendor_iv,
            })
        if point is not None:
            base.update({
                "contract_status": "included",
                "midpoint": point.get("midpoint"),
                "spread": point.get("spread"),
                "relative_spread": point.get("relative_spread"),
                "midpoint_iv": point.get("midpoint_iv"),
                "vendor_iv": point.get("vendor_iv"),
            })
        else:
            base["midpoint_iv"] = None
        observations.append(base)

    if not any(item["observed"] for item in observations):
        raise LookupError("contract_id was not observed in the selected snapshots")

    changes = []
    for previous, current in zip(observations, observations[1:]):
        same_contract = (
            previous["contract_status"] == "included"
            and current["contract_status"] == "included"
            and previous.get("expiry") == current.get("expiry")
            and previous.get("strike") == current.get("strike")
            and str(previous.get("cp", "")).upper() == str(current.get("cp", "")).upper()
        )
        if not same_contract:
            continue
        iv_change = current["midpoint_iv"] - previous["midpoint_iv"]
        bid_change = (
            current["bid"] - previous["bid"]
            if current.get("bid") is not None and previous.get("bid") is not None
            else None
        )
        ask_change = (
            current["ask"] - previous["ask"]
            if current.get("ask") is not None and previous.get("ask") is not None
            else None
        )
        changes.append({
            "from_snapshot_id": previous["snapshot_id"],
            "to_snapshot_id": current["snapshot_id"],
            "from_received_timestamp_ms": previous["received_timestamp_ms"],
            "to_received_timestamp_ms": current["received_timestamp_ms"],
            "observation_gap_seconds": round(
                (current["received_timestamp_ms"] - previous["received_timestamp_ms"]) / 1000.0,
                3,
            ),
            "contract_id": contract_id,
            "expiry": current["expiry"],
            "strike": current["strike"],
            "cp": str(current["cp"]).upper(),
            "previous_midpoint_iv": previous["midpoint_iv"],
            "current_midpoint_iv": current["midpoint_iv"],
            "midpoint_iv_change": round(iv_change, 8),
            "midpoint_iv_change_pct_points": round(iv_change * 100.0, 6),
            "bid_change": round(bid_change, 8) if bid_change is not None else None,
            "ask_change": round(ask_change, 8) if ask_change is not None else None,
            "provider_iv_change": (
                round(current["vendor_iv"] - previous["vendor_iv"], 8)
                if current.get("vendor_iv") is not None and previous.get("vendor_iv") is not None
                else None
            ),
            "provider_iv_change_pct_points": (
                round((current["vendor_iv"] - previous["vendor_iv"]) * 100.0, 6)
                if current.get("vendor_iv") is not None and previous.get("vendor_iv") is not None
                else None
            ),
        })

    return {
        "schema_version": 1,
        "status": "available" if changes else "insufficient_comparisons",
        "ticker": prepared[0]["ticker"].strip().upper(),
        "provider": prepared[0]["provider"].strip(),
        "contract_id": contract_id,
        "observation_count": len(observations),
        "included_observation_count": sum(
            1 for item in observations if item["contract_status"] == "included"
        ),
        "not_observed_count": sum(1 for item in observations if not item["observed"]),
        "excluded_observation_count": sum(
            1 for item in observations if item["contract_status"] == "excluded_from_iv_surface"
        ),
        "duplicate_snapshot_count": duplicate_count,
        "excluded_snapshot_count": excluded_count,
        "observations": observations,
        "changes": changes,
        "interpretation_warning": (
            "Only adjacent persisted observations with the same expiry, strike, and option type "
            "are compared. Provider IV is retained separately from midpoint-derived IV. "
            "Receive timestamps measure local ingestion time, not quote freshness."
        ),
    }
