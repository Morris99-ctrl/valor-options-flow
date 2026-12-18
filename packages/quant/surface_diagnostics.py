"""Read-only static-arbitrage diagnostics for raw implied-volatility surfaces.

These checks inspect observed call midpoints and midpoint-derived IV nodes. They
never interpolate, smooth, recalibrate, or rewrite the underlying surface.
"""

from collections import defaultdict
import math
from typing import Any, Dict, Mapping, Optional


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _validated_tolerance(name: str, value: Any) -> float:
    number = _finite_number(value)
    if number is None or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _check_status(sample_count: int, violation_count: int) -> str:
    if sample_count == 0:
        return "insufficient_data"
    return "warning" if violation_count else "pass"


def analyze_surface_static_arbitrage(
    surface: Mapping[str, Any],
    *,
    price_tolerance: float = 0.01,
    slope_tolerance: float = 1e-4,
    total_variance_tolerance: float = 1e-6,
    forward_moneyness_tolerance: float = 0.02,
) -> Dict[str, Any]:
    """Inspect raw surface nodes for common static-arbitrage inconsistencies.

    Call price checks use observed two-sided midpoint quotes from call contracts.
    Put-call parity is checked only where both sides exist for the same expiry
    and strike. Calendar checks compare total variance only for observed call
    nodes at nearby forward log-moneyness; no interpolation is performed.

    A warning is a diagnostic flag, not proof of an executable arbitrage. The
    source quotes may be stale or non-executable, and the surface uses European
    BSM assumptions.
    """
    if not isinstance(surface, Mapping):
        raise ValueError("surface must be a mapping")

    spot = _finite_number(surface.get("spot"))
    if spot is None or spot <= 0.0:
        raise ValueError("surface spot must be a positive finite number")
    risk_free_rate = _finite_number(surface.get("risk_free_rate"))
    dividend_yield = _finite_number(surface.get("dividend_yield"))
    if risk_free_rate is None or dividend_yield is None:
        raise ValueError("surface risk_free_rate and dividend_yield must be finite")

    price_tol = _validated_tolerance("price_tolerance", price_tolerance)
    slope_tol = _validated_tolerance("slope_tolerance", slope_tolerance)
    variance_tol = _validated_tolerance(
        "total_variance_tolerance", total_variance_tolerance
    )
    moneyness_tol = _validated_tolerance(
        "forward_moneyness_tolerance", forward_moneyness_tolerance
    )
    if moneyness_tol > 1.0:
        raise ValueError("forward_moneyness_tolerance must not exceed 1")

    raw_points = surface.get("points")
    if not isinstance(raw_points, (list, tuple)):
        raise ValueError("surface points must be a list or tuple")

    by_expiry: dict[str, list[dict[str, Any]]] = defaultdict(list)
    parity_groups: dict[tuple[str, float], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"CALL": [], "PUT": []}
    )
    invalid_node_count = 0

    for raw in raw_points:
        if not isinstance(raw, Mapping):
            invalid_node_count += 1
            continue
        expiry = raw.get("expiry")
        cp_value = raw.get("cp")
        cp = cp_value.strip().upper() if isinstance(cp_value, str) else ""
        strike = _finite_number(raw.get("strike"))
        midpoint = _finite_number(raw.get("midpoint"))
        iv = _finite_number(raw.get("midpoint_iv"))
        dte = _finite_number(raw.get("dte"))
        if (
            not isinstance(expiry, str)
            or not expiry
            or cp not in {"CALL", "PUT"}
            or strike is None
            or strike <= 0.0
            or midpoint is None
            or midpoint < 0.0
            or iv is None
            or iv <= 0.0
            or dte is None
            or dte <= 0.0
        ):
            invalid_node_count += 1
            continue

        time_years = dte / 365.0
        try:
            forward_log_moneyness = (
                math.log(strike / spot)
                - (risk_free_rate - dividend_yield) * time_years
            )
        except (ValueError, OverflowError):
            invalid_node_count += 1
            continue

        point = {
            "expiry": expiry,
            "cp": cp,
            "strike": strike,
            "midpoint": midpoint,
            "midpoint_iv": iv,
            "dte": dte,
            "time_years": time_years,
            "spread": _finite_number(raw.get("spread")) or 0.0,
            "forward_log_moneyness": forward_log_moneyness,
            "contract_id": raw.get("contract_id"),
        }
        by_expiry[expiry].append(point)
        parity_groups[(expiry, strike)][cp].append(point)

    call_curves: dict[str, list[dict[str, Any]]] = {}
    duplicate_call_strikes = 0
    expiry_dtes: dict[str, float] = {}
    for expiry, points in by_expiry.items():
        calls_by_strike: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for point in points:
            if point["cp"] == "CALL":
                calls_by_strike[point["strike"]].append(point)
        curve = []
        for strike, same_strike in calls_by_strike.items():
            if len(same_strike) != 1:
                duplicate_call_strikes += 1
                continue
            curve.append(same_strike[0])
        curve.sort(key=lambda point: point["strike"])
        if curve:
            dtes = {point["dte"] for point in curve}
            if len(dtes) == 1:
                call_curves[expiry] = curve
                expiry_dtes[expiry] = curve[0]["dte"]

    monotonicity_violations = []
    vertical_bound_violations = []
    convexity_violations = []
    monotonicity_samples = 0
    vertical_bound_samples = 0
    convexity_samples = 0

    for expiry, curve in call_curves.items():
        if len(curve) < 2:
            continue
        slopes = []
        time_years = curve[0]["time_years"]
        try:
            discount_r = math.exp(-risk_free_rate * time_years)
        except OverflowError:
            discount_r = None

        for lower, higher in zip(curve, curve[1:]):
            strike_gap = higher["strike"] - lower["strike"]
            if strike_gap <= 0.0:
                continue
            price_change = higher["midpoint"] - lower["midpoint"]
            slope = price_change / strike_gap
            slopes.append((lower, higher, slope))

            monotonicity_samples += 1
            if price_change > price_tol:
                monotonicity_violations.append({
                    "expiry": expiry,
                    "lower_strike": lower["strike"],
                    "higher_strike": higher["strike"],
                    "lower_call_midpoint": lower["midpoint"],
                    "higher_call_midpoint": higher["midpoint"],
                    "price_increase": price_change,
                })

            if discount_r is not None:
                vertical_bound_samples += 1
                if slope < -discount_r - slope_tol or slope > slope_tol:
                    vertical_bound_violations.append({
                        "expiry": expiry,
                        "lower_strike": lower["strike"],
                        "higher_strike": higher["strike"],
                        "call_price_slope": slope,
                        "minimum_slope": -discount_r,
                        "maximum_slope": 0.0,
                    })

        for left, right in zip(slopes, slopes[1:]):
            convexity_samples += 1
            left_slope = left[2]
            right_slope = right[2]
            if right_slope < left_slope - slope_tol:
                convexity_violations.append({
                    "expiry": expiry,
                    "strikes": [
                        left[0]["strike"],
                        left[1]["strike"],
                        right[1]["strike"],
                    ],
                    "left_slope": left_slope,
                    "right_slope": right_slope,
                    "slope_decrease": left_slope - right_slope,
                })

    parity_violations = []
    parity_samples = 0
    for (expiry, strike), sides in parity_groups.items():
        if len(sides["CALL"]) != 1 or len(sides["PUT"]) != 1:
            continue
        call = sides["CALL"][0]
        put = sides["PUT"][0]
        if call["dte"] != put["dte"]:
            continue
        time_years = call["time_years"]
        try:
            expected_call_minus_put = (
                spot * math.exp(-dividend_yield * time_years)
                - strike * math.exp(-risk_free_rate * time_years)
            )
        except OverflowError:
            continue
        observed_call_minus_put = call["midpoint"] - put["midpoint"]
        parity_gap = observed_call_minus_put - expected_call_minus_put
        allowed_gap = price_tol + 0.5 * (call["spread"] + put["spread"])
        parity_samples += 1
        if abs(parity_gap) > allowed_gap:
            parity_violations.append({
                "expiry": expiry,
                "strike": strike,
                "observed_call_minus_put": observed_call_minus_put,
                "expected_call_minus_put": expected_call_minus_put,
                "parity_gap": parity_gap,
                "allowed_gap": allowed_gap,
            })

    calendar_violations = []
    calendar_samples = 0
    sorted_expiries = sorted(
        call_curves,
        key=lambda expiry: (expiry_dtes[expiry], expiry),
    )
    for shorter_expiry, longer_expiry in zip(sorted_expiries, sorted_expiries[1:]):
        shorter_curve = call_curves[shorter_expiry]
        longer_curve = call_curves[longer_expiry]
        if expiry_dtes[longer_expiry] <= expiry_dtes[shorter_expiry]:
            continue

        used_longer_nodes: set[tuple[float, str]] = set()
        for short_point in shorter_curve:
            candidates = []
            for long_point in longer_curve:
                identity = (long_point["strike"], str(long_point["contract_id"]))
                if identity in used_longer_nodes:
                    continue
                distance = abs(
                    short_point["forward_log_moneyness"]
                    - long_point["forward_log_moneyness"]
                )
                if distance <= moneyness_tol:
                    candidates.append((distance, identity, long_point))
            if not candidates:
                continue

            _, identity, long_point = min(candidates, key=lambda item: (item[0], item[1]))
            used_longer_nodes.add(identity)
            short_total_variance = (
                short_point["midpoint_iv"] ** 2 * short_point["time_years"]
            )
            long_total_variance = (
                long_point["midpoint_iv"] ** 2 * long_point["time_years"]
            )
            calendar_samples += 1
            if long_total_variance + variance_tol < short_total_variance:
                calendar_violations.append({
                    "shorter_expiry": shorter_expiry,
                    "longer_expiry": longer_expiry,
                    "shorter_contract_id": short_point["contract_id"],
                    "longer_contract_id": long_point["contract_id"],
                    "shorter_forward_log_moneyness": short_point["forward_log_moneyness"],
                    "longer_forward_log_moneyness": long_point["forward_log_moneyness"],
                    "shorter_total_variance": short_total_variance,
                    "longer_total_variance": long_total_variance,
                    "total_variance_decrease": short_total_variance - long_total_variance,
                })

    checks = {
        "call_price_monotonicity": {
            "status": _check_status(monotonicity_samples, len(monotonicity_violations)),
            "sample_count": monotonicity_samples,
            "violation_count": len(monotonicity_violations),
            "violations": monotonicity_violations,
        },
        "vertical_spread_bounds": {
            "status": _check_status(vertical_bound_samples, len(vertical_bound_violations)),
            "sample_count": vertical_bound_samples,
            "violation_count": len(vertical_bound_violations),
            "violations": vertical_bound_violations,
        },
        "butterfly_convexity": {
            "status": _check_status(convexity_samples, len(convexity_violations)),
            "sample_count": convexity_samples,
            "violation_count": len(convexity_violations),
            "violations": convexity_violations,
        },
        "put_call_parity": {
            "status": _check_status(parity_samples, len(parity_violations)),
            "sample_count": parity_samples,
            "violation_count": len(parity_violations),
            "violations": parity_violations,
        },
        "calendar_total_variance": {
            "status": _check_status(calendar_samples, len(calendar_violations)),
            "sample_count": calendar_samples,
            "violation_count": len(calendar_violations),
            "violations": calendar_violations,
        },
    }

    statuses = [check["status"] for check in checks.values()]
    if "warning" in statuses:
        overall_status = "warning"
    elif all(status == "insufficient_data" for status in statuses):
        overall_status = "insufficient_data"
    elif "insufficient_data" in statuses:
        overall_status = "partial"
    else:
        overall_status = "pass"

    return {
        "schema_version": 1,
        "status": overall_status,
        "diagnostic_only": True,
        "method": (
            "Observed two-sided midpoint quotes; calls sorted by strike; "
            "calendar checks use nearest observed calls at comparable forward log-moneyness"
        ),
        "interpolation_used": False,
        "surface_modified": False,
        "tolerances": {
            "price_tolerance": price_tol,
            "slope_tolerance": slope_tol,
            "total_variance_tolerance": variance_tol,
            "forward_moneyness_tolerance": moneyness_tol,
            "calendar_day_count": "ACT/365",
        },
        "summary": {
            "expiry_count": len(by_expiry),
            "call_curve_expiry_count": len(call_curves),
            "call_monotonicity_samples": monotonicity_samples,
            "call_monotonicity_violations": len(monotonicity_violations),
            "vertical_spread_samples": vertical_bound_samples,
            "vertical_spread_violations": len(vertical_bound_violations),
            "butterfly_samples": convexity_samples,
            "butterfly_violations": len(convexity_violations),
            "put_call_parity_samples": parity_samples,
            "put_call_parity_violations": len(parity_violations),
            "calendar_samples": calendar_samples,
            "calendar_total_variance_violations": len(calendar_violations),
            "duplicate_call_strikes_excluded": duplicate_call_strikes,
            "invalid_nodes_excluded": invalid_node_count,
        },
        "checks": checks,
        "interpretation_warning": (
            "Warnings are model and quote diagnostics, not verified executable arbitrage. "
            "Source quotes may be stale, non-executable, or incomplete."
        ),
    }
