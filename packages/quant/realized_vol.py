"""Realized volatility estimators and implied-versus-realized diagnostics.

Calculations consume persisted daily OHLC observations only. They never fill
missing bars, mix providers, or treat trailing realized volatility as a forecast.
"""

from datetime import datetime, timezone
import math
import statistics
from typing import Any, Mapping, Optional, Sequence


DEFAULT_WINDOWS = (5, 10, 20, 21, 30, 60)
_TRADING_DAYS_PER_YEAR = 252.0
_MAX_CONTIGUOUS_CALENDAR_GAP_DAYS = 4.0


def _finite(value: Any) -> Optional[float]:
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


def _market_bars(
    bars: Any,
    *,
    ticker: Optional[str],
    provider: Optional[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(bars, (list, tuple)):
        raise ValueError("bars must be a list or tuple")
    requested_ticker = ticker.strip().upper() if isinstance(ticker, str) and ticker.strip() else None
    requested_provider = provider.strip() if isinstance(provider, str) and provider.strip() else None
    identities = set()
    prepared = []
    for item in bars:
        if not isinstance(item, Mapping):
            raise ValueError("every price bar must be a mapping")
        item_ticker = item.get("ticker")
        item_provider = item.get("provider")
        interval = item.get("interval", "1d")
        basis = item.get("adjustment_basis", "unadjusted")
        if not isinstance(item_ticker, str) or not item_ticker.strip():
            raise ValueError("price bar ticker must be a non-empty string")
        if not isinstance(item_provider, str) or not item_provider.strip():
            raise ValueError("price bar provider must be a non-empty string")
        if interval != "1d":
            raise ValueError("realized volatility currently requires daily bars (interval='1d')")
        if basis not in {"auto_adjusted", "unadjusted"}:
            raise ValueError("adjustment_basis must be 'auto_adjusted' or 'unadjusted'")
        normalized_ticker = item_ticker.strip().upper()
        normalized_provider = item_provider.strip()
        if requested_ticker is not None and normalized_ticker != requested_ticker:
            raise ValueError("price bars contain a different ticker than requested")
        if requested_provider is not None and normalized_provider != requested_provider:
            raise ValueError("price bars contain a different provider than requested")
        identities.add((normalized_ticker, normalized_provider, basis))
        timestamp = item.get("timestamp_ms")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise ValueError("timestamp_ms must be a non-negative integer")
        received = item.get("received_timestamp_ms")
        if isinstance(received, bool) or not isinstance(received, int) or received < 0:
            raise ValueError("received_timestamp_ms must be a non-negative integer")
        try:
            datetime.fromtimestamp(timestamp / 1000.0, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ValueError("timestamp_ms is outside the supported datetime range")
        prices = {key: _finite(item.get(key)) for key in ("open", "high", "low", "close")}
        if any(value is None or value <= 0 for value in prices.values()):
            raise ValueError("OHLC values must be finite and positive")
        opening, high, low, close = (
            prices["open"], prices["high"], prices["low"], prices["close"]
        )
        if high < max(opening, close, low) or low > min(opening, close, high):
            raise ValueError("OHLC values do not form a valid price bar")
        volume = item.get("volume")
        if volume is not None and (
            isinstance(volume, bool) or not isinstance(volume, int) or volume < 0
        ):
            raise ValueError("volume must be a non-negative integer or null")
        prepared.append({
            "ticker": normalized_ticker,
            "provider": normalized_provider,
            "interval": "1d",
            "timestamp_ms": timestamp,
            "received_timestamp_ms": received,
            "open": opening,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "adjustment_basis": basis,
        })
    if len(identities) > 1:
        raise ValueError("price bars contain mixed ticker, provider, or adjustment basis values")
    if len(identities) == 1:
        resolved_ticker, resolved_provider, basis = next(iter(identities))
    else:
        resolved_ticker, resolved_provider, basis = requested_ticker, requested_provider, None
    prepared.sort(key=lambda item: (item["timestamp_ms"], item["received_timestamp_ms"]))
    return prepared, {
        "ticker": resolved_ticker,
        "provider": resolved_provider,
        "adjustment_basis": basis,
    }


def _close_to_close(returns: Sequence[float], window: int, annualization: float) -> dict[str, Any]:
    if len(returns) < window:
        return {"value": None, "percent": None, "status": "insufficient_data", "observations": len(returns)}
    daily_std = statistics.stdev(returns[-window:])
    value = daily_std * math.sqrt(annualization)
    return {"value": value, "percent": value * 100.0, "status": "available", "observations": window}


def _parkinson(bars: Sequence[Mapping[str, Any]], window: int, annualization: float) -> dict[str, Any]:
    if len(bars) < window:
        return {"value": None, "percent": None, "status": "insufficient_data", "observations": len(bars)}
    scale = 1.0 / (4.0 * math.log(2.0))
    daily_variances = [
        math.log(float(item["high"]) / float(item["low"])) ** 2 * scale
        for item in bars[-window:]
    ]
    variance = statistics.fmean(daily_variances) * annualization
    value = math.sqrt(variance) if variance > 0.0 else None
    return {
        "value": value,
        "percent": value * 100.0 if value is not None else None,
        "status": "available" if value is not None else "non_positive_estimate",
        "observations": window,
    }


def _garman_klass(bars: Sequence[Mapping[str, Any]], window: int, annualization: float) -> dict[str, Any]:
    if len(bars) < window:
        return {"value": None, "percent": None, "status": "insufficient_data", "observations": len(bars)}
    coefficient = 2.0 * math.log(2.0) - 1.0
    daily_variances = []
    for item in bars[-window:]:
        high_low = math.log(float(item["high"]) / float(item["low"]))
        close_open = math.log(float(item["close"]) / float(item["open"]))
        daily_variances.append(0.5 * high_low * high_low - coefficient * close_open * close_open)
    variance = statistics.fmean(daily_variances) * annualization
    value = math.sqrt(variance) if variance > 0.0 else None
    return {
        "value": value,
        "percent": value * 100.0 if value is not None else None,
        "status": "available" if value is not None else "non_positive_estimate",
        "observations": window,
    }


def build_realized_volatility(
    bars: Any,
    *,
    ticker: Optional[str] = None,
    provider: Optional[str] = None,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    annualization_factor: float = _TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Calculate rolling close-to-close, Parkinson, and Garman-Klass volatility.

    A window is measured in daily sessions. Close-to-close windows require N+1
    closes. Range estimators require N complete OHLC bars. Invalid rows are
    rejected; long calendar gaps and duplicate timestamps break continuity
    rather than being bridged.
    """
    if isinstance(windows, (str, bytes)) or not isinstance(windows, (list, tuple)):
        raise ValueError("windows must be a list or tuple of session counts")
    normalized_windows = tuple(
        _positive_int("window", value, 2, 1000) for value in windows
    )
    if not normalized_windows or len(set(normalized_windows)) != len(normalized_windows):
        raise ValueError("windows must contain unique session counts")
    annualization = _finite(annualization_factor)
    if annualization is None or annualization <= 0.0:
        raise ValueError("annualization_factor must be finite and positive")

    prepared, identity = _market_bars(bars, ticker=ticker, provider=provider)
    if not prepared:
        return {
            "schema_version": 1,
            "status": "insufficient_data",
            **identity,
            "interval": "1d",
            "annualization_factor": annualization,
            "input_bar_count": 0,
            "bar_count": 0,
            "return_count": 0,
            "duplicate_timestamp_count": 0,
            "calendar_gap_count": 0,
            "invalid_bar_count": 0,
            "windows": [],
            "timestamp_basis": "provider daily bar timestamp",
            "interpretation_warning": "Insufficient daily OHLC history; no values have been imputed.",
        }

    # Duplicate timestamps are ambiguous. Exclude every row for that timestamp
    # and use it as a segment boundary so the surrounding observations are not joined.
    grouped: dict[int, list[dict[str, Any]]] = {}
    for item in prepared:
        grouped.setdefault(item["timestamp_ms"], []).append(item)
    duplicate_timestamps = {ts for ts, items in grouped.items() if len(items) > 1}
    duplicate_count = sum(len(grouped[ts]) - 1 for ts in duplicate_timestamps)

    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    calendar_gap_count = 0
    for timestamp in sorted(grouped):
        if timestamp in duplicate_timestamps:
            if current:
                segments.append(current)
                current = []
            continue
        item = grouped[timestamp][0]
        if current:
            gap_days = (timestamp - current[-1]["timestamp_ms"]) / 86_400_000.0
            if gap_days > _MAX_CONTIGUOUS_CALENDAR_GAP_DAYS:
                calendar_gap_count += 1
                segments.append(current)
                current = []
        current.append(item)
    if current:
        segments.append(current)
    latest_segment = segments[-1] if segments else []
    returns = [
        math.log(latest_segment[index]["close"] / latest_segment[index - 1]["close"])
        for index in range(1, len(latest_segment))
    ]

    window_results = []
    for window in normalized_windows:
        window_results.append({
            "window_sessions": window,
            "calendar_day_equivalent": round(window * 365.0 / annualization, 2),
            "close_to_close": _close_to_close(returns, window, annualization),
            "parkinson": _parkinson(latest_segment, window, annualization),
            "garman_klass": _garman_klass(latest_segment, window, annualization),
        })

    has_estimate = any(
        item["close_to_close"]["status"] == "available"
        or item["parkinson"]["status"] == "available"
        or item["garman_klass"]["status"] == "available"
        for item in window_results
    )
    return {
        "schema_version": 1,
        "status": "available" if has_estimate else "insufficient_data",
        **identity,
        "interval": "1d",
        "annualization_factor": annualization,
        "input_bar_count": len(prepared),
        "bar_count": len(latest_segment),
        "return_count": len(returns),
        "duplicate_timestamp_count": duplicate_count,
        "calendar_gap_count": calendar_gap_count,
        "invalid_bar_count": 0,
        "first_bar_timestamp_ms": latest_segment[0]["timestamp_ms"] if latest_segment else None,
        "latest_bar_timestamp_ms": latest_segment[-1]["timestamp_ms"] if latest_segment else None,
        "latest_bar_received_timestamp_ms": latest_segment[-1]["received_timestamp_ms"] if latest_segment else None,
        "windows": window_results,
        "timestamp_basis": "provider daily bar timestamp; not an intraday quote timestamp",
        "interpretation_warning": (
            "Realized volatility is backward-looking. Windows use contiguous persisted daily bars; "
            "long gaps and duplicate timestamps break continuity. No missing prices are filled. "
            "OHLC estimators assume consistently adjusted OHLC values."
        ),
    }


def build_iv_rv_comparison(
    iv_history: Mapping[str, Any],
    realized_volatility: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare the latest nearest-expiry ATM IV with a tenor-matched trailing RV window.

    The mapping from observed calendar DTE to sessions uses round(DTE * 252 / 365).
    The result is explicitly a backward-looking comparison, not a variance-risk
    premium estimate or a forecast evaluation.
    """
    if not isinstance(iv_history, Mapping) or not isinstance(realized_volatility, Mapping):
        raise ValueError("iv_history and realized_volatility must be mappings")
    iv_latest = iv_history.get("latest")
    reference = iv_latest.get("reference") if isinstance(iv_latest, Mapping) else None
    implied = _finite(reference.get("atm_iv")) if isinstance(reference, Mapping) else None
    observed_dte = reference.get("observed_dte") if isinstance(reference, Mapping) else None
    if isinstance(observed_dte, bool) or not isinstance(observed_dte, int) or observed_dte <= 0:
        observed_dte = None
    target_sessions = max(2, round(observed_dte * 252.0 / 365.0)) if observed_dte else None
    windows = realized_volatility.get("windows")
    windows = windows if isinstance(windows, list) else []
    selected = next(
        (item for item in windows if isinstance(item, Mapping) and item.get("window_sessions") == target_sessions),
        None,
    ) if target_sessions is not None else None
    close_to_close = selected.get("close_to_close") if isinstance(selected, Mapping) else None
    realized = _finite(close_to_close.get("value")) if isinstance(close_to_close, Mapping) else None
    valid_identity = (
        iv_history.get("ticker") == realized_volatility.get("ticker")
        and iv_history.get("provider") == realized_volatility.get("provider")
    )
    if not valid_identity:
        raise ValueError("IV and realized volatility observations must use the same ticker and provider")
    available = implied is not None and realized is not None
    spread = implied - realized if available else None
    variance_spread = implied * implied - realized * realized if available else None
    return {
        "schema_version": 1,
        "status": "available" if available else "insufficient_data",
        "ticker": iv_history.get("ticker"),
        "provider": iv_history.get("provider"),
        "implied_volatility": {
            "value": implied,
            "percent": implied * 100.0 if implied is not None else None,
            "source": "midpoint-derived ATM IV from the latest historical option snapshot",
            "snapshot_id": iv_latest.get("snapshot_id") if isinstance(iv_latest, Mapping) else None,
            "received_timestamp_ms": iv_latest.get("received_timestamp_ms") if isinstance(iv_latest, Mapping) else None,
        },
        "realized_volatility": {
            "value": realized,
            "percent": realized * 100.0 if realized is not None else None,
            "estimator": "close_to_close",
            "window_sessions": target_sessions,
            "latest_bar_timestamp_ms": realized_volatility.get("latest_bar_timestamp_ms"),
        },
        "horizon": {
            "observed_option_dte": observed_dte,
            "mapped_trading_sessions": target_sessions,
            "mapping": "round(observed_dte * 252 / 365)",
            "tenor_match": target_sessions is not None and selected is not None,
        },
        "iv_minus_trailing_rv": spread,
        "iv_minus_trailing_rv_pct_points": spread * 100.0 if spread is not None else None,
        "iv_squared_minus_rv_squared": variance_spread,
        "interpretation_warning": (
            "This compares current midpoint-derived implied volatility with backward-looking trailing "
            "realized volatility. It is not a forward variance risk premium, forecast, or trading signal."
        ),
    }


def build_iv_realized_outcomes(
    iv_history: Mapping[str, Any],
    bars: Any,
) -> dict[str, Any]:
    """Evaluate historical ATM IV against subsequent completed daily close returns.

    For each IV snapshot, the first daily bar with a timestamp strictly after the
    option snapshot is used as the forward series anchor. N subsequent close-to-close
    returns require N+1 such bars. Immature horizons remain pending.
    """
    if not isinstance(iv_history, Mapping):
        raise ValueError("iv_history must be a mapping")
    prepared, identity = _market_bars(
        bars,
        ticker=iv_history.get("ticker"),
        provider=iv_history.get("provider"),
    )
    observations = iv_history.get("observations")
    if not isinstance(observations, list):
        raise ValueError("iv_history observations must be a list")
    outcomes = []
    for item in observations:
        reference = item.get("reference") if isinstance(item, Mapping) else None
        iv = _finite(reference.get("atm_iv")) if isinstance(reference, Mapping) else None
        observed_dte = reference.get("observed_dte") if isinstance(reference, Mapping) else None
        received_ms = item.get("received_timestamp_ms") if isinstance(item, Mapping) else None
        if iv is None or isinstance(observed_dte, bool) or not isinstance(observed_dte, int) or observed_dte <= 0:
            continue
        if isinstance(received_ms, bool) or not isinstance(received_ms, int):
            continue
        horizon = max(2, round(observed_dte * 252.0 / 365.0))
        future_bars = [bar for bar in prepared if bar["timestamp_ms"] > received_ms]
        contiguous_future = []
        continuity_issue = None
        seen_future_timestamps = set()
        for future_bar in future_bars:
            if len(contiguous_future) >= horizon + 1:
                break
            future_timestamp = future_bar["timestamp_ms"]
            if future_timestamp in seen_future_timestamps:
                continuity_issue = "duplicate_future_timestamp"
                break
            seen_future_timestamps.add(future_timestamp)
            if contiguous_future:
                gap_days = (
                    future_timestamp - contiguous_future[-1]["timestamp_ms"]
                ) / 86_400_000.0
                if gap_days > _MAX_CONTIGUOUS_CALENDAR_GAP_DAYS:
                    continuity_issue = "future_calendar_gap"
                    break
            contiguous_future.append(future_bar)

        if continuity_issue is not None:
            outcomes.append({
                "snapshot_id": item.get("snapshot_id"),
                "received_timestamp_ms": received_ms,
                "observed_dte": observed_dte,
                "target_sessions": horizon,
                "implied_volatility": iv,
                "status": "unavailable_data_quality",
                "data_quality_issue": continuity_issue,
                "available_future_bars": len(contiguous_future),
                "total_future_bars": len(future_bars),
                "required_future_bars": horizon + 1,
                "realized_volatility": None,
                "iv_minus_realized": None,
            })
            continue
        if len(contiguous_future) < horizon + 1:
            outcomes.append({
                "snapshot_id": item.get("snapshot_id"),
                "received_timestamp_ms": received_ms,
                "observed_dte": observed_dte,
                "target_sessions": horizon,
                "implied_volatility": iv,
                "status": "pending",
                "available_future_bars": len(contiguous_future),
                "required_future_bars": horizon + 1,
                "realized_volatility": None,
                "iv_minus_realized": None,
            })
            continue
        selected = contiguous_future[:horizon + 1]
        returns = [
            math.log(selected[index]["close"] / selected[index - 1]["close"])
            for index in range(1, len(selected))
        ]
        realized = statistics.stdev(returns) * math.sqrt(252.0)
        outcomes.append({
            "snapshot_id": item.get("snapshot_id"),
            "received_timestamp_ms": received_ms,
            "observed_dte": observed_dte,
            "target_sessions": horizon,
            "implied_volatility": iv,
            "status": "matured",
            "available_future_bars": len(future_bars),
            "required_future_bars": horizon + 1,
            "forward_anchor_timestamp_ms": selected[0]["timestamp_ms"],
            "forward_end_timestamp_ms": selected[-1]["timestamp_ms"],
            "realized_volatility": realized,
            "iv_minus_realized": iv - realized,
        })
    matured = [item for item in outcomes if item["status"] == "matured"]
    return {
        "schema_version": 1,
        "status": "available" if matured else "insufficient_matured_outcomes",
        **identity,
        "outcome_count": len(outcomes),
        "matured_count": len(matured),
        "pending_count": sum(1 for item in outcomes if item["status"] == "pending"),
        "unavailable_data_quality_count": sum(
            1 for item in outcomes if item["status"] == "unavailable_data_quality"
        ),
        "outcomes": outcomes,
        "method": (
            "Each historical ATM IV is evaluated against the first N close-to-close returns "
            "beginning after the first daily bar timestamp strictly later than the option snapshot. "
            "N is round(observed DTE * 252 / 365)."
        ),
        "interpretation_warning": (
            "Only matured forward windows are evaluation outcomes. Daily bars must be complete and "
            "provider-consistent. This sample is not a strategy backtest and does not include option "
            "execution prices, transaction costs, or hedging."
        ),
    }
