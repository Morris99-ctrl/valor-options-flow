"""Forward IV/RV evaluation and point-in-time historical volatility benchmarks."""

import math
import statistics
from typing import Any, Mapping, Optional, Sequence

from packages.quant.realized_vol import _market_bars


DEFAULT_BASELINE_WINDOWS = (20, 60)
_MAX_CONTIGUOUS_CALENDAR_GAP_DAYS = 4.0
_DAILY_BAR_COMPLETION_GUARD_MS = 86_400_000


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


def _latest_contiguous_segment(
    bars: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for item in bars:
        grouped.setdefault(item["timestamp_ms"], []).append(dict(item))

    duplicate_timestamps = {timestamp for timestamp, rows in grouped.items() if len(rows) > 1}
    duplicate_count = sum(len(grouped[timestamp]) - 1 for timestamp in duplicate_timestamps)
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    gap_count = 0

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
                gap_count += 1
                segments.append(current)
                current = []
        current.append(item)

    if current:
        segments.append(current)
    return (segments[-1] if segments else []), duplicate_count, gap_count


def build_trailing_volatility_baselines(
    iv_history: Mapping[str, Any],
    bars: Any,
    *,
    windows: Sequence[int] = DEFAULT_BASELINE_WINDOWS,
    annualization_factor: float = 252.0,
) -> dict[str, Any]:
    """Build 20/60-session point-in-time RV baselines for each IV observation.

    Only provider daily bars with timestamp_ms strictly earlier than the
    snapshot's received_timestamp_ms are eligible. A window of N returns
    requires N+1 prior closes. No incomplete or shortened baseline is emitted.
    """
    if not isinstance(iv_history, Mapping):
        raise ValueError("iv_history must be a mapping")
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

    prepared, identity = _market_bars(
        bars,
        ticker=iv_history.get("ticker"),
        provider=iv_history.get("provider"),
    )
    observations = iv_history.get("observations")
    if not isinstance(observations, list):
        raise ValueError("iv_history observations must be a list")

    baselines = []
    seen_snapshot_ids = set()
    for observation in observations:
        if not isinstance(observation, Mapping):
            continue
        snapshot_id = observation.get("snapshot_id")
        received_ms = observation.get("received_timestamp_ms")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            continue
        snapshot_id = snapshot_id.strip()
        if snapshot_id in seen_snapshot_ids:
            raise ValueError("IV history contains duplicate snapshot IDs")
        seen_snapshot_ids.add(snapshot_id)
        if isinstance(received_ms, bool) or not isinstance(received_ms, int) or received_ms < 0:
            baselines.append({
                "snapshot_id": snapshot_id,
                "status": "unavailable_timestamp",
                "windows": {},
            })
            continue

        prior_bars = [
            item for item in prepared
            if item["timestamp_ms"] + _DAILY_BAR_COMPLETION_GUARD_MS <= received_ms
        ]
        latest_segment, duplicate_count, gap_count = _latest_contiguous_segment(prior_bars)
        window_results: dict[str, Any] = {}
        for window in normalized_windows:
            required_bars = window + 1
            if len(latest_segment) < required_bars:
                window_results[str(window)] = {
                    "status": "insufficient_history",
                    "value": None,
                    "percent": None,
                    "window_sessions": window,
                    "return_count": max(0, len(latest_segment) - 1),
                    "required_returns": window,
                    "required_bars": required_bars,
                    "available_contiguous_bars": len(latest_segment),
                    "first_bar_timestamp_ms": (
                        latest_segment[0]["timestamp_ms"] if latest_segment else None
                    ),
                    "last_bar_timestamp_ms": (
                        latest_segment[-1]["timestamp_ms"] if latest_segment else None
                    ),
                    "duplicate_timestamp_count": duplicate_count,
                    "calendar_gap_count": gap_count,
                }
                continue

            selected = latest_segment[-required_bars:]
            returns = [
                math.log(selected[index]["close"] / selected[index - 1]["close"])
                for index in range(1, len(selected))
            ]
            volatility = statistics.stdev(returns) * math.sqrt(annualization)
            window_results[str(window)] = {
                "status": "available",
                "value": volatility,
                "percent": volatility * 100.0,
                "window_sessions": window,
                "return_count": len(returns),
                "required_returns": window,
                "required_bars": required_bars,
                "available_contiguous_bars": len(latest_segment),
                "first_bar_timestamp_ms": selected[0]["timestamp_ms"],
                "last_bar_timestamp_ms": selected[-1]["timestamp_ms"],
                "duplicate_timestamp_count": duplicate_count,
                "calendar_gap_count": gap_count,
                "adjustment_basis": identity.get("adjustment_basis"),
                "timestamp_cutoff_exclusive_ms": received_ms,
            }

        baselines.append({
            "snapshot_id": snapshot_id,
            "received_timestamp_ms": received_ms,
            "status": (
                "available"
                if any(item["status"] == "available" for item in window_results.values())
                else "insufficient_history"
            ),
            "prior_bar_count": len(prior_bars),
            "latest_contiguous_bar_count": len(latest_segment),
            "timestamp_cutoff_exclusive_ms": received_ms,
            "windows": window_results,
        })

    return {
        "schema_version": 1,
        **identity,
        "annualization_factor": annualization,
        "baseline_windows": list(normalized_windows),
        "observation_count": len(baselines),
        "available_observation_count": sum(
            1 for item in baselines if item["status"] == "available"
        ),
        "baselines": baselines,
        "method": (
            "Point-in-time trailing close-to-close realized volatility. Each N-session "
            "baseline uses N returns from N+1 provider daily closes timestamped strictly "
            "before the corresponding option snapshot receive timestamp. Sample standard "
            "deviation is annualized by sqrt(annualization_factor)."
        ),
        "interpretation_warning": (
            "The cutoff prevents future bar timestamps from entering a baseline. Provider "
            "adjusted historical prices may nevertheless be restated after corporate actions; "
            "this is not a fully point-in-time archived vendor dataset."
        ),
    }


def _error_metrics(forecasts: Sequence[float], targets: Sequence[float]) -> dict[str, Any]:
    count = len(forecasts)
    if count == 0 or count != len(targets):
        return {
            "status": "insufficient_data",
            "sample_count": 0,
            "bias": None,
            "bias_pct_points": None,
            "mae": None,
            "mae_pct_points": None,
            "rmse": None,
            "rmse_pct_points": None,
            "median_absolute_error": None,
            "median_absolute_error_pct_points": None,
        }
    errors = [forecast - target for forecast, target in zip(forecasts, targets)]
    absolute_errors = [abs(value) for value in errors]
    bias = statistics.fmean(errors)
    mae = statistics.fmean(absolute_errors)
    rmse = math.sqrt(statistics.fmean(value * value for value in errors))
    median_absolute = statistics.median(absolute_errors)
    return {
        "status": "available",
        "sample_count": count,
        "bias": bias,
        "bias_pct_points": bias * 100.0,
        "mae": mae,
        "mae_pct_points": mae * 100.0,
        "rmse": rmse,
        "rmse_pct_points": rmse * 100.0,
        "median_absolute_error": median_absolute,
        "median_absolute_error_pct_points": median_absolute * 100.0,
    }


def _forecast_summary(forecasts: Sequence[float], targets: Sequence[float]) -> dict[str, Any]:
    result = _error_metrics(forecasts, targets)
    count = len(forecasts)
    result["mean_forecast_volatility"] = (
        statistics.fmean(forecasts) if count else None
    )
    result["mean_forecast_volatility_pct"] = (
        statistics.fmean(forecasts) * 100.0 if count else None
    )
    result["mean_forward_realized_volatility"] = (
        statistics.fmean(targets) if count else None
    )
    result["mean_forward_realized_volatility_pct"] = (
        statistics.fmean(targets) * 100.0 if count else None
    )
    variance = _error_metrics(
        [value * value for value in forecasts],
        [value * value for value in targets],
    )
    result["annualized_variance_error"] = {
        "status": variance["status"],
        "sample_count": variance["sample_count"],
        "bias": variance["bias"],
        "mae": variance["mae"],
        "rmse": variance["rmse"],
        "unit": "annualized decimal variance",
    }
    return result


def build_iv_realized_evaluation(
    outcomes: Mapping[str, Any],
    baselines: Mapping[str, Any],
) -> dict[str, Any]:
    """Score matured forward IV outcomes by exact horizon and paired RV baselines."""
    if not isinstance(outcomes, Mapping) or not isinstance(baselines, Mapping):
        raise ValueError("outcomes and baselines must be mappings")
    if (
        outcomes.get("ticker") != baselines.get("ticker")
        or outcomes.get("provider") != baselines.get("provider")
    ):
        raise ValueError("outcomes and baselines must use the same ticker and provider")
    outcome_items = outcomes.get("outcomes")
    baseline_items = baselines.get("baselines")
    if not isinstance(outcome_items, list) or not isinstance(baseline_items, list):
        raise ValueError("outcomes and baselines must contain result lists")

    baseline_by_id = {}
    for item in baseline_items:
        if not isinstance(item, Mapping):
            continue
        snapshot_id = item.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            if snapshot_id in baseline_by_id:
                raise ValueError("baselines contain duplicate snapshot IDs")
            baseline_by_id[snapshot_id] = item

    groups: dict[int, list[Mapping[str, Any]]] = {}
    seen_outcome_ids = set()
    for item in outcome_items:
        if not isinstance(item, Mapping):
            continue
        snapshot_id = item.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            if snapshot_id in seen_outcome_ids:
                raise ValueError("outcomes contain duplicate snapshot IDs")
            seen_outcome_ids.add(snapshot_id)
        horizon = item.get("target_sessions")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            continue
        groups.setdefault(horizon, []).append(item)

    horizon_results = []
    for horizon in sorted(groups):
        items = groups[horizon]
        matured = [item for item in items if item.get("status") == "matured"]
        pending_count = sum(1 for item in items if item.get("status") == "pending")
        unavailable_count = sum(
            1 for item in items if item.get("status") == "unavailable_data_quality"
        )
        eligible = []
        for item in matured:
            implied = _finite(item.get("implied_volatility"))
            realized = _finite(item.get("realized_volatility"))
            if implied is not None and implied > 0.0 and realized is not None and realized > 0.0:
                eligible.append((item, implied, realized))

        iv_forecasts = [entry[1] for entry in eligible]
        realized_targets = [entry[2] for entry in eligible]
        benchmark_results = {}
        for window in DEFAULT_BASELINE_WINDOWS:
            paired_forecasts = []
            paired_targets = []
            baseline_forecasts = []
            paired_snapshot_ids = []
            baseline_unavailable_snapshot_ids = []
            for item, implied, realized in eligible:
                baseline_record = baseline_by_id.get(item.get("snapshot_id"))
                baseline_window = (
                    baseline_record.get("windows", {}).get(str(window))
                    if isinstance(baseline_record, Mapping)
                    and isinstance(baseline_record.get("windows"), Mapping)
                    else None
                )
                baseline_value = (
                    _finite(baseline_window.get("value"))
                    if isinstance(baseline_window, Mapping)
                    and baseline_window.get("status") == "available"
                    else None
                )
                if baseline_value is None or baseline_value < 0.0:
                    baseline_unavailable_snapshot_ids.append(item.get("snapshot_id"))
                    continue
                paired_forecasts.append(implied)
                paired_targets.append(realized)
                baseline_forecasts.append(baseline_value)
                paired_snapshot_ids.append(item.get("snapshot_id"))

            iv_paired = _error_metrics(paired_forecasts, paired_targets)
            baseline_paired = _error_metrics(baseline_forecasts, paired_targets)
            paired_count = len(paired_forecasts)
            improvement = None
            improvement_pct = None
            comparison_status = "insufficient_paired_data"
            if paired_count > 0 and baseline_paired["rmse"] is not None:
                if baseline_paired["rmse"] > 0.0 and iv_paired["rmse"] is not None:
                    improvement = 1.0 - iv_paired["rmse"] / baseline_paired["rmse"]
                    improvement_pct = improvement * 100.0
                    comparison_status = "available"
                else:
                    comparison_status = "zero_baseline_rmse"

            benchmark_results[str(window)] = {
                "status": comparison_status,
                "window_sessions": window,
                "eligible_matured_count": len(eligible),
                "paired_count": paired_count,
                "paired_snapshot_ids": paired_snapshot_ids,
                "baseline_unavailable_count": len(eligible) - paired_count,
                "baseline_unavailable_snapshot_ids": baseline_unavailable_snapshot_ids,
                "iv_metrics_on_paired_sample": iv_paired,
                "baseline_metrics_on_paired_sample": baseline_paired,
                "iv_rmse_improvement_over_baseline": improvement,
                "iv_rmse_improvement_over_baseline_pct": improvement_pct,
                "interpretation": (
                    "Positive improvement means IV has lower RMSE than the trailing RV baseline; "
                    "negative improvement means the baseline has lower RMSE."
                ),
            }

        horizon_results.append({
            "target_sessions": horizon,
            "total_count": len(items),
            "matured_count": len(matured),
            "pending_count": pending_count,
            "unavailable_data_quality_count": unavailable_count,
            "other_status_count": sum(
                1 for item in items
                if item.get("status") not in {
                    "matured", "pending", "unavailable_data_quality"
                }
            ),
            "eligible_matured_count": len(eligible),
            "scoring_excluded_matured_count": len(matured) - len(eligible),
            "iv_metrics": _forecast_summary(iv_forecasts, realized_targets),
            "paired_benchmarks": benchmark_results,
        })

    outcome_statuses = [
        item.get("status") for item in outcome_items if isinstance(item, Mapping)
    ]
    return {
        "schema_version": 1,
        "status": "available" if any(
            item["iv_metrics"]["status"] == "available" for item in horizon_results
        ) else "insufficient_data",
        "ticker": outcomes.get("ticker"),
        "provider": outcomes.get("provider"),
        "outcome_count": len(outcome_items),
        "coverage": {
            "matured_count": sum(1 for status in outcome_statuses if status == "matured"),
            "pending_count": sum(1 for status in outcome_statuses if status == "pending"),
            "unavailable_data_quality_count": sum(
                1 for status in outcome_statuses if status == "unavailable_data_quality"
            ),
            "other_status_count": sum(
                1 for status in outcome_statuses
                if status not in {"matured", "pending", "unavailable_data_quality"}
            ),
        },
        "horizon_count": len(horizon_results),
        "horizons": horizon_results,
        "pooled_metrics": None,
        "method": (
            "Only matured outcomes with finite positive IV and forward realized volatility are scored. "
            "Forecast errors are forecast minus realized. Horizons are scored separately. Each trailing "
            "RV benchmark is compared with IV on the exact same paired snapshot IDs."
        ),
        "interpretation_warning": (
            "Implied volatility is a risk-neutral option-implied quantity, while forward realized "
            "volatility is a physical outcome. Lower historical error does not establish a profitable "
            "options strategy, executable pricing edge, or future forecasting advantage."
        ),
    }
