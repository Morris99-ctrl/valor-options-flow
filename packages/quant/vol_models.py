"""Point-in-time EWMA, HAR-RV, and GARCH volatility forecasts with walk-forward fitting.

All inputs are daily provider bars. Forecast features use only bars whose
provider timestamp plus the conservative daily completion guard is no later
than the forecast origin. HAR-RV training labels are admitted only after the
entire forward outcome and the same completion guard are observable.
"""

import math
import statistics
from typing import Any, Mapping, Optional, Sequence

from packages.quant.realized_vol import _market_bars
from packages.quant.vol_evaluation import _latest_contiguous_segment
from packages.quant.vol_garch import (
    DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    DEFAULT_GARCH_MIN_OBSERVATIONS,
    fit_garch11,
    forecast_garch11,
)
from packages.quant.vol_gjr_garch import (
    DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
    fit_gjr_garch11,
    forecast_gjr_garch11,
)


DEFAULT_ANNUALIZATION = 252.0
DEFAULT_EWMA_LAMBDA = 0.94
DEFAULT_HAR_MIN_TRAINING_OBSERVATIONS = 252
HAR_FEATURE_WINDOWS = (1, 5, 22)
DAILY_BAR_COMPLETION_GUARD_MS = 86_400_000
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


def _features_at_origin(
    prepared_bars: Sequence[Mapping[str, Any]],
    received_timestamp_ms: int,
    annualization_factor: float,
) -> dict[str, Any]:
    """Build 1, 5, and 22 session annualized variance features as of an origin."""
    completed = [
        dict(item)
        for item in prepared_bars
        if item["timestamp_ms"] + DAILY_BAR_COMPLETION_GUARD_MS <= received_timestamp_ms
    ]
    segment, duplicate_count, gap_count = _latest_contiguous_segment(completed)
    closes = [item["close"] for item in segment]
    returns = [
        math.log(closes[index] / closes[index - 1])
        for index in range(1, len(closes))
    ]
    if len(returns) < HAR_FEATURE_WINDOWS[-1]:
        return {
            "status": "insufficient_feature_history",
            "return_count": len(returns),
            "required_return_count": HAR_FEATURE_WINDOWS[-1],
            "duplicate_timestamp_count": duplicate_count,
            "calendar_gap_count": gap_count,
            "features": None,
            "completed_log_returns": returns,
        }

    squared = [value * value for value in returns]
    features = {
        "rv_1d_variance": squared[-1] * annualization_factor,
        "rv_5d_variance": statistics.fmean(squared[-5:]) * annualization_factor,
        "rv_22d_variance": statistics.fmean(squared[-22:]) * annualization_factor,
    }
    if any(not math.isfinite(value) or value < 0.0 for value in features.values()):
        return {
            "status": "invalid_features",
            "return_count": len(returns),
            "required_return_count": HAR_FEATURE_WINDOWS[-1],
            "duplicate_timestamp_count": duplicate_count,
            "calendar_gap_count": gap_count,
            "features": None,
            "completed_log_returns": returns,
        }

    # RiskMetrics EWMA initializes from the first 22 squared returns and then
    # recursively incorporates every subsequent completed daily return.
    ewma_daily_variance = statistics.fmean(squared[:22])
    for squared_return in squared[22:]:
        ewma_daily_variance = (
            DEFAULT_EWMA_LAMBDA * ewma_daily_variance
            + (1.0 - DEFAULT_EWMA_LAMBDA) * squared_return
        )
    ewma_variance = ewma_daily_variance * annualization_factor
    if not math.isfinite(ewma_variance) or ewma_variance < 0.0:
        ewma_variance = None

    return {
        "status": "available",
        "return_count": len(returns),
        "required_return_count": HAR_FEATURE_WINDOWS[-1],
        "duplicate_timestamp_count": duplicate_count,
        "calendar_gap_count": gap_count,
        "latest_completed_bar_timestamp_ms": segment[-1]["timestamp_ms"],
        "feature_cutoff_timestamp_ms": received_timestamp_ms,
        "features": features,
        "completed_log_returns": returns,
        "ewma_annualized_variance": ewma_variance,
    }


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> Optional[list[float]]:
    """Solve a small dense system using partial-pivot Gaussian elimination."""
    size = len(vector)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    matrix_scale = max(
        (abs(value) for row in matrix for value in row),
        default=0.0,
    )
    if not math.isfinite(matrix_scale) or matrix_scale <= 0.0:
        return None
    pivot_tolerance = matrix_scale * 1e-12

    for column in range(size):
        pivot_row = max(
            range(column, size),
            key=lambda row: abs(augmented[row][column]),
        )
        pivot = augmented[pivot_row][column]
        if not math.isfinite(pivot) or abs(pivot) <= pivot_tolerance:
            return None
        if pivot_row != column:
            augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]

        pivot = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot

        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]

    solution = [augmented[row][-1] for row in range(size)]
    return solution if all(math.isfinite(value) for value in solution) else None


def _fit_har_rv(
    training_rows: Sequence[Mapping[str, Any]],
    *,
    minimum_training_observations: int,
    features: Mapping[str, float],
) -> dict[str, Any]:
    valid_rows = []
    for item in training_rows:
        row_features = item.get("features")
        target_variance = _finite(item.get("target_variance"))
        if not isinstance(row_features, Mapping) or target_variance is None or target_variance < 0.0:
            continue
        values = [
            _finite(row_features.get("rv_1d_variance")),
            _finite(row_features.get("rv_5d_variance")),
            _finite(row_features.get("rv_22d_variance")),
        ]
        if any(value is None or value < 0.0 for value in values):
            continue
        valid_rows.append((values, target_variance))

    count = len(valid_rows)
    metadata = {
        "training_sample_count": count,
        "minimum_training_observations": minimum_training_observations,
        "training_start_timestamp_ms": (
            min(item["received_timestamp_ms"] for item in training_rows)
            if training_rows else None
        ),
        "training_end_timestamp_ms": (
            max(item["received_timestamp_ms"] for item in training_rows)
            if training_rows else None
        ),
        "training_latest_label_available_timestamp_ms": (
            max(
                item["forward_end_timestamp_ms"] + DAILY_BAR_COMPLETION_GUARD_MS
                for item in training_rows
                if isinstance(item.get("forward_end_timestamp_ms"), int)
                and not isinstance(item.get("forward_end_timestamp_ms"), bool)
            )
            if any(
                isinstance(item.get("forward_end_timestamp_ms"), int)
                and not isinstance(item.get("forward_end_timestamp_ms"), bool)
                for item in training_rows
            ) else None
        ),
        "training_first_snapshot_id": (
            min(training_rows, key=lambda item: item["received_timestamp_ms"])["snapshot_id"]
            if training_rows else None
        ),
        "training_last_snapshot_id": (
            max(training_rows, key=lambda item: item["received_timestamp_ms"])["snapshot_id"]
            if training_rows else None
        ),
    }
    if count < minimum_training_observations:
        return {
            "status": "insufficient_training_history",
            **metadata,
            "forecast_variance": None,
            "forecast_volatility": None,
            "coefficients": None,
            "r_squared": None,
        }

    columns = list(zip(*(row[0] for row in valid_rows)))
    means = [statistics.fmean(column) for column in columns]
    scales = [
        math.sqrt(statistics.fmean((value - mean) ** 2 for value in column))
        for column, mean in zip(columns, means)
    ]
    if any(not math.isfinite(scale) or scale <= 1e-14 for scale in scales):
        return {
            "status": "singular_training_features",
            **metadata,
            "forecast_variance": None,
            "forecast_volatility": None,
            "coefficients": None,
            "r_squared": None,
        }

    design = [
        [1.0] + [
            (value - means[index]) / scales[index]
            for index, value in enumerate(row[0])
        ]
        for row in valid_rows
    ]
    targets = [row[1] for row in valid_rows]
    gram = [
        [
            math.fsum(design[row][left] * design[row][right] for row in range(count))
            for right in range(4)
        ]
        for left in range(4)
    ]
    cross = [
        math.fsum(design[row][column] * targets[row] for row in range(count))
        for column in range(4)
    ]
    standardized_coefficients = _solve_linear_system(gram, cross)
    if standardized_coefficients is None:
        return {
            "status": "singular_training_design",
            **metadata,
            "forecast_variance": None,
            "forecast_volatility": None,
            "coefficients": None,
            "r_squared": None,
        }

    slopes = [
        standardized_coefficients[index + 1] / scales[index]
        for index in range(3)
    ]
    intercept = standardized_coefficients[0] - math.fsum(
        slopes[index] * means[index] for index in range(3)
    )
    prediction = intercept + math.fsum(
        slopes[index] * float(features[key])
        for index, key in enumerate((
            "rv_1d_variance",
            "rv_5d_variance",
            "rv_22d_variance",
        ))
    )
    if not math.isfinite(prediction) or prediction < 0.0:
        return {
            "status": "invalid_negative_or_non_finite_prediction",
            **metadata,
            "forecast_variance": None,
            "forecast_volatility": None,
            "coefficients": None,
            "r_squared": None,
        }

    target_mean = statistics.fmean(targets)
    total_sum_squares = math.fsum((value - target_mean) ** 2 for value in targets)
    residual_sum_squares = math.fsum(
        (
            targets[row]
            - (
                standardized_coefficients[0]
                + math.fsum(
                    standardized_coefficients[index + 1] * design[row][index + 1]
                    for index in range(3)
                )
            )
        ) ** 2
        for row in range(count)
    )
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0.0 else None
    )
    if r_squared is not None and not math.isfinite(r_squared):
        r_squared = None

    return {
        "status": "available",
        **metadata,
        "forecast_variance": prediction,
        "forecast_volatility": math.sqrt(prediction),
        "coefficients": {
            "intercept": intercept,
            "rv_1d_variance": slopes[0],
            "rv_5d_variance": slopes[1],
            "rv_22d_variance": slopes[2],
        },
        "r_squared": r_squared,
    }


def build_walk_forward_volatility_models(
    outcomes: Mapping[str, Any],
    bars: Any,
    *,
    minimum_training_observations: int = DEFAULT_HAR_MIN_TRAINING_OBSERVATIONS,
    minimum_garch_observations: int = DEFAULT_GARCH_MIN_OBSERVATIONS,
    minimum_gjr_garch_observations: int = DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
    annualization_factor: float = DEFAULT_ANNUALIZATION,
) -> dict[str, Any]:
    """Generate point-in-time EWMA and horizon-specific HAR-RV forecasts.

    Each exact horizon gets a separate HAR-RV regression. One candidate origin
    is retained per forward anchor and horizon: latest receive time wins, with
    lexicographically greatest snapshot ID as a deterministic tie-breaker.
    Historical training labels are used only after forward_end + one day is
    no later than the forecast origin. Features are rebuilt using bars completed
    by each individual historical origin.
    """
    if not isinstance(outcomes, Mapping):
        raise ValueError("outcomes must be a mapping")
    minimum = _positive_int(
        "minimum_training_observations",
        minimum_training_observations,
        DEFAULT_HAR_MIN_TRAINING_OBSERVATIONS,
        5000,
    )
    minimum_garch = _positive_int(
        "minimum_garch_observations",
        minimum_garch_observations,
        DEFAULT_GARCH_MIN_OBSERVATIONS,
        DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    )
    minimum_gjr_garch = _positive_int(
        "minimum_gjr_garch_observations",
        minimum_gjr_garch_observations,
        DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
        DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    )
    annualization = _finite(annualization_factor)
    if annualization is None or annualization <= 0.0:
        raise ValueError("annualization_factor must be finite and positive")
    outcome_items = outcomes.get("outcomes")
    if not isinstance(outcome_items, list):
        raise ValueError("outcomes must contain an outcomes list")

    prepared, identity = _market_bars(
        bars,
        ticker=outcomes.get("ticker"),
        provider=outcomes.get("provider"),
    )
    if outcomes.get("ticker") != identity.get("ticker") or outcomes.get("provider") != identity.get("provider"):
        raise ValueError("outcomes and selected price bars must use the same ticker and provider")
    if outcomes.get("adjustment_basis") is not None and outcomes.get("adjustment_basis") != identity.get("adjustment_basis"):
        raise ValueError("outcomes and selected price bars must use the same adjustment basis")

    grouped_timestamps: dict[int, list[dict[str, Any]]] = {}
    for item in prepared:
        grouped_timestamps.setdefault(item["timestamp_ms"], []).append(item)
    timestamps = sorted(grouped_timestamps)
    timestamp_index = {timestamp: index for index, timestamp in enumerate(timestamps)}
    duplicate_timestamps = {
        timestamp for timestamp, rows in grouped_timestamps.items() if len(rows) > 1
    }

    candidates_by_horizon: dict[int, dict[Optional[int], list[dict[str, Any]]]] = {}
    seen_snapshot_ids: set[str] = set()
    status_counts = {"matured": 0, "pending": 0, "unavailable_data_quality": 0, "other": 0}
    exclusions: dict[str, int] = {}

    def exclude(reason: str) -> None:
        exclusions[reason] = exclusions.get(reason, 0) + 1

    for item in outcome_items:
        if not isinstance(item, Mapping):
            exclude("invalid_outcome_record")
            continue
        snapshot_id = item.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            exclude("missing_snapshot_id")
            continue
        snapshot_id = snapshot_id.strip()
        if snapshot_id in seen_snapshot_ids:
            raise ValueError("outcomes contain duplicate snapshot IDs")
        seen_snapshot_ids.add(snapshot_id)
        status = item.get("status")
        if status in status_counts:
            status_counts[status] += 1
        else:
            status_counts["other"] += 1

        received = item.get("received_timestamp_ms")
        horizon = item.get("target_sessions")
        implied = _finite(item.get("implied_volatility"))
        if (
            isinstance(received, bool) or not isinstance(received, int) or received < 0
            or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 2
            or implied is None or implied <= 0.0
            or status not in {"matured", "pending"}
        ):
            exclude("invalid_or_ineligible_forecast_origin")
            continue

        future = [timestamp for timestamp in timestamps if timestamp > received]
        anchor = item.get("forward_anchor_timestamp_ms")
        if status == "matured":
            if not future:
                exclude("matured_origin_without_future_bars")
                continue
            if isinstance(anchor, bool) or not isinstance(anchor, int):
                exclude("matured_origin_missing_anchor")
                continue
            if anchor != future[0]:
                exclude("matured_forward_anchor_mismatch")
                continue
        else:
            # A current snapshot may precede the next persisted daily bar. Keep
            # one unanchored pending forecast so the model can still emit a
            # point-in-time estimate while its forward target is unavailable.
            anchor = future[0] if future else None
        if anchor is not None:
            if anchor not in timestamp_index or received >= anchor:
                exclude("invalid_forward_anchor")
                continue
            if anchor in duplicate_timestamps:
                exclude("duplicate_forward_anchor")
                continue
        if status == "matured":
            end = item.get("forward_end_timestamp_ms")
            if (
                isinstance(end, bool) or not isinstance(end, int)
                or end not in timestamp_index
            ):
                exclude("matured_origin_missing_or_invalid_end")
                continue
            anchor_index = timestamp_index[anchor]
            end_index = timestamp_index[end]
            if end_index - anchor_index != horizon:
                exclude("matured_forward_horizon_mismatch")
                continue
            window = timestamps[anchor_index:end_index + 1]
            if any(timestamp in duplicate_timestamps for timestamp in window):
                exclude("duplicate_bar_in_matured_forward_window")
                continue
            if any(
                (window[offset] - window[offset - 1]) / 86_400_000.0
                > _MAX_CONTIGUOUS_CALENDAR_GAP_DAYS
                for offset in range(1, len(window))
            ):
                exclude("calendar_gap_in_matured_forward_window")
                continue

        candidates_by_horizon.setdefault(horizon, {}).setdefault(anchor, []).append({
            "snapshot_id": snapshot_id,
            "received_timestamp_ms": received,
            "forward_anchor_timestamp_ms": anchor,
            "forward_end_timestamp_ms": item.get("forward_end_timestamp_ms"),
            "target_sessions": horizon,
            "status": status,
            "implied_volatility": implied,
            "realized_volatility": _finite(item.get("realized_volatility")),
        })

    garch_fit_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
    gjr_garch_fit_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
    horizon_results = []
    total_candidates = 0
    total_selected = 0
    total_superseded = 0

    for horizon in sorted(candidates_by_horizon):
        selected = []
        superseded = 0
        for anchor, candidates in candidates_by_horizon[horizon].items():
            candidates.sort(key=lambda row: (row["received_timestamp_ms"], row["snapshot_id"]))
            selected.append(candidates[-1])
            superseded += len(candidates) - 1
        selected.sort(key=lambda row: (
            row["forward_anchor_timestamp_ms"] is None,
            row["forward_anchor_timestamp_ms"] or 0,
            row["snapshot_id"],
        ))
        total_candidates += sum(len(items) for items in candidates_by_horizon[horizon].values())
        total_selected += len(selected)
        total_superseded += superseded

        for row in selected:
            row["feature_result"] = _features_at_origin(
                prepared,
                row["received_timestamp_ms"],
                annualization,
            )

        records = []
        for candidate in selected:
            feature_result = candidate["feature_result"]
            features = feature_result.get("features")
            common = {
                "snapshot_id": candidate["snapshot_id"],
                "received_timestamp_ms": candidate["received_timestamp_ms"],
                "forward_anchor_timestamp_ms": candidate["forward_anchor_timestamp_ms"],
                "target_sessions": horizon,
                "feature_status": feature_result["status"],
                "features": features,
                "feature_cutoff_timestamp_ms": candidate["received_timestamp_ms"],
                "latest_completed_bar_timestamp_ms": feature_result.get(
                    "latest_completed_bar_timestamp_ms"
                ),
                "feature_return_count": feature_result.get("return_count", 0),
                "duplicate_feature_timestamp_count": feature_result.get(
                    "duplicate_timestamp_count", 0
                ),
                "feature_calendar_gap_count": feature_result.get("calendar_gap_count", 0),
            }
            ewma_variance = feature_result.get("ewma_annualized_variance")
            ewma = (
                {
                    "status": "available",
                    "forecast_variance": ewma_variance,
                    "forecast_volatility": math.sqrt(ewma_variance),
                    "lambda": DEFAULT_EWMA_LAMBDA,
                    "training_sample_count": None,
                    "minimum_training_observations": None,
                }
                if features is not None and ewma_variance is not None
                else {
                    "status": feature_result["status"],
                    "forecast_variance": None,
                    "forecast_volatility": None,
                    "lambda": DEFAULT_EWMA_LAMBDA,
                    "training_sample_count": None,
                    "minimum_training_observations": None,
                }
            )

            if features is None:
                har = {
                    "status": feature_result["status"],
                    "training_sample_count": 0,
                    "minimum_training_observations": minimum,
                    "forecast_variance": None,
                    "forecast_volatility": None,
                    "coefficients": None,
                    "r_squared": None,
                    "training_start_timestamp_ms": None,
                    "training_end_timestamp_ms": None,
                    "training_first_snapshot_id": None,
                    "training_last_snapshot_id": None,
                }
            else:
                training_rows = []
                for historical in selected:
                    if historical["status"] != "matured":
                        continue
                    end = historical.get("forward_end_timestamp_ms")
                    target_volatility = historical.get("realized_volatility")
                    historical_features = historical["feature_result"].get("features")
                    if (
                        isinstance(end, bool) or not isinstance(end, int)
                        or historical["received_timestamp_ms"] >= candidate["received_timestamp_ms"]
                        or end + DAILY_BAR_COMPLETION_GUARD_MS > candidate["received_timestamp_ms"]
                        or historical_features is None
                        or target_volatility is None or target_volatility <= 0.0
                    ):
                        continue
                    training_rows.append({
                        "snapshot_id": historical["snapshot_id"],
                        "received_timestamp_ms": historical["received_timestamp_ms"],
                        "forward_end_timestamp_ms": end,
                        "features": historical_features,
                        "target_variance": target_volatility * target_volatility,
                    })
                har = _fit_har_rv(
                    training_rows,
                    minimum_training_observations=minimum,
                    features=features,
                )
            completed_returns = feature_result.get("completed_log_returns", [])
            latest_completed = feature_result.get("latest_completed_bar_timestamp_ms")
            cache_timestamp = (
                latest_completed
                if isinstance(latest_completed, int) and not isinstance(latest_completed, bool)
                else candidate["received_timestamp_ms"]
            )
            cache_key = (cache_timestamp, len(completed_returns), minimum_garch)
            if cache_key not in garch_fit_cache:
                garch_fit_cache[cache_key] = fit_garch11(
                    completed_returns,
                    minimum_observations=minimum_garch,
                    maximum_estimation_observations=DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
                )
            garch = forecast_garch11(
                garch_fit_cache[cache_key],
                horizon,
                annualization_factor=annualization,
            )
            gjr_cache_key = (cache_timestamp, len(completed_returns), minimum_gjr_garch)
            if gjr_cache_key not in gjr_garch_fit_cache:
                gjr_garch_fit_cache[gjr_cache_key] = fit_gjr_garch11(
                    completed_returns,
                    minimum_observations=minimum_gjr_garch,
                    maximum_estimation_observations=DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
                )
            gjr_garch = forecast_gjr_garch11(
                gjr_garch_fit_cache[gjr_cache_key],
                horizon,
                annualization_factor=annualization,
            )

            records.append({
                **common,
                "models": {
                    "ewma": ewma,
                    "har_rv": har,
                    "garch": garch,
                    "gjr_garch": gjr_garch,
                },
                "outcome_status": candidate["status"],
                "realized_volatility": candidate["realized_volatility"],
                "implied_volatility": candidate["implied_volatility"],
            })

        horizon_results.append({
            "target_sessions": horizon,
            "candidate_origin_count": sum(
                len(items) for items in candidates_by_horizon[horizon].values()
            ),
            "selected_origin_count": len(selected),
            "superseded_same_anchor_count": superseded,
            "ewma_available_count": sum(
                row["models"]["ewma"]["status"] == "available" for row in records
            ),
            "har_rv_available_count": sum(
                row["models"]["har_rv"]["status"] == "available" for row in records
            ),
            "garch_available_count": sum(
                row["models"]["garch"]["status"] == "available" for row in records
            ),
            "gjr_garch_available_count": sum(
                row["models"]["gjr_garch"]["status"] == "available" for row in records
            ),
            "forecast_records": records,
            "selection_rule": (
                "One forecast origin per forward anchor and exact horizon. Latest "
                "receive timestamp strictly before the anchor wins; ties use the "
                "lexicographically greatest snapshot ID."
            ),
        })

    return {
        "schema_version": 1,
        "methodology_version": "1.2",
        "status": "available" if any(
            item["ewma_available_count"]
            or item["har_rv_available_count"]
            or item["garch_available_count"]
            or item["gjr_garch_available_count"]
            for item in horizon_results
        ) else "insufficient_data",
        "ticker": identity.get("ticker"),
        "provider": identity.get("provider"),
        "adjustment_basis": identity.get("adjustment_basis"),
        "annualization_factor": annualization,
        "ewma": {
            "method": "RiskMetrics exponentially weighted daily squared returns",
            "lambda": DEFAULT_EWMA_LAMBDA,
            "initialization": "Mean of the first 22 completed squared daily log returns",
            "multi_step_assumption": (
                "The standard EWMA conditional variance forecast is held constant "
                "across the requested horizon in the absence of a long-run variance term."
            ),
        },
        "garch11": {
            "method": "Variance-targeted GARCH(1,1) estimated by Gaussian quasi-maximum likelihood",
            "minimum_observations": minimum_garch,
            "maximum_estimation_observations": DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
            "stationarity_constraint": "0 < alpha + beta < 0.995",
            "mean_model": "Constant sample mean over the latest completed daily-return estimation window",
            "multi_step_aggregation": (
                "For each exact horizon, average the recursively expected daily conditional variances "
                "and annualize by the configured session factor."
            ),
        },
        "gjr_garch11": {
            "method": "Variance-targeted asymmetric GJR-GARCH(1,1) estimated by Gaussian quasi-maximum likelihood",
            "minimum_observations": minimum_gjr_garch,
            "maximum_estimation_observations": DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
            "stationarity_constraint": "0 < alpha; 0 < beta; gamma > 0; alpha + beta + gamma / 2 < 0.995",
            "variance_target_assumption": "Symmetric standardized innovations imply E[I(z<0) z^2] = 0.5.",
            "leverage_term": "Negative shocks contribute (alpha + gamma) times squared shock size; positive shocks contribute alpha.",
            "multi_step_aggregation": (
                "Expected future variance uses alpha + beta + gamma / 2 persistence under symmetric innovations; "
                "the average expected daily variance is annualized over the exact target horizon."
            ),
        },
        "har_rv": {
            "method": "Horizon-specific OLS on annualized daily, 5-session, and 22-session realized variance",
            "feature_windows_sessions": list(HAR_FEATURE_WINDOWS),
            "target": "Phase 1M forward realized volatility squared, in annualized variance units",
            "minimum_training_observations": minimum,
            "training_rule": (
                "Training outcome end timestamp plus the daily completion guard must "
                "be no later than the forecast origin. Each training feature vector is "
                "reconstructed using only bars completed by its own historical origin."
            ),
            "negative_predictions": "Unavailable; predictions are never clipped to zero.",
        },
        "coverage": {
            "input_outcome_count": len(outcome_items),
            "status_counts": status_counts,
            "candidate_origin_count": total_candidates,
            "selected_origin_count": total_selected,
            "superseded_same_anchor_count": total_superseded,
            "excluded_origin_count": sum(exclusions.values()),
            "exclusions_by_reason": exclusions,
        },
        "horizon_count": len(horizon_results),
        "horizons": horizon_results,
        "interpretation_warning": (
            "These are historical point-in-time research forecasts, not executable "
            "trading signals. Historical adjusted prices may be restated by the provider "
            "after corporate actions, and EWMA holds its conditional variance constant "
            "across multi-step horizons."
        ),
    }


def _error_metrics(forecasts: Sequence[float], targets: Sequence[float]) -> dict[str, Any]:
    if not forecasts or len(forecasts) != len(targets):
        return {
            "status": "insufficient_data",
            "sample_count": 0,
            "bias": None,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
        }
    errors = [forecast - target for forecast, target in zip(forecasts, targets)]
    absolute = [abs(value) for value in errors]
    return {
        "status": "available",
        "sample_count": len(errors),
        "bias": statistics.fmean(errors),
        "mae": statistics.fmean(absolute),
        "rmse": math.sqrt(statistics.fmean(value * value for value in errors)),
        "median_absolute_error": statistics.median(absolute),
    }


def _forecast_summary(forecasts: Sequence[float], targets: Sequence[float]) -> dict[str, Any]:
    result = _error_metrics(forecasts, targets)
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


def build_model_forecast_evaluation(
    outcomes: Mapping[str, Any],
    baselines: Mapping[str, Any],
    model_forecasts: Mapping[str, Any],
) -> dict[str, Any]:
    """Score all walk-forward models on matured, exact-ID matched forecast origins."""
    if not all(isinstance(item, Mapping) for item in (outcomes, baselines, model_forecasts)):
        raise ValueError("outcomes, baselines, and model_forecasts must be mappings")
    for field in ("ticker", "provider"):
        values = {
            outcomes.get(field),
            baselines.get(field),
            model_forecasts.get(field),
        }
        if len(values) != 1:
            raise ValueError(f"outcomes, baselines, and model forecasts must use the same {field}")
    bases = {
        outcomes.get("adjustment_basis"),
        baselines.get("adjustment_basis"),
        model_forecasts.get("adjustment_basis"),
    }
    known_bases = {value for value in bases if value is not None}
    if len(known_bases) > 1:
        raise ValueError("outcomes, baselines, and model forecasts must use the same adjustment basis")

    outcome_items = outcomes.get("outcomes")
    baseline_items = baselines.get("baselines")
    horizon_items = model_forecasts.get("horizons")
    if not isinstance(outcome_items, list) or not isinstance(baseline_items, list) or not isinstance(horizon_items, list):
        raise ValueError("model evaluation inputs must contain result lists")

    outcome_by_id = {}
    for item in outcome_items:
        if not isinstance(item, Mapping):
            continue
        snapshot_id = item.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            if snapshot_id in outcome_by_id:
                raise ValueError("outcomes contain duplicate snapshot IDs")
            outcome_by_id[snapshot_id] = item
    baseline_by_id = {}
    for item in baseline_items:
        if not isinstance(item, Mapping):
            continue
        snapshot_id = item.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            if snapshot_id in baseline_by_id:
                raise ValueError("baselines contain duplicate snapshot IDs")
            baseline_by_id[snapshot_id] = item

    results = []
    for horizon_item in horizon_items:
        horizon = horizon_item.get("target_sessions")
        records = horizon_item.get("forecast_records")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not isinstance(records, list):
            continue
        model_results = {}
        for model_name in ("ewma", "har_rv", "garch", "gjr_garch"):
            available = []
            excluded_pending = 0
            unavailable = 0
            for record in records:
                snapshot_id = record.get("snapshot_id") if isinstance(record, Mapping) else None
                outcome = outcome_by_id.get(snapshot_id)
                model = record.get("models", {}).get(model_name) if isinstance(record, Mapping) else None
                if not isinstance(outcome, Mapping) or outcome.get("status") != "matured":
                    excluded_pending += 1
                    continue
                value = _finite(model.get("forecast_volatility")) if isinstance(model, Mapping) and model.get("status") == "available" else None
                target = _finite(outcome.get("realized_volatility"))
                if value is None or value < 0.0 or target is None or target <= 0.0:
                    unavailable += 1
                    continue
                available.append({
                    "snapshot_id": snapshot_id,
                    "forecast": value,
                    "target": target,
                    "implied": _finite(outcome.get("implied_volatility")),
                    "baseline": baseline_by_id.get(snapshot_id),
                })

            model_metrics = _forecast_summary(
                [item["forecast"] for item in available],
                [item["target"] for item in available],
            )
            iv_metrics = _forecast_summary(
                [item["implied"] for item in available if item["implied"] is not None],
                [item["target"] for item in available if item["implied"] is not None],
            )
            baseline_comparisons = {}
            for window in (20, 60):
                paired = []
                for item in available:
                    baseline_record = item["baseline"]
                    windows = baseline_record.get("windows") if isinstance(baseline_record, Mapping) else None
                    baseline_window = windows.get(str(window)) if isinstance(windows, Mapping) else None
                    baseline_value = (
                        _finite(baseline_window.get("value"))
                        if isinstance(baseline_window, Mapping) and baseline_window.get("status") == "available"
                        else None
                    )
                    if baseline_value is not None and baseline_value >= 0.0:
                        paired.append({**item, "baseline_value": baseline_value})
                model_paired = _forecast_summary(
                    [item["forecast"] for item in paired],
                    [item["target"] for item in paired],
                )
                baseline_metrics = _forecast_summary(
                    [item["baseline_value"] for item in paired],
                    [item["target"] for item in paired],
                )
                iv_paired = _forecast_summary(
                    [item["implied"] for item in paired if item["implied"] is not None],
                    [item["target"] for item in paired if item["implied"] is not None],
                )
                improvement = None
                if (
                    model_paired.get("rmse") is not None
                    and baseline_metrics.get("rmse") is not None
                    and baseline_metrics["rmse"] > 0.0
                ):
                    improvement = 1.0 - model_paired["rmse"] / baseline_metrics["rmse"]
                baseline_comparisons[str(window)] = {
                    "paired_count": len(paired),
                    "paired_snapshot_ids": [item["snapshot_id"] for item in paired],
                    "model_metrics": model_paired,
                    "implied_volatility_metrics_on_same_sample": iv_paired,
                    "trailing_rv_metrics": baseline_metrics,
                    "model_rmse_improvement_over_trailing_rv": improvement,
                    "positive_improvement_favours_model": True,
                }

            model_results[model_name] = {
                "status": model_metrics["status"],
                "out_of_sample_metrics": model_metrics,
                "implied_volatility_metrics_on_model_sample": iv_metrics,
                "paired_snapshot_ids": [item["snapshot_id"] for item in available],
                "matured_forecast_count": len(available),
                "unavailable_forecast_count": unavailable,
                "non_matured_outcome_count": excluded_pending,
                "trailing_rv_comparisons": baseline_comparisons,
                "loss_definition": "Forecast volatility minus forward realized volatility; volatility-unit MAE and RMSE.",
            }

        results.append({
            "target_sessions": horizon,
            "selected_origin_count": horizon_item.get("selected_origin_count", len(records)),
            "models": model_results,
        })

    return {
        "schema_version": 1,
        "methodology_version": model_forecasts.get("methodology_version", "1.0"),
        "status": "available" if any(
            item["models"]["ewma"]["status"] == "available"
            or item["models"]["har_rv"]["status"] == "available"
            or item["models"]["garch"]["status"] == "available"
            or item["models"]["gjr_garch"]["status"] == "available"
            for item in results
        ) else "insufficient_data",
        "ticker": outcomes.get("ticker"),
        "provider": outcomes.get("provider"),
        "adjustment_basis": outcomes.get("adjustment_basis"),
        "model_coverage": model_forecasts.get("coverage"),
        "horizon_count": len(results),
        "horizons": results,
        "comparison_warning": (
            "Each model is compared with IV and each trailing RV benchmark on the "
            "exact same matured model forecast snapshot IDs. Positive RMSE improvement "
            "means the model has lower RMSE than the corresponding trailing RV benchmark."
        ),
        "interpretation_warning": model_forecasts.get("interpretation_warning"),
    }
