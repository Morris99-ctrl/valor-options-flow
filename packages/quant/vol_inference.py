"""Dependence-aware statistical validation of forward IV/RV forecast comparisons."""

import math
from typing import Any, Mapping, Optional, Sequence

from packages.quant.realized_vol import _market_bars


DEFAULT_MIN_SAMPLE_SIZE = 30
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_SIGNIFICANCE_LEVEL = 0.05
BASELINE_WINDOWS = (20, 60)
_MAX_CONTIGUOUS_CALENDAR_GAP_DAYS = 4.0


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive_integer(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _normal_quantile(probability: float) -> float:
    """Acklam inverse-normal approximation, accurate enough for research CIs."""
    if not 0.0 < probability < 1.0:
        raise ValueError("normal quantile probability must be between zero and one")

    a = (
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    )
    b = (
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    )
    c = (
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )
    d = (
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    )

    low = 0.02425
    high = 1.0 - low
    if probability < low:
        q = math.sqrt(-2.0 * math.log(probability))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if probability > high:
        q = math.sqrt(-2.0 * math.log(1.0 - probability))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    q = probability - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def _normal_two_sided_p(statistic: float) -> float:
    if not math.isfinite(statistic):
        raise ValueError("test statistic must be finite")
    return min(1.0, max(0.0, math.erfc(abs(statistic) / math.sqrt(2.0))))


def _confidence_interval(
    estimate: float,
    standard_error: float,
    confidence_level: float,
) -> Optional[list[float]]:
    if not math.isfinite(estimate) or not math.isfinite(standard_error) or standard_error <= 0.0:
        return None
    critical = _normal_quantile((1.0 + confidence_level) / 2.0)
    return [estimate - critical * standard_error, estimate + critical * standard_error]


def _hac_mean_inference(
    values: Sequence[float],
    session_indices: Sequence[int],
    *,
    bandwidth_sessions: int,
    confidence_level: float,
) -> dict[str, Any]:
    """HAC inference for a mean using actual market-session distances.

    The Bartlett kernel is 1 - distance / bandwidth for positive integer
    distances strictly below the bandwidth. Missing forecast origins retain
    their actual market-session gaps instead of being compressed.
    """
    count = len(values)
    if count == 0 or count != len(session_indices):
        return {"status": "insufficient_data"}
    if len(set(session_indices)) != count:
        return {"status": "duplicate_session_origin"}
    if any(not math.isfinite(value) for value in values):
        return {"status": "non_finite_values"}
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in session_indices
    ):
        return {"status": "invalid_session_indices"}

    mean_value = sum(values) / count
    residuals = [value - mean_value for value in values]
    long_run_sum = sum(value * value for value in residuals)

    for left in range(count):
        for right in range(left + 1, count):
            distance = abs(session_indices[right] - session_indices[left])
            if 0 < distance < bandwidth_sessions:
                weight = 1.0 - distance / bandwidth_sessions
                long_run_sum += 2.0 * weight * residuals[left] * residuals[right]

    long_run_variance = long_run_sum / count
    if not math.isfinite(long_run_variance):
        return {
            "status": "non_finite_hac_variance",
            "mean": mean_value,
            "long_run_variance": None,
        }
    if long_run_variance <= 0.0:
        return {
            "status": "non_positive_hac_variance",
            "mean": mean_value,
            "long_run_variance": long_run_variance,
        }

    standard_error = math.sqrt(long_run_variance / count)
    if not math.isfinite(standard_error) or standard_error <= 0.0:
        return {"status": "invalid_hac_standard_error", "mean": mean_value}

    statistic = mean_value / standard_error
    p_value = _normal_two_sided_p(statistic)
    return {
        "status": "available",
        "sample_count": count,
        "mean": mean_value,
        "long_run_variance": long_run_variance,
        "standard_error": standard_error,
        "statistic": statistic,
        "p_value": p_value,
        "confidence_interval": _confidence_interval(
            mean_value, standard_error, confidence_level
        ),
    }


def _invert_2x2(matrix: Sequence[Sequence[float]]) -> Optional[list[list[float]]]:
    a, b = matrix[0]
    c, d = matrix[1]
    determinant = a * d - b * c
    scale = max(1e-300, abs(a * d), abs(b * c))
    if not math.isfinite(determinant) or abs(determinant) <= 1e-12 * scale:
        return None
    result = [[d / determinant, -b / determinant], [-c / determinant, a / determinant]]
    if not all(math.isfinite(value) for row in result for value in row):
        return None
    return result


def _matrix_product_2x2(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> list[list[float]]:
    return [
        [
            left[row][0] * right[0][column] + left[row][1] * right[1][column]
            for column in range(2)
        ]
        for row in range(2)
    ]


def _hac_regression_covariance(
    residuals: Sequence[float],
    predictors: Sequence[float],
    session_indices: Sequence[int],
    bread: Sequence[Sequence[float]],
    *,
    bandwidth_sessions: int,
) -> Optional[list[list[float]]]:
    count = len(residuals)
    if count == 0 or len(predictors) != count or len(session_indices) != count:
        return None

    scores = [
        (residuals[index], predictors[index] * residuals[index])
        for index in range(count)
    ]
    meat = [[0.0, 0.0], [0.0, 0.0]]

    for left in range(count):
        q0, q1 = scores[left]
        meat[0][0] += q0 * q0
        meat[0][1] += q0 * q1
        meat[1][0] += q1 * q0
        meat[1][1] += q1 * q1
        for right in range(left + 1, count):
            distance = abs(session_indices[right] - session_indices[left])
            if 0 < distance < bandwidth_sessions:
                weight = 1.0 - distance / bandwidth_sessions
                r0, r1 = scores[right]
                meat[0][0] += 2.0 * weight * q0 * r0
                meat[0][1] += weight * (q0 * r1 + r0 * q1)
                meat[1][0] += weight * (q1 * r0 + r1 * q0)
                meat[1][1] += 2.0 * weight * q1 * r1

    covariance = _matrix_product_2x2(
        _matrix_product_2x2(bread, meat),
        bread,
    )
    covariance[0][1] = covariance[1][0] = (
        covariance[0][1] + covariance[1][0]
    ) / 2.0
    if not all(math.isfinite(value) for row in covariance for value in row):
        return None
    scale = max(1.0, abs(covariance[0][0]), abs(covariance[1][1]))
    if covariance[0][0] < -1e-12 * scale or covariance[1][1] < -1e-12 * scale:
        return None
    covariance[0][0] = max(0.0, covariance[0][0])
    covariance[1][1] = max(0.0, covariance[1][1])
    covariance_determinant = (
        covariance[0][0] * covariance[1][1]
        - covariance[0][1] * covariance[1][0]
    )
    psd_scale = max(
        1e-300,
        covariance[0][0] * covariance[1][1],
        covariance[0][1] * covariance[1][0],
    )
    if not math.isfinite(covariance_determinant) or covariance_determinant < -1e-12 * psd_scale:
        return None
    return covariance


def _mincer_zarnowitz_diagnostics(
    cohort: Sequence[Mapping[str, Any]],
    *,
    target_sessions: int,
    minimum_sample_count: int,
    confidence_level: float,
) -> dict[str, Any]:
    count = len(cohort)
    result: dict[str, Any] = {
        "method": "OLS Mincer-Zarnowitz regression with actual-session-distance Bartlett HAC covariance",
        "target_sessions": target_sessions,
        "sample_count": count,
        "minimum_sample_count": minimum_sample_count,
        "regression": "forward_realized_volatility = alpha + beta * implied_volatility + residual",
        "identity_reference": {"alpha": 0.0, "beta": 1.0},
        "interpretation_warning": (
            "Implied volatility is risk-neutral and subsequent realized volatility is physical. "
            "The regression is a historical association and calibration diagnostic, not proof "
            "of forecast unbiasedness, a variance risk premium, or a trading edge."
        ),
    }
    if count < minimum_sample_count:
        result.update({
            "status": "insufficient_sample",
            "alpha": None,
            "beta": None,
            "r_squared": None,
        })
        return result

    predictors = [float(item["implied_volatility"]) for item in cohort]
    targets = [float(item["realized_volatility"]) for item in cohort]
    session_indices = [int(item["market_session_index"]) for item in cohort]
    sum_x = sum(predictors)
    sum_y = sum(targets)
    sum_xx = sum(value * value for value in predictors)
    sum_xy = sum(x * y for x, y in zip(predictors, targets))
    determinant = count * sum_xx - sum_x * sum_x
    scale = max(1e-300, abs(count * sum_xx), abs(sum_x * sum_x))
    if not math.isfinite(determinant) or determinant <= 1e-12 * scale:
        result.update({
            "status": "singular_implied_volatility",
            "alpha": None,
            "beta": None,
            "r_squared": None,
        })
        return result

    inverse_determinant = 1.0 / determinant
    alpha = (sum_xx * sum_y - sum_x * sum_xy) * inverse_determinant
    beta = (count * sum_xy - sum_x * sum_y) * inverse_determinant
    if not math.isfinite(alpha) or not math.isfinite(beta):
        result.update({
            "status": "non_finite_regression",
            "alpha": None,
            "beta": None,
            "r_squared": None,
        })
        return result
    fitted = [alpha + beta * value for value in predictors]
    residuals = [target - estimate for target, estimate in zip(targets, fitted)]
    mean_target = sum_y / count
    total_sum_squares = sum((value - mean_target) ** 2 for value in targets)
    residual_sum_squares = sum(value * value for value in residuals)
    if (
        not all(math.isfinite(value) for value in residuals)
        or not math.isfinite(total_sum_squares)
        or not math.isfinite(residual_sum_squares)
    ):
        result.update({
            "status": "non_finite_regression",
            "alpha": None,
            "beta": None,
            "r_squared": None,
        })
        return result
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0.0
        else None
    )

    bread = [
        [sum_xx / determinant, -sum_x / determinant],
        [-sum_x / determinant, count / determinant],
    ]
    covariance = _hac_regression_covariance(
        residuals,
        predictors,
        session_indices,
        bread,
        bandwidth_sessions=target_sessions,
    )
    result.update({
        "alpha": alpha,
        "beta": beta,
        "r_squared": r_squared,
        "residual_sum_squares": residual_sum_squares,
        "covariance_matrix": covariance,
        "hac_bandwidth_sessions": target_sessions,
        "maximum_session_lag": target_sessions - 1,
        "kernel": "Bartlett",
        "standard_errors": {"alpha": None, "beta": None},
        "coefficient_tests": {
            "alpha_equals_zero": None,
            "beta_equals_one": None,
        },
        "joint_identity_test": {
            "restriction": "alpha = 0 and beta = 1",
            "statistic": None,
            "degrees_of_freedom": 2,
            "p_value": None,
            "status": "unavailable",
        },
    })

    if covariance is None:
        result["status"] = "unavailable_hac_covariance"
        return result

    alpha_variance = covariance[0][0]
    beta_variance = covariance[1][1]
    if alpha_variance <= 0.0 or beta_variance <= 0.0:
        result["status"] = "degenerate_hac_covariance"
        return result

    alpha_se = math.sqrt(alpha_variance)
    beta_se = math.sqrt(beta_variance)
    alpha_stat = alpha / alpha_se
    beta_stat = (beta - 1.0) / beta_se
    result["standard_errors"] = {"alpha": alpha_se, "beta": beta_se}
    result["coefficient_tests"] = {
        "alpha_equals_zero": {
            "statistic": alpha_stat,
            "p_value": _normal_two_sided_p(alpha_stat),
            "confidence_interval": _confidence_interval(alpha, alpha_se, confidence_level),
        },
        "beta_equals_one": {
            "statistic": beta_stat,
            "p_value": _normal_two_sided_p(beta_stat),
            "confidence_interval": _confidence_interval(beta, beta_se, confidence_level),
        },
    }

    covariance_inverse = _invert_2x2(covariance)
    if covariance_inverse is not None:
        delta_alpha = alpha
        delta_beta = beta - 1.0
        wald = (
            delta_alpha * (
                covariance_inverse[0][0] * delta_alpha
                + covariance_inverse[0][1] * delta_beta
            )
            + delta_beta * (
                covariance_inverse[1][0] * delta_alpha
                + covariance_inverse[1][1] * delta_beta
            )
        )
        if math.isfinite(wald) and wald >= 0.0:
            result["joint_identity_test"] = {
                "restriction": "alpha = 0 and beta = 1",
                "statistic": wald,
                "degrees_of_freedom": 2,
                "p_value": math.exp(-0.5 * wald),
                "status": "available",
            }
    result["status"] = "available"
    return result


def _diebold_mariano_comparison(
    cohort: Sequence[Mapping[str, Any]],
    *,
    target_sessions: int,
    benchmark_window: int,
    loss: str,
    minimum_sample_count: int,
    confidence_level: float,
) -> dict[str, Any]:
    paired = []
    unavailable_ids = []
    for item in cohort:
        baselines = item.get("baseline_windows")
        baseline = baselines.get(str(benchmark_window)) if isinstance(baselines, Mapping) else None
        value = (
            _finite(baseline.get("value"))
            if isinstance(baseline, Mapping) and baseline.get("status") == "available"
            else None
        )
        if value is None or value < 0.0:
            unavailable_ids.append(item["snapshot_id"])
            continue
        target = item["realized_volatility"]
        implied = item["implied_volatility"]
        if loss == "absolute":
            iv_loss = abs(implied - target)
            baseline_loss = abs(value - target)
        elif loss == "squared":
            iv_error = implied - target
            baseline_error = value - target
            iv_loss = iv_error * iv_error
            baseline_loss = baseline_error * baseline_error
        else:
            raise ValueError("unsupported forecast loss")
        paired.append({
            "snapshot_id": item["snapshot_id"],
            "session_index": item["market_session_index"],
            "loss_differential": iv_loss - baseline_loss,
        })

    values = [item["loss_differential"] for item in paired]
    indices = [item["session_index"] for item in paired]
    result: dict[str, Any] = {
        "method": "Diebold-Mariano paired loss comparison with actual-session-distance Bartlett HAC",
        "target_sessions": target_sessions,
        "benchmark_window_sessions": benchmark_window,
        "loss": loss,
        "sign_convention": (
            "loss differential = IV forecast loss minus historical RV benchmark loss; "
            "negative mean favours IV and positive mean favours the benchmark"
        ),
        "sample_count": len(paired),
        "paired_snapshot_ids": [item["snapshot_id"] for item in paired],
        "baseline_unavailable_snapshot_ids": unavailable_ids,
        "minimum_sample_count": minimum_sample_count,
        "hac_bandwidth_sessions": target_sessions,
        "maximum_session_lag": target_sessions - 1,
        "kernel": "Bartlett",
        "mean_loss_differential": None,
        "hac_standard_error": None,
        "confidence_interval": None,
        "dm_statistic": None,
        "p_value": None,
        "holm_adjusted_p_value": None,
        "holm_reject_null": None,
    }
    if len(paired) < minimum_sample_count:
        result["status"] = "insufficient_paired_sample"
        return result

    inference = _hac_mean_inference(
        values,
        indices,
        bandwidth_sessions=target_sessions,
        confidence_level=confidence_level,
    )
    if inference.get("status") != "available":
        result["status"] = inference.get("status", "unavailable_hac_inference")
        result["mean_loss_differential"] = inference.get("mean")
        return result

    result.update({
        "status": "available",
        "mean_loss_differential": inference["mean"],
        "hac_long_run_variance": inference["long_run_variance"],
        "hac_standard_error": inference["standard_error"],
        "confidence_interval": inference["confidence_interval"],
        "dm_statistic": inference["statistic"],
        "p_value": inference["p_value"],
    })
    return result


def _model_diebold_mariano_comparison(
    cohort: Sequence[Mapping[str, Any]],
    model_records_by_id: Mapping[str, Mapping[str, Any]],
    *,
    model_name: str,
    comparison_against: str,
    target_sessions: int,
    loss: str,
    minimum_sample_count: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Compare one point-in-time model with IV or a trailing RV baseline."""
    paired = []
    unavailable_ids = []
    for item in cohort:
        snapshot_id = item["snapshot_id"]
        record = model_records_by_id.get(snapshot_id)
        models = record.get("models") if isinstance(record, Mapping) else None
        model = models.get(model_name) if isinstance(models, Mapping) else None
        model_value = (
            _finite(model.get("forecast_volatility"))
            if isinstance(model, Mapping) and model.get("status") == "available"
            else None
        )
        comparator_value = None
        if comparison_against == "implied_volatility":
            comparator_value = _finite(item.get("implied_volatility"))
        elif comparison_against in {"trailing_rv_20", "trailing_rv_60"}:
            window = comparison_against.rsplit("_", 1)[-1]
            baseline_windows = item.get("baseline_windows")
            baseline = (
                baseline_windows.get(window)
                if isinstance(baseline_windows, Mapping) else None
            )
            comparator_value = (
                _finite(baseline.get("value"))
                if isinstance(baseline, Mapping) and baseline.get("status") == "available"
                else None
            )
        else:
            raise ValueError("unsupported model forecast comparator")

        if (
            model_value is None or model_value < 0.0
            or comparator_value is None or comparator_value < 0.0
        ):
            unavailable_ids.append(snapshot_id)
            continue

        target = item["realized_volatility"]
        if loss == "absolute":
            model_loss = abs(model_value - target)
            comparator_loss = abs(comparator_value - target)
        elif loss == "squared":
            model_error = model_value - target
            comparator_error = comparator_value - target
            model_loss = model_error * model_error
            comparator_loss = comparator_error * comparator_error
        else:
            raise ValueError("unsupported forecast loss")
        paired.append({
            "snapshot_id": snapshot_id,
            "session_index": item["market_session_index"],
            "loss_differential": model_loss - comparator_loss,
        })

    values = [item["loss_differential"] for item in paired]
    indices = [item["session_index"] for item in paired]
    result: dict[str, Any] = {
        "method": "Paired Diebold-Mariano comparison with actual-session-distance Bartlett HAC",
        "model": model_name,
        "comparison_against": comparison_against,
        "target_sessions": target_sessions,
        "loss": loss,
        "sign_convention": (
            "loss differential = model forecast loss minus comparator forecast loss; "
            "negative mean favours the model and positive mean favours the comparator"
        ),
        "status": "insufficient_paired_sample",
        "sample_count": len(paired),
        "paired_snapshot_ids": [item["snapshot_id"] for item in paired],
        "comparison_unavailable_snapshot_ids": unavailable_ids,
        "minimum_sample_count": minimum_sample_count,
        "hac_bandwidth_sessions": target_sessions,
        "maximum_session_lag": target_sessions - 1,
        "kernel": "Bartlett",
        "mean_loss_differential": None,
        "hac_standard_error": None,
        "confidence_interval": None,
        "dm_statistic": None,
        "p_value": None,
        "holm_adjusted_p_value": None,
        "holm_reject_null": None,
    }
    if len(paired) < minimum_sample_count:
        return result

    inference = _hac_mean_inference(
        values,
        indices,
        bandwidth_sessions=target_sessions,
        confidence_level=confidence_level,
    )
    if inference.get("status") != "available":
        result["status"] = inference.get("status", "unavailable_hac_inference")
        result["mean_loss_differential"] = inference.get("mean")
        return result

    result.update({
        "status": "available",
        "mean_loss_differential": inference["mean"],
        "hac_long_run_variance": inference["long_run_variance"],
        "hac_standard_error": inference["standard_error"],
        "confidence_interval": inference["confidence_interval"],
        "dm_statistic": inference["statistic"],
        "p_value": inference["p_value"],
    })
    return result


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in the original input order."""
    count = len(p_values)
    adjusted = [1.0] * count
    ordered = sorted(range(count), key=lambda index: (p_values[index], index))
    running_max = 0.0
    for rank, original_index in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_values[original_index])
        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max
    return adjusted


def _validate_identity(
    outcomes: Mapping[str, Any],
    baselines: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> None:
    for field in ("ticker", "provider"):
        expected = identity.get(field)
        if outcomes.get(field) != baselines.get(field):
            raise ValueError(f"outcomes and baselines must use the same {field}")
        if expected is not None and outcomes.get(field) != expected:
            raise ValueError(f"outcomes and selected price bars must use the same {field}")
    expected_basis = identity.get("adjustment_basis")
    outcome_basis = outcomes.get("adjustment_basis")
    baseline_basis = baselines.get("adjustment_basis")
    if outcome_basis is not None and expected_basis is not None and outcome_basis != expected_basis:
        raise ValueError("outcomes and selected price bars must use the same adjustment basis")
    if baseline_basis is not None and expected_basis is not None and baseline_basis != expected_basis:
        raise ValueError("baselines and selected price bars must use the same adjustment basis")
    outcome_basis = outcome_basis if outcome_basis is not None else expected_basis
    baseline_basis = baseline_basis if baseline_basis is not None else expected_basis
    if outcome_basis != baseline_basis:
        raise ValueError("outcomes and baselines must use the same adjustment basis")


def _build_forecast_cohorts(
    outcomes: Mapping[str, Any],
    baselines: Mapping[str, Any],
    bars: Any,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    prepared, identity = _market_bars(
        bars,
        ticker=outcomes.get("ticker"),
        provider=outcomes.get("provider"),
    )
    _validate_identity(outcomes, baselines, identity)

    outcome_items = outcomes.get("outcomes")
    baseline_items = baselines.get("baselines")
    if not isinstance(outcome_items, list) or not isinstance(baseline_items, list):
        raise ValueError("outcomes and baselines must contain result lists")

    baseline_by_id: dict[str, Mapping[str, Any]] = {}
    for item in baseline_items:
        if not isinstance(item, Mapping):
            continue
        snapshot_id = item.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            if snapshot_id in baseline_by_id:
                raise ValueError("baselines contain duplicate snapshot IDs")
            baseline_by_id[snapshot_id] = item

    timestamp_counts: dict[int, int] = {}
    for bar in prepared:
        timestamp = bar["timestamp_ms"]
        timestamp_counts[timestamp] = timestamp_counts.get(timestamp, 0) + 1
    duplicate_timestamps = {
        timestamp for timestamp, count in timestamp_counts.items() if count > 1
    }
    session_timestamps = sorted(timestamp_counts)
    session_index = {timestamp: index for index, timestamp in enumerate(session_timestamps)}

    exclusions: dict[str, int] = {}
    candidate_groups: dict[int, dict[int, list[dict[str, Any]]]] = {}
    seen_outcome_ids: set[str] = set()
    status_counts = {
        "matured": 0,
        "pending": 0,
        "unavailable_data_quality": 0,
        "other": 0,
    }

    def exclude(reason: str) -> None:
        exclusions[reason] = exclusions.get(reason, 0) + 1

    for item in outcome_items:
        if not isinstance(item, Mapping):
            exclude("invalid_outcome_record")
            continue
        raw_snapshot_id = item.get("snapshot_id")
        if isinstance(raw_snapshot_id, str) and raw_snapshot_id.strip():
            normalized_snapshot_id = raw_snapshot_id.strip()
            if normalized_snapshot_id in seen_outcome_ids:
                raise ValueError("outcomes contain duplicate snapshot IDs")
            seen_outcome_ids.add(normalized_snapshot_id)
        status = item.get("status")
        if status != "matured":
            if status in status_counts:
                status_counts[status] += 1
            else:
                status_counts["other"] += 1
            continue
        status_counts["matured"] += 1

        snapshot_id = item.get("snapshot_id")
        received = item.get("received_timestamp_ms")
        anchor = item.get("forward_anchor_timestamp_ms")
        end = item.get("forward_end_timestamp_ms")
        horizon = item.get("target_sessions")
        implied = _finite(item.get("implied_volatility"))
        realized = _finite(item.get("realized_volatility"))

        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            exclude("missing_snapshot_id")
            continue
        snapshot_id = snapshot_id.strip()
        if (
            isinstance(received, bool) or not isinstance(received, int) or received < 0
            or isinstance(anchor, bool) or not isinstance(anchor, int) or anchor < 0
            or isinstance(end, bool) or not isinstance(end, int) or end < 0
        ):
            exclude("invalid_forward_timestamps")
            continue
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 2:
            exclude("invalid_target_horizon")
            continue
        if received >= anchor:
            exclude("snapshot_not_before_forward_anchor")
            continue
        if implied is None or implied <= 0.0 or realized is None or realized <= 0.0:
            exclude("invalid_matured_volatility")
            continue
        if anchor not in session_index or end not in session_index:
            exclude("forward_timestamp_not_in_price_history")
            continue
        if anchor in duplicate_timestamps:
            exclude("duplicate_forward_anchor_timestamp")
            continue
        anchor_index = session_index[anchor]
        end_index = session_index[end]
        if end_index <= anchor_index or end_index - anchor_index != horizon:
            exclude("forward_session_horizon_mismatch")
            continue
        window_timestamps = session_timestamps[anchor_index:end_index + 1]
        if any(timestamp in duplicate_timestamps for timestamp in window_timestamps):
            exclude("duplicate_bar_in_forward_window")
            continue
        if any(
            (window_timestamps[index] - window_timestamps[index - 1]) / 86_400_000.0
            > _MAX_CONTIGUOUS_CALENDAR_GAP_DAYS
            for index in range(1, len(window_timestamps))
        ):
            exclude("calendar_gap_in_forward_window")
            continue

        baseline_record = baseline_by_id.get(snapshot_id)
        windows = (
            baseline_record.get("windows")
            if isinstance(baseline_record, Mapping)
            and isinstance(baseline_record.get("windows"), Mapping)
            else {}
        )
        candidate = {
            "snapshot_id": snapshot_id,
            "received_timestamp_ms": received,
            "forward_anchor_timestamp_ms": anchor,
            "forward_end_timestamp_ms": end,
            "market_session_index": anchor_index,
            "target_sessions": horizon,
            "implied_volatility": implied,
            "realized_volatility": realized,
            "baseline_windows": windows,
        }
        candidate_groups.setdefault(horizon, {}).setdefault(anchor, []).append(candidate)

    cohorts: dict[int, list[dict[str, Any]]] = {}
    superseded_count = 0
    selected_anchor_count = 0
    for horizon, anchor_groups in candidate_groups.items():
        selected = []
        for anchor, candidates in anchor_groups.items():
            candidates.sort(
                key=lambda item: (item["received_timestamp_ms"], item["snapshot_id"])
            )
            winner = candidates[-1]
            selected.append(winner)
            superseded_count += len(candidates) - 1
            selected_anchor_count += 1
        selected.sort(key=lambda item: item["market_session_index"])
        cohorts[horizon] = selected

    eligible_candidate_count = sum(
        len(candidates)
        for anchor_groups in candidate_groups.values()
        for candidates in anchor_groups.values()
    )
    coverage = {
        **identity,
        "total_outcome_count": len(outcome_items),
        "status_counts": status_counts,
        "eligible_matured_candidate_count": eligible_candidate_count,
        "selected_origin_count": selected_anchor_count,
        "superseded_same_anchor_count": superseded_count,
        "excluded_outcome_count": sum(exclusions.values()),
        "exclusions_by_reason": exclusions,
        "unique_market_session_count": len(session_timestamps),
        "duplicate_market_bar_timestamp_count": len(duplicate_timestamps),
        "selection_rule": (
            "One matured forecast origin per forward anchor and exact horizon. "
            "Select the latest received_timestamp_ms strictly before the anchor; "
            "break exact receive-time ties by lexicographically greatest snapshot_id. "
            "Do not substitute an earlier snapshot when the selected snapshot lacks a baseline."
        ),
    }
    return cohorts, coverage


def build_statistical_volatility_inference(
    outcomes: Mapping[str, Any],
    baselines: Mapping[str, Any],
    bars: Any,
    *,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
    min_sample_size: int = DEFAULT_MIN_SAMPLE_SIZE,
    model_forecasts: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build horizon-specific DM/HAC and Mincer-Zarnowitz inference.

    Repeated intraday snapshots sharing a forward anchor are reduced to one
    origin. All dependence adjustments use differences between actual indices
    in the selected provider's persisted daily-bar timestamp sequence.
    """
    if not isinstance(outcomes, Mapping) or not isinstance(baselines, Mapping):
        raise ValueError("outcomes and baselines must be mappings")
    confidence = _finite(confidence_level)
    significance = _finite(significance_level)
    if confidence is None or not 0.5 < confidence < 0.999:
        raise ValueError("confidence_level must be greater than 0.5 and less than 0.999")
    if significance is None or not 0.0 < significance < 0.5:
        raise ValueError("significance_level must be greater than zero and less than 0.5")
    minimum_floor = _positive_integer("min_sample_size", min_sample_size, 30, 500)

    cohorts, coverage = _build_forecast_cohorts(outcomes, baselines, bars)
    model_records_by_horizon: dict[int, dict[str, Mapping[str, Any]]] = {}
    if model_forecasts is not None:
        if not isinstance(model_forecasts, Mapping):
            raise ValueError("model_forecasts must be a mapping")
        for field in ("ticker", "provider"):
            if model_forecasts.get(field) != outcomes.get(field):
                raise ValueError(f"model forecasts and outcomes must use the same {field}")
        if (
            model_forecasts.get("adjustment_basis") is not None
            and model_forecasts.get("adjustment_basis") != coverage.get("adjustment_basis")
        ):
            raise ValueError("model forecasts and selected price bars must use the same adjustment basis")
        model_horizons = model_forecasts.get("horizons")
        if not isinstance(model_horizons, list):
            raise ValueError("model_forecasts must contain a horizons list")
        for model_horizon in model_horizons:
            if not isinstance(model_horizon, Mapping):
                continue
            horizon_value = model_horizon.get("target_sessions")
            records = model_horizon.get("forecast_records")
            if (
                isinstance(horizon_value, bool) or not isinstance(horizon_value, int)
                or not isinstance(records, list)
            ):
                continue
            by_id: dict[str, Mapping[str, Any]] = {}
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                snapshot_id = record.get("snapshot_id")
                if isinstance(snapshot_id, str) and snapshot_id:
                    if snapshot_id in by_id:
                        raise ValueError("model forecasts contain duplicate snapshot IDs within a horizon")
                    by_id[snapshot_id] = record
            model_records_by_horizon[horizon_value] = by_id

    horizon_results = []
    p_value_references = []

    for horizon in sorted(cohorts):
        cohort = cohorts[horizon]
        required_count = max(minimum_floor, 2 * horizon)
        regression = _mincer_zarnowitz_diagnostics(
            cohort,
            target_sessions=horizon,
            minimum_sample_count=required_count,
            confidence_level=confidence,
        )
        comparisons = []
        for benchmark_window in BASELINE_WINDOWS:
            for loss in ("absolute", "squared"):
                comparison = _diebold_mariano_comparison(
                    cohort,
                    target_sessions=horizon,
                    benchmark_window=benchmark_window,
                    loss=loss,
                    minimum_sample_count=required_count,
                    confidence_level=confidence,
                )
                comparisons.append(comparison)
                if comparison.get("status") == "available" and comparison.get("p_value") is not None:
                    p_value_references.append((
                        "forecast_comparisons",
                        len(horizon_results),
                        len(comparisons) - 1,
                        comparison["p_value"],
                    ))

        model_comparisons = []
        if model_forecasts is not None:
            model_records = model_records_by_horizon.get(horizon, {})
            for model_name in ("ewma", "har_rv", "garch", "gjr_garch"):
                for comparator in (
                    "implied_volatility",
                    "trailing_rv_20",
                    "trailing_rv_60",
                ):
                    for loss in ("absolute", "squared"):
                        comparison = _model_diebold_mariano_comparison(
                            cohort,
                            model_records,
                            model_name=model_name,
                            comparison_against=comparator,
                            target_sessions=horizon,
                            loss=loss,
                            minimum_sample_count=required_count,
                            confidence_level=confidence,
                        )
                        model_comparisons.append(comparison)
                        if comparison.get("status") == "available" and comparison.get("p_value") is not None:
                            p_value_references.append((
                                "model_forecast_comparisons",
                                len(horizon_results),
                                len(model_comparisons) - 1,
                                comparison["p_value"],
                            ))

        horizon_payload = {
            "target_sessions": horizon,
            "selected_origin_count": len(cohort),
            "selected_snapshot_ids": [item["snapshot_id"] for item in cohort],
            "selected_forward_anchor_timestamps_ms": [
                item["forward_anchor_timestamp_ms"] for item in cohort
            ],
            "calibration": regression,
            "forecast_comparisons": comparisons,
        }
        if model_forecasts is not None:
            horizon_payload["model_forecast_comparisons"] = model_comparisons
        horizon_results.append(horizon_payload)

    raw_p_values = [item[3] for item in p_value_references]
    adjusted_p_values = _holm_adjust(raw_p_values)
    for reference, adjusted in zip(p_value_references, adjusted_p_values):
        collection_name, horizon_index, comparison_index, raw = reference
        comparison = horizon_results[horizon_index][collection_name][comparison_index]
        comparison["holm_adjusted_p_value"] = adjusted
        comparison["holm_reject_null"] = adjusted <= significance
        comparison["holm_family_size"] = len(raw_p_values)
        comparison["significance_level"] = significance

    eligible_count = len(raw_p_values)
    available_horizons = sum(
        1 for item in horizon_results if item["calibration"].get("status") == "available"
    )
    return {
        "schema_version": 1,
        "methodology_version": "1.0",
        "status": "available" if horizon_results and (
            available_horizons > 0 or eligible_count > 0
        ) else "insufficient_data",
        "ticker": coverage.get("ticker"),
        "provider": coverage.get("provider"),
        "adjustment_basis": coverage.get("adjustment_basis"),
        "confidence_level": confidence,
        "significance_level": significance,
        "minimum_sample_rule": "max(min_sample_size, 2 * target_sessions)",
        "min_sample_size_floor": minimum_floor,
        "coverage": coverage,
        "horizon_count": len(horizon_results),
        "horizons": horizon_results,
        "multiple_testing": {
            "method": "Holm step-down family-wise error correction",
            "eligible_comparison_count": eligible_count,
            "family_size": eligible_count,
            "significance_level": significance,
            "comparison_family": (
                "All eligible two-sided Diebold-Mariano tests across exact horizons, "
                "the implied-volatility and trailing-RV comparisons, the EWMA, HAR-RV, and GARCH(1,1) "
                "model comparisons when supplied, and absolute and squared error losses."
            ),
            "includes_model_forecasts": model_forecasts is not None,
        },
        "dependence_method": {
            "covariance": "Newey-West-style Bartlett HAC",
            "session_index": "Position in the selected provider's sorted unique persisted daily-bar timestamps",
            "bandwidth_sessions": "Exact target horizon h",
            "weight": "1 - absolute session-index distance / h for distances 1 through h-1",
            "confidence_interval_reference": "Two-sided asymptotic normal",
            "harvey_leybourne_newbold_correction": False,
        },
        "interpretation_warning": (
            "Inference describes historical forecast-loss differences and the historical "
            "relationship between risk-neutral implied volatility and physical realized "
            "volatility. It does not establish statistical causality, executable pricing, "
            "a variance-risk-premium strategy, or profitability. Results can be sensitive "
            "to sample selection, provider revisions, and regime changes."
        ),
    }
