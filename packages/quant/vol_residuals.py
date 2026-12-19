"""Distributional and serial-correlation diagnostics for fitted volatility innovations.

The tests are descriptive model checks. Their asymptotic p-values must not be
interpreted as proof that the model is correctly specified.
"""

import math
from typing import Any, Mapping, Optional, Sequence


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


def _regularized_gamma_q(shape: float, value: float) -> Optional[float]:
    """Return the regularized upper incomplete gamma function Q(shape, value)."""
    if (
        not math.isfinite(shape)
        or not math.isfinite(value)
        or shape <= 0.0
        or value < 0.0
    ):
        return None
    if value == 0.0:
        return 1.0

    log_factor = -value + shape * math.log(value) - math.lgamma(shape)
    if value < shape + 1.0:
        term = 1.0 / shape
        total = term
        shifted_shape = shape
        for _ in range(10000):
            shifted_shape += 1.0
            term *= value / shifted_shape
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        lower = total * math.exp(log_factor)
        return min(1.0, max(0.0, 1.0 - lower))

    tiny = 1e-300
    denominator = value + 1.0 - shape
    if abs(denominator) < tiny:
        denominator = tiny
    c_value = 1.0 / tiny
    d_value = 1.0 / denominator
    fraction = d_value
    for index in range(1, 10001):
        coefficient = -index * (index - shape)
        denominator += 2.0
        d_value = coefficient * d_value + denominator
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = denominator + coefficient / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        delta = d_value * c_value
        fraction *= delta
        if abs(delta - 1.0) <= 1e-14:
            break

    result = math.exp(log_factor) * fraction
    return min(1.0, max(0.0, result))


def _ljung_box(values: Sequence[float], lags: int) -> dict[str, Any]:
    count = len(values)
    if count <= lags:
        return {
            "status": "insufficient_data",
            "sample_count": count,
            "lag_count": lags,
            "q_statistic": None,
            "degrees_of_freedom": None,
            "p_value": None,
        }

    mean = math.fsum(values) / count
    centered = [value - mean for value in values]
    denominator = math.fsum(value * value for value in centered)
    if denominator <= 1e-24 or not math.isfinite(denominator):
        return {
            "status": "degenerate_series",
            "sample_count": count,
            "lag_count": lags,
            "q_statistic": None,
            "degrees_of_freedom": None,
            "p_value": None,
        }

    weighted_sum = 0.0
    for lag in range(1, lags + 1):
        covariance = math.fsum(
            centered[index] * centered[index - lag]
            for index in range(lag, count)
        )
        autocorrelation = covariance / denominator
        weighted_sum += autocorrelation * autocorrelation / (count - lag)

    statistic = count * (count + 2.0) * weighted_sum
    p_value = _regularized_gamma_q(lags / 2.0, statistic / 2.0)
    if not math.isfinite(statistic) or p_value is None:
        return {
            "status": "numerical_error",
            "sample_count": count,
            "lag_count": lags,
            "q_statistic": None,
            "degrees_of_freedom": lags,
            "p_value": None,
        }
    return {
        "status": "available",
        "sample_count": count,
        "lag_count": lags,
        "q_statistic": statistic,
        "degrees_of_freedom": lags,
        "p_value": p_value,
        "reference_distribution": "asymptotic chi-square",
    }


def diagnose_standardized_residuals(
    residuals: Sequence[Any],
    *,
    lags: int = 10,
) -> dict[str, Any]:
    """Summarize fitted standardized innovations and Ljung-Box diagnostics.

    The lag tests are unadjusted asymptotic chi-square diagnostics. They are
    intended for model screening, not automated acceptance or rejection.
    """
    lag_count = _positive_int("lags", lags, 1, 50)
    if (
        not isinstance(residuals, Sequence)
        or isinstance(residuals, (str, bytes, bytearray))
    ):
        raise ValueError("residuals must be a finite numeric sequence")

    values = [_finite(value) for value in residuals]
    if not values or any(value is None for value in values):
        raise ValueError("residuals must contain finite numeric values")
    numeric = [float(value) for value in values]
    count = len(numeric)
    if count < 2:
        return {
            "status": "insufficient_data",
            "sample_count": count,
            "moments": None,
            "ljung_box_standardized": _ljung_box(numeric, lag_count),
            "ljung_box_squared": _ljung_box(
                [value * value for value in numeric], lag_count
            ),
        }

    mean = math.fsum(numeric) / count
    centered = [value - mean for value in numeric]
    variance = math.fsum(value * value for value in centered) / count
    if not math.isfinite(variance) or variance <= 1e-24:
        return {
            "status": "degenerate_series",
            "sample_count": count,
            "moments": {
                "mean": mean,
                "variance": variance if math.isfinite(variance) else None,
                "skewness": None,
                "excess_kurtosis": None,
            },
            "ljung_box_standardized": _ljung_box(numeric, lag_count),
            "ljung_box_squared": _ljung_box(
                [value * value for value in numeric], lag_count
            ),
        }

    scale = math.sqrt(variance)
    skewness = math.fsum((value / scale) ** 3 for value in centered) / count
    excess_kurtosis = (
        math.fsum((value / scale) ** 4 for value in centered) / count - 3.0
    )
    squared = [value * value for value in numeric]
    standardized_test = _ljung_box(numeric, lag_count)
    squared_test = _ljung_box(squared, lag_count)

    return {
        "status": "available",
        "sample_count": count,
        "moments": {
            "mean": mean,
            "variance": variance,
            "skewness": skewness,
            "excess_kurtosis": excess_kurtosis,
            "moment_convention": "population central moments",
        },
        "ljung_box_standardized": standardized_test,
        "ljung_box_squared": squared_test,
        "interpretation": (
            "Small Ljung-Box p-values indicate residual serial dependence or "
            "remaining squared-residual dependence at the configured lags. "
            "Use as a diagnostic prompt, not a model acceptance threshold."
        ),
    }
