"""Monte Carlo calibration and predictive intervals for GARCH-family forecasts."""

import bisect
import math
import random
import statistics
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from packages.quant.vol_garch import fit_garch11, forecast_garch11
from packages.quant.vol_gjr_garch import fit_gjr_garch11, forecast_gjr_garch11
from packages.quant.vol_recovery import recovery_scenarios
from packages.quant.vol_simulation import simulate_garch11, simulate_gjr_garch11


DEFAULT_CALIBRATION_SEED = 20261219
DEFAULT_CALIBRATION_REPLICATIONS = 100
DEFAULT_CALIBRATION_SAMPLE_SIZES = (500, 1000)
DEFAULT_CALIBRATION_HORIZONS = (1, 5, 20)
DEFAULT_PREDICTIVE_SIMULATIONS = 500
DEFAULT_CONFIDENCE_LEVELS = (0.80, 0.90, 0.95)
_MAX_SEED = (2 ** 63) - 1
_WILSON_Z_95 = 1.959963984540054


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _integer_sequence(name: str, values: Sequence[int], minimum: int, maximum: int) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of integers")
    normalized = tuple(_bounded_int(name, value, minimum, maximum) for value in values)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must be non-empty and contain unique values")
    return tuple(sorted(normalized))


def _confidence_levels(values: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError("confidence_levels must be a sequence of numbers")
    normalized = tuple(_finite("confidence_level", value) for value in values)
    if (
        not normalized
        or len(set(normalized)) != len(normalized)
        or any(not 0.50 <= value < 1.0 for value in normalized)
    ):
        raise ValueError("confidence_levels must be unique values in [0.50, 1.0)")
    return tuple(sorted(normalized))


def _quantile(sorted_values: Sequence[float], probability: float) -> Optional[float]:
    if not sorted_values:
        return None
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one")
    position = probability * (len(sorted_values) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return float(sorted_values[lower_index])
    weight = position - lower_index
    return (
        float(sorted_values[lower_index]) * (1.0 - weight)
        + float(sorted_values[upper_index]) * weight
    )


def _error_summary(errors: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in errors if math.isfinite(value)]
    absolute = [abs(value) for value in values]
    if not values:
        return {
            "sample_count": 0,
            "mean_error": None,
            "mean_absolute_error": None,
            "median_absolute_error": None,
            "root_mean_squared_error": None,
            "p95_absolute_error": None,
        }
    ordered_absolute = sorted(absolute)
    return {
        "sample_count": len(values),
        "mean_error": statistics.fmean(values),
        "mean_absolute_error": statistics.fmean(absolute),
        "median_absolute_error": statistics.median(absolute),
        "root_mean_squared_error": math.sqrt(
            math.fsum(value * value for value in values) / len(values)
        ),
        "p95_absolute_error": _quantile(ordered_absolute, 0.95),
    }


def _wilson_interval(successes: int, total: int) -> dict[str, Optional[float]]:
    if total <= 0:
        return {"lower": None, "upper": None}
    if not 0 <= successes <= total:
        raise ValueError("successes must be between zero and total")
    proportion = successes / total
    z2 = _WILSON_Z_95 * _WILSON_Z_95
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    radius = (
        _WILSON_Z_95
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z2 / (4.0 * total * total)
        )
        / denominator
    )
    return {
        "lower": max(0.0, center - radius),
        "upper": min(1.0, center + radius),
    }


def _calibration_regression(
    predicted: Sequence[float], realized: Sequence[float]
) -> dict[str, Any]:
    if len(predicted) != len(realized):
        raise ValueError("predicted and realized values must have equal lengths")
    count = len(predicted)
    if count < 2:
        return {
            "status": "insufficient_observations",
            "sample_count": count,
            "intercept": None,
            "slope": None,
            "r_squared": None,
        }
    mean_x = statistics.fmean(predicted)
    mean_y = statistics.fmean(realized)
    centered_x = [value - mean_x for value in predicted]
    centered_y = [value - mean_y for value in realized]
    sum_xx = math.fsum(value * value for value in centered_x)
    sum_yy = math.fsum(value * value for value in centered_y)
    if sum_xx <= 1e-30:
        return {
            "status": "insufficient_forecast_variation",
            "sample_count": count,
            "intercept": None,
            "slope": None,
            "r_squared": None,
        }
    slope = math.fsum(
        x_value * y_value
        for x_value, y_value in zip(centered_x, centered_y)
    ) / sum_xx
    intercept = mean_y - slope * mean_x
    residual_sum_squares = math.fsum(
        (actual - (intercept + slope * forecast)) ** 2
        for forecast, actual in zip(predicted, realized)
    )
    return {
        "status": "available",
        "sample_count": count,
        "intercept": intercept,
        "slope": slope,
        "r_squared": (
            1.0 - residual_sum_squares / sum_yy
            if sum_yy > 1e-30
            else None
        ),
        "ideal_intercept": 0.0,
        "ideal_slope": 1.0,
    }


def _calibration_bins(
    predicted: Sequence[float],
    realized: Sequence[float],
    *,
    maximum_bins: int = 5,
) -> list[dict[str, Any]]:
    paired = sorted(zip(predicted, realized), key=lambda item: item[0])
    if not paired:
        return []
    bin_count = min(maximum_bins, len(paired))
    bins = []
    for index in range(bin_count):
        start = (index * len(paired)) // bin_count
        end = ((index + 1) * len(paired)) // bin_count
        selected = paired[start:end]
        mean_forecast = statistics.fmean(item[0] for item in selected)
        mean_realized = statistics.fmean(item[1] for item in selected)
        bins.append({
            "bin": index + 1,
            "sample_count": len(selected),
            "mean_predicted_variance": mean_forecast,
            "mean_realized_variance": mean_realized,
            "realized_to_predicted_ratio": (
                mean_realized / mean_forecast if mean_forecast > 0.0 else None
            ),
        })
    return bins


def simulate_predictive_realized_variance(
    fitted: Mapping[str, Any],
    *,
    model: str,
    horizons: Sequence[int],
    simulation_count: int = DEFAULT_PREDICTIVE_SIMULATIONS,
    seed: int = DEFAULT_CALIBRATION_SEED,
    residual_mean_offset: float = 0.0,
) -> dict[int, list[float]]:
    """Simulate predictive distributions for average future squared residuals.

    Each draw evolves the fitted conditional variance recursion and generates
    Gaussian future innovations. The returned statistic for horizon H is
    mean((epsilon[t] + residual_mean_offset) ** 2, t=1..H), conditional on
    the fitted parameters and the fit's one-step-ahead conditional variance.
    The variance recursion remains driven by epsilon, not the offset residual.
    """
    if not isinstance(fitted, Mapping) or fitted.get("status") != "available":
        raise ValueError("fitted must be an available fitted-model mapping")
    if model not in {"garch11", "gjr_garch11"}:
        raise ValueError("model must be garch11 or gjr_garch11")
    horizon_values = _integer_sequence("horizons", horizons, 1, 252)
    count = _bounded_int("simulation_count", simulation_count, 20, 100000)
    seed_value = _bounded_int("seed", seed, 0, _MAX_SEED)
    mean_offset = _finite("residual_mean_offset", residual_mean_offset)

    current = _finite(
        "one_step_conditional_daily_variance",
        fitted.get("one_step_conditional_daily_variance"),
    )
    omega = _finite("omega_daily_variance", fitted.get("omega_daily_variance"))
    alpha = _finite("alpha", fitted.get("alpha"))
    beta = _finite("beta", fitted.get("beta"))
    gamma = (
        _finite("gamma", fitted.get("gamma", 0.0))
        if model == "gjr_garch11"
        else 0.0
    )
    persistence = alpha + beta + 0.5 * gamma
    if (
        current <= 0.0 or omega <= 0.0 or alpha <= 0.0 or beta <= 0.0
        or gamma < 0.0 or persistence <= 0.0 or persistence >= 0.995
        or (model == "garch11" and gamma != 0.0)
        or (model == "gjr_garch11" and gamma <= 0.0)
    ):
        raise ValueError("fitted parameters are outside the supported stationary domain")

    maximum_horizon = max(horizon_values)
    outputs = {horizon: [] for horizon in horizon_values}
    rng = random.Random(seed_value)
    checkpoints = set(horizon_values)

    for _ in range(count):
        conditional_variance = current
        cumulative_squared_residuals = 0.0
        for step in range(1, maximum_horizon + 1):
            if not math.isfinite(conditional_variance) or conditional_variance <= 0.0:
                raise ArithmeticError("predictive simulation produced invalid variance")
            innovation = math.sqrt(conditional_variance) * rng.gauss(0.0, 1.0)
            squared_innovation = innovation * innovation
            observed_residual = innovation + mean_offset
            cumulative_squared_residuals += observed_residual * observed_residual
            negative_shock = (
                squared_innovation if model == "gjr_garch11" and innovation < 0.0
                else 0.0
            )
            conditional_variance = (
                omega + alpha * squared_innovation
                + gamma * negative_shock + beta * conditional_variance
            )
            if step in checkpoints:
                value = cumulative_squared_residuals / step
                if not math.isfinite(value) or value <= 0.0:
                    raise ArithmeticError("predictive simulation produced invalid realized variance")
                outputs[step].append(value)

    return outputs


def _summarize_intervals(
    records: Sequence[dict[str, Any]],
    confidence_levels: Sequence[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    interval_results = []
    pits = []
    for record in records:
        draws = record.get("predictive_draws")
        target = record.get("realized_variance")
        if not draws or target is None:
            continue
        ordered = sorted(draws)
        pits.append(bisect.bisect_right(ordered, target) / len(ordered))

    for level in confidence_levels:
        tail = (1.0 - level) / 2.0
        widths = []
        covered = 0
        count = 0
        for record in records:
            draws = record.get("predictive_draws")
            target = record.get("realized_variance")
            if not draws or target is None:
                continue
            ordered = sorted(draws)
            lower = _quantile(ordered, tail)
            upper = _quantile(ordered, 1.0 - tail)
            if lower is None or upper is None:
                continue
            count += 1
            widths.append(upper - lower)
            if lower <= target <= upper:
                covered += 1
        interval_results.append({
            "nominal_coverage": level,
            "sample_count": count,
            "covered_count": covered,
            "empirical_coverage": covered / count if count else None,
            "coverage_wilson_95": _wilson_interval(covered, count),
            "interval_width": _error_summary(widths),
        })

    pit_count = len(pits)
    histogram = [0] * 10
    for value in pits:
        bucket = min(9, int(value * 10.0))
        histogram[bucket] += 1
    pit_summary = {
        "sample_count": pit_count,
        "mean": statistics.fmean(pits) if pits else None,
        "variance": statistics.pvariance(pits) if pit_count > 1 else None,
        "uniform_reference_mean": 0.5,
        "uniform_reference_variance": 1.0 / 12.0,
        "histogram_bins": [
            {
                "lower": index / 10.0,
                "upper": (index + 1) / 10.0,
                "count": histogram[index],
            }
            for index in range(10)
        ],
        "interpretation": (
            "For calibrated continuous predictive distributions, PIT values "
            "should be approximately uniform. The histogram is descriptive "
            "and should be read with its sample count."
        ),
    }
    return interval_results, pit_summary


def _summarize_horizon(
    records: Sequence[dict[str, Any]],
    *,
    confidence_levels: Sequence[float],
) -> dict[str, Any]:
    fit_status_counts = Counter(record["fit_status"] for record in records)
    forecast_status_counts = Counter(record["forecast_status"] for record in records)
    predictive_status_counts = Counter(
        record.get("predictive_simulation_status", "not_reported")
        for record in records
    )
    fitted_count = fit_status_counts.get("available", 0)
    available = [
        record for record in records
        if record["forecast_status"] == "available"
        and record["point_forecast"] is not None
        and record["realized_variance"] is not None
    ]
    predicted = [record["point_forecast"] for record in available]
    realized = [record["realized_variance"] for record in available]
    latent = [record["latent_conditional_variance"] for record in available]
    variance_errors = [
        forecast - actual for forecast, actual in zip(predicted, realized)
    ]
    latent_errors = [
        forecast - actual for forecast, actual in zip(predicted, latent)
    ]
    qlike = []
    ratios = []
    for forecast, actual in zip(predicted, realized):
        if forecast > 0.0 and actual > 0.0:
            ratio = actual / forecast
            qlike.append(ratio - math.log(ratio) - 1.0)
            ratios.append(ratio)

    simulation_mean_gaps = [
        record["predictive_simulation_mean"] - record["point_forecast"]
        for record in available
        if record.get("predictive_simulation_mean") is not None
    ]
    calibration_regression = _calibration_regression(predicted, realized)
    interval_results, pit_summary = _summarize_intervals(
        available, confidence_levels
    )
    return {
        "replication_count": len(records),
        "fit_available_count": fitted_count,
        "fit_availability_rate": fitted_count / len(records) if records else None,
        "forecast_available_count": len(available),
        "forecast_availability_rate": len(available) / len(records) if records else None,
        "fit_status_counts": dict(sorted(fit_status_counts.items())),
        "forecast_status_counts": dict(sorted(forecast_status_counts.items())),
        "predictive_simulation_status_counts": dict(sorted(predictive_status_counts.items())),
        "point_forecast_calibration": {
            "forecast_realized_variance_error": _error_summary(variance_errors),
            "forecast_latent_conditional_variance_error": _error_summary(latent_errors),
            "mean_predicted_variance": statistics.fmean(predicted) if predicted else None,
            "mean_realized_variance": statistics.fmean(realized) if realized else None,
            "mean_latent_conditional_variance": statistics.fmean(latent) if latent else None,
            "realized_to_predicted_mean_ratio": (
                statistics.fmean(realized) / statistics.fmean(predicted)
                if predicted and statistics.fmean(predicted) > 0.0 else None
            ),
            "mean_qlike_loss": statistics.fmean(qlike) if qlike else None,
            "qlike_sample_count": len(qlike),
            "mean_realized_to_predicted_ratio": (
                statistics.fmean(ratios) if ratios else None
            ),
            "calibration_regression": calibration_regression,
            "calibration_bins": _calibration_bins(predicted, realized),
            "predictive_simulation_mean_minus_point_forecast": _error_summary(
                simulation_mean_gaps
            ),
        },
        "prediction_interval_calibration": interval_results,
        "probability_integral_transform": pit_summary,
    }


def run_volatility_calibration_benchmark(
    *,
    replications: int = DEFAULT_CALIBRATION_REPLICATIONS,
    sample_sizes: Sequence[int] = DEFAULT_CALIBRATION_SAMPLE_SIZES,
    horizons: Sequence[int] = DEFAULT_CALIBRATION_HORIZONS,
    predictive_simulations: int = DEFAULT_PREDICTIVE_SIMULATIONS,
    confidence_levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
    seed: int = DEFAULT_CALIBRATION_SEED,
    scenario_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run seeded forecast-calibration and predictive-interval experiments."""
    replication_count = _bounded_int("replications", replications, 1, 1000)
    sizes = _integer_sequence("sample_sizes", sample_sizes, 500, 1000)
    horizon_values = _integer_sequence("horizons", horizons, 1, 252)
    simulation_count = _bounded_int(
        "predictive_simulations", predictive_simulations, 20, 100000
    )
    levels = _confidence_levels(confidence_levels)
    seed_value = _bounded_int("seed", seed, 0, _MAX_SEED)

    scenarios = recovery_scenarios()
    if scenario_names is not None:
        if not isinstance(scenario_names, Sequence) or isinstance(scenario_names, (str, bytes)):
            raise ValueError("scenario_names must be a sequence of scenario names")
        requested = tuple(scenario_names)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("scenario_names must be non-empty and contain no duplicates")
        known = {item["name"] for item in scenarios}
        unknown = set(requested) - known
        if unknown:
            raise ValueError(f"unknown calibration scenarios: {', '.join(sorted(unknown))}")
        scenarios = [item for item in scenarios if item["name"] in requested]

    results = []
    for scenario in scenarios:
        scenario_index = next(
            index for index, item in enumerate(recovery_scenarios())
            if item["name"] == scenario["name"]
        )
        model = scenario["data_generating_model"]
        for sample_size in sizes:
            records_by_horizon = {horizon: [] for horizon in horizon_values}
            for replication in range(replication_count):
                path_seed = (
                    seed_value + scenario_index * 1_000_000 + replication
                ) % _MAX_SEED
                if model == "garch11":
                    simulated = simulate_garch11(
                        sample_size + max(horizon_values),
                        seed=path_seed,
                        alpha=scenario["alpha"],
                        beta=scenario["beta"],
                        long_run_variance=scenario["long_run_variance"],
                    )
                    fitted = fit_garch11(simulated["returns"][:sample_size])
                    forecast_function = forecast_garch11
                else:
                    simulated = simulate_gjr_garch11(
                        sample_size + max(horizon_values),
                        seed=path_seed,
                        alpha=scenario["alpha"],
                        gamma=scenario["gamma"],
                        beta=scenario["beta"],
                        long_run_variance=scenario["long_run_variance"],
                    )
                    fitted = fit_gjr_garch11(simulated["returns"][:sample_size])
                    forecast_function = forecast_gjr_garch11

                fit_status = str(fitted.get("status", "unknown"))
                predictive_by_horizon = {}
                predictive_status = "not_attempted"
                if fit_status == "available":
                    predictive_seed = (
                        seed_value + 7_000_000_000
                        + scenario_index * 1_000_000
                        + sample_size * 1009 + replication * 9176
                    ) % _MAX_SEED
                    try:
                        predictive_by_horizon = simulate_predictive_realized_variance(
                            fitted,
                            model=model,
                            horizons=horizon_values,
                            simulation_count=simulation_count,
                            seed=predictive_seed,
                        )
                        predictive_status = "available"
                    except (ArithmeticError, ValueError, OverflowError):
                        predictive_status = "simulation_failed"

                estimated_mean = (
                    _finite("mean_daily_return", fitted.get("mean_daily_return", 0.0))
                    if fit_status == "available" else 0.0
                )
                for horizon in horizon_values:
                    forecast = forecast_function(fitted, horizon)
                    forecast_status = str(forecast.get("status", "unknown"))
                    point_forecast = (
                        _finite(
                            "expected_daily_variance_mean",
                            forecast.get("expected_daily_variance_mean"),
                        )
                        if forecast_status == "available" else None
                    )
                    future_returns = simulated["returns"][
                        sample_size:sample_size + horizon
                    ]
                    future_variances = simulated["conditional_variances"][
                        sample_size:sample_size + horizon
                    ]
                    actual_realized_variance = (
                        math.fsum((value - estimated_mean) ** 2 for value in future_returns)
                        / horizon
                    )
                    actual_latent_variance = math.fsum(future_variances) / horizon
                    draws = (
                        predictive_by_horizon.get(horizon)
                        if forecast_status == "available" and predictive_status == "available"
                        else None
                    )
                    predictive_mean = (
                        statistics.fmean(draws) if draws else None
                    )
                    records_by_horizon[horizon].append({
                        "fit_status": fit_status,
                        "forecast_status": forecast_status,
                        "predictive_simulation_status": predictive_status,
                        "point_forecast": point_forecast,
                        "realized_variance": actual_realized_variance,
                        "latent_conditional_variance": actual_latent_variance,
                        "predictive_draws": draws,
                        "predictive_simulation_mean": predictive_mean,
                    })

            results.append({
                "scenario": scenario["name"],
                "data_generating_model": model,
                "estimator_model": model,
                "sample_size": sample_size,
                "replication_count": replication_count,
                "predictive_simulation_count_per_fit": simulation_count,
                "horizon_results": [
                    {
                        "forecast_horizon_sessions": horizon,
                        **_summarize_horizon(
                            records_by_horizon[horizon],
                            confidence_levels=levels,
                        ),
                    }
                    for horizon in horizon_values
                ],
            })

    return {
        "benchmark": "stochastic_volatility_forecast_calibration",
        "methodology_version": "1.0",
        "seed": seed_value,
        "replication_count": replication_count,
        "sample_sizes": list(sizes),
        "forecast_horizons_sessions": list(horizon_values),
        "predictive_simulations": simulation_count,
        "confidence_levels": list(levels),
        "scenario_count": len(scenarios),
        "result_count": len(results),
        "results": results,
        "interpretation": (
            "Seeded Gaussian GARCH-family Monte Carlo calibration. Point forecasts "
            "are expected average daily conditional variances. The realized target "
            "is the held-out average squared return residual over the stated horizon; "
            "latent conditional variance is reported separately. Predictive intervals "
            "are central parametric Monte Carlo intervals for that average squared "
            "residual, conditional on fitted parameters and the one-step variance. "
            "PIT, interval coverage, QLIKE, and calibration regressions are descriptive. "
            "The experiments do not establish empirical market calibration or trading value."
        ),
    }
