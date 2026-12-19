"""Parametric-bootstrap predictive uncertainty for GARCH-family forecasts.

This module is research-only. It compares fixed-parameter predictive intervals
with a parametric-bootstrap mixture built by simulating and refitting training
samples, then simulating future realized-variance outcomes from each refit.
"""

import bisect
import math
import statistics
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from packages.quant.vol_calibration import simulate_predictive_realized_variance
from packages.quant.vol_garch import fit_garch11, forecast_garch11
from packages.quant.vol_gjr_garch import fit_gjr_garch11, forecast_gjr_garch11
from packages.quant.vol_recovery import recovery_scenarios
from packages.quant.vol_simulation import simulate_garch11, simulate_gjr_garch11


DEFAULT_PARAMETER_UNCERTAINTY_SEED = 20261219
DEFAULT_PARAMETER_UNCERTAINTY_REPLICATIONS = 20
DEFAULT_PARAMETER_BOOTSTRAP_REPLICATES = 100
DEFAULT_FUTURE_SIMULATIONS_PER_BOOTSTRAP = 20
DEFAULT_PARAMETER_UNCERTAINTY_SAMPLE_SIZES = (500, 1000)
DEFAULT_PARAMETER_UNCERTAINTY_HORIZONS = (1, 5, 20)
DEFAULT_PARAMETER_UNCERTAINTY_LEVELS = (0.80, 0.90, 0.95)
_MAX_SEED = (2 ** 63) - 1
_WILSON_Z_95 = 1.959963984540054
_BOUNDARY_PROXIMITY_FRACTION = 0.005
_PARAMETERIZATION_BOUNDS = {
    "garch11": {
        "persistence": (0.01, 0.995),
        "shock_share": (0.005, 0.995),
    },
    "gjr_garch11": {
        "persistence": (0.01, 0.995),
        "alpha_share": (0.001, 0.90),
        "leverage_fraction": (0.001, 0.90),
    },
}

_PARAMETER_NAMES = {
    "garch11": (
        "mean_daily_return",
        "omega_daily_variance",
        "alpha",
        "beta",
        "persistence",
        "long_run_daily_variance",
    ),
    "gjr_garch11": (
        "mean_daily_return",
        "omega_daily_variance",
        "alpha",
        "gamma",
        "beta",
        "persistence",
        "long_run_daily_variance",
    ),
}


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _integer_sequence(
    name: str, values: Sequence[int], minimum: int, maximum: int
) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of integers")
    normalized = tuple(_bounded_int(name, value, minimum, maximum) for value in values)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must be non-empty and contain unique values")
    return tuple(sorted(normalized))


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


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one")
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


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


def _derived_seed(
    seed: int,
    scenario_index: int,
    sample_size: int,
    replication: int,
    bootstrap_index: int,
    stream: int,
) -> int:
    value = (
        seed
        + scenario_index * 1_000_003
        + sample_size * 10_007
        + replication * 100_003
        + bootstrap_index * 1_000_033
        + stream * 1_000_000_007
    )
    return value % _MAX_SEED


def _fit_model(returns: Sequence[float], model: str) -> dict[str, Any]:
    if model == "garch11":
        return fit_garch11(returns)
    return fit_gjr_garch11(returns)


def _filter_one_step_conditional_variance(
    returns: Sequence[float],
    fitted: Mapping[str, Any],
    model: str,
) -> float:
    """Filter the observed outer training history using one parameter draw."""
    if model not in {"garch11", "gjr_garch11"}:
        raise ValueError("model must be garch11 or gjr_garch11")
    if not isinstance(returns, Sequence) or isinstance(returns, (str, bytes, bytearray)):
        raise ValueError("returns must be a finite numeric sequence")
    if not returns:
        raise ValueError("returns must not be empty")

    mean_return = _finite("mean_daily_return", fitted.get("mean_daily_return", 0.0))
    residuals = []
    for value in returns:
        residual = _finite("return", value) - mean_return
        residuals.append(residual)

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
        omega <= 0.0 or alpha <= 0.0 or beta <= 0.0 or gamma < 0.0
        or not 0.0 < persistence < 1.0
        or (model == "garch11" and gamma != 0.0)
        or (model == "gjr_garch11" and gamma <= 0.0)
    ):
        raise ValueError("fitted parameters are outside the supported stationary domain")

    conditional_variance = statistics.fmean(
        value * value for value in residuals[: min(22, len(residuals))]
    )
    if not math.isfinite(conditional_variance) or conditional_variance <= 0.0:
        raise ValueError("observed training history has invalid backcast variance")

    for residual in residuals:
        squared = residual * residual
        negative_shock = squared if model == "gjr_garch11" and residual < 0.0 else 0.0
        conditional_variance = (
            omega + alpha * squared + gamma * negative_shock
            + beta * conditional_variance
        )
        if not math.isfinite(conditional_variance) or conditional_variance <= 0.0:
            raise ArithmeticError("filtered observed history produced invalid variance")
    return conditional_variance


def _simulate_training_sample(
    fitted: Mapping[str, Any],
    *,
    model: str,
    observation_count: int,
    seed: int,
) -> list[float]:
    common = {
        "observation_count": observation_count,
        "seed": seed,
        "alpha": _finite("alpha", fitted.get("alpha")),
        "beta": _finite("beta", fitted.get("beta")),
        "long_run_variance": _finite(
            "long_run_daily_variance", fitted.get("long_run_daily_variance")
        ),
        "mean_return": _finite(
            "mean_daily_return", fitted.get("mean_daily_return", 0.0)
        ),
        "burn_in": 1000,
    }
    if model == "garch11":
        simulated = simulate_garch11(**common)
    else:
        simulated = simulate_gjr_garch11(
            **common,
            gamma=_finite("gamma", fitted.get("gamma")),
        )
    return simulated["returns"]


def _parameter_values(fitted: Mapping[str, Any], model: str) -> dict[str, float]:
    values = {}
    for name in _PARAMETER_NAMES[model]:
        values[name] = _finite(name, fitted.get(name))
    return values


def _distribution_summary(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    ordered = sorted(finite)
    return {
        "sample_count": len(ordered),
        "mean": statistics.fmean(ordered) if ordered else None,
        "median": statistics.median(ordered) if ordered else None,
        "standard_deviation": statistics.stdev(ordered) if len(ordered) >= 2 else None,
        "minimum": ordered[0] if ordered else None,
        "percentile_2_5": _quantile(ordered, 0.025),
        "percentile_97_5": _quantile(ordered, 0.975),
        "maximum": ordered[-1] if ordered else None,
    }




def _parameterization_coordinates(
    parameter_values: Mapping[str, float], model: str
) -> dict[str, float]:
    """Recover the bounded coordinates used by each estimator's parameter map."""
    if model not in _PARAMETERIZATION_BOUNDS:
        raise ValueError("model must be garch11 or gjr_garch11")
    persistence = _finite("persistence", parameter_values.get("persistence"))
    alpha = _finite("alpha", parameter_values.get("alpha"))
    if persistence <= 0.0 or not 0.0 < alpha < persistence:
        raise ValueError("parameters do not define a valid persistence/share coordinate")
    coordinates = {
        "persistence": persistence,
        "alpha_share": alpha / persistence,
    }
    if model == "garch11":
        coordinates["shock_share"] = coordinates.pop("alpha_share")
    else:
        gamma = _finite("gamma", parameter_values.get("gamma"))
        remaining_share = persistence - alpha
        if remaining_share <= 0.0 or gamma <= 0.0:
            raise ValueError("GJR parameters do not define a valid leverage coordinate")
        coordinates["leverage_fraction"] = gamma / (2.0 * remaining_share)
    return coordinates


def _boundary_proximity_summary(
    parameter_samples: Sequence[Mapping[str, float]],
    model: str,
) -> dict[str, Any]:
    """Count estimates near transformed-coordinate bounds, not derived coefficients."""
    if model not in _PARAMETERIZATION_BOUNDS:
        raise ValueError("model must be garch11 or gjr_garch11")
    coordinate_values = {
        name: [] for name in _PARAMETERIZATION_BOUNDS[model]
    }
    for parameter_values in parameter_samples:
        coordinates = _parameterization_coordinates(parameter_values, model)
        for name, value in coordinates.items():
            coordinate_values[name].append(value)

    diagnostics = {}
    for name, (lower, upper) in _PARAMETERIZATION_BOUNDS[model].items():
        values = coordinate_values[name]
        span = upper - lower
        normalized = [(value - lower) / span for value in values]
        near_lower = sum(value <= _BOUNDARY_PROXIMITY_FRACTION for value in normalized)
        near_upper = sum(value >= 1.0 - _BOUNDARY_PROXIMITY_FRACTION for value in normalized)
        outside = sum(value < 0.0 or value > 1.0 for value in normalized)
        diagnostics[name] = {
            "lower_bound": lower,
            "upper_bound": upper,
            "sample_count": len(values),
            "near_lower_boundary_count": near_lower,
            "near_lower_boundary_rate": near_lower / len(values) if values else None,
            "near_upper_boundary_count": near_upper,
            "near_upper_boundary_rate": near_upper / len(values) if values else None,
            "outside_bounds_count": outside,
            "coordinate_distribution": _distribution_summary(values),
        }
    return {
        "proximity_tolerance_fraction_of_coordinate_range": _BOUNDARY_PROXIMITY_FRACTION,
        "coordinates": diagnostics,
    }


def _parameter_uncertainty_diagnostics(
    replication_records: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
    model: str,
) -> dict[str, Any]:
    """Separate within-outer bootstrap variation from between-outer fit variation."""
    outer_vectors = [
        record["outer_parameter_estimates"]
        for record in replication_records
        if record.get("outer_fit_status") == "available"
        and record.get("outer_parameter_estimates") is not None
    ]
    bootstrap_vectors = []
    for record in replication_records:
        grouped = record.get("bootstrap_parameter_estimates", {})
        sample_count = max(
            (len(grouped.get(name, [])) for name in parameter_names),
            default=0,
        )
        for index in range(sample_count):
            vector = {
                name: grouped[name][index]
                for name in parameter_names
                if index < len(grouped.get(name, []))
            }
            required = {"persistence", "alpha"}
            if model == "gjr_garch11":
                required.add("gamma")
            if required.issubset(vector):
                bootstrap_vectors.append(vector)

    parameter_summaries = {}
    for name in parameter_names:
        outer_values = [
            record["outer_parameter_estimates"][name]
            for record in replication_records
            if record.get("outer_fit_status") == "available"
            and record.get("outer_parameter_estimates") is not None
            and name in record["outer_parameter_estimates"]
        ]
        outer_variance = statistics.variance(outer_values) if len(outer_values) >= 2 else None
        conditional_variances = []
        conditional_standard_deviations = []
        conditional_biases = []
        per_replication = []

        for record in replication_records:
            outer_parameters = record.get("outer_parameter_estimates")
            outer_value = (
                outer_parameters.get(name)
                if record.get("outer_fit_status") == "available" and outer_parameters
                else None
            )
            bootstrap_values = record.get("bootstrap_parameter_estimates", {}).get(name, [])
            bootstrap_mean = statistics.fmean(bootstrap_values) if bootstrap_values else None
            bootstrap_variance = (
                statistics.variance(bootstrap_values) if len(bootstrap_values) >= 2 else None
            )
            bootstrap_sd = math.sqrt(bootstrap_variance) if bootstrap_variance is not None else None
            conditional_bias = (
                bootstrap_mean - outer_value
                if bootstrap_mean is not None and outer_value is not None
                else None
            )
            if bootstrap_variance is not None:
                conditional_variances.append(bootstrap_variance)
                conditional_standard_deviations.append(bootstrap_sd)
            if conditional_bias is not None:
                conditional_biases.append(conditional_bias)

            per_replication.append({
                "replication_index": record["replication_index"],
                "outer_fit_status": record["outer_fit_status"],
                "outer_fit_estimate": outer_value,
                "bootstrap_refit_count": len(bootstrap_values),
                "conditional_bootstrap_mean": bootstrap_mean,
                "conditional_bootstrap_variance": bootstrap_variance,
                "conditional_bootstrap_standard_deviation": bootstrap_sd,
                "conditional_bootstrap_bias_vs_outer_fit": conditional_bias,
            })

        mean_conditional_variance = (
            statistics.fmean(conditional_variances) if conditional_variances else None
        )
        variance_ratio = (
            mean_conditional_variance / outer_variance
            if mean_conditional_variance is not None
            and outer_variance is not None
            and outer_variance > 0.0
            else None
        )
        parameter_summaries[name] = {
            "outer_estimate_distribution": _distribution_summary(outer_values),
            "outer_estimate_sample_variance": outer_variance,
            "outer_estimate_sample_standard_deviation": (
                math.sqrt(outer_variance) if outer_variance is not None else None
            ),
            "conditional_bootstrap": {
                "eligible_outer_fit_count": len(conditional_variances),
                "total_successful_bootstrap_refits": sum(
                    len(record.get("bootstrap_parameter_estimates", {}).get(name, []))
                    for record in replication_records
                ),
                "within_outer_bootstrap_variance_distribution": _distribution_summary(
                    conditional_variances
                ),
                "within_outer_bootstrap_standard_deviation_distribution": _distribution_summary(
                    conditional_standard_deviations
                ),
                "mean_within_outer_bootstrap_variance": mean_conditional_variance,
                "mean_within_outer_bootstrap_standard_deviation": (
                    statistics.fmean(conditional_standard_deviations)
                    if conditional_standard_deviations else None
                ),
                "mean_within_to_outer_variance_ratio": variance_ratio,
                "signed_conditional_bias_distribution": _distribution_summary(
                    conditional_biases
                ),
                "mean_absolute_conditional_bias": (
                    statistics.fmean(abs(value) for value in conditional_biases)
                    if conditional_biases else None
                ),
            },
            "outer_replication_diagnostics": per_replication,
        }

    return {
        "interpretation": (
            "Conditional bootstrap variance is calculated within each available outer "
            "fit, then averaged equally across eligible outer fits. It is compared with "
            "the sample variance of original estimates across outer replications. The "
            "ratio is descriptive and can differ from one because of finite outer "
            "sample size, convergence selection, optimizer boundaries, and bootstrap "
            "approximation error. Pooled bootstrap dispersion combines within-fit and "
            "between-fit variation and must not be compared directly with outer-fit "
            "dispersion."
        ),
        "boundary_proximity": {
            "outer_fit_estimates": _boundary_proximity_summary(outer_vectors, model),
            "bootstrap_refit_estimates": _boundary_proximity_summary(bootstrap_vectors, model),
        },
        "parameters": parameter_summaries,
    }


def _summarize_predictive_distribution(
    records: Sequence[dict[str, Any]],
    *,
    draws_key: str,
    confidence_levels: Sequence[float],
) -> dict[str, Any]:
    eligible = []
    pit_values = []
    for record in records:
        draws = record.get(draws_key)
        target = record.get("realized_variance")
        if not draws or target is None:
            continue
        ordered = sorted(float(value) for value in draws)
        if not ordered or any(not math.isfinite(value) or value <= 0.0 for value in ordered):
            continue
        target_value = float(target)
        if not math.isfinite(target_value) or target_value <= 0.0:
            continue
        eligible.append((record, ordered, target_value))
        pit_values.append(bisect.bisect_right(ordered, target_value) / len(ordered))

    interval_results = []
    for level in confidence_levels:
        tail_probability = (1.0 - level) / 2.0
        covered_count = 0
        widths = []
        for _, draws, target in eligible:
            lower = _quantile(draws, tail_probability)
            upper = _quantile(draws, 1.0 - tail_probability)
            if lower is not None and upper is not None:
                covered_count += int(lower <= target <= upper)
                widths.append(upper - lower)
        count = len(eligible)
        interval_results.append({
            "nominal_coverage": level,
            "covered_count": covered_count,
            "sample_count": count,
            "empirical_coverage": covered_count / count if count else None,
            "wilson_95": _wilson_interval(covered_count, count),
            "mean_interval_width": statistics.fmean(widths) if widths else None,
            "median_interval_width": statistics.median(widths) if widths else None,
        })

    histogram = [0] * 10
    for value in pit_values:
        histogram[min(9, int(value * 10.0))] += 1
    count = len(pit_values)
    return {
        "eligible_forecast_count": len(eligible),
        "predictive_draw_count_total": sum(len(item[1]) for item in eligible),
        "mean_predictive_draws_per_forecast": (
            statistics.fmean(len(item[1]) for item in eligible) if eligible else None
        ),
        "prediction_interval_calibration": interval_results,
        "probability_integral_transform": {
            "sample_count": count,
            "mean": statistics.fmean(pit_values) if pit_values else None,
            "variance": statistics.pvariance(pit_values) if len(pit_values) >= 2 else None,
            "histogram_10_bins": histogram,
        },
    }


def _paired_coverage_comparison(
    records: Sequence[dict[str, Any]],
    confidence_levels: Sequence[float],
) -> list[dict[str, Any]]:
    comparisons = []
    for level in confidence_levels:
        tail_probability = (1.0 - level) / 2.0
        differences = []
        fixed_covered = 0
        bootstrap_covered = 0
        for record in records:
            fixed = record.get("fixed_parameter_draws")
            bootstrap = record.get("parameter_bootstrap_draws")
            target = record.get("realized_variance")
            if not fixed or not bootstrap or target is None:
                continue
            fixed_lower = _quantile(fixed, tail_probability)
            fixed_upper = _quantile(fixed, 1.0 - tail_probability)
            bootstrap_lower = _quantile(bootstrap, tail_probability)
            bootstrap_upper = _quantile(bootstrap, 1.0 - tail_probability)
            if None in (fixed_lower, fixed_upper, bootstrap_lower, bootstrap_upper):
                continue
            fixed_hit = int(fixed_lower <= target <= fixed_upper)
            bootstrap_hit = int(bootstrap_lower <= target <= bootstrap_upper)
            fixed_covered += fixed_hit
            bootstrap_covered += bootstrap_hit
            differences.append(bootstrap_hit - fixed_hit)
        count = len(differences)
        mean_difference = statistics.fmean(differences) if differences else None
        standard_error = (
            statistics.stdev(differences) / math.sqrt(count)
            if count >= 2 else None
        )
        comparisons.append({
            "nominal_coverage": level,
            "paired_origin_count": count,
            "fixed_parameter_coverage": fixed_covered / count if count else None,
            "parameter_bootstrap_coverage": bootstrap_covered / count if count else None,
            "coverage_difference_bootstrap_minus_fixed": mean_difference,
            "paired_difference_standard_error": standard_error,
        })
    return comparisons


def _point_forecast_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    usable = [
        record for record in records
        if record.get("point_forecast") is not None
        and record.get("realized_variance") is not None
        and record.get("latent_conditional_variance") is not None
    ]
    if not usable:
        return {
            "sample_count": 0,
            "mean_predicted_variance": None,
            "mean_realized_variance": None,
            "mean_latent_conditional_variance": None,
            "latent_variance_mae": None,
        }
    return {
        "sample_count": len(usable),
        "mean_predicted_variance": statistics.fmean(
            item["point_forecast"] for item in usable
        ),
        "mean_realized_variance": statistics.fmean(
            item["realized_variance"] for item in usable
        ),
        "mean_latent_conditional_variance": statistics.fmean(
            item["latent_conditional_variance"] for item in usable
        ),
        "latent_variance_mae": statistics.fmean(
            abs(item["point_forecast"] - item["latent_conditional_variance"])
            for item in usable
        ),
    }


def run_parameter_uncertainty_benchmark(
    *,
    replications: int = DEFAULT_PARAMETER_UNCERTAINTY_REPLICATIONS,
    sample_sizes: Sequence[int] = DEFAULT_PARAMETER_UNCERTAINTY_SAMPLE_SIZES,
    horizons: Sequence[int] = DEFAULT_PARAMETER_UNCERTAINTY_HORIZONS,
    parameter_bootstrap_replicates: int = DEFAULT_PARAMETER_BOOTSTRAP_REPLICATES,
    future_simulations_per_bootstrap: int = DEFAULT_FUTURE_SIMULATIONS_PER_BOOTSTRAP,
    confidence_levels: Sequence[float] = DEFAULT_PARAMETER_UNCERTAINTY_LEVELS,
    seed: int = DEFAULT_PARAMETER_UNCERTAINTY_SEED,
    scenario_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compare fixed-parameter and parametric-bootstrap predictive distributions."""
    replication_count = _bounded_int("replications", replications, 1, 1000)
    sizes = _integer_sequence("sample_sizes", sample_sizes, 500, 1000)
    horizon_values = _integer_sequence("horizons", horizons, 1, 252)
    bootstrap_count = _bounded_int(
        "parameter_bootstrap_replicates", parameter_bootstrap_replicates, 1, 500
    )
    simulations_per_fit = _bounded_int(
        "future_simulations_per_bootstrap", future_simulations_per_bootstrap, 20, 1000
    )
    if bootstrap_count * simulations_per_fit > 100000:
        raise ValueError(
            "parameter_bootstrap_replicates multiplied by "
            "future_simulations_per_bootstrap must not exceed 100000"
        )
    if (
        not isinstance(confidence_levels, Sequence)
        or isinstance(confidence_levels, (str, bytes, bytearray))
    ):
        raise ValueError("confidence_levels must be a sequence of numbers")
    levels = tuple(sorted(_finite("confidence_level", value) for value in confidence_levels))
    if (
        not levels
        or len(set(levels)) != len(levels)
        or any(not 0.50 <= value < 1.0 for value in levels)
    ):
        raise ValueError("confidence_levels must be unique values in [0.50, 1.0)")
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
            raise ValueError(
                f"unknown parameter uncertainty scenarios: {', '.join(sorted(unknown))}"
            )
        scenarios = [item for item in scenarios if item["name"] in requested]

    results = []
    for scenario in scenarios:
        scenario_index = next(
            index for index, item in enumerate(recovery_scenarios())
            if item["name"] == scenario["name"]
        )
        model = scenario["data_generating_model"]
        parameter_names = _PARAMETER_NAMES[model]

        for sample_size in sizes:
            records_by_horizon = {horizon: [] for horizon in horizon_values}
            outer_fit_status_counts = Counter()
            fixed_simulation_status_counts = Counter()
            bootstrap_fit_status_counts = Counter()
            bootstrap_simulation_failures = 0
            bootstrap_state_filter_failures = 0
            bootstrap_predictive_failures = 0
            bootstrap_attempt_count = 0
            bootstrap_available_count = 0
            original_parameter_values = {name: [] for name in parameter_names}
            bootstrap_parameter_values = {name: [] for name in parameter_names}
            parameter_replication_records = []

            for replication in range(replication_count):
                # Match Phase 1W's data path seed so the two methods use
                # exactly the same held-out observations for a given seed.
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
                    forecast_function = forecast_gjr_garch11

                training = simulated["returns"][:sample_size]
                fitted = _fit_model(training, model)
                fit_status = str(fitted.get("status", "unknown"))
                outer_fit_status_counts[fit_status] += 1
                replication_parameter_record = {
                    "replication_index": replication,
                    "outer_fit_status": fit_status,
                    "outer_parameter_estimates": None,
                    "bootstrap_parameter_estimates": {
                        name: [] for name in parameter_names
                    },
                }

                fixed_by_horizon = {}
                bootstrap_by_horizon = {horizon: [] for horizon in horizon_values}
                bootstrap_origin_fit_count = 0
                estimated_mean = 0.0

                if fit_status == "available":
                    estimated_mean = _finite(
                        "mean_daily_return", fitted.get("mean_daily_return", 0.0)
                    )
                    fitted_values = _parameter_values(fitted, model)
                    replication_parameter_record["outer_parameter_estimates"] = fitted_values
                    for name, value in fitted_values.items():
                        original_parameter_values[name].append(value)

                    fixed_seed = _derived_seed(
                        seed_value, scenario_index, sample_size,
                        replication, 0, 1,
                    )
                    fixed_status = "available"
                    try:
                        fixed_by_horizon = simulate_predictive_realized_variance(
                            fitted,
                            model=model,
                            horizons=horizon_values,
                            simulation_count=bootstrap_count * simulations_per_fit,
                            seed=fixed_seed,
                        )
                    except (ArithmeticError, ValueError, OverflowError):
                        fixed_status = "simulation_failed"
                    fixed_simulation_status_counts[fixed_status] += 1

                    for bootstrap_index in range(bootstrap_count):
                        bootstrap_attempt_count += 1
                        bootstrap_seed = _derived_seed(
                            seed_value, scenario_index, sample_size,
                            replication, bootstrap_index, 2,
                        )
                        try:
                            bootstrap_training = _simulate_training_sample(
                                fitted,
                                model=model,
                                observation_count=sample_size,
                                seed=bootstrap_seed,
                            )
                        except (ArithmeticError, ValueError, OverflowError):
                            bootstrap_simulation_failures += 1
                            continue

                        bootstrap_fit = _fit_model(bootstrap_training, model)
                        bootstrap_status = str(bootstrap_fit.get("status", "unknown"))
                        bootstrap_fit_status_counts[bootstrap_status] += 1
                        if bootstrap_status != "available":
                            continue

                        bootstrap_available_count += 1
                        bootstrap_origin_fit_count += 1
                        try:
                            bootstrap_values = _parameter_values(bootstrap_fit, model)
                            for name, value in bootstrap_values.items():
                                bootstrap_parameter_values[name].append(value)
                                replication_parameter_record[
                                    "bootstrap_parameter_estimates"
                                ][name].append(value)
                        except ValueError:
                            bootstrap_predictive_failures += 1
                            continue

                        # Re-filter the actual outer training history under
                        # this bootstrap parameter draw. The terminal state of
                        # the simulated bootstrap sample is not the state at the
                        # real forecast origin.
                        predictive_fit = dict(bootstrap_fit)
                        try:
                            predictive_fit["one_step_conditional_daily_variance"] = (
                                _filter_one_step_conditional_variance(
                                    training, bootstrap_fit, model
                                )
                            )
                        except (ArithmeticError, ValueError, OverflowError):
                            bootstrap_state_filter_failures += 1
                            continue

                        predictive_seed = _derived_seed(
                            seed_value, scenario_index, sample_size,
                            replication, bootstrap_index, 3,
                        )
                        try:
                            bootstrap_mean_offset = (
                                _finite(
                                    "mean_daily_return",
                                    bootstrap_fit.get("mean_daily_return", 0.0),
                                ) - estimated_mean
                            )
                            predictive = simulate_predictive_realized_variance(
                                predictive_fit,
                                model=model,
                                horizons=horizon_values,
                                simulation_count=simulations_per_fit,
                                seed=predictive_seed,
                                residual_mean_offset=bootstrap_mean_offset,
                            )
                            for horizon in horizon_values:
                                bootstrap_by_horizon[horizon].extend(
                                    predictive.get(horizon, [])
                                )
                        except (ArithmeticError, ValueError, OverflowError):
                            bootstrap_predictive_failures += 1

                for horizon in horizon_values:
                    forecast = (
                        forecast_function(fitted, horizon)
                        if fit_status == "available"
                        else {"status": fit_status}
                    )
                    point_forecast = (
                        _finite(
                            "expected_daily_variance_mean",
                            forecast.get("expected_daily_variance_mean"),
                        )
                        if forecast.get("status") == "available"
                        else None
                    )
                    future_returns = simulated["returns"][
                        sample_size:sample_size + horizon
                    ]
                    future_variances = simulated["conditional_variances"][
                        sample_size:sample_size + horizon
                    ]
                    realized_variance = math.fsum(
                        (value - estimated_mean) ** 2 for value in future_returns
                    ) / horizon
                    latent_variance = math.fsum(future_variances) / horizon
                    records_by_horizon[horizon].append({
                        "fit_status": fit_status,
                        "fixed_parameter_simulation_status": (
                            "available" if fixed_by_horizon else
                            ("not_attempted" if fit_status != "available" else "simulation_failed")
                        ),
                        "bootstrap_fit_available_count": bootstrap_origin_fit_count,
                        "point_forecast": point_forecast,
                        "realized_variance": realized_variance,
                        "latent_conditional_variance": latent_variance,
                        "fixed_parameter_draws": fixed_by_horizon.get(horizon, []),
                        "parameter_bootstrap_draws": bootstrap_by_horizon[horizon],
                    })

                parameter_replication_records.append(replication_parameter_record)

            horizon_results = []
            for horizon in horizon_values:
                records = records_by_horizon[horizon]
                fixed_summary = _summarize_predictive_distribution(
                    records,
                    draws_key="fixed_parameter_draws",
                    confidence_levels=levels,
                )
                bootstrap_summary = _summarize_predictive_distribution(
                    records,
                    draws_key="parameter_bootstrap_draws",
                    confidence_levels=levels,
                )
                horizon_results.append({
                    "forecast_horizon_sessions": horizon,
                    "point_forecast_reference": _point_forecast_summary(records),
                    "fixed_parameter_predictive_distribution": fixed_summary,
                    "parameter_bootstrap_predictive_distribution": bootstrap_summary,
                    "paired_coverage_comparison": _paired_coverage_comparison(
                        records, levels
                    ),
                })

            parameter_uncertainty_diagnostics = _parameter_uncertainty_diagnostics(
                parameter_replication_records, parameter_names, model
            )
            parameter_summaries = {}
            for name in parameter_names:
                parameter_summaries[name] = {
                    "original_fit_estimates": _distribution_summary(
                        original_parameter_values[name]
                    ),
                    "parametric_bootstrap_refit_estimates": _distribution_summary(
                        bootstrap_parameter_values[name]
                    ),
                }

            results.append({
                "scenario": scenario["name"],
                "data_generating_model": model,
                "estimator_model": model,
                "sample_size": sample_size,
                "outer_replication_count": replication_count,
                "outer_fit_status_counts": dict(sorted(outer_fit_status_counts.items())),
                "outer_fit_availability_rate": (
                    outer_fit_status_counts.get("available", 0) / replication_count
                ),
                "fixed_parameter_simulation_status_counts": dict(
                    sorted(fixed_simulation_status_counts.items())
                ),
                "parameter_bootstrap_replicates_per_available_outer_fit": bootstrap_count,
                "future_simulations_per_successful_bootstrap_fit": simulations_per_fit,
                "fixed_parameter_simulations_per_available_outer_fit": (
                    bootstrap_count * simulations_per_fit
                ),
                "parameter_bootstrap_fit_attempt_count": bootstrap_attempt_count,
                "parameter_bootstrap_fit_available_count": bootstrap_available_count,
                "parameter_bootstrap_fit_availability_rate": (
                    bootstrap_available_count / bootstrap_attempt_count
                    if bootstrap_attempt_count else None
                ),
                "parameter_bootstrap_fit_status_counts": dict(
                    sorted(bootstrap_fit_status_counts.items())
                ),
                "parameter_bootstrap_training_simulation_failures": bootstrap_simulation_failures,
                "parameter_bootstrap_observed_state_filter_failures": bootstrap_state_filter_failures,
                "parameter_bootstrap_predictive_simulation_failures": bootstrap_predictive_failures,
                "parameter_distributions": parameter_summaries,
                "parameter_uncertainty_diagnostics": parameter_uncertainty_diagnostics,
                "horizon_results": horizon_results,
            })

    return {
        "benchmark": "stochastic_volatility_parameter_uncertainty",
        "methodology_version": "1.3",
        "seed": seed_value,
        "replication_count": replication_count,
        "sample_sizes": list(sizes),
        "forecast_horizons_sessions": list(horizon_values),
        "parameter_bootstrap_replicates": bootstrap_count,
        "future_simulations_per_bootstrap_fit": simulations_per_fit,
        "fixed_parameter_simulations_per_fit": bootstrap_count * simulations_per_fit,
        "confidence_levels": list(levels),
        "scenario_count": len(scenarios),
        "result_count": len(results),
        "results": results,
        "interpretation": (
            "The fixed-parameter reference conditions on each outer fitted parameter "
            "vector and its filtered one-step variance. The parametric-bootstrap "
            "predictive mixture simulates a new stationary training sample from each "
            "outer fit, refits the same constrained Gaussian GARCH or GJR-GARCH "
            "estimator, and simulates future realized-variance outcomes from every "
            "available bootstrap refit. The refit mixture therefore incorporates "
            "finite-sample parameter-estimation variability while re-filtering "
            "each bootstrap parameter draw over the same observed outer training "
            "history before adding future innovation risk. Both methods are scored against the "
            "same held-out paths. Bootstrap refit failures and predictive simulation "
            "failures are reported separately. The experiment is synthetic, assumes "
            "the fitted Gaussian model is correctly specified, and does not establish "
            "empirical market calibration or trading value."
        ),
    }
