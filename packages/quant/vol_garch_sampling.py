"""Independent-sample GARCH recovery and multi-start optimizer diagnostics.

This research-only benchmark estimates the finite-sample distribution of the
existing GARCH(1,1) estimator under the high-persistence Gaussian scenario.
It also compares the production starting point with alternative starts using
the same objective, parameter map, and Nelder-Mead implementation.
"""

import math
import statistics
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from packages.quant.vol_garch import (
    _PERSISTENCE_MAX,
    _PERSISTENCE_MIN,
    _SHOCK_SHARE_MAX,
    _SHOCK_SHARE_MIN,
    _decode_parameters,
    _logit,
    _negative_log_likelihood,
    _nelder_mead,
    fit_garch11,
)
from packages.quant.vol_parameter_uncertainty import _boundary_proximity_summary
from packages.quant.vol_recovery import recovery_scenarios
from packages.quant.vol_simulation import simulate_garch11


DEFAULT_GARCH_SAMPLING_REPLICATIONS = 1000
DEFAULT_GARCH_SAMPLING_SAMPLE_SIZE = 1000
DEFAULT_GARCH_SAMPLING_SEED = 20261219
_MAX_SEED = (2 ** 63) - 1
_NEAR_BEST_OBJECTIVE_TOLERANCE = 1e-6

# The production baseline is the first point. The four corner starts probe
# materially different regions of the estimator's bounded coordinates.
_OPTIMIZER_STARTS = (
    {"name": "production_baseline", "persistence": 0.96, "shock_share": 0.08},
    {"name": "low_persistence_low_shock", "persistence": 0.85, "shock_share": 0.02},
    {"name": "low_persistence_high_shock", "persistence": 0.85, "shock_share": 0.20},
    {"name": "high_persistence_low_shock", "persistence": 0.985, "shock_share": 0.02},
    {"name": "high_persistence_high_shock", "persistence": 0.985, "shock_share": 0.20},
)

_ESTIMATE_NAMES = (
    "mean_daily_return",
    "omega_daily_variance",
    "alpha",
    "beta",
    "persistence",
    "long_run_daily_variance",
    "shock_share",
)


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution_summary(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(
        float(value) for value in values if math.isfinite(float(value))
    )
    return {
        "sample_count": len(ordered),
        "mean": statistics.fmean(ordered) if ordered else None,
        "median": statistics.median(ordered) if ordered else None,
        "standard_deviation": (
            statistics.stdev(ordered) if len(ordered) >= 2 else None
        ),
        "minimum": ordered[0] if ordered else None,
        "percentile_2_5": _quantile(ordered, 0.025),
        "percentile_97_5": _quantile(ordered, 0.975),
        "maximum": ordered[-1] if ordered else None,
    }


def _correlation(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    left_sum = math.fsum(value * value for value in left_centered)
    right_sum = math.fsum(value * value for value in right_centered)
    if left_sum <= 0.0 or right_sum <= 0.0:
        return None
    cross_sum = math.fsum(
        first * second for first, second in zip(left_centered, right_centered)
    )
    result = cross_sum / math.sqrt(left_sum * right_sum)
    return max(-1.0, min(1.0, result))


def _prepare_standardized_returns(
    returns: Sequence[float],
) -> tuple[list[float], float, float]:
    values = [float(value) for value in returns]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("returns must contain finite values")
    mean_return = statistics.fmean(values)
    residuals = [value - mean_return for value in values]
    variance_target = math.fsum(value * value for value in residuals) / len(values)
    if not math.isfinite(variance_target) or variance_target <= 1e-18:
        raise ValueError("returns have degenerate variance")
    scale = math.sqrt(variance_target)
    return [value / scale for value in residuals], mean_return, variance_target


def _parameter_estimates(
    *,
    mean_return: float,
    variance_target: float,
    omega_standardized: float,
    alpha: float,
    beta: float,
    persistence: float,
) -> dict[str, float]:
    return {
        "mean_daily_return": mean_return,
        "omega_daily_variance": omega_standardized * variance_target,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "long_run_daily_variance": variance_target,
        "shock_share": alpha / persistence,
    }


def _production_start_result(
    fitted: Mapping[str, Any],
    standardized_returns: Sequence[float],
    start: Mapping[str, Any],
) -> dict[str, Any]:
    estimates = None
    objective_value = None
    if fitted.get("status") == "available":
        persistence = float(fitted["persistence"])
        alpha = float(fitted["alpha"])
        shock_share = alpha / persistence
        point = [
            _logit(
                (persistence - _PERSISTENCE_MIN)
                / (_PERSISTENCE_MAX - _PERSISTENCE_MIN)
            ),
            _logit(
                (shock_share - _SHOCK_SHARE_MIN)
                / (_SHOCK_SHARE_MAX - _SHOCK_SHARE_MIN)
            ),
        ]
        objective_value = _negative_log_likelihood(standardized_returns, point)
        estimates = {
            "mean_daily_return": float(fitted["mean_daily_return"]),
            "omega_daily_variance": float(fitted["omega_daily_variance"]),
            "alpha": alpha,
            "beta": float(fitted["beta"]),
            "persistence": persistence,
            "long_run_daily_variance": float(fitted["long_run_daily_variance"]),
            "shock_share": shock_share,
        }

    return {
        "start_name": start["name"],
        "initial_persistence": start["persistence"],
        "initial_shock_share": start["shock_share"],
        "status": fitted.get("status", "unknown"),
        "optimizer_converged": fitted.get("optimizer_converged"),
        "optimizer_iterations": fitted.get("optimizer_iterations"),
        "optimizer_evaluations": fitted.get("optimizer_evaluations"),
        "optimizer_final_coordinate_spread": fitted.get(
            "optimizer_final_coordinate_spread"
        ),
        "optimizer_final_objective_spread": fitted.get(
            "optimizer_final_objective_spread"
        ),
        "objective_value": objective_value,
        "parameter_estimates": estimates,
    }


def _alternative_start_result(
    standardized_returns: Sequence[float],
    mean_return: float,
    variance_target: float,
    start: Mapping[str, Any],
) -> dict[str, Any]:
    point = [
        _logit(
            (float(start["persistence"]) - _PERSISTENCE_MIN)
            / (_PERSISTENCE_MAX - _PERSISTENCE_MIN)
        ),
        _logit(
            (float(start["shock_share"]) - _SHOCK_SHARE_MIN)
            / (_SHOCK_SHARE_MAX - _SHOCK_SHARE_MIN)
        ),
    ]
    evaluations = 0

    def objective(candidate: Sequence[float]) -> float:
        nonlocal evaluations
        evaluations += 1
        return _negative_log_likelihood(standardized_returns, candidate)

    (
        solution,
        objective_value,
        iterations,
        converged,
        coordinate_spread,
        objective_spread,
    ) = _nelder_mead(objective, point)

    if not math.isfinite(objective_value):
        status = "optimizer_failed"
        estimates = None
        objective_value = None
    else:
        omega_standardized, alpha, beta, persistence = _decode_parameters(solution)
        estimates = _parameter_estimates(
            mean_return=mean_return,
            variance_target=variance_target,
            omega_standardized=omega_standardized,
            alpha=alpha,
            beta=beta,
            persistence=persistence,
        )
        status = "available" if converged else "optimizer_not_converged"

    return {
        "start_name": start["name"],
        "initial_persistence": start["persistence"],
        "initial_shock_share": start["shock_share"],
        "status": status,
        "optimizer_converged": converged,
        "optimizer_iterations": iterations,
        "optimizer_evaluations": evaluations,
        "optimizer_final_coordinate_spread": coordinate_spread,
        "optimizer_final_objective_spread": objective_spread,
        "objective_value": objective_value,
        "parameter_estimates": estimates,
    }


def _range(values: Sequence[float]) -> Optional[float]:
    return max(values) - min(values) if values else None


def _summarize_start_solutions(
    start_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    converged = [
        item for item in start_results
        if item.get("status") == "available"
        and item.get("objective_value") is not None
        and item.get("parameter_estimates") is not None
    ]
    best_objective = (
        min(item["objective_value"] for item in converged) if converged else None
    )
    for item in start_results:
        item["objective_delta_from_best_converged"] = (
            item["objective_value"] - best_objective
            if best_objective is not None
            and item.get("status") == "available"
            and item.get("objective_value") is not None
            else None
        )

    objective_values = [item["objective_value"] for item in converged]
    parameter_ranges = {}
    for name in ("alpha", "beta", "persistence", "omega_daily_variance", "shock_share"):
        values = [
            item["parameter_estimates"][name]
            for item in converged
        ]
        parameter_ranges[name] = _range(values)

    near_best = [
        item for item in converged
        if item["objective_value"] - best_objective
        <= _NEAR_BEST_OBJECTIVE_TOLERANCE
    ] if best_objective is not None else []

    near_best_ranges = {}
    for name in ("alpha", "beta", "persistence", "omega_daily_variance", "shock_share"):
        values = [item["parameter_estimates"][name] for item in near_best]
        near_best_ranges[name] = _range(values)

    return {
        "converged_start_count": len(converged),
        "best_converged_objective": best_objective,
        "objective_range_across_converged_starts": _range(objective_values),
        "parameter_ranges_across_converged_starts": parameter_ranges,
        "near_best_objective_tolerance": _NEAR_BEST_OBJECTIVE_TOLERANCE,
        "near_best_objective_start_count": len(near_best),
        "parameter_ranges_among_near_best_starts": near_best_ranges,
    }


def _summarize_parameter_estimates(
    records: Sequence[Mapping[str, Any]],
    true_parameters: Mapping[str, float],
) -> dict[str, Any]:
    available = [
        item["parameter_estimates"]
        for item in records
        if item.get("fit_status") == "available"
        and item.get("parameter_estimates") is not None
    ]
    summaries = {}
    for name in _ESTIMATE_NAMES:
        values = [item[name] for item in available]
        summary = _distribution_summary(values)
        true_value = true_parameters[name]
        summary.update({
            "true_value": true_value,
            "bias": summary["mean"] - true_value if summary["mean"] is not None else None,
            "root_mean_squared_error": (
                math.sqrt(statistics.fmean((value - true_value) ** 2 for value in values))
                if values else None
            ),
            "central_95_percentile_interval_contains_true_value": (
                summary["percentile_2_5"] <= true_value <= summary["percentile_97_5"]
                if summary["sample_count"] else None
            ),
        })
        summaries[name] = summary
    return summaries


def _correlation_matrix(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    available = [
        item["parameter_estimates"]
        for item in records
        if item.get("fit_status") == "available"
        and item.get("parameter_estimates") is not None
    ]
    names = ("alpha", "beta", "persistence", "omega_daily_variance", "shock_share")
    matrix = {}
    for left in names:
        matrix[left] = {}
        for right in names:
            matrix[left][right] = _correlation(
                [item[left] for item in available],
                [item[right] for item in available],
            )
    return {"sample_count": len(available), "parameters": names, "matrix": matrix}


def _optimizer_summary(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    start_names = [item["name"] for item in _OPTIMIZER_STARTS]
    per_start = {}
    for name in start_names:
        attempts = [
            start
            for record in records
            for start in record["optimizer_starts"]
            if start["start_name"] == name
        ]
        statuses = Counter(str(item["status"]) for item in attempts)
        per_start[name] = {
            "attempt_count": len(attempts),
            "status_counts": dict(sorted(statuses.items())),
            "available_count": statuses.get("available", 0),
            "availability_rate": (
                statuses.get("available", 0) / len(attempts) if attempts else None
            ),
            "optimizer_iterations": _distribution_summary([
                float(item["optimizer_iterations"])
                for item in attempts
                if isinstance(item.get("optimizer_iterations"), int)
            ]),
            "optimizer_final_coordinate_spread": _distribution_summary([
                float(item["optimizer_final_coordinate_spread"])
                for item in attempts
                if item.get("optimizer_final_coordinate_spread") is not None
            ]),
            "optimizer_final_objective_spread": _distribution_summary([
                float(item["optimizer_final_objective_spread"])
                for item in attempts
                if item.get("optimizer_final_objective_spread") is not None
            ]),
        }

    multi_start = [
        item["multi_start_diagnostics"] for item in records
    ]
    return {
        "per_start": per_start,
        "replications_with_at_least_two_converged_starts": sum(
            item["converged_start_count"] >= 2 for item in multi_start
        ),
        "replications_with_at_least_two_near_best_objective_starts": sum(
            item["near_best_objective_start_count"] >= 2 for item in multi_start
        ),
        "objective_range_across_converged_starts": _distribution_summary([
            item["objective_range_across_converged_starts"]
            for item in multi_start
            if item["objective_range_across_converged_starts"] is not None
        ]),
        "parameter_ranges_across_converged_starts": {
            name: _distribution_summary([
                item["parameter_ranges_across_converged_starts"][name]
                for item in multi_start
                if item["parameter_ranges_across_converged_starts"][name] is not None
            ])
            for name in ("alpha", "beta", "persistence", "omega_daily_variance", "shock_share")
        },
        "near_best_objective_tolerance": _NEAR_BEST_OBJECTIVE_TOLERANCE,
        "per_replication": multi_start,
    }


def run_garch_sampling_distribution_benchmark(
    *,
    replications: int = DEFAULT_GARCH_SAMPLING_REPLICATIONS,
    sample_size: int = DEFAULT_GARCH_SAMPLING_SAMPLE_SIZE,
    seed: int = DEFAULT_GARCH_SAMPLING_SEED,
) -> dict[str, Any]:
    """Estimate the GARCH estimator sampling distribution and probe start sensitivity."""
    replication_count = _bounded_int("replications", replications, 1, 5000)
    observation_count = _bounded_int("sample_size", sample_size, 500, 1000)
    seed_value = _bounded_int("seed", seed, 0, _MAX_SEED)

    scenario_name = "garch_high_persistence"
    scenarios = recovery_scenarios()
    scenario_index = next(
        index for index, item in enumerate(scenarios)
        if item["name"] == scenario_name
    )
    scenario = scenarios[scenario_index]
    persistence = scenario["alpha"] + scenario["beta"]
    true_parameters = {
        "mean_daily_return": 0.0,
        "omega_daily_variance": (1.0 - persistence) * scenario["long_run_variance"],
        "alpha": scenario["alpha"],
        "beta": scenario["beta"],
        "persistence": persistence,
        "long_run_daily_variance": scenario["long_run_variance"],
        "shock_share": scenario["alpha"] / persistence,
    }

    records = []
    fit_status_counts = Counter()
    for replication in range(replication_count):
        # Matches the Phase 1X outer path seed for the same scenario and
        # replication index, making the first 100 paths directly comparable.
        path_seed = (
            seed_value + scenario_index * 1_000_000 + replication
        ) % _MAX_SEED
        simulated = simulate_garch11(
            observation_count,
            seed=path_seed,
            alpha=scenario["alpha"],
            beta=scenario["beta"],
            long_run_variance=scenario["long_run_variance"],
            burn_in=1000,
        )
        training = simulated["returns"]
        standardized, mean_return, variance_target = (
            _prepare_standardized_returns(training)
        )
        fitted = fit_garch11(training)
        fit_status = str(fitted.get("status", "unknown"))
        fit_status_counts[fit_status] += 1

        start_results = [
            _production_start_result(
                fitted, standardized, _OPTIMIZER_STARTS[0]
            )
        ]
        for start in _OPTIMIZER_STARTS[1:]:
            start_results.append(
                _alternative_start_result(
                    standardized, mean_return, variance_target, start
                )
            )

        multi_start_diagnostics = _summarize_start_solutions(start_results)
        estimates = (
            start_results[0]["parameter_estimates"]
            if fit_status == "available" else None
        )
        records.append({
            "replication_index": replication,
            "path_seed": path_seed,
            "fit_status": fit_status,
            "parameter_estimates": estimates,
            "optimizer_starts": start_results,
            "multi_start_diagnostics": multi_start_diagnostics,
        })

    available_count = fit_status_counts.get("available", 0)
    boundary_parameters = [
        {
            "persistence": item["parameter_estimates"]["persistence"],
            "alpha": item["parameter_estimates"]["alpha"],
        }
        for item in records
        if item["fit_status"] == "available"
    ]
    baseline_failures_rescued = sum(
        item["fit_status"] != "available"
        and any(
            start["status"] == "available"
            for start in item["optimizer_starts"][1:]
        )
        for item in records
    )

    return {
        "benchmark": "independent_garch_parameter_sampling_distribution",
        "methodology_version": "1.0",
        "seed": seed_value,
        "scenario": scenario_name,
        "data_generating_model": "garch11",
        "estimator_model": "garch11",
        "replication_count": replication_count,
        "sample_size": observation_count,
        "burn_in_observations": 1000,
        "true_parameters": true_parameters,
        "outer_fit_status_counts": dict(sorted(fit_status_counts.items())),
        "outer_fit_available_count": available_count,
        "outer_fit_availability_rate": available_count / replication_count,
        "parameter_estimates": _summarize_parameter_estimates(records, true_parameters),
        "joint_parameter_correlations": _correlation_matrix(records),
        "boundary_proximity": _boundary_proximity_summary(
            boundary_parameters, "garch11"
        ),
        "optimizer_stability": {
            **_optimizer_summary(records),
            "production_baseline_fit_failures_rescued_by_alternative_start": (
                baseline_failures_rescued
            ),
        },
        "start_configurations": [dict(item) for item in _OPTIMIZER_STARTS],
        "interpretation": (
            "Independent Gaussian GARCH(1,1) training samples are generated from the "
            "fixed high-persistence recovery scenario and fitted with the unchanged "
            "production estimator. Alternative-start diagnostics use the same bounded "
            "parameter transformation, Gaussian QML objective, Nelder-Mead implementation, "
            "and iteration limits, but are research-only and do not alter production "
            "initialization. The production baseline sampling distribution is calculated "
            "only from available baseline fits. Correlations describe joint finite-sample "
            "estimator behaviour. Near-best objective comparisons use an absolute objective "
            "difference tolerance of 1e-6. The experiment is synthetic and does not establish "
            "live-market calibration or trading value."
        ),
        "replications": records,
    }
