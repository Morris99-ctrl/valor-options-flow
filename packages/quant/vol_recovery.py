"""Monte Carlo parameter-recovery and latent-variance forecast experiments."""

import math
from typing import Any, Optional, Sequence

from packages.quant.vol_garch import fit_garch11, forecast_garch11
from packages.quant.vol_gjr_garch import fit_gjr_garch11, forecast_gjr_garch11
from packages.quant.vol_simulation import simulate_garch11, simulate_gjr_garch11


DEFAULT_RECOVERY_SEED = 20261219
DEFAULT_RECOVERY_REPLICATIONS = 5
DEFAULT_RECOVERY_SAMPLE_SIZES = (500, 1000)
DEFAULT_RECOVERY_HORIZON = 5
GJR_INITIALIZATIONS = ("baseline", "low_leverage", "high_leverage")

_RECOVERY_SCENARIOS = (
    {"name": "garch_moderate", "data_generating_model": "garch11",
     "alpha": 0.08, "gamma": 0.0, "beta": 0.88, "long_run_variance": 0.0001},
    {"name": "garch_high_persistence", "data_generating_model": "garch11",
     "alpha": 0.04, "gamma": 0.0, "beta": 0.945, "long_run_variance": 0.0001},
    {"name": "gjr_moderate", "data_generating_model": "gjr_garch11",
     "alpha": 0.05, "gamma": 0.10, "beta": 0.85, "long_run_variance": 0.0001},
    {"name": "gjr_high_leverage", "data_generating_model": "gjr_garch11",
     "alpha": 0.04, "gamma": 0.12, "beta": 0.86, "long_run_variance": 0.0001},
)


def recovery_scenarios() -> list[dict[str, Any]]:
    """Return copies of the fixed Monte Carlo scenarios."""
    return [dict(scenario) for scenario in _RECOVERY_SCENARIOS]


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _percentile(values: Sequence[float], probability: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _metric_summary(errors: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in errors if math.isfinite(float(value))]
    if not values:
        return {"sample_count": 0, "mean_error": None, "mean_absolute_error": None,
                "root_mean_squared_error": None, "median_absolute_error": None,
                "p95_absolute_error": None}
    absolute = [abs(value) for value in values]
    return {
        "sample_count": len(values),
        "mean_error": math.fsum(values) / len(values),
        "mean_absolute_error": math.fsum(absolute) / len(absolute),
        "root_mean_squared_error": math.sqrt(
            math.fsum(value * value for value in values) / len(values)
        ),
        "median_absolute_error": _percentile(absolute, 0.5),
        "p95_absolute_error": _percentile(absolute, 0.95),
    }


def _distribution_summary(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "sample_count": len(finite),
        "minimum": min(finite) if finite else None,
        "median": _percentile(finite, 0.5),
        "p95": _percentile(finite, 0.95),
        "maximum": max(finite) if finite else None,
    }


def _summarize_initialization(
    records: Sequence[dict[str, Any]], *,
    true_parameters: dict[str, float], parameter_names: Sequence[str],
) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    for record in records:
        status = str(record["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    available = [record for record in records if record["status"] == "available"]
    optimizer_attempts = [
        record for record in records
        if isinstance(record.get("optimizer_converged"), bool)
    ]
    optimizer_converged_count = sum(
        record["optimizer_converged"] is True for record in optimizer_attempts
    )
    forecast_status_counts: dict[str, int] = {}
    for record in records:
        forecast_status = str(record["forecast_status"])
        forecast_status_counts[forecast_status] = (
            forecast_status_counts.get(forecast_status, 0) + 1
        )

    parameter_recovery = {}
    for name in parameter_names:
        errors = [
            record["parameter_estimates"][name] - true_parameters[name]
            for record in available
            if record["parameter_estimates"].get(name) is not None
            and math.isfinite(record["parameter_estimates"][name])
        ]
        parameter_recovery[name] = {
            "true_value": true_parameters[name],
            **_metric_summary(errors),
        }

    variance_errors = [
        item["variance_forecast_error"] for item in available
        if item["variance_forecast_error"] is not None
    ]
    volatility_errors = [
        item["volatility_forecast_error"] for item in available
        if item["volatility_forecast_error"] is not None
    ]
    return {
        "fit_count": len(records),
        "available_count": len(available),
        "fit_availability_rate": len(available) / len(records) if records else None,
        "optimizer_convergence_rate": (
            optimizer_converged_count / len(optimizer_attempts)
            if optimizer_attempts else None
        ),
        "optimizer_attempt_count": len(optimizer_attempts),
        "optimizer_converged_count": optimizer_converged_count,
        "status_counts": dict(sorted(status_counts.items())),
        "forecast_status_counts": dict(sorted(forecast_status_counts.items())),
        "optimizer_iterations": _distribution_summary(
            [item["optimizer_iterations"] for item in records]
        ),
        "optimizer_evaluations": _distribution_summary(
            [item["optimizer_evaluations"] for item in records]
        ),
        "parameter_recovery": parameter_recovery,
        "latent_conditional_variance_forecast_error": _metric_summary(variance_errors),
        "latent_conditional_volatility_forecast_error": _metric_summary(volatility_errors),
    }


def run_volatility_recovery_benchmark(
    *, replications: int = DEFAULT_RECOVERY_REPLICATIONS,
    sample_sizes: Sequence[int] = DEFAULT_RECOVERY_SAMPLE_SIZES,
    horizon_sessions: int = DEFAULT_RECOVERY_HORIZON,
    seed: int = DEFAULT_RECOVERY_SEED,
    scenario_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run seeded Monte Carlo recovery experiments with paired GJR starts."""
    replication_count = _bounded_int("replications", replications, 1, 1000)
    horizon = _bounded_int("horizon_sessions", horizon_sessions, 1, 252)
    seed_value = _bounded_int("seed", seed, 0, (2 ** 63) - 1)
    if not isinstance(sample_sizes, Sequence) or isinstance(sample_sizes, (str, bytes)):
        raise ValueError("sample_sizes must be a sequence of integers")
    sizes = tuple(_bounded_int("sample_size", value, 500, 1000) for value in sample_sizes)
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("sample_sizes must be non-empty and contain no duplicates")

    scenarios = recovery_scenarios()
    if scenario_names is not None:
        if not isinstance(scenario_names, Sequence) or isinstance(scenario_names, (str, bytes)):
            raise ValueError("scenario_names must be a sequence of scenario names")
        requested = tuple(scenario_names)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("scenario_names must be non-empty and contain no duplicates")
        known = {scenario["name"] for scenario in scenarios}
        unknown = set(requested) - known
        if unknown:
            raise ValueError(f"unknown recovery scenarios: {', '.join(sorted(unknown))}")
        scenarios = [item for item in scenarios if item["name"] in requested]

    results: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_index = next(
            index for index, item in enumerate(_RECOVERY_SCENARIOS)
            if item["name"] == scenario["name"]
        )
        model = scenario["data_generating_model"]
        parameter_names = (
            ("omega_daily_variance", "alpha", "beta", "persistence")
            if model == "garch11"
            else ("omega_daily_variance", "alpha", "gamma", "beta", "persistence")
        )
        persistence = scenario["alpha"] + scenario["beta"] + 0.5 * scenario["gamma"]
        true_parameters = {
            "omega_daily_variance": (
                (1.0 - persistence) * scenario["long_run_variance"]
            ),
            "alpha": scenario["alpha"], "gamma": scenario["gamma"],
            "beta": scenario["beta"], "persistence": persistence,
        }
        initializations = ("baseline",) if model == "garch11" else GJR_INITIALIZATIONS

        for sample_size in sizes:
            records_by_initialization = {name: [] for name in initializations}
            for replication in range(replication_count):
                # Reuse a path seed across sample sizes. This makes shorter
                # estimation samples prefixes of the longer sample for the
                # same scenario and replication.
                path_seed = (
                    seed_value + scenario_index * 1_000_000 + replication
                ) % ((2 ** 63) - 1)
                if model == "garch11":
                    simulated = simulate_garch11(
                        sample_size + horizon, seed=path_seed,
                        alpha=scenario["alpha"], beta=scenario["beta"],
                        long_run_variance=scenario["long_run_variance"],
                    )
                else:
                    simulated = simulate_gjr_garch11(
                        sample_size + horizon, seed=path_seed,
                        alpha=scenario["alpha"], gamma=scenario["gamma"],
                        beta=scenario["beta"],
                        long_run_variance=scenario["long_run_variance"],
                    )

                training = simulated["returns"][:sample_size]
                future_variances = simulated["conditional_variances"][sample_size:sample_size + horizon]
                actual_variance = math.fsum(future_variances) / horizon
                actual_volatility = math.sqrt(actual_variance)

                for initialization in initializations:
                    if model == "garch11":
                        fitted = fit_garch11(training)
                        forecast = forecast_garch11(fitted, horizon) if fitted["status"] == "available" else {"status": fitted["status"]}
                    else:
                        fitted = fit_gjr_garch11(
                            training, optimizer_initialization=initialization
                        )
                        forecast = forecast_gjr_garch11(fitted, horizon) if fitted["status"] == "available" else {"status": fitted["status"]}

                    forecast_available = fitted["status"] == "available" and forecast.get("status") == "available"
                    predicted_variance = forecast.get("expected_daily_variance_mean") if forecast_available else None
                    predicted_volatility = (
                        math.sqrt(predicted_variance)
                        if predicted_variance is not None and math.isfinite(predicted_variance)
                        and predicted_variance > 0.0 else None
                    )
                    estimates = {name: fitted.get(name) for name in parameter_names}
                    records_by_initialization[initialization].append({
                        "status": fitted["status"],
                        "optimizer_converged": fitted.get("optimizer_converged"),
                        "optimizer_iterations": int(fitted.get("optimizer_iterations", 0)),
                        "optimizer_evaluations": int(fitted.get("optimizer_evaluations", 0)),
                        "parameter_estimates": estimates,
                        "variance_forecast_error": (
                            predicted_variance - actual_variance
                            if predicted_variance is not None else None
                        ),
                        "volatility_forecast_error": (
                            predicted_volatility - actual_volatility
                            if predicted_volatility is not None else None
                        ),
                        "forecast_status": forecast.get("status"),
                    })

            initial_results = []
            for initialization, records in records_by_initialization.items():
                initial_results.append({
                    "initialization": initialization,
                    **_summarize_initialization(
                        records, true_parameters=true_parameters,
                        parameter_names=parameter_names,
                    ),
                })
            results.append({
                "scenario": scenario["name"],
                "data_generating_model": model,
                "estimator_model": model,
                "true_parameters": true_parameters,
                "long_run_variance": scenario["long_run_variance"],
                "sample_size": sample_size,
                "forecast_horizon_sessions": horizon,
                "replication_count": replication_count,
                "initialization_results": initial_results,
            })

    return {
        "benchmark": "stochastic_volatility_parameter_recovery",
        "methodology_version": "1.0",
        "seed": seed_value,
        "replication_count": replication_count,
        "sample_sizes": list(sizes),
        "forecast_horizon_sessions": horizon,
        "scenario_count": len(scenarios),
        "result_count": len(results),
        "results": results,
        "interpretation": (
            "Seeded Gaussian Monte Carlo experiments with known GARCH-family "
            "data-generating parameters. Parameter errors measure finite-sample "
            "recovery; forecast errors compare expected variance forecasts with "
            "the simulator's latent future conditional variance path. Results "
            "are synthetic and do not establish market-data fit or trading value."
        ),
    }
