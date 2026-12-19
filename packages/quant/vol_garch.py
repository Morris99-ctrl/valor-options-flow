"""Variance-targeted Gaussian QML estimation for point-in-time GARCH(1,1) forecasts."""

import math
import statistics
from typing import Any, Mapping, Optional, Sequence

from packages.quant.vol_residuals import diagnose_standardized_residuals


DEFAULT_GARCH_MIN_OBSERVATIONS = 500
DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS = 1000
DEFAULT_GARCH_MAX_ITERATIONS = 200
_PERSISTENCE_MIN = 0.01
_PERSISTENCE_MAX = 0.995
_SHOCK_SHARE_MIN = 0.005
_SHOCK_SHARE_MAX = 0.995
_OPTIMIZER_COORDINATE_TOLERANCE = 1e-5
_OPTIMIZER_OBJECTIVE_TOLERANCE = 1e-9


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


def _sigmoid(value: float) -> float:
    bounded = max(-30.0, min(30.0, value))
    if bounded >= 0.0:
        inverse = math.exp(-bounded)
        return 1.0 / (1.0 + inverse)
    exponent = math.exp(bounded)
    return exponent / (1.0 + exponent)


def _logit(value: float) -> float:
    bounded = min(1.0 - 1e-12, max(1e-12, value))
    return math.log(bounded / (1.0 - bounded))


def _decode_parameters(point: Sequence[float]) -> tuple[float, float, float, float]:
    persistence = _PERSISTENCE_MIN + (
        _PERSISTENCE_MAX - _PERSISTENCE_MIN
    ) * _sigmoid(point[0])
    shock_share = _SHOCK_SHARE_MIN + (
        _SHOCK_SHARE_MAX - _SHOCK_SHARE_MIN
    ) * _sigmoid(point[1])
    alpha = persistence * shock_share
    beta = persistence * (1.0 - shock_share)
    omega = 1.0 - persistence
    return omega, alpha, beta, persistence


def _negative_log_likelihood(returns: Sequence[float], point: Sequence[float]) -> float:
    omega, alpha, beta, _ = _decode_parameters(point)
    backcast = statistics.fmean(
        value * value for value in returns[: min(22, len(returns))]
    )
    if not math.isfinite(backcast) or backcast <= 1e-12:
        return math.inf

    conditional_variance = backcast
    terms = []
    for value in returns:
        if not math.isfinite(conditional_variance) or conditional_variance <= 1e-12:
            return math.inf
        term = math.log(conditional_variance) + value * value / conditional_variance
        if not math.isfinite(term):
            return math.inf
        terms.append(term)
        conditional_variance = omega + alpha * value * value + beta * conditional_variance

    result = math.fsum(terms)
    return result if math.isfinite(result) else math.inf


def _nelder_mead(
    objective,
    initial: Sequence[float],
    *,
    max_iterations: int = DEFAULT_GARCH_MAX_ITERATIONS,
) -> tuple[list[float], float, int, bool, float, Optional[float]]:
    """Minimize a two-parameter objective without external dependencies."""
    simplex = [
        [float(initial[0]), float(initial[1])],
        [float(initial[0]) + 0.25, float(initial[1])],
        [float(initial[0]), float(initial[1]) + 0.25],
    ]
    values = [objective(point) for point in simplex]
    converged = False
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        order = sorted(range(3), key=lambda index: values[index])
        simplex = [simplex[index] for index in order]
        values = [values[index] for index in order]

        coordinate_spread = max(
            max(
                abs(simplex[index][axis] - simplex[0][axis])
                for index in range(1, 3)
            )
            for axis in range(2)
        )
        objective_spread = values[-1] - values[0]
        if (
            coordinate_spread <= _OPTIMIZER_COORDINATE_TOLERANCE
            and objective_spread <= _OPTIMIZER_OBJECTIVE_TOLERANCE * len(values)
        ):
            converged = True
            break

        centroid = [
            (simplex[0][axis] + simplex[1][axis]) / 2.0
            for axis in range(2)
        ]
        worst = simplex[2]
        reflected = [
            centroid[axis] + (centroid[axis] - worst[axis])
            for axis in range(2)
        ]
        reflected_value = objective(reflected)

        if values[0] <= reflected_value < values[1]:
            simplex[2], values[2] = reflected, reflected_value
            continue

        if reflected_value < values[0]:
            expanded = [
                centroid[axis] + 2.0 * (reflected[axis] - centroid[axis])
                for axis in range(2)
            ]
            expanded_value = objective(expanded)
            if expanded_value < reflected_value:
                simplex[2], values[2] = expanded, expanded_value
            else:
                simplex[2], values[2] = reflected, reflected_value
            continue

        if reflected_value < values[2]:
            contracted = [
                centroid[axis] + 0.5 * (reflected[axis] - centroid[axis])
                for axis in range(2)
            ]
            contracted_value = objective(contracted)
            if contracted_value <= reflected_value:
                simplex[2], values[2] = contracted, contracted_value
                continue
        else:
            contracted = [
                centroid[axis] + 0.5 * (worst[axis] - centroid[axis])
                for axis in range(2)
            ]
            contracted_value = objective(contracted)
            if contracted_value < values[2]:
                simplex[2], values[2] = contracted, contracted_value
                continue

        best = simplex[0]
        for index in (1, 2):
            simplex[index] = [
                best[axis] + 0.5 * (simplex[index][axis] - best[axis])
                for axis in range(2)
            ]
            values[index] = objective(simplex[index])

    best_index = min(range(3), key=lambda index: values[index])
    best_point = simplex[best_index]
    coordinate_spread = max(
        abs(simplex[index][axis] - best_point[axis])
        for index in range(3)
        for axis in range(2)
    )
    objective_spread = (
        max(values) - min(values)
        if all(math.isfinite(value) for value in values)
        else None
    )
    # The final simplex update may satisfy the tolerances on the last allowed
    # iteration. Check that final state before declaring iteration exhaustion.
    if (
        not converged
        and objective_spread is not None
        and coordinate_spread <= _OPTIMIZER_COORDINATE_TOLERANCE
        and objective_spread <= _OPTIMIZER_OBJECTIVE_TOLERANCE * len(values)
    ):
        converged = True
    return (
        best_point, values[best_index], iterations, converged,
        coordinate_spread, objective_spread,
    )


def fit_garch11(
    returns: Sequence[Any],
    *,
    minimum_observations: int = DEFAULT_GARCH_MIN_OBSERVATIONS,
    maximum_estimation_observations: int = DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
) -> dict[str, Any]:
    """Fit a stationary, variance-targeted GARCH(1,1) model by Gaussian QML.

    The conditional mean is the estimation-window sample mean. The
    unconditional variance is targeted to the estimation-window population
    variance, so omega equals (1 - alpha - beta) times that variance. Alpha
    and beta are strictly positive and persistence is constrained below one.
    """
    minimum = _positive_int("minimum_observations", minimum_observations, 500, 1000)
    maximum = _positive_int(
        "maximum_estimation_observations",
        maximum_estimation_observations,
        minimum,
        1000,
    )
    if not isinstance(returns, Sequence) or isinstance(returns, (str, bytes, bytearray)):
        raise ValueError("returns must be a finite numeric sequence")

    values = [_finite(value) for value in returns]
    if any(value is None for value in values):
        raise ValueError("returns must contain only finite numeric values")
    values = [float(value) for value in values]
    source_count = len(values)
    values = values[-maximum:]
    count = len(values)
    base = {
        "source_return_count": source_count,
        "estimation_sample_count": count,
        "minimum_observations": minimum,
        "maximum_estimation_observations": maximum,
        "estimation_window": "latest completed daily log returns",
        "optimizer": "deterministic two-parameter Nelder-Mead Gaussian quasi-maximum likelihood",
        "forecast_variance": None,
        "forecast_volatility": None,
        "parameters": None,
        "optimizer_iterations": 0,
        "optimizer_evaluations": 0,
        "optimizer_converged": None,
        "optimizer_iteration_limit": DEFAULT_GARCH_MAX_ITERATIONS,
        "optimizer_coordinate_tolerance": _OPTIMIZER_COORDINATE_TOLERANCE,
        "optimizer_objective_tolerance": _OPTIMIZER_OBJECTIVE_TOLERANCE * 3,
        "optimizer_final_coordinate_spread": None,
        "optimizer_final_objective_spread": None,
        "residual_diagnostics": None,
    }
    if count < minimum:
        return {"status": "insufficient_training_history", **base}

    mean_return = statistics.fmean(values)
    residuals = [value - mean_return for value in values]
    variance_target = math.fsum(value * value for value in residuals) / count
    if not math.isfinite(variance_target) or variance_target <= 1e-18:
        return {"status": "degenerate_return_variance", **base}

    scale = math.sqrt(variance_target)
    standardized = [value / scale for value in residuals]
    initial = [
        _logit(
            (0.96 - _PERSISTENCE_MIN)
            / (_PERSISTENCE_MAX - _PERSISTENCE_MIN)
        ),
        _logit(
            (0.08 - _SHOCK_SHARE_MIN)
            / (_SHOCK_SHARE_MAX - _SHOCK_SHARE_MIN)
        ),
    ]
    objective_evaluations = 0

    def objective_function(candidate: Sequence[float]) -> float:
        nonlocal objective_evaluations
        objective_evaluations += 1
        return _negative_log_likelihood(standardized, candidate)

    (
        point, objective, iterations, converged,
        final_coordinate_spread, final_objective_spread,
    ) = _nelder_mead(objective_function, initial)
    optimizer_diagnostics = {
        "optimizer_iterations": iterations,
        "optimizer_evaluations": objective_evaluations,
        "optimizer_converged": converged,
        "optimizer_final_coordinate_spread": final_coordinate_spread,
        "optimizer_final_objective_spread": final_objective_spread,
        "optimizer_final_spreads_within_tolerance": (
            final_coordinate_spread <= _OPTIMIZER_COORDINATE_TOLERANCE
            and final_objective_spread is not None
            and final_objective_spread <= _OPTIMIZER_OBJECTIVE_TOLERANCE * 3
        ),
    }
    if not math.isfinite(objective):
        return {
            "status": "optimizer_failed",
            **base,
            **optimizer_diagnostics,
        }
    if not converged:
        return {
            "status": "optimizer_not_converged",
            **base,
            **optimizer_diagnostics,
        }

    omega_standardized, alpha, beta, persistence = _decode_parameters(point)
    omega = omega_standardized * variance_target
    long_run_variance = variance_target
    conditional_variance = statistics.fmean(
        value * value for value in standardized[: min(22, count)]
    )
    standardized_innovations = []
    for value in standardized:
        standardized_innovations.append(
            value / math.sqrt(conditional_variance)
        )
        conditional_variance = (
            omega_standardized
            + alpha * value * value
            + beta * conditional_variance
        )
    residual_diagnostics = diagnose_standardized_residuals(
        standardized_innovations
    )
    next_variance = conditional_variance * variance_target
    log_likelihood = -0.5 * (
        count * math.log(2.0 * math.pi)
        + objective
        + count * math.log(variance_target)
    )

    if (
        not all(math.isfinite(value) for value in (
            omega,
            alpha,
            beta,
            persistence,
            next_variance,
            long_run_variance,
            log_likelihood,
        ))
        or omega <= 0.0
        or alpha <= 0.0
        or beta <= 0.0
        or persistence <= 0.0
        or persistence >= 1.0
        or next_variance <= 0.0
    ):
        return {
            "status": "invalid_fitted_parameters",
            **base,
            **{**optimizer_diagnostics, "optimizer_converged": True},
        }

    parameters = {
        "omega_daily_variance": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "long_run_daily_variance": long_run_variance,
    }
    return {
        "status": "available",
        **base,
        **{**optimizer_diagnostics, "optimizer_converged": True},
        "residual_diagnostics": residual_diagnostics,
        "mean_daily_return": mean_return,
        "variance_target_daily": variance_target,
        "omega_daily_variance": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "long_run_daily_variance": long_run_variance,
        "one_step_conditional_daily_variance": next_variance,
        "parameters": parameters,
        "log_likelihood": log_likelihood,
        "stationarity": "alpha + beta is constrained below 0.995",
    }


def forecast_garch11(
    fitted: Mapping[str, Any],
    horizon_sessions: int,
    *,
    annualization_factor: float = 252.0,
) -> dict[str, Any]:
    """Aggregate expected daily GARCH variances across an exact session horizon."""
    if not isinstance(fitted, Mapping):
        raise ValueError("fitted must be a mapping")
    horizon = _positive_int("horizon_sessions", horizon_sessions, 1, 10000)
    annualization = _finite(annualization_factor)
    if annualization is None or annualization <= 0.0:
        raise ValueError("annualization_factor must be finite and positive")
    if fitted.get("status") != "available":
        return {
            **dict(fitted),
            "forecast_horizon_sessions": horizon,
            "annualization_factor": annualization,
            "forecast_variance": None,
            "forecast_volatility": None,
        }

    omega = _finite(fitted.get("omega_daily_variance"))
    persistence = _finite(fitted.get("persistence"))
    long_run = _finite(fitted.get("long_run_daily_variance"))
    current = _finite(fitted.get("one_step_conditional_daily_variance"))
    if (
        omega is None
        or omega <= 0.0
        or persistence is None
        or not 0.0 < persistence < 1.0
        or long_run is None
        or long_run <= 0.0
        or current is None
        or current <= 0.0
    ):
        return {
            **dict(fitted),
            "status": "invalid_fitted_parameters",
            "forecast_horizon_sessions": horizon,
            "annualization_factor": annualization,
            "forecast_variance": None,
            "forecast_volatility": None,
        }

    expected_daily_variances = []
    for _ in range(horizon):
        expected_daily_variances.append(current)
        current = omega + persistence * current
    average_daily_variance = math.fsum(expected_daily_variances) / horizon
    annualized_variance = average_daily_variance * annualization
    if not math.isfinite(annualized_variance) or annualized_variance <= 0.0:
        return {
            **dict(fitted),
            "status": "invalid_forecast_variance",
            "forecast_horizon_sessions": horizon,
            "annualization_factor": annualization,
            "forecast_variance": None,
            "forecast_volatility": None,
        }

    return {
        **dict(fitted),
        "status": "available",
        "forecast_horizon_sessions": horizon,
        "annualization_factor": annualization,
        "expected_daily_variance_mean": average_daily_variance,
        "forecast_variance": annualized_variance,
        "forecast_volatility": math.sqrt(annualized_variance),
        "forecast_aggregation": (
            "Annualized forecast variance is 252 times the average expected "
            "daily conditional variance across the exact target horizon."
        ),
    }
