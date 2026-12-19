"""Variance-targeted asymmetric GJR-GARCH(1,1) estimation and forecasting."""

import math
import statistics
from typing import Any, Mapping, Optional, Sequence

from packages.quant.vol_residuals import diagnose_standardized_residuals
from packages.quant.vol_garch import (
    DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    DEFAULT_GARCH_MIN_OBSERVATIONS,
    _finite,
    _logit,
    _positive_int,
    _sigmoid,
)


DEFAULT_GJR_GARCH_MIN_OBSERVATIONS = DEFAULT_GARCH_MIN_OBSERVATIONS
DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS = DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS
DEFAULT_GJR_GARCH_MAX_ITERATIONS = 200
_PERSISTENCE_MIN = 0.01
_PERSISTENCE_MAX = 0.995
_COMPONENT_MIN = 0.001
_COMPONENT_MAX = 0.90
_OPTIMIZER_COORDINATE_TOLERANCE = 1e-5
_OPTIMIZER_OBJECTIVE_TOLERANCE = 1e-9


def _decode_parameters(point: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Map unconstrained optimizer coordinates to a stationary GJR parameter set."""
    persistence = _PERSISTENCE_MIN + (
        _PERSISTENCE_MAX - _PERSISTENCE_MIN
    ) * _sigmoid(point[0])
    alpha_share = _COMPONENT_MIN + (
        _COMPONENT_MAX - _COMPONENT_MIN
    ) * _sigmoid(point[1])
    leverage_fraction = _COMPONENT_MIN + (
        _COMPONENT_MAX - _COMPONENT_MIN
    ) * _sigmoid(point[2])
    half_leverage_share = (1.0 - alpha_share) * leverage_fraction
    beta_share = (1.0 - alpha_share) * (1.0 - leverage_fraction)
    alpha = persistence * alpha_share
    gamma = 2.0 * persistence * half_leverage_share
    beta = persistence * beta_share
    omega = 1.0 - persistence
    return omega, alpha, gamma, beta, persistence


def _negative_log_likelihood(
    standardized_returns: Sequence[float],
    point: Sequence[float],
) -> float:
    omega, alpha, gamma, beta, _ = _decode_parameters(point)
    backcast = statistics.fmean(
        value * value for value in standardized_returns[: min(22, len(standardized_returns))]
    )
    if not math.isfinite(backcast) or backcast <= 1e-12:
        return math.inf

    conditional_variance = backcast
    terms = []
    for value in standardized_returns:
        if not math.isfinite(conditional_variance) or conditional_variance <= 1e-12:
            return math.inf
        squared = value * value
        term = math.log(conditional_variance) + squared / conditional_variance
        if not math.isfinite(term):
            return math.inf
        terms.append(term)
        negative_shock = squared if value < 0.0 else 0.0
        conditional_variance = (
            omega + alpha * squared + gamma * negative_shock
            + beta * conditional_variance
        )
    result = math.fsum(terms)
    return result if math.isfinite(result) else math.inf


def _nelder_mead(
    objective,
    initial: Sequence[float],
    *,
    max_iterations: int = DEFAULT_GJR_GARCH_MAX_ITERATIONS,
) -> tuple[list[float], float, int, bool, float, Optional[float]]:
    """Deterministic dimension-generic Nelder-Mead minimization."""
    dimensions = len(initial)
    if dimensions < 1:
        raise ValueError("optimizer requires at least one dimension")
    simplex = [list(float(value) for value in initial)]
    for axis in range(dimensions):
        point = list(float(value) for value in initial)
        point[axis] += 0.25
        simplex.append(point)
    values = [objective(point) for point in simplex]
    converged = False
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        order = sorted(range(dimensions + 1), key=lambda index: values[index])
        simplex = [simplex[index] for index in order]
        values = [values[index] for index in order]

        coordinate_spread = max(
            abs(simplex[index][axis] - simplex[0][axis])
            for index in range(1, dimensions + 1)
            for axis in range(dimensions)
        )
        objective_spread = values[-1] - values[0]
        if (
            math.isfinite(objective_spread)
            and coordinate_spread <= _OPTIMIZER_COORDINATE_TOLERANCE
            and objective_spread <= _OPTIMIZER_OBJECTIVE_TOLERANCE * len(values)
        ):
            converged = True
            break

        centroid = [
            math.fsum(simplex[index][axis] for index in range(dimensions)) / dimensions
            for axis in range(dimensions)
        ]
        worst = simplex[-1]
        reflected = [
            centroid[axis] + (centroid[axis] - worst[axis])
            for axis in range(dimensions)
        ]
        reflected_value = objective(reflected)

        if values[0] <= reflected_value < values[-2]:
            simplex[-1], values[-1] = reflected, reflected_value
            continue

        if reflected_value < values[0]:
            expanded = [
                centroid[axis] + 2.0 * (reflected[axis] - centroid[axis])
                for axis in range(dimensions)
            ]
            expanded_value = objective(expanded)
            if expanded_value < reflected_value:
                simplex[-1], values[-1] = expanded, expanded_value
            else:
                simplex[-1], values[-1] = reflected, reflected_value
            continue

        if reflected_value < values[-1]:
            contracted = [
                centroid[axis] + 0.5 * (reflected[axis] - centroid[axis])
                for axis in range(dimensions)
            ]
            contracted_value = objective(contracted)
            if contracted_value <= reflected_value:
                simplex[-1], values[-1] = contracted, contracted_value
                continue
        else:
            contracted = [
                centroid[axis] + 0.5 * (worst[axis] - centroid[axis])
                for axis in range(dimensions)
            ]
            contracted_value = objective(contracted)
            if contracted_value < values[-1]:
                simplex[-1], values[-1] = contracted, contracted_value
                continue

        best = simplex[0]
        for index in range(1, dimensions + 1):
            simplex[index] = [
                best[axis] + 0.5 * (simplex[index][axis] - best[axis])
                for axis in range(dimensions)
            ]
            values[index] = objective(simplex[index])

    best_index = min(range(dimensions + 1), key=lambda index: values[index])
    best_point = simplex[best_index]
    coordinate_spread = max(
        abs(simplex[index][axis] - best_point[axis])
        for index in range(dimensions + 1)
        for axis in range(dimensions)
    )
    objective_spread = (
        max(values) - min(values)
        if all(math.isfinite(value) for value in values)
        else None
    )
    # The final simplex update can satisfy the tolerances on the last allowed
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



_INITIALIZATION_LEVERAGE_FRACTIONS = {
    "baseline": 0.06,
    "low_leverage": 0.02,
    "high_leverage": 0.16,
}


def _initial_point(optimizer_initialization: str) -> list[float]:
    """Return a deterministic optimizer start in unconstrained coordinates."""
    if not isinstance(optimizer_initialization, str):
        raise ValueError("optimizer_initialization must be a supported string")
    leverage_fraction = _INITIALIZATION_LEVERAGE_FRACTIONS.get(optimizer_initialization)
    if leverage_fraction is None:
        raise ValueError(
            "optimizer_initialization must be one of: baseline, low_leverage, high_leverage"
        )
    persistence = 0.96
    alpha_share = 0.06
    return [
        _logit((persistence - _PERSISTENCE_MIN) / (_PERSISTENCE_MAX - _PERSISTENCE_MIN)),
        _logit((alpha_share - _COMPONENT_MIN) / (_COMPONENT_MAX - _COMPONENT_MIN)),
        _logit((leverage_fraction - _COMPONENT_MIN) / (_COMPONENT_MAX - _COMPONENT_MIN)),
    ]


def fit_gjr_garch11(
    returns: Sequence[Any],
    *,
    minimum_observations: int = DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
    maximum_estimation_observations: int = DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    optimizer_initialization: str = "baseline",
) -> dict[str, Any]:
    """Fit variance-targeted GJR-GARCH(1,1) by Gaussian quasi-maximum likelihood.

    The conditional variance is omega + alpha*epsilon^2 +
    gamma*I(epsilon<0)*epsilon^2 + beta*previous_variance. Variance targeting
    uses omega = (1 - alpha - beta - gamma/2) times the sample variance,
    assuming symmetric standardized innovations for the unconditional moment.
    """
    minimum = _positive_int(
        "minimum_observations", minimum_observations,
        DEFAULT_GJR_GARCH_MIN_OBSERVATIONS,
        DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    )
    maximum = _positive_int(
        "maximum_estimation_observations", maximum_estimation_observations,
        minimum, DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
    )
    initial = _initial_point(optimizer_initialization)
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
        "optimizer": "deterministic three-parameter Nelder-Mead Gaussian quasi-maximum likelihood",
        "optimizer_initialization": optimizer_initialization,
        "forecast_variance": None,
        "forecast_volatility": None,
        "parameters": None,
        "optimizer_iterations": 0,
        "optimizer_evaluations": 0,
        "optimizer_converged": None,
        "optimizer_iteration_limit": DEFAULT_GJR_GARCH_MAX_ITERATIONS,
        "optimizer_coordinate_tolerance": _OPTIMIZER_COORDINATE_TOLERANCE,
        "optimizer_objective_tolerance": (
            _OPTIMIZER_OBJECTIVE_TOLERANCE * 4
        ),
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
            and final_objective_spread <= _OPTIMIZER_OBJECTIVE_TOLERANCE * 4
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

    omega_standardized, alpha, gamma, beta, persistence = _decode_parameters(point)
    omega = omega_standardized * variance_target
    conditional_variance = statistics.fmean(
        value * value for value in standardized[: min(22, count)]
    )
    standardized_innovations = []
    for value in standardized:
        squared = value * value
        standardized_innovations.append(
            value / math.sqrt(conditional_variance)
        )
        conditional_variance = (
            omega_standardized + alpha * squared
            + gamma * (squared if value < 0.0 else 0.0)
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
    long_run_variance = variance_target

    if (
        not all(math.isfinite(value) for value in (
            omega, alpha, gamma, beta, persistence, next_variance,
            long_run_variance, log_likelihood,
        ))
        or omega <= 0.0 or alpha <= 0.0 or gamma <= 0.0 or beta <= 0.0
        or persistence <= 0.0 or persistence >= 1.0 or next_variance <= 0.0
        or abs(persistence - (alpha + beta + 0.5 * gamma)) > 1e-10
    ):
        return {
            "status": "invalid_fitted_parameters",
            **base,
            **{**optimizer_diagnostics, "optimizer_converged": True},
        }

    parameters = {
        "omega_daily_variance": omega,
        "alpha": alpha,
        "gamma": gamma,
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
        "gamma": gamma,
        "beta": beta,
        "persistence": persistence,
        "long_run_daily_variance": long_run_variance,
        "one_step_conditional_daily_variance": next_variance,
        "parameters": parameters,
        "log_likelihood": log_likelihood,
        "stationarity": "alpha + beta + gamma / 2 is constrained below 0.995",
        "variance_target_assumption": (
            "Symmetric standardized innovations imply E[I(z<0) z^2] = 0.5."
        ),
        "negative_shock_response": (
            "A negative innovation contributes (alpha + gamma) times its squared size; "
            "a positive innovation contributes alpha times its squared size."
        ),
    }


def forecast_gjr_garch11(
    fitted: Mapping[str, Any],
    horizon_sessions: int,
    *,
    annualization_factor: float = 252.0,
) -> dict[str, Any]:
    """Forecast the average expected daily variance over an exact session horizon."""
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
    alpha = _finite(fitted.get("alpha"))
    gamma = _finite(fitted.get("gamma"))
    beta = _finite(fitted.get("beta"))
    persistence = _finite(fitted.get("persistence"))
    long_run = _finite(fitted.get("long_run_daily_variance"))
    current = _finite(fitted.get("one_step_conditional_daily_variance"))
    expected_persistence = (
        alpha + beta + 0.5 * gamma
        if alpha is not None and beta is not None and gamma is not None
        else None
    )
    if (
        omega is None or omega <= 0.0
        or alpha is None or alpha <= 0.0
        or gamma is None or gamma <= 0.0
        or beta is None or beta <= 0.0
        or persistence is None or not 0.0 < persistence < _PERSISTENCE_MAX
        or expected_persistence is None
        or abs(expected_persistence - persistence) > 1e-10
        or long_run is None or long_run <= 0.0
        or abs(omega - (1.0 - persistence) * long_run) > 1e-10 * max(omega, long_run, 1e-300)
        or current is None or current <= 0.0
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
        # Under symmetric innovations, the expected negative-shock contribution
        # is gamma / 2 times the next expected conditional variance.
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
            "Annualized forecast variance is 252 times the average expected daily "
            "conditional variance across the exact target horizon. Future expected "
            "leverage contributions use symmetric standardized innovations."
        ),
    }
