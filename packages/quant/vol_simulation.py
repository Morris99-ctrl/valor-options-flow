"""Seeded Gaussian GARCH-family simulation paths."""

import math
import random
from typing import Any


_MAX_OBSERVATIONS = 1_000_000
_MAX_BURN_IN = 1_000_000
_MAX_SEED = (2 ** 63) - 1


def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _simulate_path(
    *, model: str, observation_count: int, seed: int,
    alpha: float, beta: float, gamma: float,
    long_run_variance: float, mean_return: float, burn_in: int,
) -> dict[str, Any]:
    count = _bounded_int("observation_count", observation_count, 1, _MAX_OBSERVATIONS)
    seed_value = _bounded_int("seed", seed, 0, _MAX_SEED)
    burn = _bounded_int("burn_in", burn_in, 0, _MAX_BURN_IN)
    alpha_value = _finite_float("alpha", alpha)
    beta_value = _finite_float("beta", beta)
    gamma_value = _finite_float("gamma", gamma)
    variance_value = _finite_float("long_run_variance", long_run_variance)
    mean_value = _finite_float("mean_return", mean_return)

    if alpha_value <= 0.0 or beta_value <= 0.0 or gamma_value < 0.0:
        raise ValueError("ARCH, GARCH, and leverage coefficients are outside their valid domain")
    if variance_value <= 0.0:
        raise ValueError("long_run_variance must be positive")
    if model == "garch11" and gamma_value != 0.0:
        raise ValueError("symmetric GARCH simulation requires gamma equal to zero")
    if model == "gjr_garch11" and gamma_value <= 0.0:
        raise ValueError("GJR-GARCH simulation requires a positive gamma")
    persistence = alpha_value + beta_value + 0.5 * gamma_value
    if not 0.0 < persistence < 0.995:
        raise ValueError("alpha + beta + gamma / 2 must be strictly between 0 and 0.995")

    omega = (1.0 - persistence) * variance_value
    rng = random.Random(seed_value)
    conditional_variance = variance_value
    returns: list[float] = []
    variances: list[float] = []
    innovations: list[float] = []

    for _ in range(burn + count):
        if not math.isfinite(conditional_variance) or conditional_variance <= 0.0:
            raise ArithmeticError("simulation produced an invalid conditional variance")
        standardized_innovation = rng.gauss(0.0, 1.0)
        innovation = math.sqrt(conditional_variance) * standardized_innovation
        returns.append(mean_value + innovation)
        variances.append(conditional_variance)
        innovations.append(innovation)
        squared_innovation = innovation * innovation
        negative_shock = squared_innovation if innovation < 0.0 else 0.0
        conditional_variance = (
            omega + alpha_value * squared_innovation
            + gamma_value * negative_shock
            + beta_value * conditional_variance
        )

    start = burn
    end = start + count
    return {
        "model": model,
        "seed": seed_value,
        "burn_in_observations": burn,
        "observation_count": count,
        "returns": returns[start:end],
        "conditional_variances": variances[start:end],
        "innovations": innovations[start:end],
        "parameters": {
            "mean_return": mean_value, "omega": omega,
            "alpha": alpha_value, "gamma": gamma_value,
            "beta": beta_value, "persistence": persistence,
            "long_run_variance": variance_value,
        },
        "innovation_distribution": "standard_normal",
        "variance_target_assumption": (
            "Symmetric standardized innovations imply E[I(z < 0) z^2] = 0.5."
            if model == "gjr_garch11"
            else "Gaussian innovations with unit variance."
        ),
    }


def simulate_garch11(
    observation_count: int = 1000, *, seed: int = 20261219,
    alpha: float = 0.08, beta: float = 0.88,
    long_run_variance: float = 0.0001, mean_return: float = 0.0,
    burn_in: int = 1000,
) -> dict[str, Any]:
    """Simulate Gaussian GARCH(1,1) returns and aligned latent variances."""
    return _simulate_path(
        model="garch11", observation_count=observation_count, seed=seed,
        alpha=alpha, beta=beta, gamma=0.0,
        long_run_variance=long_run_variance, mean_return=mean_return,
        burn_in=burn_in,
    )


def simulate_gjr_garch11(
    observation_count: int = 1000, *, seed: int = 20261219,
    alpha: float = 0.05, gamma: float = 0.10, beta: float = 0.85,
    long_run_variance: float = 0.0001, mean_return: float = 0.0,
    burn_in: int = 1000,
) -> dict[str, Any]:
    """Simulate Gaussian GJR-GARCH(1,1) using symmetric-innovation targeting."""
    return _simulate_path(
        model="gjr_garch11", observation_count=observation_count, seed=seed,
        alpha=alpha, beta=beta, gamma=gamma,
        long_run_variance=long_run_variance, mean_return=mean_return,
        burn_in=burn_in,
    )
