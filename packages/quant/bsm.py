"""Black Scholes Merton pricing and sensitivity calculations.

Conventions
-----------
* Time to expiry is expressed in years. The caller chooses the day-count
  convention when converting calendar time to years.
* Volatility, risk-free rate, and dividend yield are decimal annual rates.
* Vega and rho are derivatives per 1.00 absolute change in volatility/rate.
* Theta is the derivative for one calendar year passing, not per day.
* Vanna is the derivative of delta with respect to volatility.
* Charm is the derivative of delta with respect to calendar time passing.

This module prices European vanilla options with continuous dividend yield.
It does not model early exercise, discrete dividends, discrete borrow costs,
or market microstructure.
"""

import math
from typing import Dict


_SQRT_2 = math.sqrt(2.0)
_SQRT_2_PI = math.sqrt(2.0 * math.pi)


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _option_kind(option_type: str) -> str:
    if not isinstance(option_type, str):
        raise ValueError("option_type must be CALL, PUT, C, or P")
    kind = option_type.strip().upper()
    if kind in {"CALL", "C"}:
        return "CALL"
    if kind in {"PUT", "P"}:
        return "PUT"
    raise ValueError("option_type must be CALL, PUT, C, or P")


def _validated_inputs(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    *,
    allow_zero_volatility: bool,
):
    values = {
        "spot": _finite_float("spot", spot),
        "strike": _finite_float("strike", strike),
        "time_to_expiry_years": _finite_float(
            "time_to_expiry_years", time_to_expiry_years
        ),
        "volatility": _finite_float("volatility", volatility),
        "risk_free_rate": _finite_float("risk_free_rate", risk_free_rate),
        "dividend_yield": _finite_float("dividend_yield", dividend_yield),
    }
    if values["spot"] <= 0.0:
        raise ValueError("spot must be positive")
    if values["strike"] <= 0.0:
        raise ValueError("strike must be positive")
    if values["time_to_expiry_years"] <= 0.0:
        raise ValueError("time_to_expiry_years must be positive")
    if values["volatility"] < 0.0:
        raise ValueError("volatility cannot be negative")
    if not allow_zero_volatility and values["volatility"] == 0.0:
        raise ValueError("volatility must be positive for Greek calculations")
    return values


def _discount_factors(risk_free_rate: float, dividend_yield: float, time: float):
    try:
        discount_r = math.exp(-risk_free_rate * time)
        discount_q = math.exp(-dividend_yield * time)
    except OverflowError as exc:
        raise ValueError("discount factor overflow for supplied rates and expiry") from exc
    if not math.isfinite(discount_r) or not math.isfinite(discount_q):
        raise ValueError("discount factors must be finite")
    return discount_r, discount_q


def _normal_cdf(value: float) -> float:
    return 0.5 * math.erfc(-value / _SQRT_2)


def _normal_pdf(value: float) -> float:
    return math.exp(-0.5 * value * value) / _SQRT_2_PI


def _d1_d2(
    spot: float,
    strike: float,
    time: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
):
    root_time = math.sqrt(time)
    sigma_root_time = volatility * root_time
    d1 = (
        math.log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility * volatility
        ) * time
    ) / sigma_root_time
    return d1, d1 - sigma_root_time, root_time


def price_option(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    option_type: str,
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    """Return a European call or put value under Black Scholes Merton.

    The volatility and rates are decimals. A volatility of 0.20 means 20%.
    At zero volatility the function returns the discounted deterministic
    payoff limit. Greek calculations require strictly positive volatility.
    """
    kind = _option_kind(option_type)
    inputs = _validated_inputs(
        spot,
        strike,
        time_to_expiry_years,
        volatility,
        risk_free_rate,
        dividend_yield,
        allow_zero_volatility=True,
    )
    s = inputs["spot"]
    k = inputs["strike"]
    time = inputs["time_to_expiry_years"]
    sigma = inputs["volatility"]
    rate = inputs["risk_free_rate"]
    div_yield = inputs["dividend_yield"]
    discount_r, discount_q = _discount_factors(rate, div_yield, time)

    if sigma == 0.0:
        forward_intrinsic = s * discount_q - k * discount_r
        return max(forward_intrinsic, 0.0) if kind == "CALL" else max(
            -forward_intrinsic, 0.0
        )

    d1, d2, _ = _d1_d2(s, k, time, sigma, rate, div_yield)
    if kind == "CALL":
        value = (
            s * discount_q * _normal_cdf(d1)
            - k * discount_r * _normal_cdf(d2)
        )
    else:
        value = (
            k * discount_r * _normal_cdf(-d2)
            - s * discount_q * _normal_cdf(-d1)
        )
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("calculated option price is not finite and non-negative")
    return value


def calculate_greeks(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    volatility: float,
    option_type: str,
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> Dict[str, float]:
    """Return BSM price sensitivities for a European call or put.

    Vega is per 1.00 volatility change, rho is per 1.00 rate change, and
    theta is per year of calendar time passing. Vanna and charm use the
    conventions documented in this module's docstring.
    """
    kind = _option_kind(option_type)
    inputs = _validated_inputs(
        spot,
        strike,
        time_to_expiry_years,
        volatility,
        risk_free_rate,
        dividend_yield,
        allow_zero_volatility=False,
    )
    s = inputs["spot"]
    k = inputs["strike"]
    time = inputs["time_to_expiry_years"]
    sigma = inputs["volatility"]
    rate = inputs["risk_free_rate"]
    div_yield = inputs["dividend_yield"]
    discount_r, discount_q = _discount_factors(rate, div_yield, time)
    d1, d2, root_time = _d1_d2(s, k, time, sigma, rate, div_yield)
    pdf = _normal_pdf(d1)
    n_d1 = _normal_cdf(d1)
    n_d2 = _normal_cdf(d2)

    gamma = discount_q * pdf / (s * sigma * root_time)
    vega = s * discount_q * pdf * root_time
    common_theta = -(s * discount_q * pdf * sigma) / (2.0 * root_time)
    common_charm = -(
        discount_q
        * pdf
        * (2.0 * (rate - div_yield) * time - d2 * sigma * root_time)
        / (2.0 * time * sigma * root_time)
    )
    vanna = -discount_q * pdf * d2 / sigma

    if kind == "CALL":
        price = price_option(s, k, time, sigma, "CALL", rate, div_yield)
        delta = discount_q * n_d1
        theta = (
            common_theta
            - rate * k * discount_r * n_d2
            + div_yield * s * discount_q * n_d1
        )
        rho = k * time * discount_r * n_d2
        charm = common_charm + div_yield * discount_q * n_d1
    else:
        price = price_option(s, k, time, sigma, "PUT", rate, div_yield)
        delta = discount_q * (n_d1 - 1.0)
        theta = (
            common_theta
            + rate * k * discount_r * _normal_cdf(-d2)
            - div_yield * s * discount_q * _normal_cdf(-d1)
        )
        rho = -k * time * discount_r * _normal_cdf(-d2)
        charm = common_charm - div_yield * discount_q * _normal_cdf(-d1)

    result = {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "vanna": vanna,
        "charm": charm,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("calculated Greeks must all be finite")
    return result


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    option_type: str,
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
    *,
    price_tolerance: float = 1e-10,
    volatility_tolerance: float = 1e-10,
    max_iterations: int = 200,
    max_volatility: float = 16.0,
) -> float:
    """Invert a European option price to implied volatility.

    Uses a bracketed bisection solver. It does not depend on vega being large,
    so it remains stable for deep ITM/OTM contracts where Newton steps can
    become unreliable. Returns 0.0 at the theoretical lower price bound.
    Prices at the theoretical upper bound have no finite implied volatility.
    """
    kind = _option_kind(option_type)
    s = _finite_float("spot", spot)
    k = _finite_float("strike", strike)
    time = _finite_float("time_to_expiry_years", time_to_expiry_years)
    rate = _finite_float("risk_free_rate", risk_free_rate)
    div_yield = _finite_float("dividend_yield", dividend_yield)
    price = _finite_float("market_price", market_price)
    price_tol = _finite_float("price_tolerance", price_tolerance)
    vol_tol = _finite_float("volatility_tolerance", volatility_tolerance)
    max_vol = _finite_float("max_volatility", max_volatility)

    if s <= 0.0 or k <= 0.0:
        raise ValueError("spot and strike must be positive")
    if time <= 0.0:
        raise ValueError("time_to_expiry_years must be positive")
    if price < 0.0:
        raise ValueError("market_price cannot be negative")
    if price_tol <= 0.0 or vol_tol <= 0.0 or max_vol <= 0.0:
        raise ValueError("solver tolerances and max_volatility must be positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise ValueError("max_iterations must be a positive integer")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")

    discount_r, discount_q = _discount_factors(rate, div_yield, time)
    if kind == "CALL":
        lower_bound = max(s * discount_q - k * discount_r, 0.0)
        upper_bound = s * discount_q
    else:
        lower_bound = max(k * discount_r - s * discount_q, 0.0)
        upper_bound = k * discount_r

    if price < lower_bound - price_tol or price > upper_bound + price_tol:
        raise ValueError("market_price violates European option no-arbitrage bounds")
    if price <= lower_bound + price_tol:
        return 0.0
    if price >= upper_bound - price_tol:
        raise ValueError("market_price is at the upper bound; no finite implied volatility exists")

    low = 0.0
    high = min(0.5, max_vol)

    def model_price(vol: float) -> float:
        return price_option(
            s, k, time, vol, kind, risk_free_rate=rate, dividend_yield=div_yield
        )

    high_price = model_price(high)
    while high_price < price and high < max_vol:
        high = min(high * 2.0, max_vol)
        high_price = model_price(high)

    if high_price < price - price_tol:
        raise ValueError(
            "implied volatility exceeds max_volatility; no solution was bracketed"
        )

    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        middle_price = model_price(middle)
        if abs(middle_price - price) <= price_tol:
            return middle
        if middle_price < price:
            low = middle
        else:
            high = middle
        if high - low <= vol_tol:
            return 0.5 * (low + high)

    raise RuntimeError("implied volatility solver did not converge")
