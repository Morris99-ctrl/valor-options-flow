"""Reusable quantitative models for options analytics."""

from packages.quant.bsm import calculate_greeks, implied_volatility, price_option
from packages.quant.vol_surface import build_implied_volatility_surface
from packages.quant.surface_diagnostics import analyze_surface_static_arbitrage
from packages.quant.vol_history import build_contract_iv_history, build_historical_volatility_intelligence
from packages.quant.realized_vol import build_iv_realized_outcomes, build_iv_rv_comparison, build_realized_volatility
from packages.quant.vol_evaluation import build_iv_realized_evaluation, build_trailing_volatility_baselines
from packages.quant.vol_inference import build_statistical_volatility_inference
from packages.quant.vol_models import build_walk_forward_volatility_models, build_model_forecast_evaluation
from packages.quant.vol_garch import fit_garch11, forecast_garch11
from packages.quant.vol_gjr_garch import fit_gjr_garch11, forecast_gjr_garch11
from packages.quant.vol_simulation import simulate_garch11, simulate_gjr_garch11

__all__ = ["calculate_greeks", "implied_volatility", "price_option", "build_implied_volatility_surface", "analyze_surface_static_arbitrage", "build_contract_iv_history", "build_historical_volatility_intelligence", "build_realized_volatility", "build_iv_rv_comparison", "build_iv_realized_outcomes", "build_iv_realized_evaluation", "build_trailing_volatility_baselines", "build_statistical_volatility_inference", "build_walk_forward_volatility_models", "build_model_forecast_evaluation", "fit_garch11", "forecast_garch11", "fit_gjr_garch11", "forecast_gjr_garch11", "simulate_garch11", "simulate_gjr_garch11"]

from packages.quant.vol_calibration import (
    run_volatility_calibration_benchmark,
    simulate_predictive_realized_variance,
)

__all__.extend([
    "run_volatility_calibration_benchmark",
    "simulate_predictive_realized_variance",
])


from packages.quant.vol_parameter_uncertainty import run_parameter_uncertainty_benchmark

__all__.append("run_parameter_uncertainty_benchmark")
