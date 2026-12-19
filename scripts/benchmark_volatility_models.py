"""Reproducible performance benchmark for walk-forward volatility forecasts.

Run from the repository root:
    python -m scripts.benchmark_volatility_models --origins 250 --repeat 3
    python -m scripts.benchmark_volatility_models --origins 2000 --repeat 1 --measure-memory --profile-out benchmark-volatility.prof

The synthetic market-session series is a deterministic load fixture, not market
history. Timings are descriptive and are never used as pass/fail CI thresholds.
"""

import argparse
import cProfile
import json
import math
import platform
import pstats
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Mapping

from packages.quant.vol_models import build_walk_forward_volatility_models


BASE_TIMESTAMP_MS = 1_704_067_200_000
DAY_MS = 86_400_000
DEFAULT_HISTORY_PREFIX = 1050
MAX_BENCHMARK_ORIGINS = 2000
MODEL_NAMES = ("ewma", "har_rv", "garch", "gjr_garch")


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def build_synthetic_inputs(
    origin_count: int,
    *,
    horizon: int = 5,
    history_prefix: int = DEFAULT_HISTORY_PREFIX,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build deterministic bars and matured outcomes for a full model-builder run.

    Each forecast origin has at least the configured number of prior daily bars.
    Snapshot receive times sit after the 24-hour bar-completion guard and before
    the next forward anchor. One matured outcome is generated per anchor.
    """
    origins = _bounded_int("origin_count", origin_count, 1, MAX_BENCHMARK_ORIGINS)
    sessions = _bounded_int("horizon", horizon, 2, 252)
    prefix = _bounded_int("history_prefix", history_prefix, 1000, 5000)

    final_end_index = prefix + origins - 1 + 2 + sessions
    bar_count = final_end_index + 1
    bars: list[dict[str, Any]] = []
    close = 100.0

    for index in range(bar_count):
        if index:
            shock = (
                0.0015 * math.sin(index * 0.173)
                + 0.0011 * math.cos(index * 0.037)
                + 0.0007 * math.sin(index * 0.719)
                + 0.0002 * ((index % 9) - 4)
            )
            regime_scale = 1.0 if (index // 120) % 2 == 0 else 1.65
            close *= math.exp(0.00008 + shock * regime_scale)

        opening = close / 1.001
        timestamp = BASE_TIMESTAMP_MS + index * DAY_MS
        bars.append({
            "provider": "benchmark_synthetic",
            "ticker": "BENCH",
            "interval": "1d",
            "timestamp_ms": timestamp,
            "received_timestamp_ms": timestamp + 1000,
            "open": opening,
            "high": max(opening, close) * 1.01,
            "low": min(opening, close) * 0.99,
            "close": close,
            "volume": 100_000 + index,
            "adjustment_basis": "unadjusted",
        })

    outcomes: list[dict[str, Any]] = []
    first_origin = prefix
    for origin_index in range(first_origin, first_origin + origins):
        received = bars[origin_index]["timestamp_ms"] + DAY_MS + DAY_MS // 2
        anchor_index = origin_index + 2
        end_index = anchor_index + sessions
        forward_bars = bars[anchor_index:end_index + 1]
        forward_returns = [
            math.log(forward_bars[offset]["close"] / forward_bars[offset - 1]["close"])
            for offset in range(1, len(forward_bars))
        ]
        realized = statistics.stdev(forward_returns) * math.sqrt(252.0)
        outcomes.append({
            "snapshot_id": f"benchmark-{origin_index:06d}",
            "received_timestamp_ms": received,
            "forward_anchor_timestamp_ms": bars[anchor_index]["timestamp_ms"],
            "forward_end_timestamp_ms": bars[end_index]["timestamp_ms"],
            "target_sessions": sessions,
            "implied_volatility": 0.18 + (origin_index % 29) * 0.0015,
            "realized_volatility": realized,
            "status": "matured",
        })

    return {
        "ticker": "BENCH",
        "provider": "benchmark_synthetic",
        "adjustment_basis": "unadjusted",
        "outcomes": outcomes,
    }, bars


def summarize_model_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact workload and model-availability counts."""
    horizons = result.get("horizons")
    if not isinstance(horizons, list):
        horizons = []

    total_candidates = 0
    total_selected_origins = 0
    forecast_record_count = 0
    model_statuses = {
        name: {
            "available_count": 0,
            "status_counts": {},
            "optimizer_iterations": [],
            "optimizer_evaluations": [],
            "optimizer_diagnostics_by_status": {},
            "residual_diagnostics": {
                "fit_count": 0,
                "sample_count": [],
                "moments": {
                    "mean": [],
                    "variance": [],
                    "skewness": [],
                    "excess_kurtosis": [],
                },
                "ljung_box_standardized": {
                    "q_statistic": [],
                    "p_value": [],
                    "lag_count": [],
                    "p_value_below_0_05_count": 0,
                    "p_value_below_0_01_count": 0,
                },
                "ljung_box_squared": {
                    "q_statistic": [],
                    "p_value": [],
                    "lag_count": [],
                    "p_value_below_0_05_count": 0,
                    "p_value_below_0_01_count": 0,
                },
            },
        }
        for name in MODEL_NAMES
    }

    for horizon_result in horizons:
        if not isinstance(horizon_result, Mapping):
            continue
        total_candidates += int(horizon_result.get("candidate_origin_count", 0) or 0)
        total_selected_origins += int(horizon_result.get("selected_origin_count", 0) or 0)
        records = horizon_result.get("forecast_records")
        if not isinstance(records, list):
            continue
        forecast_record_count += len(records)
        for record in records:
            if not isinstance(record, Mapping):
                continue
            models = record.get("models")
            if not isinstance(models, Mapping):
                continue
            for name in MODEL_NAMES:
                model = models.get(name)
                status = model.get("status", "missing") if isinstance(model, Mapping) else "missing"
                counts = model_statuses[name]["status_counts"]
                counts[status] = counts.get(status, 0) + 1
                if status == "available":
                    model_statuses[name]["available_count"] += 1
                if isinstance(model, Mapping):
                    iterations = model.get("optimizer_iterations")
                    evaluations = model.get("optimizer_evaluations")
                    if isinstance(iterations, int) and not isinstance(iterations, bool) and iterations > 0:
                        model_statuses[name]["optimizer_iterations"].append(iterations)
                    if isinstance(evaluations, int) and not isinstance(evaluations, bool) and evaluations > 0:
                        model_statuses[name]["optimizer_evaluations"].append(evaluations)
                    residual = (
                        model.get("residual_diagnostics")
                        if isinstance(model, Mapping)
                        else None
                    )
                    if (
                        status == "available"
                        and isinstance(residual, Mapping)
                        and residual.get("status") == "available"
                    ):
                        residual_summary = model_statuses[name]["residual_diagnostics"]
                        residual_summary["fit_count"] += 1
                        sample_count = residual.get("sample_count")
                        if (
                            isinstance(sample_count, int)
                            and not isinstance(sample_count, bool)
                            and sample_count > 0
                        ):
                            residual_summary["sample_count"].append(sample_count)
                        moments = residual.get("moments")
                        if isinstance(moments, Mapping):
                            for field in ("mean", "variance", "skewness", "excess_kurtosis"):
                                value = moments.get(field)
                                if (
                                    isinstance(value, (int, float))
                                    and not isinstance(value, bool)
                                    and math.isfinite(value)
                                ):
                                    residual_summary["moments"][field].append(float(value))
                        for test_name in ("ljung_box_standardized", "ljung_box_squared"):
                            test_result = residual.get(test_name)
                            if isinstance(test_result, Mapping) and test_result.get("status") == "available":
                                for field in ("q_statistic", "p_value", "lag_count"):
                                    value = test_result.get(field)
                                    if (
                                        isinstance(value, (int, float))
                                        and not isinstance(value, bool)
                                        and math.isfinite(value)
                                    ):
                                        residual_summary[test_name][field].append(float(value))
                                        if field == "p_value" and value < 0.05:
                                            residual_summary[test_name][
                                                "p_value_below_0_05_count"
                                            ] += 1
                                        if field == "p_value" and value < 0.01:
                                            residual_summary[test_name][
                                                "p_value_below_0_01_count"
                                            ] += 1

                    if (
                        isinstance(iterations, int)
                        and not isinstance(iterations, bool)
                        and iterations > 0
                    ):
                        diagnostic_bucket = model_statuses[name][
                            "optimizer_diagnostics_by_status"
                        ].setdefault(status, {
                            "iterations": [],
                            "evaluations": [],
                            "final_coordinate_spread": [],
                            "final_objective_spread": [],
                            "final_spreads_within_tolerance_count": 0,
                            "final_spreads_outside_tolerance_count": 0,
                        })
                        diagnostic_bucket["iterations"].append(iterations)
                        tolerance_flag = model.get(
                            "optimizer_final_spreads_within_tolerance"
                        )
                        if isinstance(tolerance_flag, bool):
                            key = (
                                "final_spreads_within_tolerance_count"
                                if tolerance_flag
                                else "final_spreads_outside_tolerance_count"
                            )
                            diagnostic_bucket[key] += 1
                        if (
                            isinstance(evaluations, int)
                            and not isinstance(evaluations, bool)
                            and evaluations > 0
                        ):
                            diagnostic_bucket["evaluations"].append(evaluations)
                        for source, target in (
                            ("optimizer_final_coordinate_spread", "final_coordinate_spread"),
                            ("optimizer_final_objective_spread", "final_objective_spread"),
                        ):
                            value = model.get(source)
                            if (
                                isinstance(value, (int, float))
                                and not isinstance(value, bool)
                                and math.isfinite(value)
                            ):
                                diagnostic_bucket[target].append(float(value))

    for metrics in model_statuses.values():
        for field in ("optimizer_iterations", "optimizer_evaluations"):
            values = sorted(metrics[field])
            metrics[field] = {
                "fit_count": len(values),
                "minimum": min(values) if values else None,
                "median": statistics.median(values) if values else None,
                "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
                "maximum": max(values) if values else None,
            }
        grouped = {}
        for status, samples in metrics["optimizer_diagnostics_by_status"].items():
            grouped[status] = {
                "fit_count": len(samples["iterations"]),
                "final_spreads_within_tolerance_count": samples[
                    "final_spreads_within_tolerance_count"
                ],
                "final_spreads_outside_tolerance_count": samples[
                    "final_spreads_outside_tolerance_count"
                ],
            }
            for field, sample_name in (
                ("optimizer_iterations", "iterations"),
                ("optimizer_evaluations", "evaluations"),
                ("final_coordinate_spread", "final_coordinate_spread"),
                ("final_objective_spread", "final_objective_spread"),
            ):
                values = sorted(samples[sample_name])
                grouped[status][field] = {
                    "sample_count": len(values),
                    "minimum": min(values) if values else None,
                    "median": statistics.median(values) if values else None,
                    "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
                    "maximum": max(values) if values else None,
                }
        metrics["optimizer_diagnostics_by_status"] = grouped
        residual_summary = metrics["residual_diagnostics"]
        if residual_summary["fit_count"]:
            def describe(values):
                ordered = sorted(values)
                return {
                    "sample_count": len(ordered),
                    "minimum": min(ordered) if ordered else None,
                    "median": statistics.median(ordered) if ordered else None,
                    "p95": (
                        ordered[math.ceil(0.95 * len(ordered)) - 1]
                        if ordered else None
                    ),
                    "maximum": max(ordered) if ordered else None,
                }

            residual_summary["sample_count"] = describe(
                residual_summary["sample_count"]
            )
            residual_summary["moments"] = {
                field: describe(values)
                for field, values in residual_summary["moments"].items()
            }
            for test_name in ("ljung_box_standardized", "ljung_box_squared"):
                test_summary = residual_summary[test_name]
                test_summary.update({
                    field: describe(test_summary[field])
                    for field in ("q_statistic", "p_value", "lag_count")
                })
        else:
            residual_summary = None
        metrics["residual_diagnostics"] = residual_summary

    return {
        "status": result.get("status"),
        "methodology_version": result.get("methodology_version"),
        "horizon_count": len(horizons),
        "candidate_origin_count": total_candidates,
        "selected_origin_count": total_selected_origins,
        "forecast_record_count": forecast_record_count,
        "models": model_statuses,
    }


def _run_model_builder(
    outcomes: Mapping[str, Any],
    bars: list[dict[str, Any]],
) -> dict[str, Any]:
    return build_walk_forward_volatility_models(outcomes, bars)


def _top_profile_functions(profiler: cProfile.Profile, *, limit: int) -> list[dict[str, Any]]:
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, function), values in sorted(
        stats.stats.items(),
        key=lambda item: item[1][3],
        reverse=True,
    )[:limit]:
        primitive_calls, total_calls, total_time, cumulative_time, _ = values
        rows.append({
            "function": f"{Path(filename).name}:{line}({function})",
            "primitive_calls": primitive_calls,
            "total_calls": total_calls,
            "total_seconds": total_time,
            "cumulative_seconds": cumulative_time,
        })
    return rows


def run_benchmark(
    outcomes: Mapping[str, Any],
    bars: list[dict[str, Any]],
    *,
    repeat: int = 1,
    measure_memory: bool = False,
    profile_out: str | None = None,
) -> dict[str, Any]:
    repeats = _bounded_int("repeat", repeat, 1, 10)
    elapsed_samples: list[float] = []
    last_summary: dict[str, Any] | None = None

    for _ in range(repeats):
        started = time.perf_counter()
        result = _run_model_builder(outcomes, bars)
        elapsed_samples.append(time.perf_counter() - started)
        last_summary = summarize_model_result(result)
        del result

    median_seconds = statistics.median(elapsed_samples)
    selected_origins = int((last_summary or {}).get("selected_origin_count", 0))
    report: dict[str, Any] = {
        "benchmark": "walk_forward_volatility_models",
        "runtime": {
            "python_version": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "workload": {
            "synthetic": True,
            "bar_count": len(bars),
            "outcome_count": len(outcomes.get("outcomes", [])),
            "target_horizons": sorted({
                item["target_sessions"]
                for item in outcomes.get("outcomes", [])
                if isinstance(item, Mapping) and isinstance(item.get("target_sessions"), int)
            }),
        },
        "timing": {
            "repeat_count": repeats,
            "elapsed_seconds": elapsed_samples,
            "median_elapsed_seconds": median_seconds,
            "minimum_elapsed_seconds": min(elapsed_samples),
            "maximum_elapsed_seconds": max(elapsed_samples),
            "selected_origins_per_second": (
                selected_origins / median_seconds if median_seconds > 0.0 else None
            ),
            "seconds_per_selected_origin": (
                median_seconds / selected_origins if selected_origins else None
            ),
        },
        "forecast_summary": last_summary,
        "interpretation": (
            "Deterministic synthetic workload with periodic return components and "
            "stepwise regime scaling. Timing and availability measure computational "
            "behavior only. Residual diagnostics describe this fixture and are not "
            "inferential evidence about market data or forecast accuracy. Results do "
            "not represent production database latency or a universal runtime guarantee."
        ),
    }

    if measure_memory:
        tracemalloc.start()
        memory_result = _run_model_builder(outcomes, bars)
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        report["memory"] = {
            "measurement": "separate tracemalloc run; excluded from timing samples",
            "current_traced_bytes_after_run": current_bytes,
            "peak_traced_bytes": peak_bytes,
        }
        report["memory_forecast_summary"] = summarize_model_result(memory_result)
        del memory_result

    if profile_out:
        profiler = cProfile.Profile()
        profiler.enable()
        profiled_result = _run_model_builder(outcomes, bars)
        profiler.disable()
        profile_path = Path(profile_out)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(str(profile_path))
        report["profile"] = {
            "path": str(profile_path),
            "measurement": "separate cProfile run; excluded from timing samples",
            "top_cumulative_functions": _top_profile_functions(profiler, limit=20),
        }
        del profiled_result

    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the full point-in-time EWMA, HAR-RV, GARCH and GJR-GARCH model builder."
    )
    parser.add_argument("--origins", type=int, default=100,
                        help="Unique matured forecast origins (1 to 2000; default: 100).")
    parser.add_argument("--horizon", type=int, default=5,
                        help="Exact forward trading-session horizon (2 to 252; default: 5).")
    parser.add_argument("--history-prefix", type=int, default=DEFAULT_HISTORY_PREFIX,
                        help="Completed synthetic bars before the first origin (1000 to 5000).")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Number of timed runs (1 to 10; default: 1).")
    parser.add_argument("--measure-memory", action="store_true",
                        help="Run a separate tracemalloc pass and report peak traced memory.")
    parser.add_argument("--profile-out", default=None,
                        help="Optional cProfile output path, for example benchmark-volatility.prof.")
    parser.add_argument("--json-out", default=None,
                        help="Optional path to write the JSON report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        outcomes, bars = build_synthetic_inputs(
            args.origins,
            horizon=args.horizon,
            history_prefix=args.history_prefix,
        )
        report = run_benchmark(
            outcomes,
            bars,
            repeat=args.repeat,
            measure_memory=args.measure_memory,
            profile_out=args.profile_out,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
        return 2

    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
