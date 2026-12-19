"""CLI for the stochastic GARCH-family forecast-calibration benchmark."""

import argparse
import json
import time
from pathlib import Path

from packages.quant.vol_calibration import (
    DEFAULT_CALIBRATION_HORIZONS,
    DEFAULT_CALIBRATION_REPLICATIONS,
    DEFAULT_CALIBRATION_SAMPLE_SIZES,
    DEFAULT_CALIBRATION_SEED,
    DEFAULT_CONFIDENCE_LEVELS,
    DEFAULT_PREDICTIVE_SIMULATIONS,
    recovery_scenarios,
    run_volatility_calibration_benchmark,
)


def _parse_integer_sequence(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("values must be comma-separated integers") from None


def _parse_float_sequence(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("values must be comma-separated numbers") from None


def _parse_scenarios(value: str) -> tuple[str, ...] | None:
    if value.strip().lower() == "all":
        return None
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("scenarios must be 'all' or comma-separated names")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run seeded GARCH/GJR-GARCH forecast-calibration experiments."
    )
    parser.add_argument(
        "--replications", type=int, default=DEFAULT_CALIBRATION_REPLICATIONS
    )
    parser.add_argument(
        "--sample-sizes", type=_parse_integer_sequence,
        default=DEFAULT_CALIBRATION_SAMPLE_SIZES,
    )
    parser.add_argument(
        "--horizons", type=_parse_integer_sequence,
        default=DEFAULT_CALIBRATION_HORIZONS,
    )
    parser.add_argument(
        "--simulations", type=int, default=DEFAULT_PREDICTIVE_SIMULATIONS,
    )
    parser.add_argument(
        "--confidence-levels", type=_parse_float_sequence,
        default=DEFAULT_CONFIDENCE_LEVELS,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_CALIBRATION_SEED)
    choices = ", ".join(item["name"] for item in recovery_scenarios())
    parser.add_argument(
        "--scenarios", type=_parse_scenarios, default=None,
        help=f"'all' or scenario names: {choices}.",
    )
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        report = run_volatility_calibration_benchmark(
            replications=args.replications,
            sample_sizes=args.sample_sizes,
            horizons=args.horizons,
            predictive_simulations=args.simulations,
            confidence_levels=args.confidence_levels,
            seed=args.seed,
            scenario_names=args.scenarios,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report["elapsed_seconds"] = time.perf_counter() - started
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
