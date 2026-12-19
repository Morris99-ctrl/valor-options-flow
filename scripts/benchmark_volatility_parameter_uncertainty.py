"""CLI for the parametric-bootstrap GARCH predictive uncertainty benchmark."""

import argparse
import json
import time
from pathlib import Path

from packages.quant.vol_parameter_uncertainty import (
    DEFAULT_FUTURE_SIMULATIONS_PER_BOOTSTRAP,
    DEFAULT_PARAMETER_BOOTSTRAP_REPLICATES,
    DEFAULT_PARAMETER_UNCERTAINTY_HORIZONS,
    DEFAULT_PARAMETER_UNCERTAINTY_REPLICATIONS,
    DEFAULT_PARAMETER_UNCERTAINTY_SAMPLE_SIZES,
    DEFAULT_PARAMETER_UNCERTAINTY_SEED,
    run_parameter_uncertainty_benchmark,
)
from packages.quant.vol_recovery import recovery_scenarios


def _parse_integer_sequence(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            "values must be comma-separated integers"
        ) from None


def _parse_float_sequence(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            "values must be comma-separated numbers"
        ) from None


def _parse_scenarios(value: str) -> tuple[str, ...] | None:
    if value.strip().lower() == "all":
        return None
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError(
            "scenarios must be 'all' or comma-separated names"
        )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed-parameter and parametric-bootstrap "
            "GARCH/GJR-GARCH predictive intervals."
        )
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=DEFAULT_PARAMETER_UNCERTAINTY_REPLICATIONS,
    )
    parser.add_argument(
        "--sample-sizes",
        type=_parse_integer_sequence,
        default=DEFAULT_PARAMETER_UNCERTAINTY_SAMPLE_SIZES,
    )
    parser.add_argument(
        "--horizons",
        type=_parse_integer_sequence,
        default=DEFAULT_PARAMETER_UNCERTAINTY_HORIZONS,
    )
    parser.add_argument(
        "--parameter-bootstrap-replicates",
        type=int,
        default=DEFAULT_PARAMETER_BOOTSTRAP_REPLICATES,
    )
    parser.add_argument(
        "--future-simulations-per-bootstrap",
        type=int,
        default=DEFAULT_FUTURE_SIMULATIONS_PER_BOOTSTRAP,
    )
    parser.add_argument(
        "--confidence-levels",
        type=_parse_float_sequence,
        default=(0.80, 0.90, 0.95),
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_PARAMETER_UNCERTAINTY_SEED
    )
    choices = ", ".join(item["name"] for item in recovery_scenarios())
    parser.add_argument(
        "--scenarios",
        type=_parse_scenarios,
        default=None,
        help=f"'all' or scenario names: {choices}.",
    )
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        report = run_parameter_uncertainty_benchmark(
            replications=args.replications,
            sample_sizes=args.sample_sizes,
            horizons=args.horizons,
            parameter_bootstrap_replicates=args.parameter_bootstrap_replicates,
            future_simulations_per_bootstrap=args.future_simulations_per_bootstrap,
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
