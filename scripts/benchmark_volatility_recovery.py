"""CLI for the stochastic GARCH-family parameter-recovery benchmark."""

import argparse
import json
import time
from pathlib import Path

from packages.quant.vol_recovery import (
    DEFAULT_RECOVERY_HORIZON,
    DEFAULT_RECOVERY_REPLICATIONS,
    DEFAULT_RECOVERY_SAMPLE_SIZES,
    DEFAULT_RECOVERY_SEED,
    recovery_scenarios,
    run_volatility_recovery_benchmark,
)


def _parse_sample_sizes(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("sample sizes must be comma-separated integers") from None


def _parse_scenarios(value: str) -> tuple[str, ...] | None:
    if value.strip().lower() == "all":
        return None
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("scenarios must be 'all' or comma-separated names")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run seeded Monte Carlo GARCH/GJR-GARCH parameter-recovery experiments."
    )
    parser.add_argument("--replications", type=int, default=DEFAULT_RECOVERY_REPLICATIONS)
    parser.add_argument("--sample-sizes", type=_parse_sample_sizes, default=DEFAULT_RECOVERY_SAMPLE_SIZES)
    parser.add_argument("--horizon", type=int, default=DEFAULT_RECOVERY_HORIZON)
    parser.add_argument("--seed", type=int, default=DEFAULT_RECOVERY_SEED)
    choices = ", ".join(item["name"] for item in recovery_scenarios())
    parser.add_argument("--scenarios", type=_parse_scenarios, default=None,
                        help=f"'all' or scenario names: {choices}.")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        report = run_volatility_recovery_benchmark(
            replications=args.replications, sample_sizes=args.sample_sizes,
            horizon_sessions=args.horizon, seed=args.seed,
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
