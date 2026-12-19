"""CLI for the independent high-persistence GARCH sampling benchmark."""

import argparse
import json
import time
from pathlib import Path

from packages.quant.vol_garch_sampling import (
    DEFAULT_GARCH_SAMPLING_REPLICATIONS,
    DEFAULT_GARCH_SAMPLING_SAMPLE_SIZE,
    DEFAULT_GARCH_SAMPLING_SEED,
    run_garch_sampling_distribution_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the independent-sample parameter distribution and "
            "multi-start optimizer stability of high-persistence GARCH(1,1)."
        )
    )
    parser.add_argument(
        "--replications", type=int, default=DEFAULT_GARCH_SAMPLING_REPLICATIONS
    )
    parser.add_argument(
        "--sample-size", type=int, default=DEFAULT_GARCH_SAMPLING_SAMPLE_SIZE
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_GARCH_SAMPLING_SEED)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        report = run_garch_sampling_distribution_benchmark(
            replications=args.replications,
            sample_size=args.sample_size,
            seed=args.seed,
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
