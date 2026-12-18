# Phase 1S: Walk-forward volatility forecasting performance benchmark

## Objective

Establish a reproducible performance and memory baseline for the complete point-in-time volatility forecasting engine introduced in Phases 1P, 1Q, and 1R.

The benchmark exercises EWMA, horizon-specific HAR-RV, variance-targeted GARCH(1,1), and asymmetric GJR-GARCH(1,1) through the same production model-builder function. It supports up to 2,000 distinct matured forecast origins, matching the default model-history research workload.

This phase is measurement-first. It does not alter forecast equations, estimation windows, model selection, API response semantics, or point-in-time eligibility. No performance threshold is added to CI because machine-dependent wall-clock assertions would be brittle and could hide correctness regressions.

## Benchmark workload

The standard-library benchmark utility is:

`scripts/benchmark_volatility_models.py`

It creates a deterministic synthetic daily-session price path and one fully matured option-snapshot outcome per forward anchor. The workload has:

- A configurable 1 to 2,000 distinct forecast origins.
- A default five-session forward horizon, configurable from 2 to 252 sessions.
- At least 1,000 completed synthetic returns before the first forecast origin, so the GARCH models are exercised with their normal estimation-window requirements.
- A configurable pre-history from 1,000 to 5,000 bars.
- Explicit provider, ticker, daily interval, adjustment-basis, receive-time, anchor, end-time, and maturity fields.

The timestamps form consecutive synthetic daily sessions to create a controlled workload. They are not an exchange calendar and are not real market observations. The synthetic outcomes are used only to exercise computational paths; their forecast scores must not be interpreted as evidence of predictive quality.

## Commands

Run from the repository root with the project's active virtual environment:

```powershell
# Quick smoke benchmark
python -m scripts.benchmark_volatility_models --origins 25 --repeat 1

# Medium workload with repeatable timing samples
python -m scripts.benchmark_volatility_models --origins 250 --repeat 3 --json-out reports/vol-benchmark-250.json

# Larger scalability workload, including a separate memory and profiler pass
python -m scripts.benchmark_volatility_models --origins 2000 --repeat 1 --measure-memory --profile-out reports/vol-benchmark-2000.prof --json-out reports/vol-benchmark-2000.json
```

The largest workload may be computationally expensive because the historical model builder may estimate GARCH and GJR-GARCH at many distinct information-set cutoffs. Start with 25 or 250 origins before attempting 2,000.

## Measurements

The JSON report records:

- Python implementation, version, and platform.
- Synthetic bar and outcome counts, forecast horizons, and selected-origin counts.
- Each timed full model-builder execution, median, minimum, and maximum elapsed time.
- Selected forecast origins per second and seconds per selected origin.
- Available forecast counts and explicit unavailable-status counts for each of the four models.
- GARCH and GJR-GARCH optimizer iteration and objective-evaluation distributions (minimum, median, 95th percentile, and maximum), including diagnostics for non-converged fits.
- Optional peak traced memory from a separate run.
- Optional top cumulative cProfile functions and a standard .prof file from a separate profiling run.

Fixture construction is excluded from the measured model-builder duration. Memory and profiler runs are performed separately and are excluded from timing samples because instrumentation changes execution cost.

## Performance review procedure

Compare 25, 250, 1,000, and 2,000 origin workloads on the same machine, Python build, and configuration. Preserve the JSON reports and profile artifacts outside version control unless they are intentionally attached to a research record.

Use the profile to identify whether the dominant costs are:

- Per-origin completed-bar filtering and feature reconstruction.
- Repeated HAR-RV training-cohort construction and regression.
- GARCH or GJR-GARCH objective evaluations and optimizer iterations.
- Forecast serialization and response assembly.

Only implement an optimization after the measurements identify a material bottleneck. Each optimization must preserve exact forecast outputs where mathematically appropriate, or document and independently test any approved numerical tolerance. Re-run the same workload before and after the change.

## Correctness and safety constraints

Performance work must preserve:

- Completed-bar 24-hour eligibility guards and exact historical information cutoffs.
- Latest contiguous return segments, including duplicate timestamp and calendar-gap exclusions.
- Exact forward-anchor and target-horizon cohort selection.
- Matured-only training labels, with the existing completion guard.
- Paired evaluation on identical snapshot IDs.
- Existing GARCH and GJR-GARCH stationarity and variance-targeting constraints.
- Explicit unavailable states for insufficient data, singularity, optimizer failure, and invalid forecasts.
- The opt-in API behaviour and existing response compatibility.

No wall-clock benchmark assertion is part of the unit test or CI suite. Unit tests validate deterministic fixture construction, timestamp alignment, summary counts, and input bounds. The full correctness suite remains the merge gate.

## Limitations

This is a local CPU and Python memory benchmark of the in-process model builder. It does not measure SQLite query latency, network/provider latency, concurrent API load, production deployment behaviour, or forecast accuracy. The synthetic consecutive-session fixture deliberately isolates computational scaling and is not a substitute for measuring a representative licensed market-data sample.

Phase 1S is complete when the deterministic benchmark is available, its unit tests pass, and a 25/250/1,000/2,000-origin baseline has been captured on the target development machine. Any optimization is a separate measured change within this phase, not an assumed outcome.
