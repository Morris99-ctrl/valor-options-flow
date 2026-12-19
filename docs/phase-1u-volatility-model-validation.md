# Phase 1U: Stochastic volatility model recovery and optimizer calibration

## Objective

Establish whether the existing GARCH(1,1) and GJR-GARCH(1,1) estimators recover known data-generating parameters and forecast latent conditional variance under controlled stochastic experiments.

Phase 1U builds a reproducible Gaussian Monte Carlo framework. It measures parameter bias and RMSE, optimizer convergence, computational effort, and out-of-sample conditional variance forecast error. It also exposes controlled GJR-GARCH starting values so candidate initializations can be compared against the unchanged default.

This phase is an estimator-validation study. Synthetic recovery does not establish that Gaussian GARCH models fit market data, that their forecasts are superior in production, or that any options strategy is profitable.

## Why this follows Phase 1T

Phase 1S and 1T used a deterministic synthetic workload with periodic components and regime scaling. That fixture is appropriate for repeatable performance measurement and diagnostic code-path coverage, but its serial structure does not provide a known stochastic GARCH process for parameter recovery.

Phase 1T also showed that a portion of GJR-GARCH fits exhaust the existing 200-iteration limit. Phase 1U investigates this under known stochastic processes without raising the limit or weakening convergence tolerances.

## 1. Stochastic data generation

The new packages/quant/vol_simulation.py module implements dependency-free, seeded simulation for:

GARCH(1,1):

h_t = omega + alpha * epsilon_(t-1)^2 + beta * h_(t-1)

GJR-GARCH(1,1):

h_t = omega + alpha * epsilon_(t-1)^2 + gamma * I(epsilon_(t-1) < 0) * epsilon_(t-1)^2 + beta * h_(t-1)

Returns are generated as r_t = mu + sqrt(h_t) * z_t, where z_t are independent standard-normal draws.

The simulator initializes conditional variance to the target long-run variance, discards a configurable burn-in, and returns aligned series of returns, latent conditional variances, and innovations. For GJR-GARCH, the long-run variance uses the same symmetric-innovation moment as the estimator:

omega = (1 - alpha - beta - gamma / 2) * long_run_variance

The generator rejects invalid, non-finite, non-stationary, or out-of-domain parameter configurations. It does not generate Student-t innovations or claim to represent empirical return distributions.

## 2. Recovery scenarios and sample sizes

The initial experiment uses four fixed scenarios:

| Scenario | Process | alpha | gamma | beta | Persistence |
|---|---|---:|---:|---:|---:|
| garch_moderate | GARCH | 0.08 | 0.00 | 0.880 | 0.960 |
| garch_high_persistence | GARCH | 0.04 | 0.00 | 0.945 | 0.985 |
| gjr_moderate | GJR-GARCH | 0.05 | 0.10 | 0.850 | 0.950 |
| gjr_high_leverage | GJR-GARCH | 0.04 | 0.12 | 0.860 | 0.960 |

Each scenario and replication receives a deterministic path seed that is reused across sample sizes. The 500-observation estimation sample is therefore a prefix of the corresponding 1,000-observation path, providing a paired nested sample-size comparison. Each sample size is evaluated at its own forecast origin, followed by the same configured forecast horizon. The default experiment uses five replications and estimator sample sizes of 500 and 1,000 returns, followed by a separate five-session forecast horizon.

The current production estimators cap their fitting window at 1,000 observations. The Phase 1U recovery benchmark therefore does not claim to test a 2,000-observation estimation window. Increasing that production cap is outside this phase unless separately justified and reviewed.

## 3. Parameter recovery and forecast evaluation

For every scenario, sample size, and replication, the report captures:

- Fit status and convergence rate.
- Optimizer iterations and objective evaluations.
- Signed parameter error, mean absolute error, and root mean squared error for the known parameters.
- Mean error, mean absolute error, and root mean squared error for the forecast of average latent conditional variance over the test horizon.
- Forecast error in latent conditional volatility units.

The estimator sees only the training returns. The following test returns are not passed to the fitter. Forecast errors are compared with the simulator's latent conditional variance path over the future horizon.

Each GJR initialization is evaluated on the same generated paths, making the comparison paired by replication. GARCH uses its existing estimator. Results remain separated by scenario and sample size; no unlike cohorts are pooled into a single score.

## 4. GJR optimizer initialization experiment

The GJR estimator accepts three deterministic starting configurations:

- baseline: the existing default starting point.
- low_leverage: a lower initial leverage fraction.
- high_leverage: a higher initial leverage fraction.

The default remains baseline, preserving existing behavior for all current callers. The recovery benchmark evaluates all three starts on identical simulated paths.

The estimator's likelihood, parameter transformation, stationarity constraints, variance-targeting assumptions, 200-iteration limit, and convergence tolerances are unchanged. No multi-start selection or automatic fallback is introduced into production forecasting.

A GARCH-seeded warm start is intentionally not included in this first comparison. The three controlled starts establish a clean baseline before adding a strategy that incurs another model fit and requires a separate selection rule.

## 5. Commands

Run a small smoke experiment first:

    python -m scripts.benchmark_volatility_recovery --replications 1 --sample-sizes 500 --scenarios garch_moderate --horizon 2

Run the complete default Monte Carlo experiment:

    python -m scripts.benchmark_volatility_recovery --replications 5 --sample-sizes 500,1000 --horizon 5 --json-out reports/volatility-recovery-phase-1u.json

Available scenario names are garch_moderate, garch_high_persistence, gjr_moderate, and gjr_high_leverage. No third-party dependency is required.

## 6. Interpretation and limitations

- Parameter recovery depends on sample size, persistence, leverage, and stochastic realization. A finite-sample estimate need not equal the true parameter.
- A higher convergence rate is not sufficient if parameter error or forecast error worsens.
- GJR's positive leverage parameterization does not include an exact gamma-equals-zero boundary. This experiment therefore evaluates GJR under genuinely asymmetric generating processes rather than claiming it is an exactly nested estimator at gamma zero.
- The future latent conditional variance is a controlled target available only because the simulator exposes it. It is not the same as noisy realized squared returns.
- Gaussian simulation does not test heavy tails, jumps, structural breaks, microstructure effects, or market data quality.
- Monte Carlo replications are independent paths within the simulator, but estimates remain specific to the fixed scenarios and seeds.
- This benchmark does not modify the walk-forward evaluation API or select a production model.

## Validation

Run:

    python -m compileall -q packages services tests scripts
    python -m unittest discover -s tests -v

The full test suite must pass locally and in the existing Python 3.11, 3.12, and 3.13 CI matrix. The Monte Carlo benchmark is a research tool and is not run as a wall-clock performance gate in CI.
