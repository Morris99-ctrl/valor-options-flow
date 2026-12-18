# Phase 0 engineering baseline

Baseline revision: `322388375f11a16012372f26b5bd0685ff9dc1b1` (`Initial project setup`, 2026-12-18).

## Repository state at audit

- The repository is private and `main` is the default branch.
- The initial history contains one commit.
- The tree contains 24 tracked files, including six Python test modules.
- No `.github/workflows` workflow was present in the baseline tree.
- GitHub reported no workflow runs and no pull requests at the time of audit.
- GitHub branch metadata reported `main` as unprotected.
- The repository rulesets API returned a plan restriction for this private repository. GitHub documents private-repository branch protection and rulesets as requiring GitHub Pro, Team, or Enterprise. This leaves the PR-only rule as a manual process until plan/visibility constraints change.

## Existing test and dependency setup

- Tests use the Python standard-library `unittest` framework. The documented command is `python -m unittest discover -s tests -v`.
- Tests cover the SQLite store, HTTP/WebSocket server behavior, alert evaluation, flow classification, AI-style GEX responses, and a Yahoo Finance adapter using fakes.
- The core test suite does not require a live Yahoo Finance connection.
- `requirements.txt` contains only the optional `yfinance` dependency with a lower-bound version range. It is not a fully resolved dependency lock. The current automated test workflow intentionally avoids installing this optional feed dependency.
- There was no declared Python version matrix, development dependency lock, CI workflow, or automated dependency update configuration.

## Quantitative and market-data issues identified for later phases

These are audit findings, not fixes made in Phase 0. They must be addressed in their designated data and quantitative phases before any output is treated as validated.

1. **Quantitative logic is not isolated.** The BSM Greek routine is in `services/ingestor/yfinance_adapter.py`; a second GEX/Greek approximation is embedded in `packages/db/store.py`. The same conceptual outputs are therefore produced in more than one place.
2. **The SQLite GEX path synthesizes missing information.** It uses fixed volatility assumptions, fallback spot values, and a generated strike ladder when records are sparse. A generated value must not be confused with observed option-chain data.
3. **The Yahoo Finance path is not an OPRA trade feed.** The adapter obtains option-chain snapshots and constructs quote/trade-like events from those snapshots. Those generated events are not exchange-reported trade prints.
4. **Dealer positioning is an inference, not an observation.** The current `standard`/`inverse` convention applies a chosen sign rule. Open interest and a sign convention alone do not reveal which side dealers hold.
5. **Current Greek tests are narrow.** There is a small BSM reference case and edge-case smoke test, but not yet a comprehensive independent validation suite for all Greeks, units, day-count rules, exercise styles, or exposure aggregation.
6. **Current tests are not predictive validation.** They test software behavior and synthetic/fake inputs. They do not establish signal quality, backtest validity, or live trading readiness.

## Phase 0 acceptance gates

- A least-privilege GitHub Actions workflow runs source compilation and the full `unittest` suite on Python 3.11, 3.12, and 3.13 for pull requests and pushes to `main`.
- Workflow actions are pinned to verified full commit SHAs.
- Dependabot checks GitHub Actions and pip dependencies weekly.
- Repository contribution instructions define branch, PR, test, and quantitative review requirements.
- The baseline and outstanding limitations are documented.
- The new workflow completes successfully on the Phase 0 pull request. Until that run is green, the test baseline is not verified by CI.

## Explicitly out of scope for Phase 0

Phase 0 does not change option pricing, IV, Greeks, GEX formulas, market-data semantics, dealer-positioning assumptions, signal logic, or strategy behavior. Those changes need their own research, specifications, independent benchmarks, and regression suites.