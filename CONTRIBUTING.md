# Contributing and engineering workflow

## Branch discipline

`main` is the accepted baseline. Do not commit directly to `main`. Create one branch for one bounded improvement, open a pull request, review the complete diff, and merge only after the required checks pass. Do not combine unrelated cleanup with a quantitative or data change.

The repository has an active GitHub ruleset targeting the default branch, `main`. It requires pull requests and successful completion of all three CI matrix checks (Python 3.11, 3.12, and 3.13), requires the branch to be up to date before merging, blocks force pushes and deletion, and has no bypass actors. The required approval count is currently zero because this is a solo-maintained repository. These are GitHub-enforced rules, not merely manual maintainer guidance. Keep this document synchronized if the repository ruleset changes.

Suggested branch names:

- `phase-0/<scope>` for engineering foundation work
- `data/<scope>` for market-data changes
- `quant/<scope>` for pricing, Greeks, volatility, or exposure changes
- `fix/<scope>` for narrowly scoped defects
- `docs/<scope>` for documentation-only changes

## Local environment

Use a supported CPython version from the CI matrix: 3.11, 3.12, or 3.13.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m compileall -q packages services tests
python -m unittest discover -s tests -v
```

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m compileall -q packages services tests
python -m unittest discover -s tests -v
```

The automated test suite uses the Python standard library and fake market-data objects. It does not need live Yahoo Finance access. Install `requirements.txt` only when running the optional Yahoo Finance feed:

```bash
python -m pip install -r requirements.txt
```

`unittest` discovery is the canonical test command because it is what the repository README and CI execute. A local `pytest` run can be useful, but it is not a substitute for the CI matrix.

## Pull request acceptance checklist

- The change is limited to the stated improvement and has a clear rationale.
- Tests cover the changed behavior, including negative and boundary cases where relevant.
- `python -m compileall -q packages services tests` passes.
- `python -m unittest discover -s tests -v` passes locally, and every CI matrix job passes.
- Documentation describes changed behavior, assumptions, units, and operational impact.
- No credentials, tokens, local databases, personal data, or generated artifacts are committed.
- Existing behavior is not silently reinterpreted. Breaking changes are explicit and covered by migration or compatibility notes.

## Additional requirements for quantitative changes

Any pricing, implied-volatility, Greeks, or exposure change must include:

- A written mathematical specification, including units, annualization, day-count convention, rates, dividends, exercise style, settlement, contract multiplier, and sign convention where applicable.
- Independent numerical reference cases with stated tolerances, plus finite-difference or other appropriate cross-checks.
- Tests for puts and calls, in-the-money and out-of-the-money cases, short and long expiries, and numerical boundary conditions.
- Clear separation between observable market data and inferred quantities such as dealer positioning.
- A reproducible source or derivation for every externally sourced formula or market convention.

Passing software tests does not establish predictive value, market-data quality, or readiness for live capital. Those require separate validation gates.
