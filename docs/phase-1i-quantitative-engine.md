# Phase 1I: Canonical European option pricing engine

## Objective

Introduce one reusable Black Scholes Merton implementation for European vanilla option prices and sensitivities. Add a robust implied volatility inversion routine and validate the formulas independently before extending the platform's risk analytics.

## Scope

- Add packages/quant/bsm.py as the canonical model implementation.
- Price European calls and puts with continuous dividend yield.
- Calculate price, Delta, Gamma, Vega, Theta, Rho, Vanna, and Charm.
- Solve implied volatility with a bracketed bisection algorithm.
- Route the existing Yahoo adapter and SQLite flow store BSM sensitivity calculations through the shared model.
- Preserve the existing adapter response fields and exposure scaling.
- Add benchmark tests, put-call parity checks, finite-difference Greek checks, implied-volatility round trips, and invalid-input cases.

## Mathematical conventions

- Spot and strike are positive currency values.
- Time to expiry is supplied in years. Current adapter and store callers convert day counts using ACT/365.
- Volatility, risk-free rate, and continuous dividend yield are decimal annual rates.
- Vega and Rho are per 1.00 absolute change in their corresponding input.
- Theta is per year of calendar time passing. Divide by 365 only when a per-calendar-day value is required.
- Vanna is the derivative of Delta with respect to volatility.
- Charm is the derivative of Delta with respect to calendar time passing.
- The model is European and uses a continuous dividend yield. American exercise and discrete dividend cash flows are not modeled.

## Validation gates

1. Match standard at-the-money reference prices and first-order Greeks to documented numerical values.
2. Satisfy continuous-dividend put-call parity.
3. Match Delta, Gamma, Vega, Theta, and Rho to central finite differences within tight numerical tolerances.
4. Recover the input volatility from call and put prices across in-the-money and out-of-the-money cases.
5. Reject invalid inputs and option prices outside European no-arbitrage bounds.
6. Keep the complete existing test suite passing on the supported Python matrix.

## Explicit limitations

- This is a model implementation, not evidence that Yahoo option marks are executable market prices.
- The implied volatility solver only inverts European BSM prices. It does not adjust for American exercise or discrete dividends.
- Current dealer GEX sign conventions remain modeled assumptions, not observed dealer inventory.
- The legacy flow-store GEX path still contains demo fallback values when observed flow rows are sparse. Those values must not be presented as market-observed exposure.
- A calibrated volatility surface, American option model, and historical strategy validation remain separate future phases.
