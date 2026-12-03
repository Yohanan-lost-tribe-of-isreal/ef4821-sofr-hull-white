# Local Agent Rules — src/sofr_hw/models/

## Strict Internal File Separation
1. `hw_affine.py` (N8A — Tier-1 Analytical Kernel ONLY):
   - Computes `hw_b(tau, kappa)`, `hw_a(tau, kappa, sigma)`, integrated forward-bond vol `v_i = sigma * b(dt) * sqrt((1 - exp(-2*kappa*T_prev)) / (2*kappa))`, and ZCB-put/call caplet & floorlet prices using `curve.df(t)` ONLY.
   - NEVER call `curve.inst_forward(t)` or import `hw_exact_fit` or `hw_tree`.
2. `hw_calibration.py` (N8B — In-Sample Optimizer ONLY):
   - Signature MUST accept `calib_set: CalibrationSet` (never `CalibrationTestSplit` or `Sequence[CapFloorQuote]`).
   - Optimize unconstrained `(log_kappa, log_sigma)` via `scipy.optimize.least_squares` with Vega-weighted residuals `(C_hw - C_mkt) / vega`.
   - Enforce `kappa_bounds` and `sigma_bounds` from config; return frozen `HullWhiteParams`.
3. `hw_exact_fit.py` (N9A Part 1 — Tier-2 Continuous Exact Fit):
   - Consumes frozen `HullWhiteParams` + `curve.inst_forward(t)` (Tier 2).
   - Computes `phi(u) = f_mkt(0, u) + 0.5 * sigma^2 * b(u)^2`, `theta(t) = phi'(t) + kappa * phi(t)`, yield-vol ceiling `sigma * b(tau) / tau`, and Gaussian negative-rate probability `Phi(-phi(t) / sqrt(sigma^2 * (1 - exp(-2*kappa*t)) / (2*kappa)))`.
4. `hw_tree.py` (N9A Part 2 — Tier-1 Discrete Recombining Tree):
   - Calibrates discrete shift `phi_n` via Arrow–Debreu forward induction matching `curve.df(t_n)` (Tier 1) at every step to `< 1e-8` BEFORE pricing any derivative.
5. `hw_evaluation.py` (N9B — Uniform In-Sample & OOS Auditor):
   - Consumes frozen `HullWhiteParams`, `HullWhiteTree`, `curve`, `CalibrationTestSplit` (read-only), and `price_to_implied_vol` from `sofr_hw.pricing.market_quotes`.
   - Evaluates ALL THREE sets (`calibration`, `oos_term_structure`, `oos_moneyness`) identically through analytical & tree pricers, inverts prices to model IV via bisection, and exports `oos_error_matrix.parquet` + `.csv`.