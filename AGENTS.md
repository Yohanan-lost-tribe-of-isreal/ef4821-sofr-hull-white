# AGENTS.md — EF4821 SOFR Hull–White Harness Constitution

## 1. Mission & Context Loading Order
You are building a single-maintainer quantitative fixed-income library (`src/sofr_hw/`) implementing EF4821: SOFR OIS bootstrapping & C² cubic splines, ~820-day historical PCA & 3-factor hedging, 1-factor Hull–White calibration with strict out-of-sample (OOS) evaluation, Hull–White tree valuation, and model-free Cap–Floor parity.

Before editing any file, ALWAYS read in order:
1. `PLAN.md` (execute ONLY the active slice; do not skip ahead)
2. `SPEC.md` (exact equations, function signatures, units, and tolerances)
3. `docs/dag_manifest.yaml` (allowed/forbidden imports and artifact lineage)
4. Nearest subdirectory `AGENTS.md` (if editing inside `src/sofr_hw/models/`)

## 2. Hard Mathematical & Architectural Invariants (NEVER Violate)
- **Units:** Every rate, yield, strike, and volatility inside `src/` is a DECIMAL (`0.0425`, never `4.25`). Every derivative price is per `$1.0` notional.
- **Hull–White Parameterization Lock:** Constant scalar `kappa > 0`, `sigma > 0` with deterministic curve-fitting drift `theta(t)` (`r(t) = phi(t) + r_hat(t)` with `r_hat(0) = 0`). NEVER implement time-varying `kappa(t)` or `sigma(t)`.
- **Dependency Inversion:** Domain modules (`pricing/`, `pca/`, `models/`, `reporting/`) MUST depend ONLY on `YieldCurve` and frozen dataclasses from `sofr_hw.interfaces`. NEVER import `SOFRCurve`, `loaders.py`, or raw CSV paths inside domain math.
- **Strict Two-Tier Curve Law:**
  - `models/hw_affine.py` and `models/hw_calibration.py` MUST call `curve.df(t)` ONLY (Tier 1). NEVER call `curve.inst_forward(t)` or differentiate `theta(t)` inside calibration.
  - `curve.inst_forward(t)` (Tier 2, C²-smooth) is called ONLY inside `models/hw_exact_fit.py` AFTER `(kappa_hat, sigma_hat)` is frozen.
- **Zero Extrapolation:** Raise `ValueError` if any curve query requests `t < 0` or `t > curve.max_maturity`.
- **OOS Anti-Leakage Firewall:** `calibrate_hw_params()` accepts ONLY `CalibrationSet`. NEVER pass raw DataFrames, full quote lists, or OOS buckets to calibration. NEVER treat ATM Floors alone as an OOS test for ATM-Cap-calibrated parameters.
- **Library Tier Policy:**
  - **Tier A (Wrap directly):** `numpy`, `scipy` (`CubicSpline`, `least_squares`, `brentq`, `stats.norm`), `scikit-learn` (`PCA`), `pandas`, `pyarrow`, `pyyaml`, `matplotlib`.
  - **Tier B (Implement from scratch in `src/sofr_hw/`):** Bootstrapping, swaps, Bachelier/Black caplet pricing & bisection IV, parity, HW affine ZCB-put caplets, exact-fit `phi(u)/theta(t)`, recombining HW tree, 3-factor PCA hedge solver.
  - **Tier C (Dev-only Oracle):** NEVER import `QuantLib` inside `src/sofr_hw/`. Use `QuantLib` ONLY inside `tests/test_oracle_quantlib.py`.
- **Contract Immutability:** Do NOT alter `src/sofr_hw/interfaces.py` or `configs/conventions.yaml` after Slice 0 without explicit human approval.
- **Zero Logic in Notebooks:** `notebooks/` and `reporting/plots.py` are strictly read-only consumers of `data/processed/*`.

## 3. External Reference Rule (`references/algorithms/LINKS.md`)
- Prefer local `references/algorithms/hw_trinomial_spec.md` and `references/course_notes/*` first.
- Only fetch URLs in `LINKS.md` if an edge case is ambiguous (e.g., small-kappa Taylor terms in QuantLib Issue #2864 or Databento `GLBX.MDP3` `stat_type` codes).
- Always fetch raw endpoints (`raw.githubusercontent.com`) rather than rendered GitHub HTML.
- NEVER copy-paste third-party source code verbatim (especially GPL-3.0 repositories); re-implement cleanly against `sofr_hw.interfaces` and verify via `tests/test_oracle_quantlib.py`.
- If offline or web fetch is blocked, proceed strictly from local `references/` specs without stalling.

## 4. Mandatory Verification Loop (Definition of Done for Every Slice)
A slice is NOT complete until ALL commands below pass with zero errors:
```bash
ruff check .
mypy --strict src/sofr_hw
pytest -v
python pipelines/run_all.py --mode mock
```