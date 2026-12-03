# EF4821 — Empirical Calibration of the One-Factor Hull–White Model for SOFR Interest Rate Options

Single-maintainer, Spec-Driven Harness repository implementing **SOFR curve construction**, **historical PCA & out-of-sample 3-factor hedging**, **one-factor Hull–White calibration with strict out-of-sample (OOS) evaluation**, **Hull–White trinomial tree valuation**, and **model-free Cap–Floor / Put–Call parity testing**.

> **Important Data Governance Rule:** This repository supports two strictly segregated execution modes:
> - **`--mode databento`** (*Empirical Report Results*): Uses live CME exchange data from Databento (`GLBX.MDP3`, `statistics` schema) on valuation date **`2026-09-30`** and PCA window **`2023-07-03` – `2026-09-30`**. Writes exclusively to `outputs/{figures,tables}/databento/`.
> - **`--mode synthetic`** (*Code Verification Only*): Uses deterministic seed-4821 Bloomberg-style synthetic `USOSFR` & `VCUB` CSVs with known ground truth ($\kappa = 0.03, \sigma = 0.0085$). Writes exclusively to `outputs/{figures,tables}/synthetic/`. **Synthetic numbers must never appear in the final report.**

---

## 1. Dual-Mode Market Data Scope

| Mode | Curve Instrument | Option Quotes | Historical PCA Series | Output Directory |
| :--- | :--- | :--- | :--- | :--- |
| **`--mode databento`** *(Live Empirical Study)* | CME **SR3 (3M SOFR) futures** (39 quarterly contracts, `0–9.7Y`, ACT/360 scaled by `365/360`, Sep-26 deposit stub to `2026-12-16`, iterative HW convexity fixed-point spline) | **Options on SR3** (`2026-09-30`: 20 expiries `0.04Y → 3.96Y`, 3,260 settlements; Put = caplet, Call = floorlet; OTM-only Bachelier normal-vol inversion) | **Eris SOFR swap futures** (`1Y–30Y`, 11 tenors, prev-day max OI roll, flat-4% annuity, 817 daily changes; validated against SR3 on 88-day overlap) | `outputs/{figures,tables}/databento/` |
| **`--mode synthetic`** *(Code Check Only)* | Synthetic **USOSFR** par swaps (`1M–30Y`, 19 tenors, recursive OIS bootstrap + $C^2$ cubic spline) | Synthetic **VCUB** 2D cap/floor grid (150 rows, `1Y–30Y` $\times$ `ATM, ±50, ±100 bp`, quarterly caplets excluding first period) | Synthetic 813-day bootstrapped zero-yield panel (`truth_zero_yields.csv`) | `outputs/{figures,tables}/synthetic/` |

---

## 2. Harness Architecture & Mathematical Dataflow DAG (`N1`–`N11`)

Built under **Spec-Driven Agentic Development (SDD)** principles (Hexagonal Architecture, Dependency Inversion via `interfaces.py`, Design by Contract, Type-Driven OOS Anti-Leakage, and AST-enforced architecture boundaries):

- **Tier-1 Curve Coupling (`curve.df(t)` only):** `instruments.py`, `market_quotes.py`, `parity.py`, `hw_affine.py`, `hw_sr3_options.py`, `hw_calibration.py`, and `hw_tree.py`. No $\theta(t)$ differentiation inside calibration.
- **Tier-2 Curve Coupling (`curve.inst_forward(t)`):** Used strictly inside `hw_exact_fit.py` *after* $(\hat{\kappa}, \hat{\sigma})$ is frozen.
- **Small-$\kappa$ Safety:** All Hull–White exponential expressions use `-np.expm1(-kappa * tau) / kappa` + Taylor fallbacks to eliminate cancellation near $\hat{\kappa} \to 0.001$.

```mermaid
flowchart TB
    subgraph L0["LAYER 0: Immutable Inputs & Single Source of Truth"]
        CFG["configs/conventions.yaml<br/>val_date=2026-09-30 | vcub + sr3/eris rules | OOS manifest"]
        RAW_DB[("data/raw/databento/ (GLBX.MDP3)<br/>SR3 Futures, SR3 Options, Eris Swaps")]
        RAW_SYN[("data/synthetic/ (Seed 4821)<br/>usosfr_history.csv & vcub_2026-09-30.csv")]
    end

    subgraph L1["LAYER 1: Ingestion, Unified Curve Engine & Shared Swap Kernel (N1–N3)"]
        N1["N1: data/{loaders,databento_loader,validators,synthetic}.py<br/>Schema Check, Calendar Align, ACT/360->365 & Decimal Scaling"]
        N2A["N2A: curves/bootstrap.py + spline.py (Batch Historical)<br/>Daily Zero-Yield Panel (synthetic mode)"]
        N2B["N2B: curves/{bootstrap,spline,sr3_curve,curve_object}.py (t0)<br/>C² SOFRCurve + SR3 HW Convexity Fixed Point | Gate: NPV = 0"]
        N3["N3: pricing/instruments.py (Stateless Shared Kernel)<br/>build_schedule, forward_swap_rate, forward payer_swap_pv"]
        ART_HIST[("data/processed/zero_yields_history.parquet")]
        ART_CRV[("SOFRCurve (YieldCurve Protocol)<br/>+ curve_knots_20260930.json")]
    end

    CFG & RAW_DB & RAW_SYN --> N1
    N1 --> N2A --> ART_HIST
    N1 --> N2B --> ART_CRV
    ART_CRV -->|"Tier 1: df(t)"| N3
    N3 -.->|"Bootstrap Consistency (< 1e-10)"| N2B

    subgraph L2A["LAYER 2A: Backward P-Measure PCA & 252d OOS Hedging (N4)"]
        N4A["N4A: pca/{eris_changes,factor_model}.py<br/>Eris Prev-Day Max-OI Changes / Zero Changes -> 3 PCs (>98%)"]
        N4B["N4B: pca/{hedging,backtest}.py<br/>7Y Target: Level (10Y) vs 3F (2Y/10Y/30Y) | 252d OOS Test"]
        ART_PCA[("data/processed/pca_summary.json + hedge_backtest.parquet")]
    end

    subgraph L2B["LAYER 2B: Quote Translation & OOS Firewall (N5–N6)"]
        N5["N5: pricing/market_quotes.py<br/>Bachelier/Black Vol <-> Price + Vega | OTM SR3 Inversion"]
        N6{{"N6: pricing/dataset_split.py (OOS SPLIT FIREWALL)<br/>Gate: calib_ids DISJOINT (oos_mat U oos_strike)"}}
    end

    subgraph L2C["LAYER 2C: Model-Free Parity Bypass (N7)"]
        N7["N7: pricing/parity.py<br/>OTC Forward-Swap Parity & Independent SR3 C-P=D(F-K)"]
        ART_PAR[("data/processed/parity_residuals.parquet + .csv")]
    end

    subgraph L2D["LAYER 2D: Static t0 Q-Measure 1F Hull-White Track (N8–N9)"]
        N8A["N8A: models/{hw_affine,hw_sr3_options}.py (Tier-1 ONLY)<br/>Small-kappa-safe ZCB-Put Caplets & Black SR3 Option Pricer"]
        N8B["N8B: models/hw_calibration.py<br/>CalibrationSet ONLY | Unconstrained (ln kappa, ln sigma) Fit"]
        ART_HW[("Frozen HullWhiteParams + calibration_fit.json")]
        N9A["N9A: models/{hw_exact_fit,hw_tree}.py<br/>Tier-2 phi(u)/theta(t)/P(r<0) & Tier-1 Trinomial Tree (48/yr)"]
        ART_FIT[("data/processed/hw_diagnostics.json")]
        N9B["N9B: models/hw_evaluation.py<br/>Uniform Audit: Calib vs OOS-Mat vs OOS-Strike (Price + IV)"]
        ART_OOS[("data/processed/oos_error_matrix.parquet + .csv")]
    end

    ART_HIST & N1 --> N4A --> N4B --> ART_PCA
    N3 & ART_CRV --> N4B
    N1 & CFG & ART_CRV & N3 --> N5 --> N6
    CFG --> N6
    N6 & N3 & ART_CRV --> N7 --> ART_PAR
    N8A --> N8B
    N6 -->|"CalibrationSet ONLY"| N8B
    ART_CRV -->|"Tier 1: df(t) ONLY"| N8B
    CFG --> N8B --> ART_HW
    ART_HW & N8A --> N9A
    ART_CRV -->|"Tier 1 df + Tier 2 C² inst_forward"| N9A
    N9A --> ART_FIT
    ART_HW & N8A & N9A & ART_CRV & N6 & N5 --> N9B --> ART_OOS

    subgraph L3["LAYER 3: Read-Only Fan-In Synthesis (N10)"]
        N10["N10: reporting/synthesis.py<br/>PCA vs OOS Errors | American Parity | kappa Lower-Bound Critique"]
        ART_SYN[("data/processed/synthesis_summary.json + .csv")]
    end

    ART_PCA & ART_PAR & ART_HW & ART_FIT & ART_OOS --> N10 --> ART_SYN

    subgraph L4["LAYER 4: Read-Only Visualization (N11 — Zero Pricing Logic)"]
        N11["N11: reporting/plots.py & notebooks/01_report_figures.ipynb<br/>outputs/figures/{mode}/*.pdf & outputs/tables/{mode}/*.csv"]
    end

    ART_CRV & ART_PCA & ART_PAR & ART_HW & ART_FIT & ART_OOS & ART_SYN --> N11
```

---

## 3. Calibration vs. Out-of-Sample (OOS) Evaluation Protocol

All split rules are declarative in `configs/conventions.yaml` and enforced by `CalibrationSet` and `tests/test_no_leakage.py`:

| Dataset Bucket | `--mode databento` (`sr3:`) | `--mode synthetic` (`vcub:`) | Enters Optimizer? |
| :--- | :--- | :--- | :---: |
| **In-Sample Calibration (`CalibrationSet`)** | ATM SR3 caplets at `Sep-27`, `Sep-28`, `Sep-29` (~1Y/2Y/3Y) | ATM Caps `{2Y, 5Y, 10Y}` | **Yes** |
| **OOS-Maturity (Term Structure)** | 17 remaining ATM SR3 expiries (`0.04Y → 3.96Y`) | Remaining ATM Caps (`1Y–30Y`) | **No** |
| **OOS-Strike (Moneyness / Smile)** | `±50 / ±100 bp` strikes at `{0.2, 0.45, 0.95, 1.96, 2.96, 3.96}Y` | ITM/OTM `±50 / ±100 bp` Caps & Floors | **No** |
| **Model-Free Parity Set** | All 1,630 strikes with independent Call & Put settlements | Matched `(maturity, strike)` pairs | **No** |

---

## 4. Harness Context Stack (For Human & AI Agent)

| File | Role |
| :--- | :--- |
| `AGENTS.md` & `src/sofr_hw/models/AGENTS.md` | Global and stochastic-module agent constitutions, forbidden imports, and CLI Definition of Done. |
| `SPEC.md` | Exact equations, function signatures, units, and numerical tolerances for `N1`–`N11`. |
| `PLAN.md` | Ordered vertical execution slices (`Slice 0` → `Slice 5`) with Red → Green exit gates. |
| `docs/dag_manifest.yaml` & `docs/architecture.mmd` | Machine-readable DAG mirror parsed by `tests/test_architecture_dag.py` (AST linter). |
| `configs/conventions.yaml` | Single source of truth for valuation date, bounds, tree grid, and dual-mode OOS splits. |
| `references/` | Read-only schemas, patched course derivations, and `hw_trinomial_spec.md` (excluded from packaging/linting). |

---

## 5. Automated 4-Layer Verification Pyramid

| Layer | Test Suite | Enforced Invariant |
| :--- | :--- | :--- |
| **Layer 0: Architecture AST** | `tests/test_architecture_dag.py` | Zero forbidden/unlisted `sofr_hw.*` imports; zero `inst_forward` in `N8A/N8B`; zero `QuantLib` inside `src/`. |
| **Layer 1: Curve Contracts** | `tests/test_contracts.py` | `df(0)==1`, `df(t)>0`, extrapolation `ValueError`, `inst_forward` vs. central FD `< 1e-6`, small-$\kappa$ continuity. |
| **Layer 2: Domain Math** | `test_curves.py`, `test_pca_hedging.py`, `test_hw_and_parity.py`, `test_synthetic_data.py` | Swap/SR3 repricing `< 1e-10`; $C^\top C = I$; 3F betas `< 1e-10`; synthetic $(\kappa=0.03, \sigma=0.0085)$ recovery; tree `df` `< 1e-8` & cap error `<= 0.2%`; model parity `< 1e-10`. |
| **Layer 3: OOS Firewall** | `tests/test_no_leakage.py` | Strict disjointness between `CalibrationSet` and both OOS test sets across `vcub` and `sr3` configs. |
| **Layer 4: Dev Oracle** | `tests/test_oracle_quantlib.py` | Cross-verifies curve, Bachelier caplets, analytical HW (`< 1e-6`), and HW tree (`< 1e-4`) against `QuantLib` (dev-only). |

---

## 6. Quickstart & Reproduction

```bash
# 1. Environment setup (editable install + dev harness tools)
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -e ".[dev,databento]"         # Omit `databento` if running synthetic checks only

# 2. Run full harness verification (lint, strict typing, 4-layer pytest)
ruff check .
mypy --strict src/sofr_hw
pytest -v

# 3. Synthetic ground-truth verification (code check ONLY — do not put in report)
python pipelines/make_synthetic_data.py
python pipelines/run_all.py --mode synthetic

# 4. Live CME Databento empirical study (place/symlink raw folders under data/raw/databento/)
python pipelines/prepare_databento.py     # Raw GLBX.MDP3 -> data/processed/databento_*.parquet
python pipelines/run_all.py --mode databento
```