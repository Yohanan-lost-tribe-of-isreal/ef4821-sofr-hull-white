# Real-data study on CME (Databento) data: methods, results, caveats

Notes for writing the report. Every number below comes from
`python pipelines/run_all.py --mode databento`. The full tables are in
`outputs/tables/databento/` and the figures in `outputs/figures/databento/`. Valuation date:
**30 Sep 2026**. PCA window: **3 Jul 2023 – 30 Sep 2026**.

## 1. Why the study changed from the original plan

The Bloomberg pull (USOSFR OIS swaps plus the VCUB cap/floor vol surface) never arrived. The
data we do have is CME exchange data from Databento (`GLBX.MDP3`, *statistics* schema,
daily settlements). It contains:

| Dataset | Coverage | Role in the study |
|---|---|---|
| SR3 (3M SOFR) futures | 25 May – 25 Nov 2026, 39 quarterly contracts to Mar 2036 | Valuation-date curve, 0–9.7Y |
| Options on SR3 | Same window; on 30 Sep 2026: 20 expiries (0.04Y → 3.96Y), 3,260 settlements | Replace VCUB: each option is one caplet/floorlet |
| Eris SOFR swap futures, 1Y–30Y | Nov 2021 – Nov 2026 | Daily swap-rate changes for PCA and hedging |
| CME Term SOFR | Ends 5 Jan 2024 | Not used (ends before the window) |

The code paths for Bloomberg-style caps are kept and tested on `data/synthetic/`. Those
synthetic numbers check the code only and **must not appear in the report**.

## 2. Methods

**Curve (SR3 futures).** The SR3 rate is `100 − price`: SOFR compounded over the reference
quarter (third Wednesday to third Wednesday), quoted ACT/360. All market rates, strikes, premia
and vols are scaled by 365/360 to match the model's ACT/365 year fractions. The contract whose
quarter is already running (Sep-26) becomes a deposit stub to 16 Dec 2026. (Shortcut: there are
no daily SOFR fixings, so the stub assumes the SOFR already fixed equals the futures rate.)

A future is daily-margined, so its rate is the risk-neutral *expectation* of compounded SOFR.
That sits above the forward rate by a convexity adjustment. Under Hull–White it has a closed form:
`(P(0,t1)/P(0,t2))·(e^C − 1)/τ`, with `C = V(t2) − V(t1) − Cov(∫₀^{t1}x, ∫_{t1}^{t2}x)`. We
subtract it, then solve for the node discount factors so that the **same** C² natural cubic spline
on `ln P(0,t)` reprices every instrument to 1e-10. The adjustment depends on (κ, σ), and (κ, σ)
are calibrated on the curve, so the two are iterated to a fixed point. This converges in about
three rounds.

**Vol quotes (SR3 options).** A put on the futures price pays `max(R − K, 0)`, which is a
caplet. A call on the price is a floorlet. Strikes are taken at ATM (the listed strike nearest
the futures rate) and at ±50/±100 bp. Each strike's normal vol is inverted from the
**out-of-the-money** premium with the European Bachelier formula, then used for both the cap and
the floor (as in a vol surface). Using OTM premia matters because SR3 options are American (see
§3.4), and early exercise has negligible value for OTM options.

**Hull–White pricing of an option on a SOFR future.** Under HW, `1 + τR_fut(T₀)` is lognormal,
with total vol `b·σ·√((1 − e^{−2κT₀})/2κ)`, where `b = (e^{−κ(t1−T₀)} − e^{−κ(t2−T₀)})/κ`. This
gives an exact Black formula. Premia are discounted from expiry. The model price is converted
back into a normal vol so that model and market are compared in the same units.

**Calibration and out-of-sample split** (`configs/conventions.yaml`, `sr3:` block):
- **Calibration:** ATM caplets at the Sep-27, Sep-28 and Sep-29 expiries (≈1Y/2Y/3Y), fitted by
  least squares on normal-vol errors in bp. κ ∈ [0.001, 2].
- **OOS term structure:** the 17 other ATM expiries.
- **OOS moneyness:** ±50/±100 bp strikes at 0.2/0.45/0.95/1.96/2.96/3.96Y.
- **Parity:** every strike with both premia (1,630 pairs).

The calibration function only accepts a `CalibrationSet`, so no OOS quote can reach it.

**Eris → rate changes.** A long Eris future is a receive-fixed swap with a fixed coupon:
`price = 100 + NPV + accrual terms`. The coupons are not in the data, so rate *levels* can't be
recovered, but the daily change is `ΔS = −ΔP / (100 × annuity)`. Each day uses the contract with
the highest open interest on the *previous* day (no look-ahead). Shortcut: the annuities use a
flat 4%, so a 1% level error scales a 10Y change by about 5%.

**PCA and hedging.** Eigen-decomposition of the covariance of demeaned daily changes across 11
tenors (1Y–30Y). Signs are fixed so that Level > 0, Slope rises at the long end, and Curvature
has the belly up. Hedge test: PCA is estimated on Jul-23 → Sep-25, and hedges are tested on
Oct-25 → Sep-26 (252 days, out of sample). The target is +1 DV01 at 7Y. Two hedges are compared:
level-only (10Y) and a 3-factor hedge (2Y/10Y/30Y, minimum-norm notionals that zero all three
factor exposures).

## 3. Results

### 3.1 Curve

| | 3M | 1Y | 2Y | 5Y | 9Y |
|---|---|---|---|---|---|
| Zero rate (cont. comp.) | 4.03% | 4.49% | 4.69% | 4.75% | 4.78% |

The futures convexity adjustment grows from 0.1 bp (Dec-26) to **60 bp at 9Y** (67 bp on the
last contract). Raw futures rates climb to 5.42% at 9Y, while the convexity-adjusted forwards are
flat at about 4.8–4.86% from 4Y on. Without the adjustment the long end would be badly biased.

### 3.2 Data check: Eris against SR3

On the 88 days where both are available (May–Sep 2026), Eris daily changes match the par-swap
changes implied by the SR3 curve:

| Tenor | 1Y | 2Y | 3Y | 5Y | 7Y | 9Y vs 10Y |
|---|---|---|---|---|---|---|
| Correlation | 0.992 | 0.997 | 0.998 | 0.998 | 0.995 | 0.983 |
| Beta | 1.15 | 1.04 | 1.00 | 1.00 | 0.93 | 0.90 |

The 1Y beta is above 1 because the front 1Y Eris contract is a forward-starting 1Y (from
December), not spot. *Cumulative* Eris changes drift upward by about 0.2–0.3 bp/day. That's
roll-down: each contract is fixed to calendar dates and slides along an inverted curve. PCA
demeans the changes, so the drift doesn't affect it, but Eris can't be used for rate levels.

### 3.3 PCA (817 daily changes)

| | Level | Slope | Curvature | Total |
|---|---|---|---|---|
| Explained variance | 89.4% | 7.3% | 1.9% | **98.7%** |

The loadings have the textbook shapes. Curvature is dominated by the 1Y point (−0.85), which
reflects Fed-path news hitting the front end. The 7Y and 12Y points are noisier, because those
Eris contracts trade less.

**Hedging a 7Y position** (variance reduction):

| Hedge | Notionals | In-sample | Out-of-sample |
|---|---|---|---|
| Level only | 10Y −0.80 | 72.4% | **90.6%** |
| 3-factor PCA | 2Y −0.07, 10Y −2.16, 30Y +1.93 | **84.7%** | 84.4% |

In-sample, the 3-factor hedge wins, as theory predicts. Out of sample the ranking flips. The
3-factor hedge needs large offsetting 10Y/30Y legs, which carry noise outside the three factors
(PC4+ is 1.3% of variance), and the test year was dominated by level moves. I tried five
different 3-factor instrument sets; all got 81–86% out of sample, while single-instrument hedges
got 91–93%. The finding is robust to the instrument choice: **hedging more factors is not
automatically better out of sample.**

### 3.4 Hull–White calibration and out-of-sample errors

**κ̂ = 0.001 (lower bound), σ̂ = 118.7 bp.** The fit hits the bound for a reason. Market ATM
normal vols **rise** with expiry: about 60 bp under 3 months, 85 bp at 0.3–0.45Y, 102 bp at
0.7Y, then a flat 113–127 bp from 1Y to 4Y. With constant κ > 0, HW can only produce caplet vols
that are flat or *falling* in expiry. The best it can do is κ → 0, i.e. Ho–Lee: one flat vol.

| Bucket | n | Mean error | RMSE | Max abs |
|---|---|---|---|---|
| Calibration | 3 | 0.0 bp | 4.9 bp | 7.0 bp |
| OOS term structure | 17 | +15.8 bp | 29.8 bp | 63.1 bp |
| OOS moneyness | 48 | +4.7 bp | 17.9 bp | 52.4 bp |

- **Term structure:** from 1.2Y to 4Y the errors are within ±7 bp. Below 1Y the model is
  **too high by 18–63 bp**, because the market prices low short-dated vol (a well-anchored policy
  path). Constant-parameter HW can't produce this; a time-dependent σ(t) is the natural extension.
- **Moneyness:** at 2–4Y, high-strike (OTM cap) vols are 7–19 bp above the model (0–7 bp at 1Y). That's a
  payer skew, which Gaussian HW (normal rates, no smile) can't produce. At 0.2–0.45Y the errors
  are mostly the term-structure miss above.
- **Tree check:** the trinomial tree (48 steps/yr) matches the closed-form caps to within 0.2%
  for 1–9Y caps.

### 3.5 Put–call (caplet–floorlet) parity on independent premia

European parity is `C − P = D(T₀)·(F − K)`, with `D` from our curve.

| \|K − F\| | ATM ≤12.5bp | 12.5–50bp | 50–100bp | 100–200bp | >200bp |
|---|---|---|---|---|---|
| Mean \|residual\| | **0.18 bp** | 0.78 bp | 2.0 bp | 6.5 bp | 26.0 bp |

Parity holds almost exactly near the money. The breakdown grows with moneyness and expiry
(mean residual +0.04 bp at 0.04Y up to +12.7 bp at 3Y). The discount factor implied by `C − P`
is always **above** the curve's (0.914 against 0.829 at 4Y), so `C − P` sits closer to the
undiscounted `F − K`. That's what CME's American-style SR3 options with up-front premium
should show: deep-ITM options are worth at least intrinsic, so early exercise breaks European
parity. Because the call and put premia are *independent* settlement prices, this is a genuine
test. With VCUB (one vol for the cap and the floor) parity would hold by construction.

## 4. Limitations to state in the report

1. **No OIS swaps or OTC caps.** The curve ends at 9.7Y, and options reach 4Y instead of 20Y.
2. **Single-curve, ACT/365 model** applied to ACT/360 market quotes, rescaled by 365/360.
3. **Deposit stub** assumes the SOFR already fixed this quarter equals the futures rate.
4. **American options valued as European.** This is fine for the OTM premia used for vols, but
   it's the reason European parity fails deep ITM.
5. **Eris levels unavailable:** changes only, with flat-4% annuities. This was validated
   against SR3 (correlation ≥ 0.98).
6. **κ at its lower bound:** the data rejects constant-κ>0 HW for this vol term structure, and
   the interface does not allow κ ≤ 0.

## 5. Reproduce

```bash
pip install -e ".[dev]"
# Put the Databento folders under data/raw/databento/ (gitignored; a symlink is fine)
python pipelines/prepare_databento.py      # ~1 min -> data/processed/*.parquet
python pipelines/run_all.py --mode databento
python pipelines/run_all.py --mode synthetic   # code check against known answers
pytest -q
```
