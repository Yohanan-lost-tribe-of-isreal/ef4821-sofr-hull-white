# Hull–White (1994) Recombining Trinomial Tree Specification

**Authoritative References:** Hull & White (1994), *"Numerical Procedures for Implementing Term Structure Models I: Single-Factor Models"*; Brigo & Mercurio (2006), *Interest Rate Models — Theory and Practice*, Section 3.3.2; QuantLib Issue #2864 (small-$\kappa$ cancellation).

**Scope:** Implements `src/sofr_hw/models/hw_tree.py` (Node `N9A`). Consumes **Tier-1 `curve.df(t)` ONLY** and frozen `HullWhiteParams(kappa, sigma)`. Never calls `curve.inst_forward(t)`.

---

## 1. State Decomposition & Time Grid

Decompose the one-factor Hull–White short rate $dr_t = (\theta(t) - \kappa r_t)\,dt + \sigma\,dB_t$ ($\kappa > 0, \sigma > 0$ constant) as:
$$r(t) = x(t) + \alpha(t), \qquad dx(t) = -\kappa x(t)\,dt + \sigma\,dB(t), \qquad x(0) = 0$$

- **Uniform Time Grid:** Choose `steps_per_year = 48` so $\Delta t = 1/48$ yr and every quarterly accrual date $T_i = 0.25 k$ lands on an exact grid index $m_i = 12 k$ ($t_m = m \Delta t$, $m = 0, 1, \dots, N_{\text{steps}}$ where $N_{\text{steps}} = \lceil T_{\max} / \Delta t \rceil$).
- **Exact One-Step OU Moments (Small-$\kappa$ Safe):**
  $$M = e^{-\kappa \Delta t} - 1 = \operatorname{expm1}(-\kappa \Delta t)$$
  $$V = \frac{\sigma^2}{2\kappa}\bigl(1 - e^{-2\kappa \Delta t}\bigr) = \begin{cases} \dfrac{\sigma^2}{2\kappa}\bigl(-\operatorname{expm1}(-2\kappa \Delta t)\bigr), & 2\kappa\Delta t \ge 10^{-6} \\[6pt] \sigma^2 \Delta t\left(1 - \kappa\Delta t + \dfrac{2}{3}(\kappa\Delta t)^2\right), & 2\kappa\Delta t < 10^{-6} \end{cases}$$
- **State Spacing:**
  $$\Delta x = \sqrt{3 V}$$
  At step $m$, integer state index $j$ corresponds to $x_j = j\,\Delta x$ and piecewise-constant short rate $r_{m,j} = \alpha_m + j\,\Delta x$ over $[t_m, t_{m+1}]$.

---

## 2. Branching Geometry & Non-Negative Transition Probabilities

To ensure mean reversion keeps all transition probabilities strictly positive ($p_u, p_m, p_d > 0$), define the vertical branching cutoff:
$$j_{\max} = \left\lceil \frac{0.184}{-M} \right\rceil$$
*(Derived from $1 - \sqrt{2/3} \approx 0.183503$, the exact lower positivity root of $p_m$ in the outer branching regime.)*

- **Memory Guard for Small $\kappa$ (Critical when $\hat{\kappa} \to 0.001$):**
  At $\kappa = 0.001$ and $\Delta t = 1/48$, $j_{\max} \approx 8{,}832$, whereas a 10Y tree has only $N_{\text{steps}} = 480$. Therefore, the active half-width at step $m$ MUST be:
  $$j_m = \min(m, j_{\max}), \qquad j \in \{-j_m, \dots, +j_m\}$$
  Do NOT pre-allocate dense arrays of size $2 j_{\max} + 1$.

Let $\eta = j M$ (note $M < 0$, so $\eta < 0$ for $j > 0$ and $\eta > 0$ for $j < 0$). Every branching regime matches exact conditional mean $\mathbb{E}[\Delta J] = j M$ and second moment $\mathbb{E}[(\Delta J)^2] = \frac{1}{3} + j^2 M^2$:

1. **Standard Branching ($|j| < j_{\max}$)** — transitions to $k \in \{j+1,\; j,\; j-1\}$:
   $$p_u = \frac{1}{6} + \frac{j^2 M^2 + j M}{2}, \qquad p_m = \frac{2}{3} - j^2 M^2, \qquad p_d = \frac{1}{6} + \frac{j^2 M^2 - j M}{2}$$

2. **Upper Boundary Branching ($j = +j_{\max}$)** — transitions downward to $k \in \{j,\; j-1,\; j-2\}$:
   $$p_u = \frac{7}{6} + \frac{j^2 M^2 + 3 j M}{2}, \qquad p_m = -\frac{1}{3} - j^2 M^2 - 2 j M, \qquad p_d = \frac{1}{6} + \frac{j^2 M^2 + j M}{2}$$

3. **Lower Boundary Branching ($j = -j_{\max}$)** — transitions upward to $k \in \{j+2,\; j+1,\; j\}$:
   $$p_u = \frac{1}{6} + \frac{j^2 M^2 - j M}{2}, \qquad p_m = -\frac{1}{3} - j^2 M^2 + 2 j M, \qquad p_d = \frac{7}{6} + \frac{j^2 M^2 - 3 j M}{2}$$

**Hard Runtime Assertion:** Assert `p_u >= 0 and p_m >= 0 and p_d >= 0` and `abs(p_u + p_m + p_d - 1.0) < 1e-12` at every active node $(m, j)$.

---

## 3. Exact Term-Structure Calibration (Arrow–Debreu Forward Induction)

Let $Q_{m, j}$ denote the $t=0$ Arrow–Debreu state price paying `$1` at node $(m, j)$.

1. **Initialize:** $Q_{0, 0} = 1.0$.
2. **Loop for $m = 0, 1, \dots, N_{\text{steps}} - 1$:**
   - Query Tier-1 market discount factor $P^{\text{mkt}}(0, t_{m+1}) = \text{curve.df}(t_{m+1})$.
   - Compute deterministic shift $\alpha_m$ in closed form:
     $$\alpha_m = \frac{1}{\Delta t} \ln\!\left(\frac{\sum_{j=-j_m}^{j_m} Q_{m, j}\, e^{-j\,\Delta x\,\Delta t}}{P^{\text{mkt}}(0, t_{m+1})}\right)$$
   - Compute one-step discount factors $d_{m, j} = e^{-(\alpha_m + j\,\Delta x)\Delta t}$.
   - Propagate state prices to step $m+1$ (zero-initialized over $-j_{m+1} \dots +j_{m+1}$):
     $$Q_{m+1, k} \mathrel{+}= Q_{m, j}\, p_{j \to k}\, d_{m, j} \qquad \forall\, k \in \text{children}(j)$$

**Exact-Fit Verification Gate:** At every step $m = 1, \dots, N_{\text{steps}}$:
$$\left|\sum_{j=-j_m}^{j_m} Q_{m, j} - P^{\text{mkt}}(0, t_m)\right| < 10^{-8}$$

---

## 4. Option Valuation on the Tree (Caplets, Floorlets, Caps & Floors)

To price a single caplet or floorlet covering $[T_{i-1}, T_i]$ ($\tau = T_i - T_{i-1}$) with fixed strike $K$:

1. Locate exact integer grid indices $m_1 = \operatorname{round}(T_{i-1}/\Delta t)$ and $m_2 = \operatorname{round}(T_i/\Delta t)$ (assert $|m_1\Delta t - T_{i-1}| < 10^{-9}$ and $|m_2\Delta t - T_i| < 10^{-9}$).
2. **Conditional ZCB Price $P^{\text{tree}}(T_{i-1}, T_i; j)$ via Sub-Tree Backward Induction:**
   - Set terminal vector $B_{m_2, j} = 1.0$ for all $j \in \{-j_{m_2}, \dots, +j_{m_2}\}$.
   - For $m = m_2 - 1$ down to $m_1$:
     $$B_{m, j} = d_{m, j} \sum_{k \in \text{children}(j)} p_{j \to k}\, B_{m+1, k}$$
   - Then $P^{\text{tree}}(T_{i-1}, T_i; j) = B_{m_1, j}$.
3. **Reset-Date Folded Payoff at $m_1$ (Bond-Option Identity):**
   - With $K_P = \frac{1}{1 + K\tau}$:
     $$W_{m_1, j}^{\text{caplet}} = (1 + K\tau)\max\!\left(0,\; K_P - B_{m_1, j}\right)$$
     $$W_{m_1, j}^{\text{floorlet}} = (1 + K\tau)\max\!\left(0,\; B_{m_1, j} - K_P\right)$$
4. **Present Value at $t = 0$ (Exact Arrow–Debreu Contraction):**
   $$V_0 = \sum_{j = -j_{m_1}}^{j_{m_1}} Q_{m_1, j}\, W_{m_1, j}$$
   *(Mathematically identical to backward-inducing $W_{m_1, j}$ from $m_1$ down to $0$; verify both paths match to $< 10^{-12}$ in `tests/test_hw_and_parity.py`.)*
5. **Multi-Period Cap / Floor:** Sum over $i = 2, \dots, N$ when `exclude_first=True` (spot-starting OTC cap/floor convention).

---

## 5. Required Unit-Test Benchmarks (`tests/test_hw_and_parity.py`)

- All branching probabilities strictly non-negative across $\kappa \in \{0.001, 0.03, 0.5\}$.
- Zero-coupon bond repricing error $|P^{\text{tree}}(0, t_m) - P^{\text{mkt}}(0, t_m)| < 10^{-8}$ at every step.
- Arrow–Debreu contraction matches full backward induction to `< 1e-12`.
- At `steps_per_year = 48`, tree cap prices match analytical `hw_cap_price` within **0.2%** across `1Y–9Y` caps, and converge to `< 1e-4` as `steps_per_year` increases.
- Tree parity `tree_cap - tree_floor - forward_payer_swap_pv` equals `0` within `< 1e-10`.