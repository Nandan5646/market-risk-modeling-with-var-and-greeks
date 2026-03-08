"""
================================================================================
PHASE 2 — VaR & CVaR COMPUTATION
================================================================================
DATA SOURCE:
  - price_df / returns_df from Phase 1 (GBM-simulated, 500 days)
  - Portfolio weights, covariance matrix from Phase 1
  - Basel III standard: 99% confidence, 10-day holding period
  - Scaling: 1-day VaR → 10-day via √10 rule (Basel III Article 325bc)

METHODS IMPLEMENTED:
  A) Historical Simulation VaR
     - Non-parametric: sort past returns, read 1st percentile
     - No distributional assumption
     - CVaR = mean of all returns below VaR threshold

  B) Monte Carlo VaR
     - 100,000 correlated scenarios via Cholesky decomposition
     - Multivariate normal shocks → correlated asset P&L
     - More stable tail estimates than HS for short histories

  C) Parametric VaR (bonus — for comparison)
     - Variance-Covariance method
     - Assumes normal returns: VaR = -μ + z * σ  (z=2.326 at 99%)
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# ── Re-run Phase 1 to get data ────────────────────────────────────────────────
np.random.seed(42)
ASSETS = ["AAPL", "JPM", "XOM", "MSFT", "SPY"]
WEIGHTS = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
PORTFOLIO_VALUE = 10_000_000
MU    = np.array([0.12, 0.10, 0.08, 0.14, 0.10])
SIGMA = np.array([0.25, 0.30, 0.28, 0.27, 0.18])
RHO = np.array([
    [1.00, 0.35, 0.20, 0.75, 0.70],
    [0.35, 1.00, 0.30, 0.32, 0.65],
    [0.20, 0.30, 1.00, 0.18, 0.55],
    [0.75, 0.32, 0.18, 1.00, 0.72],
    [0.70, 0.65, 0.55, 0.72, 1.00],
])
S0 = np.array([175.0, 145.0, 60.0, 380.0, 450.0])
T_DAYS = 500; DT = 1/252

L = np.linalg.cholesky(RHO)
prices = np.zeros((T_DAYS + 1, len(S0))); prices[0] = S0
for t in range(1, T_DAYS + 1):
    eps = L @ np.random.standard_normal(len(S0))
    prices[t] = prices[t-1] * np.exp((MU - 0.5*SIGMA**2)*DT + SIGMA*np.sqrt(DT)*eps)
dates = pd.bdate_range(end="2024-12-31", periods=T_DAYS + 1)
price_df = pd.DataFrame(prices, index=dates, columns=ASSETS)
returns_df = np.log(price_df / price_df.shift(1)).dropna()
port_returns = returns_df @ WEIGHTS
cov_matrix = returns_df.cov() * 252


# ══════════════════════════════════════════════════════════════════════════════
# METHOD A — HISTORICAL SIMULATION VaR & CVaR
# ══════════════════════════════════════════════════════════════════════════════

def historical_simulation_var(port_returns, confidence=0.99, holding_days=10,
                               portfolio_value=10_000_000):
    """
    Historical Simulation VaR.

    Algorithm:
      1. Compute 1-day portfolio P&L: PnL_t = portfolio_value × r_t
      2. Sort P&L ascending
      3. VaR_1d = -percentile(PnL, 1%)        [Basel III: 99% confidence]
      4. VaR_10d = VaR_1d × √10               [square-root-of-time scaling]
      5. CVaR    = -mean(PnL below -VaR_1d)    [Expected Shortfall]

    Returns
    -------
    var_1d, var_10d, cvar_1d, cvar_10d : float (in $ dollar terms)
    pnl_series : array of daily P&L in $
    """
    pnl = port_returns.values * portfolio_value   # $ P&L per day

    # 1-day VaR at 99%
    var_1d  = -np.percentile(pnl, (1 - confidence) * 100)
    var_10d = var_1d * np.sqrt(holding_days)

    # CVaR (Expected Shortfall) — mean of losses beyond VaR
    tail_losses = pnl[pnl < -var_1d]
    cvar_1d  = -tail_losses.mean() if len(tail_losses) > 0 else var_1d
    cvar_10d = cvar_1d * np.sqrt(holding_days)

    return var_1d, var_10d, cvar_1d, cvar_10d, pnl


# ══════════════════════════════════════════════════════════════════════════════
# METHOD B — MONTE CARLO VaR & CVaR
# ══════════════════════════════════════════════════════════════════════════════

def monte_carlo_var(weights, cov_matrix, mu_daily, confidence=0.99,
                    holding_days=10, portfolio_value=10_000_000,
                    n_simulations=100_000, seed=99):
    """
    Monte Carlo VaR using Cholesky decomposition for correlated shocks.

    Algorithm:
      1. Cholesky: Σ = L L^T  →  correlated returns = L @ z  where z ~ N(0,I)
      2. Simulate n_simulations 1-day portfolio returns
      3. Convert to P&L; compute 1st percentile
      4. Scale to 10-day via √10

    Parameters
    ----------
    weights      : portfolio weight vector
    cov_matrix   : annualised covariance matrix
    mu_daily     : vector of daily expected returns per asset
    """
    rng = np.random.default_rng(seed)
    cov_daily = cov_matrix.values / 252   # daily covariance

    # Cholesky of daily covariance
    L = np.linalg.cholesky(cov_daily)

    # Simulate: shape (n_simulations, n_assets)
    z = rng.standard_normal((n_simulations, len(weights)))
    sim_returns = z @ L.T + mu_daily    # μ + L z  →  correlated returns

    # Portfolio returns
    port_sim = sim_returns @ weights
    pnl_sim  = port_sim * portfolio_value

    # VaR & CVaR
    var_1d  = -np.percentile(pnl_sim, (1 - confidence) * 100)
    var_10d = var_1d * np.sqrt(holding_days)

    tail    = pnl_sim[pnl_sim < -var_1d]
    cvar_1d = -tail.mean() if len(tail) > 0 else var_1d
    cvar_10d = cvar_1d * np.sqrt(holding_days)

    return var_1d, var_10d, cvar_1d, cvar_10d, pnl_sim


# ══════════════════════════════════════════════════════════════════════════════
# METHOD C — PARAMETRIC (Variance-Covariance) VaR
# ══════════════════════════════════════════════════════════════════════════════

def parametric_var(weights, cov_matrix, mu_daily, confidence=0.99,
                   holding_days=10, portfolio_value=10_000_000):
    """
    Variance-Covariance VaR. Assumes normal distribution.

    VaR_1d = portfolio_value × (-μ_p + z_α × σ_p)
    where σ_p = √(w^T Σ w)
    """
    cov_daily = cov_matrix.values / 252
    mu_p      = float(weights @ mu_daily)
    sigma_p   = float(np.sqrt(weights @ cov_daily @ weights))
    z_alpha   = stats.norm.ppf(confidence)          # 2.3263 at 99%

    var_1d  = portfolio_value * (-mu_p + z_alpha * sigma_p)
    var_10d = var_1d * np.sqrt(holding_days)

    # CVaR for normal: E[X | X < -VaR] = μ - σ × φ(z_α) / (1-α)
    cvar_1d = portfolio_value * (
        -mu_p + sigma_p * stats.norm.pdf(z_alpha) / (1 - confidence)
    )
    cvar_10d = cvar_1d * np.sqrt(holding_days)

    return var_1d, var_10d, cvar_1d, cvar_10d


# ── Run All Methods ───────────────────────────────────────────────────────────
mu_daily = (MU / 252)   # annualised → daily

print("=" * 70)
print("PHASE 2 — VaR & CVaR COMPUTATION")
print("=" * 70)

# A: Historical Simulation
hs_var1, hs_var10, hs_cvar1, hs_cvar10, pnl_hist = \
    historical_simulation_var(port_returns)

# B: Monte Carlo
mc_var1, mc_var10, mc_cvar1, mc_cvar10, pnl_mc = \
    monte_carlo_var(WEIGHTS, cov_matrix, mu_daily)

# C: Parametric
p_var1, p_var10, p_cvar1, p_cvar10 = \
    parametric_var(WEIGHTS, cov_matrix, mu_daily)

# Results Table
print(f"\n{'Method':<22} {'VaR 1d ($)':>14} {'VaR 10d ($)':>14} "
      f"{'CVaR 1d ($)':>14} {'CVaR 10d ($)':>14}")
print("─" * 80)
fmt = lambda x: f"${x:>12,.0f}"
for name, v1, v10, c1, c10 in [
    ("Historical Sim",   hs_var1, hs_var10, hs_cvar1, hs_cvar10),
    ("Monte Carlo",      mc_var1, mc_var10, mc_cvar1, mc_cvar10),
    ("Parametric (N)",    p_var1,  p_var10,  p_cvar1,  p_cvar10),
]:
    print(f"  {name:<20} {fmt(v1)}  {fmt(v10)}  {fmt(c1)}  {fmt(c10)}")

print(f"\n  Basel III Capital Requirement (10-day, 99% MC VaR):")
print(f"  ├─ VaR  : {fmt(mc_var10)}  ({mc_var10/PORTFOLIO_VALUE:.2%} of portfolio)")
print(f"  └─ CVaR : {fmt(mc_cvar10)}  ({mc_cvar10/PORTFOLIO_VALUE:.2%} of portfolio)")

# Per-asset standalone VaR
print(f"\n  Per-Asset 1-day VaR (99%, standalone):")
print(f"  {'Asset':<8} {'VaR 1d ($)':>14} {'VaR 10d ($)':>14} {'% Portfolio':>14}")
print("  " + "─" * 54)
for i, asset in enumerate(ASSETS):
    asset_pnl = returns_df[asset].values * PORTFOLIO_VALUE * WEIGHTS[i]
    av1 = -np.percentile(asset_pnl, 1)
    av10 = av1 * np.sqrt(10)
    print(f"  {asset:<8} {fmt(av1)}  {fmt(av10)}  "
          f"{av10/PORTFOLIO_VALUE:>13.2%}")


# ── Diversification Benefit ───────────────────────────────────────────────────
standalone_var_sum = sum(
    -np.percentile(returns_df[a].values * PORTFOLIO_VALUE * WEIGHTS[i], 1)
    for i, a in enumerate(ASSETS)
)
diversification_benefit = standalone_var_sum - hs_var1
print(f"\n  Diversification Benefit:")
print(f"  ├─ Sum of standalone VaRs : ${standalone_var_sum:,.0f}")
print(f"  ├─ Portfolio VaR (HS)     : ${hs_var1:,.0f}")
print(f"  └─ Benefit                : ${diversification_benefit:,.0f}  "
      f"({diversification_benefit/standalone_var_sum:.1%} reduction)")


# ── Visualisation ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 11), facecolor="#0a0e1a")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
colors = ["#00d4ff", "#ff6b35", "#7fff6b", "#b06bff", "#ffc832"]

# Plot 1: HS P&L distribution with VaR / CVaR marked
ax1 = fig.add_subplot(gs[0, :2])
ax1.set_facecolor("#0f1525")
pnl_k = pnl_hist / 1000
n, bins, patches = ax1.hist(pnl_k, bins=60, color="#00d4ff", alpha=0.6,
                              edgecolor="none", density=True)
# Colour the tail red
for patch, left in zip(patches, bins[:-1]):
    if left < -hs_var1/1000:
        patch.set_facecolor("#ff3b3b")
        patch.set_alpha(0.85)
ax1.axvline(-hs_var1/1000,  color="#ffc832", lw=2, ls="--",
            label=f"VaR 99% = ${hs_var1/1e3:,.1f}K")
ax1.axvline(-hs_cvar1/1000, color="#ff6b35", lw=2, ls=":",
            label=f"CVaR 99% = ${hs_cvar1/1e3:,.1f}K")
ax1.set_title("Historical Simulation — P&L Distribution with VaR & CVaR",
              color="white", fontsize=11, pad=10)
ax1.legend(framealpha=0, labelcolor="white", fontsize=9)
ax1.set_xlabel("Daily P&L ($K)", color="#4a5568", fontsize=9)
ax1.tick_params(colors="#4a5568", labelsize=8)
for sp in ax1.spines.values(): sp.set_color("#1a2035")
ax1.grid(True, color="#1a2035", lw=0.5)

# Plot 2: MC P&L distribution
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor("#0f1525")
pnl_mc_k = pnl_mc / 1000
ax2.hist(pnl_mc_k, bins=100, color="#b06bff", alpha=0.6, edgecolor="none", density=True)
ax2.axvline(-mc_var1/1000,  color="#ffc832", lw=2, ls="--",
            label=f"VaR=${mc_var1/1e3:,.1f}K")
ax2.axvline(-mc_cvar1/1000, color="#ff6b35", lw=2, ls=":",
            label=f"CVaR=${mc_cvar1/1e3:,.1f}K")
ax2.set_title("Monte Carlo (100K sims)", color="white", fontsize=11, pad=10)
ax2.legend(framealpha=0, labelcolor="white", fontsize=8)
ax2.set_xlabel("Daily P&L ($K)", color="#4a5568", fontsize=9)
ax2.tick_params(colors="#4a5568", labelsize=8)
for sp in ax2.spines.values(): sp.set_color("#1a2035")

# Plot 3: 10-day VaR comparison bar chart
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_facecolor("#0f1525")
methods = ["Hist.\nSim.", "Monte\nCarlo", "Parametric\n(Normal)"]
var_vals  = [hs_var10, mc_var10, p_var10]
cvar_vals = [hs_cvar10, mc_cvar10, p_cvar10]
x = np.arange(3)
ax3.bar(x - 0.2, np.array(var_vals)/1e3,  0.35, label="VaR",  color="#00d4ff", alpha=0.8)
ax3.bar(x + 0.2, np.array(cvar_vals)/1e3, 0.35, label="CVaR", color="#ff6b35", alpha=0.8)
ax3.set_xticks(x); ax3.set_xticklabels(methods, color="white", fontsize=8)
ax3.set_title("10-Day VaR vs CVaR ($K)", color="white", fontsize=11, pad=10)
ax3.legend(framealpha=0, labelcolor="white", fontsize=9)
ax3.tick_params(colors="#4a5568", labelsize=8)
ax3.set_ylabel("$K", color="#4a5568", fontsize=9)
for sp in ax3.spines.values(): sp.set_color("#1a2035")
ax3.grid(True, color="#1a2035", lw=0.5, axis="y")

# Plot 4: Rolling 30-day VaR
ax4 = fig.add_subplot(gs[1, 1:])
ax4.set_facecolor("#0f1525")
rolling_var = []
window = 30
pnl_s = port_returns.values * PORTFOLIO_VALUE
for i in range(window, len(pnl_s)):
    w_pnl = pnl_s[i-window:i]
    rolling_var.append(-np.percentile(w_pnl, 1))
rv_dates = returns_df.index[window:]
ax4.fill_between(rv_dates, np.array(rolling_var)/1e3, alpha=0.3, color="#00d4ff")
ax4.plot(rv_dates, np.array(rolling_var)/1e3, color="#00d4ff", lw=1.5,
         label="Rolling 30-day VaR 99%")
ax4.axhline(hs_var1/1e3, color="#ffc832", lw=1.5, ls="--", alpha=0.7,
            label=f"Full-period VaR = ${hs_var1/1e3:,.1f}K")
ax4.set_title("Rolling 30-Day VaR (1-day, 99%)", color="white", fontsize=11, pad=10)
ax4.legend(framealpha=0, labelcolor="white", fontsize=9)
ax4.set_ylabel("VaR ($K)", color="#4a5568", fontsize=9)
ax4.tick_params(colors="#4a5568", labelsize=8)
for sp in ax4.spines.values(): sp.set_color("#1a2035")
ax4.grid(True, color="#1a2035", lw=0.5)

fig.suptitle("Phase 2 — VaR & CVaR  |  Basel III  |  99% Confidence · 10-Day Horizon",
             color="white", fontsize=13, fontweight="bold", y=0.98)
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase2_var_cvar.png", dpi=150,
            bbox_inches="tight", facecolor="#0a0e1a")
plt.close()
print("\n[✓] Chart saved → phase2_var_cvar.png")
print("\nPhase 2 complete. VaR values ready for Phase 3 (Backtesting).")
