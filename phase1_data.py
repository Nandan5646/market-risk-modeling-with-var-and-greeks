"""
================================================================================
PHASE 1 — DATA & PORTFOLIO SETUP
================================================================================
DATA SOURCE:
  - Synthetic price data generated via Geometric Brownian Motion (GBM)
  - Parameters calibrated to real-world equity statistics:
      * Annual returns  : 8–15%  (typical S&P 500 constituents)
      * Annual vol      : 15–40% (AAPL ~25%, JPM ~30%, SPY ~18%)
      * Correlations    : sector-realistic (0.3–0.8 range)
  - Options data generated using Black-Scholes-consistent parameters
  - In production: replace generate_prices() with yfinance / Bloomberg / Refinitiv feed

WHAT THIS PHASE PRODUCES:
  - price_df       : DataFrame of daily prices (500 trading days, 5 assets)
  - returns_df     : Daily log-returns
  - cov_matrix     : 5×5 annualised covariance matrix
  - corr_matrix    : 5×5 correlation matrix
  - portfolio      : Dict of asset weights
  - options_book   : List of option positions for Greeks (Phase 4)
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Portfolio Definition ──────────────────────────────────────────────────────
ASSETS = ["AAPL", "JPM", "XOM", "MSFT", "SPY"]
PORTFOLIO_VALUE = 10_000_000   # $10M total portfolio
WEIGHTS = np.array([0.25, 0.20, 0.15, 0.25, 0.15])   # must sum to 1

# Calibrated GBM parameters (annualised)
MU    = np.array([0.12, 0.10, 0.08, 0.14, 0.10])      # expected returns
SIGMA = np.array([0.25, 0.30, 0.28, 0.27, 0.18])      # volatilities

# Realistic sector correlation matrix
#           AAPL   JPM   XOM   MSFT   SPY
RHO = np.array([
    [1.00,  0.35,  0.20,  0.75,  0.70],   # AAPL
    [0.35,  1.00,  0.30,  0.32,  0.65],   # JPM
    [0.20,  0.30,  1.00,  0.18,  0.55],   # XOM
    [0.75,  0.32,  0.18,  1.00,  0.72],   # MSFT
    [0.70,  0.65,  0.55,  0.72,  1.00],   # SPY
])

T_DAYS    = 500    # 2 trading years of history
S0        = np.array([175.0, 145.0, 60.0, 380.0, 450.0])   # starting prices
DT        = 1 / 252   # daily time step


def generate_prices(S0, mu, sigma, rho, n_days, dt=1/252, seed=42):
    """
    Multivariate GBM simulation with correlated Brownian motions.

    dS_i = S_i * (mu_i * dt + sigma_i * dW_i)
    where dW is drawn from a multivariate normal with covariance = rho

    Parameters
    ----------
    S0     : array (n_assets,)  — initial prices
    mu     : array (n_assets,)  — annual drift
    sigma  : array (n_assets,)  — annual volatility
    rho    : array (n, n)       — correlation matrix
    n_days : int                — number of trading days
    dt     : float              — time step (1/252 for daily)

    Returns
    -------
    prices : DataFrame (n_days+1, n_assets)
    """
    n = len(S0)

    # Cholesky decomposition of correlation matrix → correlated shocks
    L = np.linalg.cholesky(rho)   # lower-triangular, L @ L.T = rho

    prices = np.zeros((n_days + 1, n))
    prices[0] = S0

    for t in range(1, n_days + 1):
        z = np.random.standard_normal(n)          # independent shocks
        eps = L @ z                                # correlated shocks
        # GBM exact solution for one step
        prices[t] = prices[t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * eps
        )

    dates = pd.bdate_range(end="2024-12-31", periods=n_days + 1)
    return pd.DataFrame(prices, index=dates, columns=ASSETS)


def compute_log_returns(price_df):
    """Log returns: r_t = ln(S_t / S_{t-1})"""
    return np.log(price_df / price_df.shift(1)).dropna()


def compute_portfolio_returns(returns_df, weights):
    """Weighted sum of asset log-returns → portfolio return series"""
    return returns_df @ weights


def build_options_book(price_df):
    """
    Construct a simple options book for Greeks computation (Phase 4).
    Each option: {asset, S, K, T, r, sigma, type, qty, multiplier}

    Data source: prices from price_df (last row = current spot)
    Vol: same SIGMA calibration used for underlying GBM
    Risk-free rate: 5.25% (US Fed Funds as of late 2024)
    """
    S_current = price_df.iloc[-1]
    r = 0.0525   # risk-free rate

    options_book = [
        # AAPL call — slightly OTM
        {"asset": "AAPL", "S": S_current["AAPL"], "K": 180.0,
         "T": 60/252, "r": r, "sigma": SIGMA[0], "type": "call",
         "qty": 100, "multiplier": 100},

        # AAPL put — slightly OTM (hedge)
        {"asset": "AAPL", "S": S_current["AAPL"], "K": 165.0,
         "T": 60/252, "r": r, "sigma": SIGMA[0], "type": "put",
         "qty": 50, "multiplier": 100},

        # JPM call — ATM
        {"asset": "JPM",  "S": S_current["JPM"],  "K": S_current["JPM"],
         "T": 30/252, "r": r, "sigma": SIGMA[1], "type": "call",
         "qty": 80, "multiplier": 100},

        # MSFT call — deep ITM
        {"asset": "MSFT", "S": S_current["MSFT"], "K": 360.0,
         "T": 90/252, "r": r, "sigma": SIGMA[3], "type": "call",
         "qty": 60, "multiplier": 100},

        # SPY put — protective put
        {"asset": "SPY",  "S": S_current["SPY"],  "K": 430.0,
         "T": 45/252, "r": r, "sigma": SIGMA[4], "type": "put",
         "qty": 200, "multiplier": 100},
    ]
    return options_book


# ── Run Phase 1 ───────────────────────────────────────────────────────────────
print("=" * 70)
print("PHASE 1 — DATA & PORTFOLIO SETUP")
print("=" * 70)

# 1. Generate price series
price_df = generate_prices(S0, MU, SIGMA, RHO, T_DAYS)
print(f"\n[1] Price Series Generated")
print(f"    Shape : {price_df.shape}  ({T_DAYS} trading days × {len(ASSETS)} assets)")
print(f"    Range : {price_df.index[0].date()} → {price_df.index[-1].date()}")
print(f"\n    Latest prices:")
for asset, px in price_df.iloc[-1].items():
    print(f"      {asset:6s}: ${px:,.2f}")

# 2. Log returns
returns_df = compute_log_returns(price_df)
print(f"\n[2] Log Returns Computed")
print(f"    Shape : {returns_df.shape}")
print(f"\n    Annualised Stats (×√252):")
print(f"    {'Asset':<8} {'Mean Return':>14} {'Volatility':>12} {'Skew':>8} {'Kurt':>8}")
print("    " + "-" * 56)
for asset in ASSETS:
    r = returns_df[asset]
    print(f"    {asset:<8} {r.mean()*252:>13.2%}  {r.std()*np.sqrt(252):>11.2%}"
          f"  {r.skew():>7.3f}  {r.kurt():>7.3f}")

# 3. Covariance & correlation
cov_matrix  = returns_df.cov() * 252    # annualised
corr_matrix = returns_df.corr()
print(f"\n[3] Covariance Matrix (annualised):\n")
print(pd.DataFrame(cov_matrix, columns=ASSETS, index=ASSETS).to_string())

print(f"\n[4] Correlation Matrix:\n")
print(pd.DataFrame(corr_matrix, columns=ASSETS, index=ASSETS).round(3).to_string())

# 4. Portfolio summary
port_returns = compute_portfolio_returns(returns_df, WEIGHTS)
print(f"\n[5] Portfolio Summary")
print(f"    Total Value        : ${PORTFOLIO_VALUE:,.0f}")
print(f"    Weights            : {dict(zip(ASSETS, WEIGHTS))}")
print(f"    Annual Return (μ)  : {port_returns.mean() * 252:.2%}")
print(f"    Annual Vol  (σ)    : {port_returns.std() * np.sqrt(252):.2%}")
print(f"    Sharpe (rf=5.25%)  : {(port_returns.mean()*252 - 0.0525) / (port_returns.std()*np.sqrt(252)):.3f}")

# 5. Options book
options_book = build_options_book(price_df)
print(f"\n[6] Options Book ({len(options_book)} positions)")
print(f"    {'Asset':<8} {'Type':<6} {'Spot':>8} {'Strike':>8} {'T(days)':>9} {'Qty':>6}")
print("    " + "-" * 52)
for o in options_book:
    print(f"    {o['asset']:<8} {o['type']:<6} {o['S']:>8.2f} {o['K']:>8.2f}"
          f"  {o['T']*252:>6.0f}d  {o['qty']:>5}")

# ── Visualisation ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10), facecolor="#0a0e1a")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

colors = ["#00d4ff", "#ff6b35", "#7fff6b", "#b06bff", "#ffc832"]

# Plot 1: Normalised price series
ax1 = fig.add_subplot(gs[0, :2])
ax1.set_facecolor("#0f1525")
for i, asset in enumerate(ASSETS):
    norm = price_df[asset] / price_df[asset].iloc[0]
    ax1.plot(price_df.index, norm, color=colors[i], lw=1.5, label=asset, alpha=0.9)
ax1.set_title("Normalised Price Series (Base = 1.0)", color="white", fontsize=11, pad=10)
ax1.legend(framealpha=0, labelcolor="white", fontsize=9)
ax1.tick_params(colors="#4a5568", labelsize=8)
ax1.set_facecolor("#0f1525")
for spine in ax1.spines.values(): spine.set_color("#1a2035")
ax1.yaxis.label.set_color("white")
ax1.grid(True, color="#1a2035", lw=0.5)

# Plot 2: Portfolio return distribution
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor("#0f1525")
ax2.hist(port_returns * 100, bins=50, color="#00d4ff", alpha=0.7, edgecolor="none")
ax2.axvline(port_returns.mean()*100, color="#ffc832", lw=1.5, ls="--", label="Mean")
ax2.set_title("Portfolio Daily Returns", color="white", fontsize=11, pad=10)
ax2.tick_params(colors="#4a5568", labelsize=8)
for spine in ax2.spines.values(): spine.set_color("#1a2035")
ax2.legend(framealpha=0, labelcolor="white", fontsize=9)
ax2.set_xlabel("Return (%)", color="#4a5568", fontsize=8)

# Plot 3: Correlation heatmap
ax3 = fig.add_subplot(gs[1, :2])
ax3.set_facecolor("#0f1525")
im = ax3.imshow(corr_matrix.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
ax3.set_xticks(range(len(ASSETS))); ax3.set_yticks(range(len(ASSETS)))
ax3.set_xticklabels(ASSETS, color="white", fontsize=9)
ax3.set_yticklabels(ASSETS, color="white", fontsize=9)
ax3.set_title("Asset Correlation Matrix", color="white", fontsize=11, pad=10)
for i in range(len(ASSETS)):
    for j in range(len(ASSETS)):
        ax3.text(j, i, f"{corr_matrix.values[i,j]:.2f}",
                 ha="center", va="center", fontsize=9,
                 color="black" if abs(corr_matrix.values[i,j]) > 0.5 else "white")
plt.colorbar(im, ax=ax3, shrink=0.8)

# Plot 4: Weight pie chart
ax4 = fig.add_subplot(gs[1, 2])
ax4.set_facecolor("#0f1525")
wedges, texts, autotexts = ax4.pie(
    WEIGHTS, labels=ASSETS, autopct="%1.0f%%",
    colors=colors, startangle=90,
    textprops={"color": "white", "fontsize": 9},
    wedgeprops={"linewidth": 2, "edgecolor": "#0a0e1a"}
)
for a in autotexts: a.set_fontsize(8)
ax4.set_title("Portfolio Weights", color="white", fontsize=11, pad=10)

fig.suptitle("Phase 1 — Portfolio Data Overview", color="white",
             fontsize=14, fontweight="bold", y=0.98)
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase1_data.png", dpi=150,
            bbox_inches="tight", facecolor="#0a0e1a")
plt.close()
print("\n[✓] Chart saved → phase1_data.png")
print("\nPhase 1 complete. Data ready for Phase 2 (VaR & CVaR).")
