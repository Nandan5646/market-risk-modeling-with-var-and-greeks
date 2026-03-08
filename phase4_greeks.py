"""
================================================================================
PHASE 4 — OPTIONS GREEKS (Black-Scholes)
================================================================================
DATA SOURCE:
  - Spot prices from Phase 1 (last day of simulated price series)
  - Implied volatility: same as GBM sigmas (calibrated to sector vols)
  - Risk-free rate: 5.25% (US Federal Funds Rate, late 2024)
  - Options book: 5 positions constructed in Phase 1
  - Greeks formulas: closed-form Black-Scholes partial derivatives

GREEKS COMPUTED:
  Δ  Delta  — dV/dS        : P&L per $1 move in spot
  Γ  Gamma  — d²V/dS²      : rate of change of delta (curvature)
  ν  Vega   — dV/dσ        : P&L per 1% move in implied vol
  Θ  Theta  — dV/dt        : P&L per 1 calendar day time decay
  ρ  Rho    — dV/dr        : P&L per 1bp move in risk-free rate

AGGREGATION:
  - Position Greeks = unit Greek × qty × multiplier
  - Portfolio Greeks = sum of all position Greeks
  - Dollar Greeks: ΔS, ΓS², νσ for risk attribution

P&L APPROXIMATION (Taylor series):
  dV ≈ Δ·dS + ½·Γ·dS² + ν·dσ + Θ·dt + ρ·dr
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm

np.random.seed(42)


# ══════════════════════════════════════════════════════════════════════════════
# BLACK-SCHOLES PRICING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def bs_d1_d2(S, K, T, r, sigma):
    """Compute d1 and d2 for Black-Scholes formula."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, option_type="call"):
    """
    Black-Scholes option price.
    C = S·N(d1) - K·e^{-rT}·N(d2)
    P = K·e^{-rT}·N(-d2) - S·N(-d1)
    """
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def compute_greeks(S, K, T, r, sigma, option_type="call"):
    """
    Compute all 5 Black-Scholes Greeks analytically.

    Returns dict with:
      price, delta, gamma, vega, theta, rho
    """
    d1, d2 = bs_d1_d2(S, K, T, r, sigma)
    price  = bs_price(S, K, T, r, sigma, option_type)
    Nd1    = norm.cdf(d1)
    nd1    = norm.pdf(d1)   # standard normal PDF at d1

    # ── Delta ────────────────────────────────────────────────────────────────
    # Δ_call = N(d1)    Δ_put  = N(d1) - 1
    delta = Nd1 if option_type == "call" else Nd1 - 1.0

    # ── Gamma ─────────────────────────────────────────────────────────────── 
    # Γ = φ(d1) / (S·σ·√T)  — same for calls and puts
    gamma = nd1 / (S * sigma * np.sqrt(T))

    # ── Vega ─────────────────────────────────────────────────────────────────
    # ν = S·φ(d1)·√T   [per unit σ — divide by 100 for per 1%]
    vega = S * nd1 * np.sqrt(T) / 100    # per 1% change in vol

    # ── Theta ────────────────────────────────────────────────────────────────
    # Θ = -(S·φ(d1)·σ)/(2√T) - r·K·e^{-rT}·N(±d2)   [per year → /365]
    common = -(S * nd1 * sigma) / (2 * np.sqrt(T))
    if option_type == "call":
        theta = (common - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        theta = (common + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365

    # ── Rho ──────────────────────────────────────────────────────────────────
    # ρ_call =  K·T·e^{-rT}·N(d2) / 10000   [per 1bp]
    # ρ_put  = -K·T·e^{-rT}·N(-d2) / 10000
    if option_type == "call":
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 10000
    else:
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 10000

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega" : vega,
        "theta": theta,
        "rho"  : rho,
        "d1"   : d1,
        "d2"   : d2,
        "moneyness": S / K,
    }


# ══════════════════════════════════════════════════════════════════════════════
# OPTIONS BOOK (same as Phase 1)
# ══════════════════════════════════════════════════════════════════════════════

ASSETS_PRICES = {"AAPL": 302.67, "JPM": 180.89, "XOM": 86.11,
                 "MSFT": 676.53, "SPY": 824.78}
SIGMA_MAP     = {"AAPL": 0.25, "JPM": 0.30, "XOM": 0.28, "MSFT": 0.27, "SPY": 0.18}
R_FREE        = 0.0525

OPTIONS_BOOK = [
    {"id": "OPT1", "asset": "AAPL", "S": 302.67, "K": 180.00,
     "T": 60/252, "r": R_FREE, "sigma": 0.25, "type": "call", "qty": 100, "mult": 100},
    {"id": "OPT2", "asset": "AAPL", "S": 302.67, "K": 165.00,
     "T": 60/252, "r": R_FREE, "sigma": 0.25, "type": "put",  "qty": 50,  "mult": 100},
    {"id": "OPT3", "asset": "JPM",  "S": 180.89, "K": 180.89,
     "T": 30/252, "r": R_FREE, "sigma": 0.30, "type": "call", "qty": 80,  "mult": 100},
    {"id": "OPT4", "asset": "MSFT", "S": 676.53, "K": 360.00,
     "T": 90/252, "r": R_FREE, "sigma": 0.27, "type": "call", "qty": 60,  "mult": 100},
    {"id": "OPT5", "asset": "SPY",  "S": 824.78, "K": 430.00,
     "T": 45/252, "r": R_FREE, "sigma": 0.18, "type": "put",  "qty": 200, "mult": 100},
]


# ── Compute Greeks per position ───────────────────────────────────────────────
def compute_book_greeks(options_book):
    rows = []
    for opt in options_book:
        g = compute_greeks(opt["S"], opt["K"], opt["T"],
                           opt["r"], opt["sigma"], opt["type"])
        scale = opt["qty"] * opt["mult"]   # position size (contracts × multiplier)
        rows.append({
            "ID"         : opt["id"],
            "Asset"      : opt["asset"],
            "Type"       : opt["type"].upper(),
            "Spot"       : opt["S"],
            "Strike"     : opt["K"],
            "T(days)"    : round(opt["T"] * 252),
            "Moneyness"  : round(g["moneyness"], 3),
            "Price"      : round(g["price"], 4),
            "Qty×Mult"   : scale,
            # Unit Greeks
            "Δ_unit"     : round(g["delta"], 4),
            "Γ_unit"     : round(g["gamma"], 6),
            "ν_unit"     : round(g["vega"],  4),
            "Θ_unit"     : round(g["theta"], 4),
            "ρ_unit"     : round(g["rho"],   6),
            # Position Greeks (unit × scale)
            "Δ_pos"      : round(g["delta"] * scale, 2),
            "Γ_pos"      : round(g["gamma"] * scale, 4),
            "ν_pos"      : round(g["vega"]  * scale, 2),
            "Θ_pos"      : round(g["theta"] * scale, 2),
            "ρ_pos"      : round(g["rho"]   * scale, 4),
            # Dollar Greeks
            "$Δ"         : round(g["delta"] * scale * opt["S"], 0),
            "$Γ"         : round(0.5 * g["gamma"] * scale * opt["S"]**2, 0),
        })
    return pd.DataFrame(rows)


# ── Run Phase 4 ───────────────────────────────────────────────────────────────
print("=" * 70)
print("PHASE 4 — OPTIONS GREEKS (Black-Scholes)")
print("=" * 70)

greeks_df = compute_book_greeks(OPTIONS_BOOK)

print(f"\n── Unit Greeks per Option ──")
unit_cols = ["ID", "Asset", "Type", "Spot", "Strike", "Moneyness",
             "Price", "Δ_unit", "Γ_unit", "ν_unit", "Θ_unit", "ρ_unit"]
print(greeks_df[unit_cols].to_string(index=False))

print(f"\n── Position Greeks (unit × qty × multiplier) ──")
pos_cols = ["ID", "Asset", "Type", "Qty×Mult", "Δ_pos", "Γ_pos", "ν_pos", "Θ_pos", "ρ_pos"]
print(greeks_df[pos_cols].to_string(index=False))

# Portfolio aggregate Greeks
print(f"\n── Portfolio Aggregate Greeks ──")
agg = {g: greeks_df[f"{g}_pos"].sum()
       for g in ["Δ", "Γ", "ν", "Θ", "ρ"]}
print(f"   Total Δ  (Delta)  : {agg['Δ']:>12,.2f}  [units: shares equivalent]")
print(f"   Total Γ  (Gamma)  : {agg['Γ']:>12,.6f}  [units: delta per $1 move]")
print(f"   Total ν  (Vega)   : {agg['ν']:>12,.2f}  [$/1% vol change]")
print(f"   Total Θ  (Theta)  : {agg['Θ']:>12,.2f}  [$/calendar day]")
print(f"   Total ρ  (Rho)    : {agg['ρ']:>12,.4f}  [$/1bp rate change]")

# P&L Sensitivity scenarios
print(f"\n── P&L Sensitivity Analysis ──")
shocks = [
    ("Spot +1%",    "dS",  0.01,   "delta"),
    ("Spot -1%",    "dS", -0.01,   "delta"),
    ("Vol  +1%",    "dv",  0.01,   "vega"),
    ("Vol  -1%",    "dv", -0.01,   "vega"),
    ("1 day decay", "dt",  1,      "theta"),
    ("Rate +10bp",  "dr",  10,     "rho"),
]

print(f"   {'Scenario':<18} {'Est. P&L ($)':>14}")
print("   " + "─" * 35)
for label, kind, shock, greek_key in shocks:
    if kind == "dS":
        # ΔdS + ½Γ(dS)²
        total_pnl = 0
        for opt in OPTIONS_BOOK:
            g = compute_greeks(opt["S"], opt["K"], opt["T"],
                               opt["r"], opt["sigma"], opt["type"])
            scale = opt["qty"] * opt["mult"]
            dS = opt["S"] * shock
            pnl = (g["delta"] * dS + 0.5 * g["gamma"] * dS**2) * scale
            total_pnl += pnl
    elif kind == "dv":
        total_pnl = agg["ν"] * shock * 100   # shock in decimal × 100 = % points
    elif kind == "dt":
        total_pnl = agg["Θ"] * shock
    elif kind == "dr":
        total_pnl = agg["ρ"] * shock
    print(f"   {label:<18} ${total_pnl:>12,.0f}")


# ── Visualisation ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12), facecolor="#0a0e1a")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)
colors = ["#00d4ff", "#ff6b35", "#7fff6b", "#b06bff", "#ffc832"]

# Plot 1: Delta vs Spot (for each option)
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor("#0f1525")
for i, opt in enumerate(OPTIONS_BOOK):
    spot_range = np.linspace(opt["S"] * 0.7, opt["S"] * 1.3, 200)
    deltas = [compute_greeks(s, opt["K"], opt["T"], opt["r"],
                             opt["sigma"], opt["type"])["delta"]
              for s in spot_range]
    ax1.plot(spot_range, deltas, color=colors[i], lw=1.8,
             label=f"{opt['id']} {opt['type'].upper()}")
    ax1.axvline(opt["S"], color=colors[i], lw=0.5, ls=":", alpha=0.5)
ax1.axhline(0, color="#1a2035", lw=1)
ax1.set_title("Delta vs Spot Price", color="white", fontsize=10, pad=8)
ax1.set_xlabel("Spot Price", color="#4a5568", fontsize=8)
ax1.set_ylabel("Delta", color="#4a5568", fontsize=8)
ax1.legend(framealpha=0, labelcolor="white", fontsize=7)
ax1.tick_params(colors="#4a5568", labelsize=7)
for sp in ax1.spines.values(): sp.set_color("#1a2035")
ax1.grid(True, color="#1a2035", lw=0.5)

# Plot 2: Gamma vs Spot
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor("#0f1525")
for i, opt in enumerate(OPTIONS_BOOK):
    spot_range = np.linspace(opt["S"] * 0.7, opt["S"] * 1.3, 200)
    gammas = [compute_greeks(s, opt["K"], opt["T"], opt["r"],
                             opt["sigma"], opt["type"])["gamma"]
              for s in spot_range]
    ax2.plot(spot_range, gammas, color=colors[i], lw=1.8, label=opt["id"])
    ax2.axvline(opt["S"], color=colors[i], lw=0.5, ls=":", alpha=0.5)
ax2.set_title("Gamma vs Spot Price", color="white", fontsize=10, pad=8)
ax2.set_xlabel("Spot Price", color="#4a5568", fontsize=8)
ax2.set_ylabel("Gamma", color="#4a5568", fontsize=8)
ax2.legend(framealpha=0, labelcolor="white", fontsize=7)
ax2.tick_params(colors="#4a5568", labelsize=7)
for sp in ax2.spines.values(): sp.set_color("#1a2035")
ax2.grid(True, color="#1a2035", lw=0.5)

# Plot 3: Vega vs Spot
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor("#0f1525")
for i, opt in enumerate(OPTIONS_BOOK):
    spot_range = np.linspace(opt["S"] * 0.7, opt["S"] * 1.3, 200)
    vegas = [compute_greeks(s, opt["K"], opt["T"], opt["r"],
                            opt["sigma"], opt["type"])["vega"]
             for s in spot_range]
    ax3.plot(spot_range, vegas, color=colors[i], lw=1.8, label=opt["id"])
ax3.set_title("Vega vs Spot Price (per 1% vol)", color="white", fontsize=10, pad=8)
ax3.set_xlabel("Spot Price", color="#4a5568", fontsize=8)
ax3.set_ylabel("Vega ($)", color="#4a5568", fontsize=8)
ax3.legend(framealpha=0, labelcolor="white", fontsize=7)
ax3.tick_params(colors="#4a5568", labelsize=7)
for sp in ax3.spines.values(): sp.set_color("#1a2035")
ax3.grid(True, color="#1a2035", lw=0.5)

# Plot 4: Theta decay over time (OPT1 AAPL call)
ax4 = fig.add_subplot(gs[1, 0])
ax4.set_facecolor("#0f1525")
opt_theta = OPTIONS_BOOK[0]
t_range = np.linspace(1/252, opt_theta["T"], 100)
thetas  = [compute_greeks(opt_theta["S"], opt_theta["K"], t, opt_theta["r"],
                          opt_theta["sigma"], "call")["theta"]
           for t in t_range]
prices_t = [bs_price(opt_theta["S"], opt_theta["K"], t, opt_theta["r"],
                     opt_theta["sigma"], "call")
            for t in t_range]
ax4.plot([t*252 for t in t_range], thetas, color="#ffc832", lw=2)
ax4.set_title("Theta Decay — AAPL Call", color="white", fontsize=10, pad=8)
ax4.set_xlabel("Days to Expiry", color="#4a5568", fontsize=8)
ax4.set_ylabel("Theta ($/day)", color="#4a5568", fontsize=8)
ax4.tick_params(colors="#4a5568", labelsize=7)
for sp in ax4.spines.values(): sp.set_color("#1a2035")
ax4.grid(True, color="#1a2035", lw=0.5)

# Plot 5: Portfolio Greeks bar chart
ax5 = fig.add_subplot(gs[1, 1])
ax5.set_facecolor("#0f1525")
greek_names = ["Δ_pos", "Γ_pos", "ν_pos", "Θ_pos"]
greek_labels = ["Delta\n(shares)", "Gamma\n(×100)", "Vega\n($/1%)", "Theta\n($/day)"]
greek_vals = [
    greeks_df["Δ_pos"].sum(),
    greeks_df["Γ_pos"].sum() * 100,
    greeks_df["ν_pos"].sum(),
    greeks_df["Θ_pos"].sum(),
]
bar_colors = [c if v >= 0 else "#ff3b3b" for c, v in zip(colors, greek_vals)]
bars = ax5.bar(greek_labels, greek_vals, color=bar_colors, alpha=0.8, edgecolor="none")
ax5.axhline(0, color="#4a5568", lw=1)
ax5.set_title("Portfolio Aggregate Greeks", color="white", fontsize=10, pad=8)
ax5.tick_params(colors="#4a5568", labelsize=8)
for sp in ax5.spines.values(): sp.set_color("#1a2035")
ax5.grid(True, color="#1a2035", lw=0.5, axis="y")
for bar, val in zip(bars, greek_vals):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f"{val:,.0f}", ha="center", va="bottom" if val >= 0 else "top",
             color="white", fontsize=7)

# Plot 6: P&L sensitivity tornado
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor("#0f1525")
scenario_names = ["S +1%", "S −1%", "Vol +1%", "Vol −1%", "1d decay", "Rate +10bp"]
scenario_pnls  = []
for label, kind, shock, _ in shocks:
    if kind == "dS":
        total_pnl = sum(
            (compute_greeks(o["S"], o["K"], o["T"], o["r"], o["sigma"], o["type"])["delta"] * o["S"] * shock +
             0.5 * compute_greeks(o["S"], o["K"], o["T"], o["r"], o["sigma"], o["type"])["gamma"] * (o["S"]*shock)**2)
            * o["qty"] * o["mult"]
            for o in OPTIONS_BOOK
        )
    elif kind == "dv":
        total_pnl = agg["ν"] * shock * 100
    elif kind == "dt":
        total_pnl = agg["Θ"] * shock
    elif kind == "dr":
        total_pnl = agg["ρ"] * shock
    scenario_pnls.append(total_pnl)

bar_c = ["#00c851" if v >= 0 else "#ff3b3b" for v in scenario_pnls]
ax6.barh(scenario_names, [v/1e3 for v in scenario_pnls], color=bar_c, alpha=0.8)
ax6.axvline(0, color="#4a5568", lw=1)
ax6.set_title("P&L Sensitivity ($K)", color="white", fontsize=10, pad=8)
ax6.set_xlabel("P&L ($K)", color="#4a5568", fontsize=8)
ax6.tick_params(colors="#4a5568", labelsize=8)
for sp in ax6.spines.values(): sp.set_color("#1a2035")
ax6.grid(True, color="#1a2035", lw=0.5, axis="x")

fig.suptitle("Phase 4 — Options Greeks  |  Black-Scholes  |  Δ · Γ · ν · Θ · ρ",
             color="white", fontsize=13, fontweight="bold", y=0.98)
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase4_greeks.png", dpi=150,
            bbox_inches="tight", facecolor="#0a0e1a")
plt.close()
print("\n[✓] Chart saved → phase4_greeks.png")
print("\nPhase 4 complete. Proceeding to Phase 5 (Stress Testing).")
