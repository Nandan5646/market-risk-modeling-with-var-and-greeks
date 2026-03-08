"""
================================================================================
PHASE 5 — STRESS TESTING
================================================================================
DATA SOURCE:
  - Portfolio positions from Phase 1 (equity holdings + options book)
  - Stress parameters calibrated to historical crises:
      Equity Crash  −30%  : 2008 GFC (-38.5%), 2020 COVID (-34%), 1987 Black Monday
      Rate Spike +300bps  : 1994 bond massacre, 2022 Fed hiking cycle (+425bps)
      Liquidity Shock     : 2008 bid-ask widening, GFC repo market freeze
  - Options repriced via full Black-Scholes revaluation under stressed inputs

SCENARIOS:
  1. EQUITY CRASH     : All equity spots ↓30%, vol + 20% (VIX spike), rates ↓50bps
  2. RATE SPIKE       : Risk-free rate +300bps, equity ↓10% (growth selloff), vol +5%
  3. LIQUIDITY SHOCK  : Position size haircut −40%, bid-ask spread ×3, forced unwind
  4. COMBINED (worst) : Equity ↓20%, rates +200bps, liquidity haircut −25%

PORTFOLIO P&L:
  - Equity book  : position_value × return_shock
  - Options book : full revaluation (BS) under stressed S, σ, r
  - Total         : equity_pnl + options_pnl
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm

np.random.seed(42)

# ── Portfolio from Phase 1 ────────────────────────────────────────────────────
ASSETS = ["AAPL", "JPM", "XOM", "MSFT", "SPY"]
WEIGHTS = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
PORTFOLIO_VALUE = 10_000_000

SPOT_PRICES = np.array([302.67, 180.89, 86.11, 676.53, 824.78])
SIGMA       = np.array([0.25,   0.30,   0.28,  0.27,   0.18])
R_FREE      = 0.0525
POSITION_VALUES = PORTFOLIO_VALUE * WEIGHTS   # $ per asset

OPTIONS_BOOK = [
    {"id": "OPT1", "asset": "AAPL", "S": 302.67, "K": 180.00, "T": 60/252,
     "r": R_FREE, "sigma": 0.25, "type": "call", "qty": 100, "mult": 100},
    {"id": "OPT2", "asset": "AAPL", "S": 302.67, "K": 165.00, "T": 60/252,
     "r": R_FREE, "sigma": 0.25, "type": "put",  "qty": 50,  "mult": 100},
    {"id": "OPT3", "asset": "JPM",  "S": 180.89, "K": 180.89, "T": 30/252,
     "r": R_FREE, "sigma": 0.30, "type": "call", "qty": 80,  "mult": 100},
    {"id": "OPT4", "asset": "MSFT", "S": 676.53, "K": 360.00, "T": 90/252,
     "r": R_FREE, "sigma": 0.27, "type": "call", "qty": 60,  "mult": 100},
    {"id": "OPT5", "asset": "SPY",  "S": 824.78, "K": 430.00, "T": 45/252,
     "r": R_FREE, "sigma": 0.18, "type": "put",  "qty": 200, "mult": 100},
]
ASSET_IDX = {a: i for i, a in enumerate(ASSETS)}


# ══════════════════════════════════════════════════════════════════════════════
# BLACK-SCHOLES (repriced under stress)
# ══════════════════════════════════════════════════════════════════════════════

def bs_price_full(S, K, T, r, sigma, otype):
    if T <= 0: return max(0, S-K) if otype=="call" else max(0, K-S)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if otype == "call":
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


# ══════════════════════════════════════════════════════════════════════════════
# STRESS SCENARIO ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def run_stress_scenario(scenario_name, equity_shocks, vol_shift, rate_shift,
                        liquidity_haircut=0.0):
    """
    Run a stress scenario and compute portfolio P&L.

    Parameters
    ----------
    scenario_name     : str
    equity_shocks     : array (5,) — multiplicative shock per asset (e.g. -0.30)
    vol_shift         : float — additive shift to all vols (e.g. +0.20)
    rate_shift        : float — additive shift to risk-free rate (e.g. +0.03)
    liquidity_haircut : float — fractional reduction in position value (e.g. 0.40)

    Returns
    -------
    dict with P&L breakdown per component
    """
    stressed_spots = SPOT_PRICES * (1 + equity_shocks)
    stressed_sigma = np.clip(SIGMA + vol_shift, 0.01, 5.0)
    stressed_r     = R_FREE + rate_shift

    # ── Equity book P&L ──────────────────────────────────────────────────────
    equity_pnl_by_asset = POSITION_VALUES * equity_shocks
    equity_pnl_total    = float(equity_pnl_by_asset.sum())

    # Apply liquidity haircut on top (forced-sale discount)
    if liquidity_haircut > 0:
        equity_pnl_total -= PORTFOLIO_VALUE * liquidity_haircut * 0.5
        # 50% of portfolio assumed illiquid; haircut on half

    # ── Options book P&L (full BS revaluation) ────────────────────────────────
    options_pnl_by_pos = {}
    for opt in OPTIONS_BOOK:
        asset_idx = ASSET_IDX[opt["asset"]]
        S_stress  = stressed_spots[asset_idx]
        sig_stress = stressed_sigma[asset_idx]

        price_base = bs_price_full(opt["S"], opt["K"], opt["T"],
                                   opt["r"], opt["sigma"], opt["type"])
        price_stressed = bs_price_full(S_stress, opt["K"], opt["T"],
                                       stressed_r, sig_stress, opt["type"])

        scale = opt["qty"] * opt["mult"]
        pnl   = (price_stressed - price_base) * scale
        options_pnl_by_pos[opt["id"]] = {
            "asset"         : opt["asset"],
            "type"          : opt["type"],
            "price_base"    : price_base,
            "price_stressed": price_stressed,
            "pnl"           : pnl,
            "scale"         : scale,
        }

    options_pnl_total = sum(v["pnl"] for v in options_pnl_by_pos.values())
    total_pnl = equity_pnl_total + options_pnl_total

    return {
        "scenario"          : scenario_name,
        "equity_pnl"        : equity_pnl_total,
        "options_pnl"       : options_pnl_total,
        "total_pnl"         : total_pnl,
        "pnl_pct"           : total_pnl / PORTFOLIO_VALUE,
        "equity_by_asset"   : dict(zip(ASSETS, equity_pnl_by_asset)),
        "options_by_pos"    : options_pnl_by_pos,
        "stressed_spots"    : dict(zip(ASSETS, stressed_spots)),
        "stressed_sigma"    : dict(zip(ASSETS, stressed_sigma)),
        "stressed_r"        : stressed_r,
    }


# ── Define Stress Scenarios ───────────────────────────────────────────────────
SCENARIOS = [
    {
        "name"     : "Equity Crash (−30%)",
        "reference": "2008 GFC / COVID-19 Mar 2020",
        "params"   : dict(
            equity_shocks    = np.array([-0.30, -0.30, -0.30, -0.30, -0.30]),
            vol_shift        = +0.20,    # VIX spike from ~15 to ~80
            rate_shift       = -0.0050,  # flight-to-quality rate cut
            liquidity_haircut= 0.0,
        ),
    },
    {
        "name"     : "Rate Spike (+300bps)",
        "reference": "2022 Fed hike cycle / 1994 bond rout",
        "params"   : dict(
            equity_shocks    = np.array([-0.10, -0.05, +0.03, -0.12, -0.09]),
            vol_shift        = +0.05,
            rate_shift       = +0.030,
            liquidity_haircut= 0.0,
        ),
    },
    {
        "name"     : "Liquidity Shock",
        "reference": "2008 repo freeze / 2020 March dash-for-cash",
        "params"   : dict(
            equity_shocks    = np.array([-0.08, -0.12, -0.06, -0.08, -0.10]),
            vol_shift        = +0.15,
            rate_shift       = +0.0025,
            liquidity_haircut= 0.40,     # 40% forced-sale discount
        ),
    },
    {
        "name"     : "Combined Shock",
        "reference": "Hypothetical systemic crisis",
        "params"   : dict(
            equity_shocks    = np.array([-0.20, -0.18, -0.15, -0.22, -0.19]),
            vol_shift        = +0.18,
            rate_shift       = +0.020,
            liquidity_haircut= 0.25,
        ),
    },
]


# ── Run All Scenarios ─────────────────────────────────────────────────────────
print("=" * 70)
print("PHASE 5 — STRESS TESTING")
print("=" * 70)

results = []
for sc in SCENARIOS:
    r = run_stress_scenario(sc["name"], **sc["params"])
    results.append(r)

# Summary table
print(f"\n{'Scenario':<28} {'Equity P&L':>14} {'Options P&L':>14} "
      f"{'Total P&L':>14} {'% Portfolio':>13}")
print("─" * 88)
for r in results:
    pnl_sign = "🔴" if r["total_pnl"] < 0 else "🟢"
    print(f"  {r['scenario']:<26} "
          f"${r['equity_pnl']:>12,.0f}  "
          f"${r['options_pnl']:>12,.0f}  "
          f"${r['total_pnl']:>12,.0f}  "
          f"{r['pnl_pct']:>12.2%}  {pnl_sign}")

# Detailed breakdown for each scenario
for r in results:
    print(f"\n── {r['scenario']} ──")
    print(f"   Equity P&L by asset:")
    for asset, pnl in r["equity_by_asset"].items():
        print(f"     {asset:<8}: ${pnl:>12,.0f}")
    print(f"   Options P&L by position:")
    for pos_id, d in r["options_by_pos"].items():
        print(f"     {pos_id} {d['asset']:<6} {d['type']:<5}: "
              f"base=${d['price_base']:>8.3f}  "
              f"stressed=${d['price_stressed']:>8.3f}  "
              f"P&L=${d['pnl']:>10,.0f}")
    print(f"   ─────────────────────────────────────────")
    print(f"   TOTAL: ${r['total_pnl']:>12,.0f}  ({r['pnl_pct']:.2%})")


# ── Visualisation ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12), facecolor="#0a0e1a")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32)

scenario_names = [r["scenario"].replace(" (", "\n(") for r in results]
scenario_colors = ["#ff3b3b", "#ff8c00", "#b06bff", "#ff1744"]
colors_asset = ["#00d4ff", "#ff6b35", "#7fff6b", "#b06bff", "#ffc832"]

# Plot 1: Total P&L by scenario
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor("#0f1525")
total_pnls = [r["total_pnl"]/1e6 for r in results]
bars = ax1.barh(scenario_names, total_pnls,
                color=scenario_colors, alpha=0.8, height=0.55)
ax1.axvline(0, color="#4a5568", lw=1)
for bar, val in zip(bars, total_pnls):
    ax1.text(val - 0.02, bar.get_y() + bar.get_height()/2,
             f"${val:.2f}M", va="center", ha="right", color="white", fontsize=8)
ax1.set_title("Total Portfolio P&L by Scenario ($M)", color="white", fontsize=10, pad=8)
ax1.set_xlabel("P&L ($M)", color="#4a5568", fontsize=8)
ax1.tick_params(colors="#4a5568", labelsize=7)
for sp in ax1.spines.values(): sp.set_color("#1a2035")
ax1.grid(True, color="#1a2035", lw=0.5, axis="x")

# Plot 2: Equity vs Options P&L split
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor("#0f1525")
eq_pnl  = [r["equity_pnl"]/1e6  for r in results]
opt_pnl = [r["options_pnl"]/1e6 for r in results]
x = np.arange(len(results))
ax2.bar(x - 0.2, eq_pnl,  0.35, label="Equity Book",  color="#00d4ff", alpha=0.8)
ax2.bar(x + 0.2, opt_pnl, 0.35, label="Options Book", color="#ff6b35", alpha=0.8)
ax2.axhline(0, color="#4a5568", lw=1)
ax2.set_xticks(x)
ax2.set_xticklabels([s.split("\n")[0][:12] for s in scenario_names],
                    color="white", fontsize=7, rotation=15)
ax2.set_title("Equity vs Options P&L ($M)", color="white", fontsize=10, pad=8)
ax2.legend(framealpha=0, labelcolor="white", fontsize=8)
ax2.set_ylabel("P&L ($M)", color="#4a5568", fontsize=8)
ax2.tick_params(colors="#4a5568", labelsize=7)
for sp in ax2.spines.values(): sp.set_color("#1a2035")
ax2.grid(True, color="#1a2035", lw=0.5, axis="y")

# Plot 3: Per-asset equity P&L — Equity Crash scenario
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_facecolor("#0f1525")
crash = results[0]
asset_pnls = [crash["equity_by_asset"][a]/1e3 for a in ASSETS]
bars3 = ax3.bar(ASSETS, asset_pnls, color=colors_asset, alpha=0.8)
ax3.axhline(0, color="#4a5568", lw=1)
for bar, val in zip(bars3, asset_pnls):
    ax3.text(bar.get_x() + bar.get_width()/2, val,
             f"${val:.0f}K", ha="center", va="top" if val < 0 else "bottom",
             color="white", fontsize=8)
ax3.set_title("Equity Crash: Asset-Level P&L ($K)", color="white", fontsize=10, pad=8)
ax3.set_ylabel("P&L ($K)", color="#4a5568", fontsize=8)
ax3.tick_params(colors="#4a5568", labelsize=8)
for sp in ax3.spines.values(): sp.set_color("#1a2035")
ax3.grid(True, color="#1a2035", lw=0.5, axis="y")

# Plot 4: Stress P&L as % of portfolio
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_facecolor("#0f1525")
pnl_pcts = [r["pnl_pct"] * 100 for r in results]
ax4.bar(range(len(results)), pnl_pcts, color=scenario_colors, alpha=0.8, width=0.5)
ax4.axhline(0, color="#4a5568", lw=1)
# Add VaR reference line
var_pct = -(286027 / PORTFOLIO_VALUE) * 100
ax4.axhline(var_pct, color="#00d4ff", lw=1.5, ls="--", alpha=0.7,
            label=f"1-day VaR 99% = {var_pct:.2f}%")
ax4.set_xticks(range(len(results)))
ax4.set_xticklabels([s.split("\n")[0][:12] for s in scenario_names],
                    color="white", fontsize=7, rotation=15)
for i, val in enumerate(pnl_pcts):
    ax4.text(i, val, f"{val:.1f}%", ha="center",
             va="top" if val < 0 else "bottom", color="white", fontsize=8)
ax4.set_title("Stress P&L as % of Portfolio", color="white", fontsize=10, pad=8)
ax4.set_ylabel("P&L (%)", color="#4a5568", fontsize=8)
ax4.legend(framealpha=0, labelcolor="white", fontsize=8)
ax4.tick_params(colors="#4a5568", labelsize=7)
for sp in ax4.spines.values(): sp.set_color("#1a2035")
ax4.grid(True, color="#1a2035", lw=0.5, axis="y")

fig.suptitle("Phase 5 — Stress Testing  |  Equity Crash · Rate Spike · Liquidity Shock",
             color="white", fontsize=13, fontweight="bold", y=0.98)
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase5_stress.png", dpi=150,
            bbox_inches="tight", facecolor="#0a0e1a")
plt.close()
print("\n[✓] Chart saved → phase5_stress.png")
print("\nPhase 5 complete. Proceeding to Phase 6 (Final Report).")
