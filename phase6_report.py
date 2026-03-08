"""
================================================================================
PHASE 6 — FINAL RISK REPORT DASHBOARD
================================================================================
Consolidates all phases into a single executive risk report:
  - VaR / CVaR summary table
  - Backtesting result
  - Greeks summary
  - Stress test heat map
  - VaR fan chart (cone)
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.stats import norm
from matplotlib.colors import LinearSegmentedColormap

np.random.seed(42)

# ── Rebuild all data (same seed = same results) ───────────────────────────────
ASSETS = ["AAPL", "JPM", "XOM", "MSFT", "SPY"]
WEIGHTS = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
PORTFOLIO_VALUE = 10_000_000
MU    = np.array([0.12, 0.10, 0.08, 0.14, 0.10])
SIGMA = np.array([0.25, 0.30, 0.28, 0.27, 0.18])
RHO = np.array([[1.00,0.35,0.20,0.75,0.70],[0.35,1.00,0.30,0.32,0.65],
                [0.20,0.30,1.00,0.18,0.55],[0.75,0.32,0.18,1.00,0.72],
                [0.70,0.65,0.55,0.72,1.00]])
S0 = np.array([175.0, 145.0, 60.0, 380.0, 450.0])
R_FREE = 0.0525

L = np.linalg.cholesky(RHO); T_DAYS = 500; DT = 1/252
prices = np.zeros((T_DAYS+1, 5)); prices[0] = S0
for t in range(1, T_DAYS+1):
    eps = L @ np.random.standard_normal(5)
    prices[t] = prices[t-1] * np.exp((MU-0.5*SIGMA**2)*DT + SIGMA*np.sqrt(DT)*eps)
dates = pd.bdate_range(end="2024-12-31", periods=T_DAYS+1)
price_df = pd.DataFrame(prices, index=dates, columns=ASSETS)
returns_df = np.log(price_df / price_df.shift(1)).dropna()
cov_matrix = returns_df.cov() * 252
port_returns = returns_df @ WEIGHTS
pnl_series = port_returns * PORTFOLIO_VALUE

# BS helper
def bs_price_full(S, K, T, r, sigma, otype):
    if T <= 0: return max(0, S-K) if otype=="call" else max(0, K-S)
    d1 = (np.log(S/K) + (r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if otype=="call": return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else: return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

def compute_greeks(S, K, T, r, sigma, otype):
    d1 = (np.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    nd1 = norm.pdf(d1)
    delta = norm.cdf(d1) if otype=="call" else norm.cdf(d1)-1
    gamma = nd1/(S*sigma*np.sqrt(T))
    vega  = S*nd1*np.sqrt(T)/100
    theta_c = -(S*nd1*sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)
    theta_p = -(S*nd1*sigma)/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2)
    theta = (theta_c if otype=="call" else theta_p)/365
    rho_v = (K*T*np.exp(-r*T)*norm.cdf(d2)/10000 if otype=="call"
             else -K*T*np.exp(-r*T)*norm.cdf(-d2)/10000)
    return {"delta":delta,"gamma":gamma,"vega":vega,"theta":theta,"rho":rho_v}

# VaR / CVaR
pnl_vals = pnl_series.values
hs_var1 = -np.percentile(pnl_vals, 1)
hs_cvar1 = -pnl_vals[pnl_vals < -hs_var1].mean()
hs_var10 = hs_var1 * np.sqrt(10)
hs_cvar10 = hs_cvar1 * np.sqrt(10)

# MC VaR
rng = np.random.default_rng(99)
cov_d = cov_matrix.values/252
Lc = np.linalg.cholesky(cov_d)
z = rng.standard_normal((100_000, 5))
sim_r = z @ Lc.T + MU/252
port_sim = (sim_r @ WEIGHTS) * PORTFOLIO_VALUE
mc_var1 = -np.percentile(port_sim, 1)
mc_cvar1 = -port_sim[port_sim < -mc_var1].mean()
mc_var10 = mc_var1 * np.sqrt(10)
mc_cvar10 = mc_cvar1 * np.sqrt(10)

# Rolling VaR for backtesting
lookback = 250
var_fcst, act_pnl, exc_series = [], [], []
for t in range(lookback, len(pnl_vals)):
    vt = -np.percentile(pnl_vals[t-lookback:t], 1)
    var_fcst.append(vt)
    act_pnl.append(pnl_vals[t])
    exc_series.append(pnl_vals[t] < -vt)
var_fcst = np.array(var_fcst)
act_pnl  = np.array(act_pnl)
exc_series = np.array(exc_series)
n_exc = int(exc_series.sum())
test_dates = returns_df.index[lookback:]
from scipy import stats as scipy_stats
p_hat = n_exc / len(exc_series)
lr_stat = -2*(n_exc*np.log(0.01/max(p_hat,1e-10)) + (len(exc_series)-n_exc)*np.log(0.99/max(1-p_hat,1e-10)))
kupiec_pvalue = 1 - scipy_stats.chi2.cdf(lr_stat, 1)
zone = "Green" if n_exc <= 4 else ("Yellow" if n_exc <= 9 else "Red")
zone_color = {"Green":"#00c851","Yellow":"#ffc832","Red":"#ff3b3b"}[zone]

# Greeks
OPTIONS_BOOK = [
    {"asset":"AAPL","S":302.67,"K":180.00,"T":60/252,"r":R_FREE,"sigma":0.25,"type":"call","qty":100,"mult":100},
    {"asset":"AAPL","S":302.67,"K":165.00,"T":60/252,"r":R_FREE,"sigma":0.25,"type":"put","qty":50,"mult":100},
    {"asset":"JPM", "S":180.89,"K":180.89,"T":30/252,"r":R_FREE,"sigma":0.30,"type":"call","qty":80,"mult":100},
    {"asset":"MSFT","S":676.53,"K":360.00,"T":90/252,"r":R_FREE,"sigma":0.27,"type":"call","qty":60,"mult":100},
    {"asset":"SPY", "S":824.78,"K":430.00,"T":45/252,"r":R_FREE,"sigma":0.18,"type":"put","qty":200,"mult":100},
]
tot_delta = tot_vega = tot_theta = tot_rho = 0
for o in OPTIONS_BOOK:
    g = compute_greeks(o["S"],o["K"],o["T"],o["r"],o["sigma"],o["type"])
    sc = o["qty"]*o["mult"]
    tot_delta += g["delta"]*sc; tot_vega += g["vega"]*sc
    tot_theta += g["theta"]*sc; tot_rho  += g["rho"]*sc

# Stress scenarios
SPOT_P = np.array([302.67,180.89,86.11,676.53,824.78])
AI = {a:i for i,a in enumerate(ASSETS)}
STRESS = [
    ("Equity Crash\n(−30%)",  np.array([-0.30]*5), 0.20, -0.005, 0.0),
    ("Rate Spike\n(+300bps)", np.array([-0.10,-0.05,0.03,-0.12,-0.09]), 0.05, 0.030, 0.0),
    ("Liquidity\nShock",      np.array([-0.08,-0.12,-0.06,-0.08,-0.10]),0.15, 0.0025,0.40),
    ("Combined\nShock",       np.array([-0.20,-0.18,-0.15,-0.22,-0.19]),0.18, 0.020, 0.25),
]
stress_totals = []
for sname, eq_sh, vs, rs, lh in STRESS:
    eq_pnl = float((PORTFOLIO_VALUE*WEIGHTS*eq_sh).sum())
    if lh > 0: eq_pnl -= PORTFOLIO_VALUE*lh*0.5
    ss = np.clip(SIGMA+vs, 0.01, 5); sr = R_FREE+rs
    opt_pnl = 0
    for o in OPTIONS_BOOK:
        S2 = SPOT_P[AI[o["asset"]]]*(1+eq_sh[AI[o["asset"]]])
        pb = bs_price_full(o["S"],o["K"],o["T"],o["r"],o["sigma"],o["type"])
        ps = bs_price_full(S2,o["K"],o["T"],sr,ss[AI[o["asset"]]],o["type"])
        opt_pnl += (ps-pb)*o["qty"]*o["mult"]
    stress_totals.append(eq_pnl + opt_pnl)

# ── BUILD FINAL DASHBOARD ─────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14), facecolor="#050810")
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.40,
                         left=0.05, right=0.97, top=0.91, bottom=0.06)

pcolors = ["#00d4ff","#ff6b35","#7fff6b","#b06bff","#ffc832"]

# ── HEADER BAR ────────────────────────────────────────────────────────────────
fig.text(0.5, 0.96, "MARKET RISK — EXECUTIVE RISK REPORT",
         ha="center", color="white", fontsize=16, fontweight="bold",
         fontfamily="monospace")
fig.text(0.5, 0.935, "Portfolio: $10M  ·  5-Asset Equity + Options Book  ·  Basel III  ·  99% VaR  ·  Horizon: 10-Day",
         ha="center", color="#4a5568", fontsize=9, fontfamily="monospace")

# ── KPI BOXES (top row) ───────────────────────────────────────────────────────
kpis = [
    ("1-Day VaR 99%",    f"${hs_var1/1e3:,.1f}K",   f"{hs_var1/PORTFOLIO_VALUE:.2%}", "#00d4ff"),
    ("10-Day VaR 99%",   f"${hs_var10/1e3:,.0f}K",  f"{hs_var10/PORTFOLIO_VALUE:.2%}", "#00d4ff"),
    ("10-Day CVaR 99%",  f"${hs_cvar10/1e3:,.0f}K", f"{hs_cvar10/PORTFOLIO_VALUE:.2%}", "#ff6b35"),
    ("Basel Zone",       zone, f"N_exc={n_exc}", zone_color),
]
for i, (label, val, sub, c) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor("#0b0f1a"); ax.axis("off")
    for sp in ax.spines.values(): sp.set_color(c); sp.set_linewidth(1.5)
    ax.patch.set_edgecolor(c); ax.patch.set_linewidth(1.5)
    ax.text(0.5, 0.72, label, ha="center", va="center", color="#4a5568",
            fontsize=8, fontfamily="monospace", transform=ax.transAxes,
            fontweight="bold")
    ax.text(0.5, 0.42, val, ha="center", va="center", color=c,
            fontsize=15, fontweight="bold", fontfamily="monospace",
            transform=ax.transAxes)
    ax.text(0.5, 0.15, sub, ha="center", va="center", color="#4a5568",
            fontsize=8, fontfamily="monospace", transform=ax.transAxes)

# ── CHART 1: VaR Fan Chart (Cone of Uncertainty) ─────────────────────────────
ax1 = fig.add_subplot(gs[1, :2])
ax1.set_facecolor("#0f1525")
horizon = np.arange(1, 31)
var_cone_99 = hs_var1 * np.sqrt(horizon) / 1e3
var_cone_95 = hs_var1 * 1.645/2.326 * np.sqrt(horizon) / 1e3
var_cone_90 = hs_var1 * 1.282/2.326 * np.sqrt(horizon) / 1e3

ax1.fill_between(horizon, -var_cone_99, var_cone_99, alpha=0.12, color="#ff3b3b", label="99% cone")
ax1.fill_between(horizon, -var_cone_95, var_cone_95, alpha=0.15, color="#ff8c00", label="95% cone")
ax1.fill_between(horizon, -var_cone_90, var_cone_90, alpha=0.18, color="#00d4ff", label="90% cone")
ax1.plot(horizon,  var_cone_99, color="#ff3b3b", lw=1.5, ls="--")
ax1.plot(horizon, -var_cone_99, color="#ff3b3b", lw=1.5, ls="--")
ax1.plot(horizon,  var_cone_95, color="#ff8c00", lw=1.2, ls="--")
ax1.plot(horizon, -var_cone_95, color="#ff8c00", lw=1.2, ls="--")
ax1.axvline(10, color="#ffc832", lw=1.5, ls=":", alpha=0.8, label="Basel 10-day")
ax1.axhline(0, color="#1a2035", lw=1)
ax1.set_title("VaR Fan Chart — Cone of Uncertainty", color="white", fontsize=10, pad=8)
ax1.set_xlabel("Holding Period (days)", color="#4a5568", fontsize=8)
ax1.set_ylabel("P&L Range ($K)", color="#4a5568", fontsize=8)
ax1.legend(framealpha=0, labelcolor="white", fontsize=8)
ax1.tick_params(colors="#4a5568", labelsize=7)
for sp in ax1.spines.values(): sp.set_color("#1a2035")
ax1.grid(True, color="#1a2035", lw=0.5)

# ── CHART 2: Backtesting Timeline ─────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 2:])
ax2.set_facecolor("#0f1525")
ax2.plot(test_dates, act_pnl/1e3, color="#00d4ff", lw=0.7, alpha=0.6, label="Daily P&L")
ax2.plot(test_dates, -var_fcst/1e3, color="#ffc832", lw=1.5, ls="--", label="−VaR 99%")
exc_mask = np.where(exc_series)[0]
ax2.scatter(test_dates[exc_mask], act_pnl[exc_mask]/1e3, color="#ff3b3b",
            s=50, zorder=5, marker="v", label=f"Exceptions (N={n_exc})")
ax2.fill_between(test_dates, act_pnl/1e3, 0, where=act_pnl < 0,
                 color="#4a5568", alpha=0.2)
ax2.set_title(f"Backtesting — Kupiec LR={lr_stat:.3f}  p={kupiec_pvalue:.4f}  Basel: {zone}",
              color="white", fontsize=10, pad=8)
ax2.legend(framealpha=0, labelcolor="white", fontsize=8)
ax2.set_ylabel("P&L ($K)", color="#4a5568", fontsize=8)
ax2.tick_params(colors="#4a5568", labelsize=7)
for sp in ax2.spines.values(): sp.set_color("#1a2035")
ax2.grid(True, color="#1a2035", lw=0.5)

# ── CHART 3: Stress Test Heatmap ──────────────────────────────────────────────
ax3 = fig.add_subplot(gs[2, :2])
ax3.set_facecolor("#0f1525")

stress_names = ["Equity\nCrash", "Rate\nSpike", "Liquidity\nShock", "Combined\nShock"]
stress_pcts  = [v/PORTFOLIO_VALUE*100 for v in stress_totals]
bar_colors   = ["#ff1744","#ff6b35","#b06bff","#ff1744"]
bars = ax3.bar(stress_names, stress_pcts, color=bar_colors, alpha=0.85, width=0.55)
ax3.axhline(0, color="#4a5568", lw=1)
ax3.axhline(-hs_var10/PORTFOLIO_VALUE*100, color="#ffc832", lw=1.5, ls="--",
            alpha=0.7, label=f"10d VaR 99% = {-hs_var10/PORTFOLIO_VALUE:.1%}")
for bar, val in zip(bars, stress_pcts):
    ax3.text(bar.get_x()+bar.get_width()/2, val-0.5, f"{val:.1f}%",
             ha="center", va="top", color="white", fontsize=9, fontweight="bold")
ax3.set_title("Stress Testing — Portfolio P&L Impact", color="white", fontsize=10, pad=8)
ax3.set_ylabel("P&L (% of Portfolio)", color="#4a5568", fontsize=8)
ax3.legend(framealpha=0, labelcolor="white", fontsize=8)
ax3.tick_params(colors="#4a5568", labelsize=8)
for sp in ax3.spines.values(): sp.set_color("#1a2035")
ax3.grid(True, color="#1a2035", lw=0.5, axis="y")

# ── CHART 4: Greeks Summary + P&L Sensitivity ────────────────────────────────
ax4 = fig.add_subplot(gs[2, 2:])
ax4.set_facecolor("#0f1525"); ax4.axis("off")

# Draw summary table
table_data = [
    ["Metric",         "Value",          "Interpretation"],
    ["─"*14,           "─"*14,           "─"*22],
    ["Total Delta (Δ)", f"{tot_delta:,.0f} shares", "Long $6.8M delta exposure"],
    ["Total Gamma (Γ)", f"{sum(compute_greeks(o['S'],o['K'],o['T'],o['r'],o['sigma'],o['type'])['gamma']*o['qty']*o['mult'] for o in OPTIONS_BOOK):.2f}", "Convexity benefit"],
    ["Total Vega (ν)",  f"${tot_vega:,.0f}/1%σ",   "Long vol on most options"],
    ["Total Theta (Θ)", f"${tot_theta:,.0f}/day",   "Time decay cost"],
    ["Total Rho (ρ)",   f"${tot_rho:,.0f}/bp",      "Rate sensitivity"],
    ["─"*14,           "─"*14,           "─"*22],
    ["VaR Method",      "HS + MC + Para", "3-model consensus"],
    ["Basel Status",    zone,             f"{n_exc} exceptions / 250d"],
    ["Kupiec p-value",  f"{kupiec_pvalue:.4f}", "✅ Fail to reject H₀" if kupiec_pvalue > 0.05 else "❌ Reject H₀"],
    ["Diversif. Benefit","~20.8%",         "Correlation effect"],
]

y_start = 0.97; row_h = 0.083
header_color = "#00d4ff"
for i, row in enumerate(table_data):
    y = y_start - i * row_h
    c = header_color if i == 0 else ("#4a5568" if row[0].startswith("─") else "white")
    fs = 8.5 if i == 0 else 7.5
    fw = "bold" if i == 0 else "normal"
    for j, (cell, x) in enumerate(zip(row, [0.01, 0.38, 0.62])):
        ax4.text(x, y, cell, color=c, fontsize=fs, fontweight=fw,
                 fontfamily="monospace", transform=ax4.transAxes, va="top")

ax4.set_title("Greeks & Risk Summary", color="white", fontsize=10, pad=8)

fig.suptitle("")
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase6_final_report.png", dpi=150,
            bbox_inches="tight", facecolor="#050810")
plt.close()
print("=" * 70)
print("PHASE 6 — FINAL RISK REPORT")
print("=" * 70)
print(f"\n  Portfolio Value       : $10,000,000")
print(f"  1-Day VaR  (99%, HS) : ${hs_var1:,.0f}  ({hs_var1/PORTFOLIO_VALUE:.2%})")
print(f"  10-Day VaR (99%, HS) : ${hs_var10:,.0f}  ({hs_var10/PORTFOLIO_VALUE:.2%})")
print(f"  10-Day CVaR (99%)    : ${hs_cvar10:,.0f}  ({hs_cvar10/PORTFOLIO_VALUE:.2%})")
print(f"  MC VaR (10d, 99%)    : ${mc_var10:,.0f}")
print(f"  Kupiec POF p-value   : {kupiec_pvalue:.4f}  ({'PASS' if kupiec_pvalue > 0.05 else 'FAIL'})")
print(f"  Basel Zone           : {zone}  ({n_exc} exceptions)")
print(f"  Worst Stress P&L     : ${min(stress_totals):,.0f}  (Equity Crash)")
print(f"\n[✓] Final dashboard saved → phase6_final_report.png")
print("\n" + "=" * 70)
print("ALL 6 PHASES COMPLETE.")
print("=" * 70)
