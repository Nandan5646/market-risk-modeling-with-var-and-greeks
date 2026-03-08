"""
================================================================================
PHASE 3 — BACKTESTING: KUPIEC POF TEST & BASEL TRAFFIC-LIGHT
================================================================================
DATA SOURCE:
  - Historical P&L series from Phase 1 (500-day simulated returns)
  - VaR forecasts: rolling-window re-estimation (250-day lookback)
  - Backtesting standard: Basel III FRTB (Fundamental Review of the Trading Book)
  - Reference: Kupiec (1995), Basel Committee on Banking Supervision (2019)

TESTS IMPLEMENTED:
  A) Kupiec's Proportion of Failures (POF) Test
     - H0: observed failure rate = expected failure rate (1% at 99% VaR)
     - LR statistic follows Chi-squared(1) under H0
     - Reject H0 if LR > 3.841 (χ²(1) at 5% significance)

  B) Basel Traffic-Light Framework (BCBS)
     - Counts VaR exceptions in most recent 250 trading days
     - Green zone  (0–4 exceptions) : model accepted
     - Yellow zone (5–9 exceptions) : capital surcharge applied
     - Red zone    (10+  exceptions): model rejected, rebuild required

  C) Christoffersen Independence Test
     - Tests whether exceptions cluster (serial dependence)
     - Good model: exceptions should be iid, not clustered
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

# ── Rebuild data from Phase 1 (same seed) ────────────────────────────────────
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
pnl_series = returns_df @ WEIGHTS * PORTFOLIO_VALUE   # daily portfolio P&L in $


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Rolling VaR Forecasts (250-day lookback window)
# ══════════════════════════════════════════════════════════════════════════════

def rolling_var_forecasts(pnl_series, confidence=0.99, lookback=250):
    """
    For each day t, estimate VaR using the previous `lookback` days.
    This produces an out-of-sample VaR forecast series.

    Returns
    -------
    var_forecast : pd.Series — 1-day VaR forecast for each test-period day
    actual_pnl   : pd.Series — actual P&L on each day (the day being forecast for)
    """
    var_forecasts = []
    test_indices  = []
    pnl_vals = pnl_series.values

    for t in range(lookback, len(pnl_vals)):
        window = pnl_vals[t - lookback : t]
        var_t  = -np.percentile(window, (1 - confidence) * 100)
        var_forecasts.append(var_t)
        test_indices.append(pnl_series.index[t])

    var_forecast = pd.Series(var_forecasts, index=test_indices, name="VaR_forecast")
    actual_pnl   = pnl_series.iloc[lookback:].rename("actual_pnl")
    return var_forecast, actual_pnl


# ══════════════════════════════════════════════════════════════════════════════
# TEST A — KUPIEC POF (Proportion of Failures)
# ══════════════════════════════════════════════════════════════════════════════

def kupiec_pof_test(actual_pnl, var_forecast, confidence=0.99):
    """
    Kupiec (1995) Proportion of Failures Test.

    H0: p_observed = p_expected  (where p_expected = 1 - confidence = 0.01)

    LR_pof = -2 * ln[ (1-p)^(T-N) * p^N ]
               + 2 * ln[ (1-N/T)^(T-N) * (N/T)^N ]

    ~ χ²(1) under H0

    Parameters
    ----------
    actual_pnl    : pd.Series of realised P&L
    var_forecast  : pd.Series of VaR forecasts (positive = loss amount)
    confidence    : VaR confidence level

    Returns
    -------
    result dict with LR stat, p-value, decision
    """
    exceptions = (actual_pnl < -var_forecast)   # True when loss exceeds VaR
    N = int(exceptions.sum())   # number of exceptions
    T = len(exceptions)         # total observations
    p_hat = N / T               # observed failure rate
    p_exp = 1 - confidence      # expected failure rate (0.01)

    # Avoid log(0) edge cases
    eps = 1e-10
    p_hat_c = np.clip(p_hat, eps, 1 - eps)

    # Likelihood ratio statistic
    lr_stat = -2 * (
        N * np.log(p_exp / p_hat_c) +
        (T - N) * np.log((1 - p_exp) / (1 - p_hat_c))
    )
    p_value  = 1 - stats.chi2.cdf(lr_stat, df=1)
    critical = stats.chi2.ppf(0.95, df=1)   # 3.841

    return {
        "T"               : T,
        "N_exceptions"    : N,
        "p_observed"      : p_hat,
        "p_expected"      : p_exp,
        "LR_stat"         : lr_stat,
        "critical_value"  : critical,
        "p_value"         : p_value,
        "reject_H0"       : lr_stat > critical,
        "exceptions_series": exceptions,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TEST B — BASEL TRAFFIC-LIGHT (last 250 days)
# ══════════════════════════════════════════════════════════════════════════════

BASEL_ZONES = {
    "Green"  : (0,  4, "#00c851", 0.00),
    "Yellow5": (5,  5, "#ffc832", 0.40),
    "Yellow6": (6,  6, "#ffc832", 0.50),
    "Yellow7": (7,  7, "#ffc832", 0.65),
    "Yellow8": (8,  8, "#ffc832", 0.75),
    "Yellow9": (9,  9, "#ffc832", 0.85),
    "Red"    : (10, 999, "#ff3b3b", 1.00),
}

def basel_traffic_light(exceptions_series, window=250):
    """
    Basel Committee Traffic-Light Test.
    Counts exceptions in the most recent `window` trading days.
    Maps exception count to capital surcharge zone.
    """
    recent = exceptions_series.iloc[-window:]
    n_exc  = int(recent.sum())

    if n_exc <= 4:
        zone, color, surcharge = "Green", "#00c851", 0.00
    elif n_exc <= 9:
        zone, color = "Yellow", "#ffc832"
        surcharge_map = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
        surcharge = surcharge_map.get(n_exc, 0.85)
    else:
        zone, color, surcharge = "Red", "#ff3b3b", 1.00

    return {
        "window"            : window,
        "n_exceptions"      : n_exc,
        "zone"              : zone,
        "color"             : color,
        "capital_surcharge" : surcharge,
        "action"            : {
            "Green"  : "Model accepted. No action required.",
            "Yellow" : f"Capital add-on: +{surcharge:.0%}. Review model assumptions.",
            "Red"    : "Model REJECTED. Mandatory rebuild required.",
        }.get(zone, ""),
    }


# ══════════════════════════════════════════════════════════════════════════════
# TEST C — CHRISTOFFERSEN INDEPENDENCE TEST
# ══════════════════════════════════════════════════════════════════════════════

def christoffersen_independence_test(exceptions_series):
    """
    Tests whether VaR exceptions are serially independent.
    Clustered exceptions → model underestimates tail risk during stress.

    LR_ind = -2 ln L_independence + 2 ln L_markov
    ~ χ²(1) under H0 (independence)
    """
    exc = exceptions_series.astype(int).values
    n00 = np.sum((exc[:-1] == 0) & (exc[1:] == 0))
    n01 = np.sum((exc[:-1] == 0) & (exc[1:] == 1))
    n10 = np.sum((exc[:-1] == 1) & (exc[1:] == 0))
    n11 = np.sum((exc[:-1] == 1) & (exc[1:] == 1))

    eps = 1e-10
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p   = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    L_indep  = ((1 - p) ** (n00 + n10)) * (p ** (n01 + n11))
    p01c, p11c = np.clip(p01, eps, 1-eps), np.clip(p11, eps, 1-eps)
    p_c = np.clip(p, eps, 1-eps)
    L_markov = (
        ((1 - p01c) ** n00) * (p01c ** n01) *
        ((1 - p11c) ** n10) * (p11c ** n11)
    )

    lr_ind  = -2 * (np.log(L_indep + eps) - np.log(L_markov + eps))
    p_value = 1 - stats.chi2.cdf(lr_ind, df=1)
    critical = stats.chi2.ppf(0.95, df=1)

    return {
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "pi_01": p01, "pi_11": p11,
        "LR_ind"       : lr_ind,
        "p_value"      : p_value,
        "reject_H0"    : lr_ind > critical,
        "clustered"    : p11 > p01,
    }


# ── Run All Tests ─────────────────────────────────────────────────────────────
print("=" * 70)
print("PHASE 3 — BACKTESTING")
print("=" * 70)

var_forecast, actual_pnl = rolling_var_forecasts(pnl_series, lookback=250)
kupiec = kupiec_pof_test(actual_pnl, var_forecast)
basel  = basel_traffic_light(kupiec["exceptions_series"])
chris  = christoffersen_independence_test(kupiec["exceptions_series"])

# Print Kupiec
print(f"\n── A) KUPIEC POF TEST (99% VaR, {kupiec['T']}-day test window) ──")
print(f"   Observations          : {kupiec['T']}")
print(f"   VaR Exceptions (N)    : {kupiec['N_exceptions']}")
print(f"   Observed failure rate : {kupiec['p_observed']:.4f}  "
      f"(expected: {kupiec['p_expected']:.4f})")
print(f"   LR Statistic          : {kupiec['LR_stat']:.4f}")
print(f"   Critical Value (χ²₁)  : {kupiec['critical_value']:.4f}  (α=5%)")
print(f"   p-value               : {kupiec['p_value']:.4f}")
print(f"   Decision              : {'❌ REJECT H0 — Model mis-specified' if kupiec['reject_H0'] else '✅ FAIL TO REJECT H0 — Model adequate'}")

# Print Basel
print(f"\n── B) BASEL TRAFFIC-LIGHT FRAMEWORK (last {basel['window']} days) ──")
print(f"   Exceptions            : {basel['n_exceptions']}")
zone_bar = {"Green": "🟢", "Yellow": "🟡", "Red": "🔴"}
print(f"   Zone                  : {zone_bar.get(basel['zone'], '')} {basel['zone'].upper()}")
print(f"   Capital Surcharge     : {basel['capital_surcharge']:.0%}")
print(f"   Supervisory Action    : {basel['action']}")

# Print Christoffersen
print(f"\n── C) CHRISTOFFERSEN INDEPENDENCE TEST ──")
print(f"   Transition counts  : n00={chris['n00']}  n01={chris['n01']}  "
      f"n10={chris['n10']}  n11={chris['n11']}")
print(f"   π₀₁ (no-exc→exc)   : {chris['pi_01']:.4f}  "
      f"(prob exception after no-exception)")
print(f"   π₁₁ (exc→exc)      : {chris['pi_11']:.4f}  "
      f"(prob exception after exception)")
print(f"   LR Independence     : {chris['LR_ind']:.4f}")
print(f"   p-value             : {chris['p_value']:.4f}")
print(f"   Clustering          : {'YES ⚠️ — Exceptions tend to cluster' if chris['clustered'] else 'NO ✅ — Exceptions appear independent'}")
print(f"   Decision            : {'❌ REJECT independence' if chris['reject_H0'] else '✅ FAIL TO REJECT independence'}")


# ── Visualisation ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 11), facecolor="#0a0e1a")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32)

# Plot 1: P&L vs Rolling VaR (backtesting chart)
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor("#0f1525")
ax1.plot(actual_pnl.index, actual_pnl.values/1e3, color="#00d4ff", lw=0.8,
         alpha=0.7, label="Daily P&L")
ax1.plot(var_forecast.index, -var_forecast.values/1e3, color="#ffc832", lw=1.5,
         ls="--", label="−VaR 99% (forecast)")
ax1.fill_between(actual_pnl.index, actual_pnl.values/1e3, 0,
                 where=actual_pnl.values < 0,
                 color="#4a5568", alpha=0.3)

exc_idx = kupiec["exceptions_series"]
exc_dates = exc_idx[exc_idx].index
exc_pnl = actual_pnl[exc_dates].values / 1e3
ax1.scatter(exc_dates, exc_pnl, color="#ff3b3b", s=60, zorder=5,
            label=f"Exceptions (N={kupiec['N_exceptions']})", marker="v")
ax1.axhline(0, color="#1a2035", lw=1)
ax1.set_title("Backtesting — P&L vs Rolling VaR Forecast (250-day lookback)",
              color="white", fontsize=11, pad=10)
ax1.legend(framealpha=0, labelcolor="white", fontsize=9)
ax1.set_ylabel("P&L ($K)", color="#4a5568", fontsize=9)
ax1.tick_params(colors="#4a5568", labelsize=8)
for sp in ax1.spines.values(): sp.set_color("#1a2035")
ax1.grid(True, color="#1a2035", lw=0.5)

# Plot 2: Basel traffic-light summary panel
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor("#0f1525")
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
ax2.axis("off")

zone_colors = [("#00c851","Green\n0–4"), ("#ffc832","Yellow\n5–9"), ("#ff3b3b","Red\n10+")]
for i, (c, lbl) in enumerate(zone_colors):
    rect = plt.Rectangle((0.05 + i*0.32, 0.55), 0.28, 0.30,
                          facecolor=c, alpha=0.2 if basel["zone"].capitalize() not in lbl else 0.8,
                          edgecolor=c, linewidth=2)
    ax2.add_patch(rect)
    ax2.text(0.19 + i*0.32, 0.70, lbl, ha="center", va="center",
             color="white", fontsize=9, fontweight="bold")

ax2.text(0.5, 0.45, f"Exceptions: {basel['n_exceptions']}",
         ha="center", va="center", color="white", fontsize=13, fontweight="bold")
ax2.text(0.5, 0.32, f"Zone: {basel['zone'].upper()}",
         ha="center", va="center", color=basel["color"], fontsize=14, fontweight="bold")
ax2.text(0.5, 0.18, f"Capital surcharge: {basel['capital_surcharge']:.0%}",
         ha="center", va="center", color="#ffc832", fontsize=10)
ax2.text(0.5, 0.07, basel["action"], ha="center", va="center",
         color="#4a5568", fontsize=7.5, wrap=True)
ax2.set_title("Basel Traffic-Light Framework", color="white", fontsize=11, pad=10)

# Plot 3: Kupiec LR vs critical
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor("#0f1525")
x = np.linspace(0, 8, 300)
ax3.plot(x, stats.chi2.pdf(x, 1), color="#00d4ff", lw=2, label="χ²(1)")
ax3.axvline(kupiec["critical_value"], color="#ffc832", lw=1.5, ls="--",
            label=f"Critical = {kupiec['critical_value']:.3f}")
ax3.axvline(kupiec["LR_stat"], color="#ff6b35", lw=2,
            label=f"LR stat = {kupiec['LR_stat']:.3f}")
reject_region = x[x > kupiec["critical_value"]]
ax3.fill_between(reject_region, stats.chi2.pdf(reject_region, 1),
                 color="#ff3b3b", alpha=0.25, label="Reject H₀ region (5%)")
ax3.set_title("Kupiec POF — LR vs χ²(1)", color="white", fontsize=11, pad=10)
ax3.legend(framealpha=0, labelcolor="white", fontsize=8)
ax3.set_xlabel("LR Statistic", color="#4a5568", fontsize=9)
ax3.tick_params(colors="#4a5568", labelsize=8)
for sp in ax3.spines.values(): sp.set_color("#1a2035")
ax3.grid(True, color="#1a2035", lw=0.5)
ax3.set_ylim(bottom=0)

fig.suptitle("Phase 3 — Backtesting  |  Kupiec POF · Basel Traffic-Light · Independence",
             color="white", fontsize=13, fontweight="bold", y=0.98)
plt.savefig("/Users/nandan_rohilla/Projects/market_risk_modelling_with_var_and_greeks/files/phase3_backtesting.png", dpi=150,
            bbox_inches="tight", facecolor="#0a0e1a")
plt.close()
print("\n[✓] Chart saved → phase3_backtesting.png")
print("\nPhase 3 complete. Proceeding to Phase 4 (Options Greeks).")
