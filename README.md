# 📊 Market Risk Engine
### VaR · CVaR · Greeks · Stress Testing | Basel III Compliant

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.x-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)
![Basel III](https://img.shields.io/badge/Standard-Basel%20III%20FRTB-FF6B35?style=for-the-badge)

**A production-grade quantitative market risk framework built with Python and NumPy.**  
Implements Historical Simulation and Monte Carlo VaR, CVaR, Black-Scholes Greeks, and multi-scenario stress testing — all fully Basel III compliant.

[Overview](#-overview) · [Features](#-features) · [Installation](#-installation) · [Usage](#-usage) · [Methodology](#-methodology) · [Results](#-results) · [Structure](#-project-structure)

</div>

---

## 🔍 Overview

This project implements a complete **market risk measurement system** for a multi-asset equity portfolio with an options overlay. It is designed to reflect real-world quantitative risk management workflows used by banks and asset managers under the **Basel III / FRTB** regulatory framework.

The system operates on a **$10M portfolio** across 5 assets (AAPL, JPM, XOM, MSFT, SPY) and produces:

- **Value-at-Risk (VaR)** at 99% confidence, 10-day horizon
- **Conditional VaR (CVaR / Expected Shortfall)** per Basel III Article 325bc
- **Backtesting** via Kupiec's POF test and the Basel traffic-light framework
- **Options Greeks** (Δ, Γ, ν, Θ, ρ) via closed-form Black-Scholes
- **Stress Testing** under equity crash, rate spike, and liquidity shock scenarios

---

## ✨ Features

| Module | Description |
|--------|-------------|
| `phase1_data.py` | Multivariate GBM price simulation with Cholesky-correlated Brownian motions |
| `phase2_var_cvar.py` | Historical Simulation, Monte Carlo (100K sims), and Parametric VaR/CVaR |
| `phase3_backtesting.py` | Kupiec POF test, Basel traffic-light, Christoffersen independence test |
| `phase4_greeks.py` | Full Black-Scholes Greeks engine with portfolio aggregation and P&L attribution |
| `phase5_stress.py` | 4-scenario stress engine with full BS revaluation under shocked inputs |
| `phase6_report.py` | Executive risk dashboard with VaR cone, backtesting timeline, and heatmaps |

---

## 📐 Methodology

### Data Source

> **Simulation Mode (default):** Prices are generated via **Geometric Brownian Motion (GBM)** — the same stochastic process underpinning Black-Scholes — with parameters calibrated to real-world equity statistics:

| Parameter | Source | Values |
|-----------|--------|--------|
| Annual drift (μ) | Typical S&P 500 constituents | 8–14% |
| Annual volatility (σ) | Sector-realistic estimates | 18–30% |
| Correlation (ρ) | Sector adjacency matrix | 0.18–0.75 |
| Risk-free rate | US Fed Funds Rate (late 2024) | 5.25% |

> **Production Mode:** Replace the `generate_prices()` function in `phase1_data.py` with a live data feed:

```python
import yfinance as yf
price_df = yf.download(["AAPL","JPM","XOM","MSFT","SPY"],
                        start="2022-01-01", end="2024-12-31")["Adj Close"]
```

Everything downstream (VaR, Greeks, stress tests) works identically.

---

### Phase 1 — Data & Portfolio Setup

Simulates 500 trading days of correlated price paths using **multivariate GBM**:

$$dS_i = S_i \left(\mu_i \, dt + \sigma_i \, dW_i\right)$$

where $dW$ is drawn from a multivariate normal with covariance $\Sigma$, decomposed via Cholesky:

$$\Sigma = L L^\top \quad \Rightarrow \quad \varepsilon = L z, \quad z \sim \mathcal{N}(0, I)$$

---

### Phase 2 — VaR & CVaR

Three parallel methods, all at **99% confidence, 10-day horizon**:

#### A) Historical Simulation
Non-parametric. No distributional assumption.
$$\text{VaR}_{1d}^{99\%} = -Q_{1\%}(\text{PnL}_t) \qquad \text{VaR}_{10d} = \text{VaR}_{1d} \times \sqrt{10}$$

#### B) Monte Carlo
100,000 correlated scenarios via Cholesky decomposition of the daily covariance matrix.

#### C) Parametric (Variance-Covariance)
Assumes normally distributed returns:
$$\text{VaR}_{1d} = \text{PV} \times (-\mu_p + z_\alpha \sigma_p), \qquad z_{0.99} = 2.3263$$

**CVaR (Expected Shortfall)** is the mean loss in the tail beyond VaR:
$$\text{CVaR} = -\mathbb{E}\left[\text{PnL} \;\middle|\; \text{PnL} < -\text{VaR}\right]$$

---

### Phase 3 — Backtesting

#### Kupiec POF Test (1995)
Tests whether the observed exception rate equals the expected rate ($p = 1\%$):

$$LR_{POF} = -2\ln\left[\frac{(1-p)^{T-N} p^N}{(1-\hat{p})^{T-N} \hat{p}^N}\right] \sim \chi^2(1)$$

Reject $H_0$ if $LR > 3.841$ (5% significance).

#### Basel Traffic-Light Framework
Counts exceptions in the most recent 250 trading days:

| Zone | Exceptions | Action |
|------|-----------|--------|
| 🟢 **Green** | 0–4 | Model accepted |
| 🟡 **Yellow** | 5–9 | Capital surcharge (+40% to +85%) |
| 🔴 **Red** | 10+ | Model rejected — mandatory rebuild |

#### Christoffersen Independence Test
Tests for serial clustering of exceptions. Clustered exceptions indicate the model underestimates tail risk during stress periods.

---

### Phase 4 — Options Greeks (Black-Scholes)

All Greeks computed analytically from closed-form Black-Scholes partial derivatives:

| Greek | Formula | Interpretation |
|-------|---------|----------------|
| **Δ Delta** | $\partial V / \partial S$ | P&L per $1 move in spot |
| **Γ Gamma** | $\partial^2 V / \partial S^2$ | Rate of change of delta |
| **ν Vega** | $\partial V / \partial \sigma$ | P&L per 1% move in implied vol |
| **Θ Theta** | $\partial V / \partial t$ | P&L per 1 calendar day |
| **ρ Rho** | $\partial V / \partial r$ | P&L per 1bp move in rate |

P&L approximation via Taylor expansion:

$$\Delta V \approx \Delta \cdot \Delta S + \tfrac{1}{2}\Gamma \cdot (\Delta S)^2 + \nu \cdot \Delta\sigma + \Theta \cdot \Delta t + \rho \cdot \Delta r$$

---

### Phase 5 — Stress Testing

Full Black-Scholes **revaluation** under 4 calibrated scenarios:

| Scenario | Equity Shock | Vol Shift | Rate Shift | Reference Crisis |
|----------|-------------|-----------|------------|-----------------|
| Equity Crash | −30% all assets | +20% | −50bps | 2008 GFC, COVID-19 Mar 2020 |
| Rate Spike | −5% to −12% | +5% | +300bps | 2022 Fed hikes, 1994 bond rout |
| Liquidity Shock | −6% to −12% | +15% | +25bps | 2008 repo freeze, March 2020 dash-for-cash |
| Combined Shock | −15% to −22% | +18% | +200bps | Hypothetical systemic crisis |

Options are fully repriced at stressed $(S^*, \sigma^*, r^*)$, not approximated via Greeks.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **1-Day VaR (99%, HS)** | $286,027 (2.86%) |
| **10-Day VaR (99%, HS)** | $904,497 (9.04%) |
| **10-Day CVaR (99%)** | $991,288 (9.91%) |
| **MC VaR (10-day, 99%)** | $881,706 (8.82%) |
| **Diversification Benefit** | ~20.8% reduction vs standalone sum |
| **Kupiec p-value** | 0.0594 ✅ Fail to reject H₀ |
| **Basel Zone** | 🟡 Yellow (6 exceptions / 250 days) |
| **Portfolio Delta (Δ)** | 20,357 share-equivalents |
| **Portfolio Vega (ν)** | $1,982 / 1% vol change |
| **Portfolio Theta (Θ)** | −$1,348 / calendar day |
| **Worst Stress P&L** | −$5,059,582 (Equity Crash, −50.6%) |

---

## 🚀 Installation

### Prerequisites

```bash
Python 3.10+
numpy >= 1.24
scipy >= 1.10
pandas >= 1.5
matplotlib >= 3.6
```

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/market-risk-engine.git
cd market-risk-engine

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
numpy>=1.24.0
scipy>=1.10.0
pandas>=1.5.0
matplotlib>=3.6.0
yfinance>=0.2.0      # optional — for live data
```

---

## 💻 Usage

### Run All Phases Sequentially

```bash
python phase1_data.py
python phase2_var_cvar.py
python phase3_backtesting.py
python phase4_greeks.py
python phase5_stress.py
python phase6_report.py
```

### Run a Single Phase

Each phase is fully self-contained and rebuilds its own data from the same random seed, so they can be run independently:

```bash
python phase3_backtesting.py   # runs backtesting standalone
```

### Switch to Live Market Data

In `phase1_data.py`, replace the `generate_prices()` call with:

```python
import yfinance as yf

price_df = yf.download(
    tickers = ["AAPL", "JPM", "XOM", "MSFT", "SPY"],
    start   = "2022-01-01",
    end     = "2024-12-31",
    auto_adjust = True
)["Close"]

returns_df = np.log(price_df / price_df.shift(1)).dropna()
```

### Customise Portfolio

Edit these constants in `phase1_data.py`:

```python
ASSETS          = ["AAPL", "JPM", "XOM", "MSFT", "SPY"]   # any tickers
WEIGHTS         = np.array([0.25, 0.20, 0.15, 0.25, 0.15]) # must sum to 1
PORTFOLIO_VALUE = 10_000_000                                 # $ portfolio size
```

---

## 📁 Project Structure

```
market-risk-engine/
│
├── phase1_data.py          # Data generation & portfolio setup
├── phase2_var_cvar.py      # Historical, Monte Carlo & Parametric VaR/CVaR
├── phase3_backtesting.py   # Kupiec POF, Basel traffic-light, Christoffersen
├── phase4_greeks.py        # Black-Scholes Greeks engine & P&L attribution
├── phase5_stress.py        # Multi-scenario stress testing (full revaluation)
├── phase6_report.py        # Executive risk dashboard
│
├── outputs/
│   ├── phase1_data.png             # Price series, correlation heatmap
│   ├── phase2_var_cvar.png         # P&L distribution, rolling VaR
│   ├── phase3_backtesting.png      # Exception timeline, Kupiec χ² chart
│   ├── phase4_greeks.png           # Delta/Gamma curves, P&L sensitivity
│   ├── phase5_stress.png           # Stress P&L bar charts
│   └── phase6_final_report.png     # Executive dashboard
│
├── requirements.txt
└── README.md
```

---

## 📚 References & Standards

| Reference | Description |
|-----------|-------------|
| **Basel III / FRTB** | Basel Committee on Banking Supervision (2019) — *Minimum capital requirements for market risk* |
| **Kupiec (1995)** | Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* |
| **Christoffersen (1998)** | Evaluating interval forecasts. *International Economic Review* |
| **Hull (2018)** | *Options, Futures, and Other Derivatives*, 10th Edition |
| **McNeil, Frey & Embrechts (2005)** | *Quantitative Risk Management* — Princeton University Press |
| **Black & Scholes (1973)** | The pricing of options and corporate liabilities. *Journal of Political Economy* |

---

## 🗂️ Regulatory Context

This implementation follows the **Basel III Fundamental Review of the Trading Book (FRTB)** standards:

- **Article 325bc** — Expected Shortfall (CVaR) replaces VaR as primary capital metric
- **99% confidence, 10-day horizon** — Standard internal models approach (IMA)
- **√10 scaling rule** — Square-root-of-time for holding period scaling
- **250-day backtesting window** — Mandatory for Basel traffic-light framework
- **Stressed capital multiplier** — Applied based on backtesting zone (1.5× in red zone)

---

## 🔧 Extending the Project

Some ideas for further development:

- **GARCH volatility modelling** — Replace constant σ with GARCH(1,1) for time-varying vol
- **t-distribution tails** — Use Student-t instead of Normal for fatter tails in MC
- **Filtered Historical Simulation** — Combine HS returns with GARCH scaling
- **Marginal VaR & Component VaR** — Risk attribution by asset
- **Implied volatility surface** — Replace flat vol with vol smile/skew per strike & expiry
- **Monte Carlo with jumps** — Add Poisson jump process to GBM for crash modelling
- **Streamlit dashboard** — Convert Phase 6 into an interactive web app

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built for quantitative finance education and risk management research.  
**Star ⭐ the repo if you found it useful.**

</div>
