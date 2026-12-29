# RegimeQuant — Institutional Market Regime Detection, Conformal Volatility & Portfolio Risk Engine

> Built for **Goldman Sachs Data Science / AI & ML Engineering** interviews. Inspired by Goldman Sachs Marquee & Quantitative Risk Engineering.

---

## Why This Project Stands Out in Goldman Sachs Interviews

Most student finance ML projects ("predict AAPL stock price with an LSTM") fail institutional scrutiny because they leak future data, ignore transaction costs, and omit risk governance. **RegimeQuant** solves real institutional problems end-to-end on **12 years of real historical multi-asset ETF data (2015–2026)**:

1. **Institutional Data Cleaning & Fat-Tail Audit (`app/data/pipeline.py`)**
   - Ingests real daily adjusted prices from Yahoo Finance (`SPY`, `QQQ`, `TLT`, `GLD`, `HYG`, `SHY`), cached to CSV for instant reproducibility.
   - Strictly causal cleaning: chronological deduplication, trading-calendar alignment, non-positive/infinite sanitization, **forward-fill only imputation (zero backfill leakage)**, Hampel modified Z-score bad-tick vs. macro-tail audit, and Jarque-Bera fat-tail diagnostics.
2. **Causal Gaussian Hidden Markov Model (`app/models/regime_hmm.py`)**
   - Built from scratch in pure NumPy/SciPy (log-space Baum-Welch EM + Forward-Backward).
   - Separates latent market regimes (*Calm / Bull*, *Elevated Stress*, *Crisis*) and uses **strictly causal online filtering** $P(S_t \mid X_{1:t})$ — unit-tested to prove zero lookahead bias.
3. **Walk-Forward Volatility Ensemble + Conformal Prediction (`app/models/volatility.py`)**
   - Combines **HAR-RV** (Corsi 2009), **MLE GARCH(1,1)**, and **Gradient Boosted Trees** on strictly causal expanding walk-forward windows.
   - Wraps predictions in **Split Conformal Prediction** for statistically calibrated 90% uncertainty bands, evaluated on **QLIKE** & RMSE, with **SR 11-7** permutation feature attribution.
4. **Regime-Aware Hierarchical Risk Parity & Walk-Forward Backtester (`app/risk/`, `app/backtest/`)**
   - Ledoit-Wolf shrinkage covariance + **Hierarchical Risk Parity (HRP)** (López de Prado 2016) + causal regime-conditional risk budgeting.
   - Realistic transaction costs (bps + slippage) and turnover tracking vs. Equal-Weight and Institutional Static 60/40.
   - Parametric, Historical, and **10,000-path Multivariate Student-t Monte Carlo VaR & Expected Shortfall (CVaR)** + interactive macro stress testing.
5. **Real-Time Market Surveillance (`app/models/surveillance.py`, `WS /ws/stream`)**
   - Isolation Forest + Mahalanobis distance cross-asset correlation breakdown detector streaming live ticks over WebSockets.

---

## Architecture

```
Yahoo Finance (SPY, QQQ, TLT, GLD, HYG, SHY)
        │
        ▼
[Data Cleaning & Audit Pipeline] ──► raw_market_prices.csv / clean_market_prices.csv
        │   (Zero-backfill imputation, Hampel tail audit, Jarque-Bera, causal features)
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   Quantitative ML & Risk Engine                      │
│  • Gaussian HMM (Baum-Welch EM + Causal Online Filtering)            │
│  • Volatility Ensemble (HAR-RV + GARCH(1,1) + GBM + Conformal 90%)   │
│  • HRP + Regime-Conditional Allocation + Walk-Forward Backtester     │
│  • Parametric / Historical / Student-t MC VaR & CVaR + Stress Tests  │
│  • Isolation Forest + Mahalanobis Live Market Surveillance           │
└──────────────────────────────────────────────────────────────────────┘
        │  REST API (/api/*) + WebSocket (/ws/stream)
        ▼
[React + TypeScript + Tailwind + Recharts Institutional Risk Terminal]
```

---

## Quick Start

### 1. Refresh Real Historical Data (Optional — already cached in `backend/data/`)
```bash
cd backend
python3 scripts/fetch_data.py
```

### 2. Run the Test Suite (Mathematical, Zero-Leakage & API Invariants)
```bash
cd backend
PYTHONPATH=. pytest -v
```

### 3. Start the FastAPI Backend
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### 4. Start the React + TypeScript Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser.

---

## Resume Bullets (Tailored for Goldman Sachs DS / AI / ML New Grad)

- **RegimeQuant — Institutional Market Regime, Volatility & Portfolio Risk Engine** *(Python, FastAPI, NumPy/SciPy, scikit-learn, React, TypeScript, WebSockets)*
  - Engineered an end-to-end financial ML pipeline on 12 years of real multi-asset ETF data (3,000+ trading days), implementing strictly causal data cleaning (zero backfill leakage, Hampel bad-tick audit, Jarque-Bera fat-tail diagnostics) and a custom log-space **Gaussian HMM** with online Bayesian filtering.
  - Built a walk-forward 5-day realized volatility ensemble (**HAR-RV + MLE GARCH(1,1) + HistGradientBoosting**) with **Split Conformal Prediction** achieving calibrated ~90% out-of-sample coverage, evaluated via QLIKE loss and SR 11-7 permutation feature attribution.
  - Developed a **Hierarchical Risk Parity (HRP)** dynamic portfolio optimizer and transaction-cost-aware walk-forward backtester, paired with 10,000-path Student-t Monte Carlo **VaR/CVaR**, macro stress testing, and a live WebSocket **Isolation Forest + Mahalanobis** surveillance terminal.

---

## Likely Goldman Sachs Interview Questions & How to Answer Them

1. **"How did you prevent data leakage / lookahead bias?"**
   - *Answer*: Four layers of protection: (a) Data cleaning uses strictly forward-fill (`ffill`) with zero backward-fill; (b) HMM uses online forward filtering $P(S_t \mid X_{1:t})$ rather than full-sample smoothing; (c) Volatility models refit on expanding windows with a gap equal to the forecast horizon `h=5` before the test point; (d) Unit test `test_hmm_invariants_and_zero_lookahead_bias` mutates future data by 15x and asserts bit-identical past regime probabilities.
2. **"Why QLIKE instead of just MSE for volatility forecasting?"**
   - *Answer*: Volatility is strictly positive and right-skewed; MSE penalizes high-vol spikes quadratically and is sensitive to noise in realized variance proxies, whereas QLIKE is a homogeneous, consistent scoring function (Patton 2011) that directly reflects risk-management cost of under-predicting tail volatility.
3. **"Why Student-t Monte Carlo and CVaR instead of Gaussian VaR?"**
   - *Answer*: Our Data Quality Audit empirically shows excess kurtosis of ~14 on SPY and ~25 on HYG (Jarque-Bera $p < 10^{-6}$). Gaussian VaR severely underestimates tail losses and is not a coherent risk measure (fails subadditivity), whereas Expected Shortfall (CVaR) under a Student-t ($\nu=5$) copula captures fat tails and satisfies Basel FRTB coherence.
4. **"Why Hierarchical Risk Parity (HRP) over Markowitz Mean-Variance?"**
   - *Answer*: Classic Mean-Variance requires inverting a noisy sample covariance matrix, amplifying estimation error and concentrating weights in extreme corners. HRP uses hierarchical clustering + recursive bisection without matrix inversion, producing stable, diversified out-of-sample weights with lower turnover.
