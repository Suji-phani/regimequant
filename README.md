# RegimeQuant

**Institutional Market Regime Detection, Conformal Volatility Forecasting & Dynamic Portfolio Risk Engine**

RegimeQuant is a full-stack quantitative machine learning and portfolio risk platform built on **12 years of real daily multi-asset ETF data (2015–2026)**. Rather than attempting noisy next-day price prediction, RegimeQuant models latent market regimes, forecasts realized volatility with statistically calibrated uncertainty intervals, dynamically allocates capital using Hierarchical Risk Parity (HRP) net of transaction costs, and monitors live cross-asset dislocations.

---

## Key Capabilities & Verified Results

Evaluated strictly out-of-sample across **3,003 real trading days (2015-01-02 → 2026-12-10)** covering `SPY`, `QQQ`, `TLT`, `GLD`, `HYG`, and `SHY`:

| Component | Methodology | Verified Out-of-Sample Result |
| :--- | :--- | :--- |
| **Data Cleaning & Audit** | Chronological deduplication, forward-fill only (zero backfill), Hampel bad-tick audit, Jarque-Bera fat-tail diagnostics | **3,003 / 3,003** clean aligned trading days; empirical fat tails confirmed (excess kurtosis `14.09` on `SPY`, `25.41` on `HYG`) |
| **Market Regime Detection** | Custom 3-state Gaussian HMM (log-space Baum-Welch EM + strictly causal online filtering `P(S_t \| X_1:t)`) | Separates *Calm/Bull*, *Elevated Stress*, and *Crisis* states with **zero lookahead bias** |
| **Volatility & Uncertainty** | Walk-forward ensemble (**HAR-RV + MLE GARCH(1,1) + HistGradientBoosting**) + **Split Conformal Prediction** | **93.4%** empirical out-of-sample coverage (Target: `90%`), evaluated on QLIKE & RMSE |
| **Portfolio & Backtesting** | Ledoit-Wolf shrinkage covariance + **Hierarchical Risk Parity (HRP)** + regime-conditional risk budgeting (net of `10 bps` costs) | Out-of-sample **Max Drawdown reduced to `-10.12%`** vs. **`-27.63%`** for Static 60/40 |
| **Tail Risk & Stress Testing** | Parametric, Historical, and **10,000-path Multivariate Student-t (`ν=5`) Monte Carlo VaR & CVaR** + custom shock simulator | `1D 99% CVaR = 0.79%` under defensive crisis tilt; interactive GFC, 2022 Rate Shock, COVID & custom stress scenarios |
| **Market Surveillance** | **Isolation Forest + Mahalanobis Distance** over REST & live WebSocket stream (`/ws/stream`) | **54** historical cross-asset dislocations flagged; real-time anomaly alerts & permutation feature attribution |

---

## System Architecture

```text
Yahoo Finance (SPY, QQQ, TLT, GLD, HYG, SHY)
        │
        ▼
[Causal Data Ingestion & Cleaning Pipeline]  ──► backend/data/{raw,clean}_market_prices.csv
        │  • Zero-backfill imputation, Hampel tail audit, Jarque-Bera diagnostics
        │  • Causal feature engineering (HAR realized vols, dispersion, stock-bond corr, credit spread)
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     Quantitative ML & Risk Core (Python)                   │
│  • Gaussian HMM          Log-space Baum-Welch EM + causal online filter    │
│  • Volatility Ensemble   HAR-RV + MLE GARCH(1,1) + GBM + Split Conformal   │
│  • Portfolio & Backtest  Ledoit-Wolf HRP + regime risk tilt + tx costs     │
│  • Tail Risk Engine      Parametric / Historical / Student-t MC VaR & CVaR │
│  • Surveillance Engine   Isolation Forest + Mahalanobis anomaly detector   │
└────────────────────────────────────────────────────────────────────────────┘
        │  FastAPI REST (/api/*) + Live WebSocket (/ws/stream)
        ▼
[React + TypeScript + Tailwind + Recharts Risk Dashboard]
```

---

## Methodology

### 1. Strictly Causal Data Pipeline (`backend/app/data/pipeline.py`)
Financial time series are prone to subtle data leakage. RegimeQuant enforces:
- **Zero-backfill imputation**: Missing values are imputed strictly via causal forward-fill (`limit=5`), never backward-fill.
- **Hampel Modified Z-Score audit**: Flags extreme daily return spikes (`|z| > 10`) while preserving genuine macro tail events (e.g., March 2020 liquidity shock).
- **Fat-tail verification**: Computes per-asset skewness, excess kurtosis, and Jarque-Bera normality tests to justify non-Gaussian Student-t tail risk modeling.

### 2. Custom Gaussian HMM (`backend/app/models/regime_hmm.py`)
Implemented from scratch in NumPy/SciPy using log-space Forward-Backward and Baum-Welch EM:
- States are canonically ordered by ascending volatility (`0: Calm / Bull`, `1: Elevated Stress`, `2: Crisis`).
- Regime probabilities used for portfolio allocation and volatility features come strictly from the **causal forward filter** `P(S_t | X_1:t)` rather than full-sample smoothing — verified by an automated unit test that mutates future observations by 15x and asserts bit-identical historical probabilities.

### 3. Walk-Forward Volatility & Split Conformal Prediction (`backend/app/models/volatility.py`)
- Forecasts 5-day ahead annualized realized volatility using an expanding walk-forward split (50% train, 15% conformal calibration, 35% out-of-sample test with periodic refits respecting the 5-day forecast horizon gap).
- Combines **HAR-RV** (Corsi, 2009), **MLE GARCH(1,1)** (constrained to `α + β < 1`), and **HistGradientBoostingRegressor**.
- Wraps ensemble forecasts in **locally normalized Split Conformal Prediction** intervals so uncertainty bands widen naturally during turbulent regimes.
- Computes out-of-sample permutation feature importance for transparent model governance (aligned with SR 11-7 principles).

### 4. Regime-Aware Hierarchical Risk Parity & Tail Risk (`backend/app/risk/`, `backend/app/backtest/`)
- Estimates positive-definite covariance matrices via **Ledoit-Wolf shrinkage**.
- Allocates capital via **Hierarchical Risk Parity (HRP)** (López de Prado, 2016) blended with causal HMM regime probabilities, rotating defensively toward `SHY`, `GLD`, and `TLT` as Stress/Crisis probabilities rise.
- Evaluates out-of-sample performance net of configurable transaction costs (`bps`) and rebalancing frequency against **Equal-Weight (1/N)** and **Static 60/40** benchmarks.
- Quantifies 1-day to 10-day **95% / 99% VaR and Expected Shortfall (CVaR)** across Parametric, Historical, and 10,000-path Multivariate Student-t Monte Carlo simulations.

---

## Tech Stack

- **Backend**: Python 3, FastAPI, Pydantic v2, Uvicorn, WebSockets
- **Quantitative & ML**: NumPy, SciPy, pandas, scikit-learn, yfinance
- **Testing**: pytest, FastAPI TestClient
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons

---

## Project Structure

```text
regimequant/
├── backend/
│   ├── app/
│   │   ├── data/pipeline.py         # Yahoo Finance ingestion, causal cleaning & audit
│   │   ├── models/regime_hmm.py     # Custom log-space Gaussian HMM & online filter
│   │   ├── models/volatility.py     # HAR-RV + GARCH(1,1) + GBM + Conformal Prediction
│   │   ├── models/surveillance.py   # Isolation Forest + Mahalanobis anomaly detector
│   │   ├── risk/portfolio.py        # Ledoit-Wolf covariance, HRP & regime risk tilt
│   │   ├── risk/metrics.py          # Parametric, Historical & Student-t MC VaR/CVaR + stress tests
│   │   ├── backtest/engine.py       # Walk-forward backtester with transaction costs
│   │   ├── schemas.py               # Pydantic v2 request schemas
│   │   └── main.py                  # FastAPI REST endpoints & /ws/stream WebSocket
│   ├── scripts/fetch_data.py        # CLI script to refresh Yahoo Finance CSV cache
│   ├── tests/test_engine.py         # Mathematical, zero-leakage & API invariant tests
│   └── requirements.txt
└── frontend/
    └── src/
        ├── App.tsx                  # Dashboard shell & KPI strip
        ├── api.ts                   # Typed API client
        ├── types.ts                 # Shared TypeScript interfaces
        └── components/
            ├── RegimeVolatilityTab.tsx
            ├── PortfolioBacktestTab.tsx
            ├── RiskStressTab.tsx
            └── DataSurveillanceTab.tsx
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, active data source, and trading date range |
| `GET` | `/api/overview` | Executive KPI summary (live regime, conformal vol, Sharpe, Max DD, CVaR) |
| `GET` | `/api/data-quality` | Full data cleaning audit, Hampel tail flags, and Jarque-Bera diagnostics |
| `GET` | `/api/regimes` | Causal HMM regime probabilities, transition matrix, and regime statistics |
| `GET` | `/api/volatility` | Out-of-sample volatility forecasts, conformal bands, QLIKE metrics, and feature attribution |
| `POST` | `/api/backtest` | Run walk-forward backtest with custom `lookback_days`, `rebalance_freq`, and `tx_cost_bps` |
| `POST` | `/api/risk/stress` | Compute VaR/CVaR suite and evaluate institutional + custom cross-asset stress shocks |
| `GET` | `/api/surveillance` | Historical cross-asset anomaly alerts and recent Mahalanobis scores |
| `WS` | `/ws/stream` | Live streaming multi-asset tick simulator with online HMM & anomaly scoring |

---

## Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Install Backend Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Refresh Real Market Data *(Optional — cached dataset included in `backend/data/`)*
```bash
cd backend
python3 scripts/fetch_data.py
```

### 3. Run the Test Suite
Verifies causal data cleaning, zero lookahead bias in HMM filtering, GARCH stationarity (`α + β < 1`), conformal band ordering, PSD covariance, `CVaR ≥ VaR ≥ 0`, transaction cost monotonicity, and all FastAPI endpoints:
```bash
cd backend
PYTHONPATH=. pytest -v
```

### 4. Run Locally (2 Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — React Dashboard (`http://localhost:5173`):**
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser (interactive Swagger API docs are available at **http://127.0.0.1:8000/docs**).
