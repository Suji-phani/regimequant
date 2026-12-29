"""RegimeQuant FastAPI Backend — REST API + Live WebSocket Market Surveillance Stream."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.backtest.engine import BacktestResult, run_walk_forward_backtest
from app.data.pipeline import DataQualityReport, TICKERS, load_market_dataset
from app.models.regime_hmm import (
    REGIME_LABELS,
    GaussianHMM,
    RegimeModelResult,
    fit_market_regimes,
)
from app.models.surveillance import MarketSurveillanceEngine, SurveillanceResult
from app.models.volatility import VolatilityForecastResult, run_walk_forward_volatility
from app.risk.metrics import compute_var_cvar_suite, run_stress_tests
from app.schemas import BacktestRequest, StressTestRequest


@dataclass
class EngineState:
    prices: pd.DataFrame
    log_returns: pd.DataFrame
    features: pd.DataFrame
    data_report: DataQualityReport
    hmm_model: GaussianHMM
    regime_result: RegimeModelResult
    vol_result: VolatilityForecastResult
    surveillance_engine: MarketSurveillanceEngine
    surveillance_result: SurveillanceResult
    default_backtest: BacktestResult
    default_risk: dict[str, Any]
    default_stress: list[dict[str, Any]]


def _build_engine_state() -> EngineState:
    prices, log_returns, features, report = load_market_dataset(
        refresh=False, allow_synthetic_fallback=True
    )
    # Fit HMM on initial 65% of history and filter strictly causally over full history
    train_cutoff = int(len(features) * 0.65)
    hmm_model, regime_result = fit_market_regimes(
        features, log_returns, train_end_idx=train_cutoff
    )
    vol_result = run_walk_forward_volatility(features, regime_result.causal_probs)
    surv_engine = MarketSurveillanceEngine(contamination=0.025, seed=42)
    surv_result = surv_engine.fit_and_audit(log_returns)

    default_bt = run_walk_forward_backtest(
        log_returns,
        regime_result.causal_probs,
        features.index,
        lookback_days=126,
        rebalance_freq=21,
        tx_cost_bps=10.0,
    )

    tickers = list(log_returns.columns)
    w_rq = np.array([default_bt.current_weights[t] for t in tickers])
    w_6040 = np.zeros(len(tickers))
    if "SPY" in tickers and "TLT" in tickers:
        w_6040[tickers.index("SPY")] = 0.60
        w_6040[tickers.index("TLT")] = 0.40
    else:
        w_6040 = np.full(len(tickers), 1.0 / len(tickers))

    default_risk = compute_var_cvar_suite(log_returns.tail(504), w_rq)
    default_stress = run_stress_tests(tickers, w_rq, w_6040)

    return EngineState(
        prices=prices,
        log_returns=log_returns,
        features=features,
        data_report=report,
        hmm_model=hmm_model,
        regime_result=regime_result,
        vol_result=vol_result,
        surveillance_engine=surv_engine,
        surveillance_result=surv_result,
        default_backtest=default_bt,
        default_risk=default_risk,
        default_stress=default_stress,
    )


STATE: EngineState | None = None


def get_state() -> EngineState:
    global STATE
    if STATE is None:
        STATE = _build_engine_state()
    return STATE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_state()
    yield


app = FastAPI(
    title="RegimeQuant API",
    description="Institutional Market Regime Detection, Conformal Volatility & Portfolio Risk Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    st = get_state()
    return {
        "status": "ok",
        "source": st.data_report.source,
        "date_range": f"{st.data_report.start_date} -> {st.data_report.end_date}",
        "clean_rows": st.data_report.clean_rows,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    st = get_state()
    rq_summary = st.default_backtest.summary["RegimeQuant HRP"]
    b6040_summary = st.default_backtest.summary["Static 60/40"]
    cvar_99 = st.default_risk["metrics"]["99%"]["monte_carlo_t"]["cvar_pct"]
    return {
        "source": st.data_report.source,
        "date_range": f"{st.data_report.start_date} to {st.data_report.end_date}",
        "trading_days": st.data_report.clean_rows,
        "current_regime": st.regime_result.current_regime,
        "current_regime_label": st.regime_result.current_regime_label,
        "current_probs": st.regime_result.current_probs,
        "vol_forecast_5d": st.vol_result.latest_forecast,
        "conformal_coverage_pct": st.vol_result.metrics["empirical_coverage_pct"],
        "regime_quant_sharpe": rq_summary["sharpe"],
        "benchmark_6040_sharpe": b6040_summary["sharpe"],
        "regime_quant_max_dd_pct": rq_summary["max_drawdown_pct"],
        "benchmark_6040_max_dd_pct": b6040_summary["max_drawdown_pct"],
        "cvar_99_1d_pct": cvar_99,
        "total_anomalies": st.surveillance_result.total_anomalies,
        "current_weights": st.default_backtest.current_weights,
    }


@app.get("/api/data-quality")
def data_quality() -> dict[str, Any]:
    st = get_state()
    return st.data_report.to_dict()


@app.get("/api/regimes")
def regimes() -> dict[str, Any]:
    st = get_state()
    rr = st.regime_result
    spy = st.prices["SPY"].reindex(st.features.index)
    # Downsample slightly for crisp frontend rendering (~300 points) while keeping latest point
    n = len(rr.dates)
    step = max(n // 320, 1)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    series = [
        {
            "date": rr.dates[i],
            "spy_price": round(float(spy.iloc[i]), 2),
            "rv_21d_pct": round(float(st.features["rv_21d"].iloc[i]) * 100.0, 2),
            "regime": int(rr.causal_regime[i]),
            "regime_label": REGIME_LABELS[int(rr.causal_regime[i])],
            "p_calm": round(float(rr.causal_probs[i, 0]) * 100.0, 1),
            "p_stress": round(float(rr.causal_probs[i, 1]) * 100.0, 1),
            "p_crisis": round(float(rr.causal_probs[i, 2]) * 100.0, 1),
        }
        for i in idxs
    ]

    return {
        "current_regime": rr.current_regime,
        "current_regime_label": rr.current_regime_label,
        "current_probs": rr.current_probs,
        "log_likelihood": round(rr.log_likelihood, 2),
        "transition_matrix": [
            [round(float(v) * 100.0, 2) for v in row] for row in rr.transition_matrix
        ],
        "regime_labels": [REGIME_LABELS[k] for k in range(3)],
        "regime_stats": rr.regime_stats,
        "series": series,
    }


@app.get("/api/volatility")
def volatility() -> dict[str, Any]:
    st = get_state()
    vr = st.vol_result
    n = len(vr.dates)
    step = max(n // 260, 1)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    series = [
        {
            "date": vr.dates[i],
            "actual_pct": round(float(vr.actual_rv[i]) * 100.0, 2),
            "ensemble_pct": round(float(vr.ensemble_pred[i]) * 100.0, 2),
            "har_pct": round(float(vr.har_pred[i]) * 100.0, 2),
            "garch_pct": round(float(vr.garch_pred[i]) * 100.0, 2),
            "gbm_pct": round(float(vr.gbm_pred[i]) * 100.0, 2),
            "lower_90_pct": round(float(vr.conformal_lower[i]) * 100.0, 2),
            "upper_90_pct": round(float(vr.conformal_upper[i]) * 100.0, 2),
        }
        for i in idxs
    ]

    return {
        "latest_forecast": vr.latest_forecast,
        "metrics": vr.metrics,
        "garch_params": vr.garch_params,
        "feature_importance": vr.feature_importance,
        "series": series,
    }


@app.post("/api/backtest")
def backtest(req: BacktestRequest) -> dict[str, Any]:
    st = get_state()
    if (
        req.lookback_days == 126
        and req.rebalance_freq == 21
        and abs(req.tx_cost_bps - 10.0) < 1e-9
    ):
        bt = st.default_backtest
    else:
        bt = run_walk_forward_backtest(
            st.log_returns,
            st.regime_result.causal_probs,
            st.features.index,
            lookback_days=req.lookback_days,
            rebalance_freq=req.rebalance_freq,
            tx_cost_bps=req.tx_cost_bps,
        )

    n = len(bt.dates)
    step = max(n // 300, 1)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    curves = [
        {
            "date": bt.dates[i],
            "regime_quant": bt.equity_curves["regime_quant"][i],
            "equal_weight": bt.equity_curves["equal_weight"][i],
            "static_60_40": bt.equity_curves["static_60_40"][i],
        }
        for i in idxs
    ]

    return {
        "params": bt.params,
        "summary": bt.summary,
        "current_weights": bt.current_weights,
        "curves": curves,
        "weight_history": bt.weight_history,
        "tickers": list(st.log_returns.columns),
    }


@app.post("/api/risk/stress")
def risk_stress(req: StressTestRequest) -> dict[str, Any]:
    st = get_state()
    tickers = list(st.log_returns.columns)
    w_rq = np.array([st.default_backtest.current_weights[t] for t in tickers])
    w_6040 = np.zeros(len(tickers))
    if "SPY" in tickers and "TLT" in tickers:
        w_6040[tickers.index("SPY")] = 0.60
        w_6040[tickers.index("TLT")] = 0.40
    else:
        w_6040 = np.full(len(tickers), 1.0 / len(tickers))

    risk_suite = compute_var_cvar_suite(
        st.log_returns.tail(504),
        w_rq,
        portfolio_value=req.portfolio_value,
        horizon_days=req.horizon_days,
    )
    stress_rows = run_stress_tests(
        tickers,
        w_rq,
        w_6040,
        portfolio_value=req.portfolio_value,
        custom_shocks=req.custom_shocks,
    )
    return {
        "risk": risk_suite,
        "stress_scenarios": stress_rows,
        "current_weights": st.default_backtest.current_weights,
    }


@app.get("/api/surveillance")
def surveillance() -> dict[str, Any]:
    st = get_state()
    sr = st.surveillance_result
    return {
        "total_anomalies": sr.total_anomalies,
        "anomaly_rate_pct": sr.anomaly_rate_pct,
        "mahalanobis_threshold": sr.mahalanobis_threshold,
        "alerts": sr.alerts,
        "recent_scores": sr.recent_scores,
    }


@app.websocket("/ws/stream")
async def live_surveillance_stream(websocket: WebSocket) -> None:
    """Real-time institutional market-tick & Bayesian regime filter stream."""
    await websocket.accept()
    st = get_state()
    tickers = list(st.log_returns.columns)
    rng = np.random.default_rng()

    # Bootstrap live covariance from recent 126 trading days
    recent_rets = st.log_returns.tail(126).values
    chol = np.linalg.cholesky(np.cov(recent_rets, rowvar=False) + np.eye(len(tickers)) * 1e-6)
    prices = st.prices.iloc[-1].values.copy()
    curr_probs = st.regime_result.causal_probs[-1].copy()
    base_feat = st.features[["rv_21d", "downside_vol_21d", "drawdown_63d", "cross_asset_dispersion"]].iloc[-1].values.copy()

    tick_num = 0
    try:
        while True:
            tick_num += 1
            # Inject an occasional synthetic stress burst every ~14 ticks so live alerts fire visibly
            is_shock_tick = (tick_num % 14 == 0)
            scale = 3.2 if is_shock_tick else 1.0
            z = rng.standard_normal(len(tickers))
            sim_ret = (chol @ z) * scale
            if is_shock_tick and "SPY" in tickers:
                sim_ret[tickers.index("SPY")] = -abs(sim_ret[tickers.index("SPY")]) - 0.025
                if "QQQ" in tickers:
                    sim_ret[tickers.index("QQQ")] = -abs(sim_ret[tickers.index("QQQ")]) - 0.032

            prices = prices * np.exp(sim_ret)
            surv_score = st.surveillance_engine.score_tick(sim_ret)

            # Update causal HMM state online
            inst_vol = abs(float(sim_ret[0])) * np.sqrt(252.0)
            obs_feat = np.array(
                [
                    0.85 * base_feat[0] + 0.15 * inst_vol,
                    0.85 * base_feat[1] + 0.15 * (inst_vol if sim_ret[0] < 0 else base_feat[1]),
                    min(0.0, base_feat[2] + float(sim_ret[0])),
                    float(np.std(sim_ret) * np.sqrt(252.0)),
                ]
            )
            base_feat = 0.90 * base_feat + 0.10 * obs_feat
            curr_probs = st.hmm_model.predict_next_step(curr_probs, obs_feat)
            regime_id = int(np.argmax(curr_probs))

            payload = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "tick": tick_num,
                "prices": {t: round(float(prices[i]), 2) for i, t in enumerate(tickers)},
                "returns_pct": {t: round(float(sim_ret[i]) * 100.0, 2) for i, t in enumerate(tickers)},
                "regime_id": regime_id,
                "regime_label": REGIME_LABELS[regime_id],
                "regime_probs": {
                    REGIME_LABELS[k]: round(float(curr_probs[k]) * 100.0, 1) for k in range(3)
                },
                "surveillance": surv_score,
            }
            await websocket.send_json(payload)
            await asyncio.sleep(1.2)
    except WebSocketDisconnect:
        return
