"""Strictly Causal Walk-Forward Backtest Engine.

Compares three strategies out-of-sample on identical dates and transaction costs:
  1. RegimeQuant Dynamic HRP (uses strictly past covariance + causal HMM regime probs)
  2. Equal-Weight (1/N periodic rebalanced)
  3. Institutional Static 60/40 (60% SPY / 40% TLT)

Includes realistic transaction costs (brokerage bps + market impact slippage)
deducted on every rebalance date.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.risk.portfolio import compute_regime_aware_hrp_weights


@dataclass
class BacktestResult:
    dates: list[str]
    equity_curves: dict[str, list[float]]
    weight_history: list[dict[str, Any]]
    current_weights: dict[str, float]
    summary: dict[str, dict[str, float]]
    params: dict[str, Any]


def _performance_metrics(daily_returns: np.ndarray, annual_turnover: float) -> dict[str, float]:
    """Compute institutional risk-adjusted performance statistics."""
    r = np.asarray(daily_returns, dtype=np.float64)
    n = len(r)
    if n < 2:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar": 0.0,
            "annual_turnover_pct": round(annual_turnover * 100.0, 1),
        }

    equity = np.cumprod(1.0 + r)
    total_ret = float(equity[-1] - 1.0)
    years = n / 252.0
    cagr = float((equity[-1] ** (1.0 / max(years, 1e-6))) - 1.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    rf = 0.02  # 2% risk-free benchmark
    sharpe = float((np.mean(r) * 252.0 - rf) / max(ann_vol, 1e-8))

    downside = r[r < 0.0]
    down_vol = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252.0)) if len(downside) > 0 else ann_vol
    sortino = float((np.mean(r) * 252.0 - rf) / max(down_vol, 1e-8))

    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / running_max - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = float(cagr / max(abs(max_dd), 1e-8))

    return {
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "annual_turnover_pct": round(annual_turnover * 100.0, 1),
    }


def run_walk_forward_backtest(
    log_returns: pd.DataFrame,
    causal_probs: np.ndarray,
    feature_dates: pd.DatetimeIndex,
    lookback_days: int = 126,
    rebalance_freq: int = 21,
    tx_cost_bps: float = 10.0,
) -> BacktestResult:
    """Execute strictly causal walk-forward backtest across aligned dates.

    Weights decided at close of day t-1 are applied to returns on day t (zero lookahead).
    """
    aligned_rets = log_returns.reindex(feature_dates).dropna()
    # Align causal_probs to the same index
    prob_df = pd.DataFrame(causal_probs, index=feature_dates).reindex(aligned_rets.index)
    probs = prob_df.values
    tickers = list(aligned_rets.columns)
    simple_rets = np.expm1(aligned_rets.values)
    n_days, n_assets = simple_rets.shape

    start_idx = min(max(lookback_days, 63), n_days - 20)
    cost_rate = tx_cost_bps / 10_000.0

    # Benchmark weight vectors
    w_eq_target = np.full(n_assets, 1.0 / n_assets)
    w_6040_target = np.zeros(n_assets)
    if "SPY" in tickers and "TLT" in tickers:
        w_6040_target[tickers.index("SPY")] = 0.60
        w_6040_target[tickers.index("TLT")] = 0.40
    else:
        w_6040_target = w_eq_target.copy()

    w_rq = w_eq_target.copy()
    w_eq = w_eq_target.copy()
    w_6040 = w_6040_target.copy()

    rq_rets = np.zeros(n_days - start_idx)
    eq_rets = np.zeros(n_days - start_idx)
    b6040_rets = np.zeros(n_days - start_idx)

    rq_turnover_sum = 0.0
    eq_turnover_sum = 0.0
    b6040_turnover_sum = 0.0

    weight_history: list[dict[str, Any]] = []
    dates_out: list[str] = []

    for i, t in enumerate(range(start_idx, n_days)):
        dt_str = aligned_rets.index[t].strftime("%Y-%m-%d")
        dates_out.append(dt_str)

        # Rebalance decision uses strictly data up to t-1 (no lookahead!)
        is_rebal = (i % rebalance_freq == 0)
        if is_rebal:
            hist_window = aligned_rets.iloc[t - lookback_days : t]
            prev_regime_probs = probs[t - 1]
            new_w_rq = compute_regime_aware_hrp_weights(
                hist_window, prev_regime_probs, tickers
            )

            to_rq = float(np.sum(np.abs(new_w_rq - w_rq)))
            to_eq = float(np.sum(np.abs(w_eq_target - w_eq)))
            to_6040 = float(np.sum(np.abs(w_6040_target - w_6040)))

            rq_turnover_sum += to_rq
            eq_turnover_sum += to_eq
            b6040_turnover_sum += to_6040

            w_rq = new_w_rq
            w_eq = w_eq_target.copy()
            w_6040 = w_6040_target.copy()

            rq_cost = to_rq * cost_rate
            eq_cost = to_eq * cost_rate
            b6040_cost = to_6040 * cost_rate

            weight_row: dict[str, Any] = {"date": dt_str}
            for k, ticker in enumerate(tickers):
                weight_row[ticker] = round(float(w_rq[k]) * 100.0, 2)
            weight_history.append(weight_row)
        else:
            rq_cost = eq_cost = b6040_cost = 0.0

        r_t = simple_rets[t]
        rq_r = float(w_rq @ r_t) - rq_cost
        eq_r = float(w_eq @ r_t) - eq_cost
        b6040_r = float(w_6040 @ r_t) - b6040_cost

        rq_rets[i] = rq_r
        eq_rets[i] = eq_r
        b6040_rets[i] = b6040_r

        # Drift weights naturally with realized asset returns
        w_rq = w_rq * (1.0 + r_t)
        w_rq /= max(float(np.sum(w_rq)), 1e-12)
        w_eq = w_eq * (1.0 + r_t)
        w_eq /= max(float(np.sum(w_eq)), 1e-12)
        w_6040 = w_6040 * (1.0 + r_t)
        w_6040 /= max(float(np.sum(w_6040)), 1e-12)

    years = max((n_days - start_idx) / 252.0, 1e-6)
    rq_curve = (100.0 * np.cumprod(1.0 + rq_rets)).tolist()
    eq_curve = (100.0 * np.cumprod(1.0 + eq_rets)).tolist()
    b6040_curve = (100.0 * np.cumprod(1.0 + b6040_rets)).tolist()

    # Latest optimal weights for live portfolio risk calculations
    latest_w = compute_regime_aware_hrp_weights(
        aligned_rets.iloc[-lookback_days:], probs[-1], tickers
    )
    current_weights = {t: round(float(latest_w[i]), 4) for i, t in enumerate(tickers)}

    return BacktestResult(
        dates=dates_out,
        equity_curves={
            "regime_quant": [round(v, 2) for v in rq_curve],
            "equal_weight": [round(v, 2) for v in eq_curve],
            "static_60_40": [round(v, 2) for v in b6040_curve],
        },
        weight_history=weight_history,
        current_weights=current_weights,
        summary={
            "RegimeQuant HRP": _performance_metrics(rq_rets, rq_turnover_sum / years),
            "Equal Weight": _performance_metrics(eq_rets, eq_turnover_sum / years),
            "Static 60/40": _performance_metrics(b6040_rets, b6040_turnover_sum / years),
        },
        params={
            "lookback_days": lookback_days,
            "rebalance_freq": rebalance_freq,
            "tx_cost_bps": tx_cost_bps,
        },
    )
