"""Institutional Tail-Risk Metrics (VaR, Expected Shortfall / CVaR) & Stress Testing.

Computes 1-day and 10-day VaR and Expected Shortfall (CVaR) at 95% and 99% confidence
across three methodologies:
  1. Parametric (Gaussian)
  2. Historical Simulation
  3. Monte Carlo (Multivariate Student-t with fat tails, df=5)

Guarantees mathematical coherence: CVaR >= VaR >= 0 (expressed as positive loss %).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from app.risk.portfolio import regularized_covariance

STRESS_SCENARIOS: dict[str, dict[str, Any]] = {
    "gfc_2008": {
        "name": "2008 GFC / Equity Crash",
        "description": "Severe equity & credit selloff with flight-to-quality into Treasuries and Gold.",
        "shocks": {"SPY": -0.28, "QQQ": -0.32, "TLT": 0.14, "GLD": 0.08, "HYG": -0.18, "SHY": 0.02},
    },
    "rate_shock_2022": {
        "name": "2022 Fed Rate Shock",
        "description": "Inflation spike & aggressive hiking cycle: both equities and long bonds fall together.",
        "shocks": {"SPY": -0.18, "QQQ": -0.26, "TLT": -0.24, "GLD": -0.02, "HYG": -0.12, "SHY": -0.03},
    },
    "covid_liquidity": {
        "name": "March 2020 Liquidity Dash",
        "description": "Rapid correlation-to-1 liquidation across risky assets and credit spreads blowing out.",
        "shocks": {"SPY": -0.30, "QQQ": -0.25, "TLT": 0.10, "GLD": -0.05, "HYG": -0.20, "SHY": 0.01},
    },
    "stagflation": {
        "name": "Stagflation Shock",
        "description": "Growth slowdown with persistent inflation: Gold outperforms while equities & bonds bleed.",
        "shocks": {"SPY": -0.16, "QQQ": -0.22, "TLT": -0.14, "GLD": 0.18, "HYG": -0.11, "SHY": 0.01},
    },
}


def compute_var_cvar_suite(
    log_returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value: float = 1_000_000.0,
    horizon_days: int = 1,
    n_mc_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Parametric, Historical, and Monte Carlo (Student-t) VaR & CVaR."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    port_rets = log_returns.values @ w

    mu = float(np.mean(port_rets)) * horizon_days
    sigma = float(np.std(port_rets, ddof=1)) * np.sqrt(horizon_days)

    # Multivariate Student-t Monte Carlo (df = 5 captures realistic equity/credit fat tails)
    rng = np.random.default_rng(seed)
    cov = regularized_covariance(log_returns) * horizon_days
    mean_vec = log_returns.mean().values * horizon_days
    chol = np.linalg.cholesky(cov)
    df_t = 5.0
    z = rng.standard_normal((n_mc_sims, len(w)))
    chi = rng.chisquare(df_t, size=(n_mc_sims, 1))
    # Normalize variance of t-distribution to match covariance matrix
    t_shocks = z * np.sqrt((df_t - 2.0) / chi)
    sim_asset_rets = mean_vec + t_shocks @ chol.T
    sim_port_rets = sim_asset_rets @ w

    # Scale historical returns to horizon
    hist_port_rets = port_rets * np.sqrt(horizon_days) if horizon_days > 1 else port_rets

    results: dict[str, Any] = {}
    for conf in (0.95, 0.99):
        alpha = 1.0 - conf
        label = f"{int(conf * 100)}%"

        # 1. Parametric Gaussian
        z_a = norm.ppf(alpha)
        p_var = max(-(mu + z_a * sigma), 0.0)
        p_cvar = max(-(mu - sigma * norm.pdf(z_a) / alpha), p_var)

        # 2. Historical
        h_q = float(np.quantile(hist_port_rets, alpha))
        h_tail = hist_port_rets[hist_port_rets <= h_q]
        h_var = max(-h_q, 0.0)
        h_cvar = max(-float(np.mean(h_tail)) if len(h_tail) > 0 else h_var, h_var)

        # 3. Monte Carlo Student-t
        m_q = float(np.quantile(sim_port_rets, alpha))
        m_tail = sim_port_rets[sim_port_rets <= m_q]
        m_var = max(-m_q, 0.0)
        m_cvar = max(-float(np.mean(m_tail)) if len(m_tail) > 0 else m_var, m_var)

        results[label] = {
            "parametric": {
                "var_pct": round(p_var * 100.0, 2),
                "cvar_pct": round(p_cvar * 100.0, 2),
                "var_usd": round(p_var * portfolio_value, 0),
                "cvar_usd": round(p_cvar * portfolio_value, 0),
            },
            "historical": {
                "var_pct": round(h_var * 100.0, 2),
                "cvar_pct": round(h_cvar * 100.0, 2),
                "var_usd": round(h_var * portfolio_value, 0),
                "cvar_usd": round(h_cvar * portfolio_value, 0),
            },
            "monte_carlo_t": {
                "var_pct": round(m_var * 100.0, 2),
                "cvar_pct": round(m_cvar * 100.0, 2),
                "var_usd": round(m_var * portfolio_value, 0),
                "cvar_usd": round(m_cvar * portfolio_value, 0),
            },
        }

    # Distribution histogram of Monte Carlo P&L for charting
    hist_counts, bin_edges = np.histogram(sim_port_rets * 100.0, bins=28, range=(-8.0, 8.0))
    distribution = [
        {
            "bin_pct": round(float(0.5 * (bin_edges[i] + bin_edges[i + 1])), 2),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    return {
        "portfolio_value": portfolio_value,
        "horizon_days": horizon_days,
        "metrics": results,
        "mc_distribution": distribution,
    }


def run_stress_tests(
    tickers: list[str],
    regime_weights: np.ndarray,
    benchmark_weights: np.ndarray,
    portfolio_value: float = 1_000_000.0,
    custom_shocks: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate portfolio vs 60/40 benchmark P&L across institutional stress scenarios."""
    scenarios = dict(STRESS_SCENARIOS)
    if custom_shocks:
        scenarios["custom"] = {
            "name": "Custom User Shock",
            "description": "User-defined cross-asset stress scenario.",
            "shocks": custom_shocks,
        }

    rows: list[dict[str, Any]] = []
    for key, sc in scenarios.items():
        shocks_vec = np.array([float(sc["shocks"].get(t, 0.0)) for t in tickers])
        rq_pnl_pct = float(regime_weights @ shocks_vec)
        bm_pnl_pct = float(benchmark_weights @ shocks_vec)
        protection_pct = rq_pnl_pct - bm_pnl_pct
        rows.append(
            {
                "id": key,
                "name": sc["name"],
                "description": sc["description"],
                "regime_quant_pnl_pct": round(rq_pnl_pct * 100.0, 2),
                "regime_quant_pnl_usd": round(rq_pnl_pct * portfolio_value, 0),
                "benchmark_60_40_pnl_pct": round(bm_pnl_pct * 100.0, 2),
                "benchmark_60_40_pnl_usd": round(bm_pnl_pct * portfolio_value, 0),
                "drawdown_protection_pct": round(protection_pct * 100.0, 2),
                "shocks": {t: round(float(sc["shocks"].get(t, 0.0)) * 100.0, 1) for t in tickers},
            }
        )
    return rows
