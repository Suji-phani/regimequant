"""Walk-Forward Volatility Forecasting & Conformal Uncertainty Quantification.

Combines:
1. HAR-RV (Corsi 2009 Heterogeneous Autoregressive Realized Volatility)
2. GARCH(1,1) (MLE with stationarity constraint alpha + beta < 0.999)
3. HistGradientBoostingRegressor (non-linear macro + regime probability features)
4. Split Conformal Prediction (statistically calibrated 90% prediction intervals)
5. Permutation Feature Importance (SR 11-7 model governance & explainability)

All out-of-sample predictions are generated strictly causally (expanding window,
zero target leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge


@dataclass
class VolatilityForecastResult:
    dates: list[str]
    actual_rv: np.ndarray
    har_pred: np.ndarray
    garch_pred: np.ndarray
    gbm_pred: np.ndarray
    ensemble_pred: np.ndarray
    conformal_lower: np.ndarray
    conformal_upper: np.ndarray
    metrics: dict[str, Any]
    garch_params: dict[str, float]
    feature_importance: list[dict[str, Any]]
    latest_forecast: dict[str, float]


def fit_garch11(returns: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Fit GARCH(1,1) by Gaussian quasi-MLE: sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2."""
    r = np.asarray(returns, dtype=np.float64)
    r_centered = r - np.mean(r)
    var_uncond = float(np.var(r_centered)) + 1e-10

    def neg_log_lik(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-12 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.998:
            return 1e12
        n = len(r_centered)
        sigma2 = np.empty(n, dtype=np.float64)
        sigma2[0] = var_uncond
        for t in range(1, n):
            sigma2[t] = omega + alpha * (r_centered[t - 1] ** 2) + beta * sigma2[t - 1]
        sigma2 = np.maximum(sigma2, 1e-12)
        return float(0.5 * np.sum(np.log(sigma2) + (r_centered**2) / sigma2))

    x0 = np.array([var_uncond * 0.05, 0.08, 0.87], dtype=np.float64)
    bounds = [(1e-10, var_uncond * 2.0), (1e-4, 0.45), (0.30, 0.98)]
    res = minimize(neg_log_lik, x0, method="L-BFGS-B", bounds=bounds)
    omega, alpha, beta = res.x
    if alpha + beta >= 0.998:
        scale = 0.99 / (alpha + beta)
        alpha *= scale
        beta *= scale

    n = len(r_centered)
    sigma2 = np.empty(n, dtype=np.float64)
    sigma2[0] = var_uncond
    for t in range(1, n):
        sigma2[t] = omega + alpha * (r_centered[t - 1] ** 2) + beta * sigma2[t - 1]

    ann_vol = np.sqrt(np.maximum(sigma2, 1e-12) * 252.0)
    return float(omega), float(alpha), float(beta), ann_vol


def _qlike_loss(actual: np.ndarray, pred: np.ndarray) -> float:
    """Quasi-Likelihood (QLIKE) loss — the gold-standard volatility evaluation metric."""
    a = np.maximum(actual, 1e-4) ** 2
    p = np.maximum(pred, 1e-4) ** 2
    return float(np.mean(a / p - np.log(a / p) - 1.0))


def run_walk_forward_volatility(
    features: pd.DataFrame,
    causal_probs: np.ndarray,
    horizon: int = 5,
    alpha_conformal: float = 0.10,
) -> VolatilityForecastResult:
    """Strictly causal walk-forward volatility forecasting with Conformal Prediction.

    Target at time t: forward 5-day annualized realized volatility rv_5d_{t+horizon}.
    We use a 3-way temporal split:
      - Train: first 50% (fits HAR-RV, GARCH(1,1), and GBM)
      - Calibration: next 15% (strictly out-of-sample residuals for Split Conformal Prediction)
      - Out-of-Sample Test: final 35% (rolling refit every 63 trading days, zero leakage)
    """
    df = features.copy()
    for k in range(causal_probs.shape[1]):
        df[f"regime_prob_{k}"] = causal_probs[:, k]

    # Forward target: realized vol over next `horizon` days (strictly shifted!)
    target = df["rv_5d"].shift(-horizon)
    valid_mask = target.notna()
    df_valid = df.loc[valid_mask].copy()
    y_all = target.loc[valid_mask].values

    har_cols = ["rv_1d", "rv_5d", "rv_21d", "rv_63d"]
    gbm_cols = [
        "rv_1d",
        "rv_5d",
        "rv_21d",
        "rv_63d",
        "downside_vol_21d",
        "drawdown_63d",
        "cross_asset_dispersion",
        "spy_tlt_corr_21d",
        "credit_spread_proxy_21d",
        "regime_prob_0",
        "regime_prob_1",
        "regime_prob_2",
    ]

    X_har = df_valid[har_cols].values
    X_gbm = df_valid[gbm_cols].values
    spy_rets = df_valid["spy_ret"].values
    n = len(df_valid)

    train_end = int(n * 0.50)
    cal_end = int(n * 0.65)

    # Fit GARCH(1,1) strictly on training slice, then filter forward causally
    omega, g_alpha, g_beta, _ = fit_garch11(spy_rets[:train_end])
    r_mean = float(np.mean(spy_rets[:train_end]))
    r_c = spy_rets - r_mean
    sigma2 = np.empty(n, dtype=np.float64)
    sigma2[0] = float(np.var(r_c[:train_end])) + 1e-10
    for t in range(1, n):
        sigma2[t] = omega + g_alpha * (r_c[t - 1] ** 2) + g_beta * sigma2[t - 1]
    # 5-day ahead GARCH volatility forecast
    persistence = g_alpha + g_beta
    uncond_var = omega / max(1.0 - persistence, 1e-4)
    garch_5d_var = uncond_var + (persistence**horizon) * (sigma2 - uncond_var)
    garch_all = np.sqrt(np.maximum(garch_5d_var, 1e-10) * 252.0)

    # Initial fit on train slice for calibration
    har_model = Ridge(alpha=1.0)
    har_model.fit(X_har[:train_end], y_all[:train_end])

    gbm_model = HistGradientBoostingRegressor(
        max_iter=120,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    gbm_model.fit(X_gbm[:train_end], y_all[:train_end])

    # Calibration residuals for Split Conformal Prediction (strictly out-of-sample)
    cal_har = np.clip(har_model.predict(X_har[train_end:cal_end]), 0.02, 2.0)
    cal_gbm = np.clip(gbm_model.predict(X_gbm[train_end:cal_end]), 0.02, 2.0)
    cal_garch = np.clip(garch_all[train_end:cal_end], 0.02, 2.0)
    cal_ens = 0.40 * cal_har + 0.25 * cal_garch + 0.35 * cal_gbm

    # Locally-weighted / normalized conformal nonconformity score: |y - y_hat| / max(y_hat, 0.05)
    # Scales interval width naturally during high-vol regimes!
    cal_scores = np.abs(y_all[train_end:cal_end] - cal_ens) / np.maximum(cal_ens, 0.05)
    q_level = min(
        np.ceil((len(cal_scores) + 1) * (1.0 - alpha_conformal)) / len(cal_scores),
        1.0,
    )
    q_hat = float(np.quantile(cal_scores, q_level))

    # Walk-forward OOS test predictions with periodic expanding refits every 63 days
    test_len = n - cal_end
    har_oos = np.empty(test_len, dtype=np.float64)
    gbm_oos = np.empty(test_len, dtype=np.float64)
    garch_oos = np.clip(garch_all[cal_end:], 0.02, 2.0)

    refit_step = 63
    for start in range(0, test_len, refit_step):
        end = min(start + refit_step, test_len)
        fit_cutoff = cal_end + start - horizon  # strictly avoid overlapping future targets!
        har_wf = Ridge(alpha=1.0).fit(X_har[:fit_cutoff], y_all[:fit_cutoff])
        gbm_wf = HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        ).fit(X_gbm[:fit_cutoff], y_all[:fit_cutoff])
        har_oos[start:end] = np.clip(har_wf.predict(X_har[cal_end + start : cal_end + end]), 0.02, 2.0)
        gbm_oos[start:end] = np.clip(gbm_wf.predict(X_gbm[cal_end + start : cal_end + end]), 0.02, 2.0)

    ens_oos = 0.40 * har_oos + 0.25 * garch_oos + 0.35 * gbm_oos
    actual_oos = y_all[cal_end:]

    half_width = q_hat * np.maximum(ens_oos, 0.05)
    conf_lower = np.clip(ens_oos - half_width, 0.01, 2.0)
    conf_upper = np.clip(ens_oos + half_width, 0.02, 2.5)

    # Metrics
    rmse = lambda a, p: float(np.sqrt(np.mean((a - p) ** 2)))
    mae = lambda a, p: float(np.mean(np.abs(a - p)))
    r2 = lambda a, p: float(1.0 - np.sum((a - p) ** 2) / max(np.sum((a - np.mean(a)) ** 2), 1e-12))

    coverage = float(np.mean((actual_oos >= conf_lower) & (actual_oos <= conf_upper)))
    avg_band_width = float(np.mean(conf_upper - conf_lower))

    metrics = {
        "oos_samples": int(test_len),
        "target_coverage_pct": round((1.0 - alpha_conformal) * 100.0, 1),
        "empirical_coverage_pct": round(coverage * 100.0, 1),
        "avg_interval_width_pct": round(avg_band_width * 100.0, 2),
        "models": {
            "HAR-RV": {
                "rmse_pct": round(rmse(actual_oos, har_oos) * 100.0, 2),
                "mae_pct": round(mae(actual_oos, har_oos) * 100.0, 2),
                "qlike": round(_qlike_loss(actual_oos, har_oos), 4),
                "r2": round(r2(actual_oos, har_oos), 3),
            },
            "GARCH(1,1)": {
                "rmse_pct": round(rmse(actual_oos, garch_oos) * 100.0, 2),
                "mae_pct": round(mae(actual_oos, garch_oos) * 100.0, 2),
                "qlike": round(_qlike_loss(actual_oos, garch_oos), 4),
                "r2": round(r2(actual_oos, garch_oos), 3),
            },
            "GBM": {
                "rmse_pct": round(rmse(actual_oos, gbm_oos) * 100.0, 2),
                "mae_pct": round(mae(actual_oos, gbm_oos) * 100.0, 2),
                "qlike": round(_qlike_loss(actual_oos, gbm_oos), 4),
                "r2": round(r2(actual_oos, gbm_oos), 3),
            },
            "Ensemble": {
                "rmse_pct": round(rmse(actual_oos, ens_oos) * 100.0, 2),
                "mae_pct": round(mae(actual_oos, ens_oos) * 100.0, 2),
                "qlike": round(_qlike_loss(actual_oos, ens_oos), 4),
                "r2": round(r2(actual_oos, ens_oos), 3),
            },
        },
    }

    # Permutation feature importance on out-of-sample calibration/test data for SR 11-7 governance
    perm = permutation_importance(
        gbm_model,
        X_gbm[train_end:cal_end],
        y_all[train_end:cal_end],
        n_repeats=8,
        random_state=42,
    )
    imp_raw = np.maximum(perm.importances_mean, 0.0)
    imp_norm = imp_raw / max(float(np.sum(imp_raw)), 1e-12)
    pretty_names = {
        "rv_1d": "1D Realized Vol",
        "rv_5d": "5D Realized Vol",
        "rv_21d": "21D Realized Vol",
        "rv_63d": "63D Realized Vol",
        "downside_vol_21d": "21D Downside Semi-Vol",
        "drawdown_63d": "63D Rolling Drawdown",
        "cross_asset_dispersion": "Cross-Asset Dispersion",
        "spy_tlt_corr_21d": "SPY-TLT Stock/Bond Corr",
        "credit_spread_proxy_21d": "HYG-TLT Credit Spread",
        "regime_prob_0": "HMM P(Calm)",
        "regime_prob_1": "HMM P(Stress)",
        "regime_prob_2": "HMM P(Crisis)",
    }
    feature_importance = sorted(
        [
            {
                "feature": pretty_names.get(col, col),
                "importance_pct": round(float(imp_norm[i]) * 100.0, 2),
            }
            for i, col in enumerate(gbm_cols)
        ],
        key=lambda x: x["importance_pct"],
        reverse=True,
    )

    # Latest live 5-day forecast using the very last available row in features
    last_har = float(np.clip(har_wf.predict(df[har_cols].iloc[-1:].values)[0], 0.02, 2.0))
    last_gbm = float(np.clip(gbm_wf.predict(df[gbm_cols].iloc[-1:].values)[0], 0.02, 2.0))
    last_garch = float(np.clip(garch_all[-1], 0.02, 2.0))
    last_ens = 0.40 * last_har + 0.25 * last_garch + 0.35 * last_gbm
    last_hw = q_hat * max(last_ens, 0.05)

    latest_forecast = {
        "ensemble_vol_pct": round(last_ens * 100.0, 2),
        "lower_90_pct": round(max(last_ens - last_hw, 0.01) * 100.0, 2),
        "upper_90_pct": round(min(last_ens + last_hw, 2.5) * 100.0, 2),
        "har_vol_pct": round(last_har * 100.0, 2),
        "garch_vol_pct": round(last_garch * 100.0, 2),
        "gbm_vol_pct": round(last_gbm * 100.0, 2),
    }

    return VolatilityForecastResult(
        dates=[d.strftime("%Y-%m-%d") for d in df_valid.index[cal_end:]],
        actual_rv=actual_oos,
        har_pred=har_oos,
        garch_pred=garch_oos,
        gbm_pred=gbm_oos,
        ensemble_pred=ens_oos,
        conformal_lower=conf_lower,
        conformal_upper=conf_upper,
        metrics=metrics,
        garch_params={
            "omega": round(omega, 8),
            "alpha": round(g_alpha, 4),
            "beta": round(g_beta, 4),
            "persistence": round(g_alpha + g_beta, 4),
        },
        feature_importance=feature_importance,
        latest_forecast=latest_forecast,
    )
