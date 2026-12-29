"""Market Surveillance & Cross-Asset Anomaly Detection Engine.

Combines:
1. Mahalanobis Distance (multivariate covariance-aware tail & correlation breakdown score)
2. Isolation Forest (non-parametric multi-asset return & feature anomaly detector)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest


@dataclass
class SurveillanceResult:
    alerts: list[dict[str, Any]]
    total_anomalies: int
    anomaly_rate_pct: float
    mahalanobis_threshold: float
    recent_scores: list[dict[str, Any]]


class MarketSurveillanceEngine:
    """Detects cross-asset correlation breakdowns and anomalous market days."""

    def __init__(self, contamination: float = 0.025, seed: int = 42) -> None:
        self.contamination = contamination
        self.seed = seed
        self.iso_forest = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=seed,
        )
        self.mu_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.mahal_threshold_: float = 0.0
        self.tickers_: list[str] = []

    def fit_and_audit(self, log_returns: pd.DataFrame) -> SurveillanceResult:
        """Fit on historical multi-asset returns and return structured anomaly alerts."""
        self.tickers_ = list(log_returns.columns)
        X = log_returns.values
        n, d = X.shape

        # Regularized covariance for numerically stable Mahalanobis distance
        self.mu_ = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False) + np.eye(d) * 1e-6
        self.inv_cov_ = np.linalg.inv(cov)

        diff = X - self.mu_
        mahal_sq = np.einsum("ij,jk,ik->i", diff, self.inv_cov_, diff)
        mahal = np.sqrt(np.maximum(mahal_sq, 0.0))

        # 99% Chi-squared critical threshold for d degrees of freedom
        self.mahal_threshold_ = float(np.sqrt(chi2.ppf(0.99, df=d)))

        self.iso_forest.fit(X)
        iso_scores = -self.iso_forest.decision_function(X)  # higher = more anomalous
        iso_preds = self.iso_forest.predict(X)  # -1 = anomaly

        is_anomaly = (mahal > self.mahal_threshold_) & (iso_preds == -1)

        alerts: list[dict[str, Any]] = []
        dates = log_returns.index
        for idx in np.where(is_anomaly)[0]:
            row = X[idx]
            driver_idx = int(np.argmax(np.abs(row)))
            driver_ticker = self.tickers_[driver_idx]
            driver_move = float(row[driver_idx]) * 100.0
            severity = (
                "CRITICAL"
                if mahal[idx] > self.mahal_threshold_ * 1.6
                else "HIGH"
                if mahal[idx] > self.mahal_threshold_ * 1.25
                else "ELEVATED"
            )
            alerts.append(
                {
                    "date": dates[idx].strftime("%Y-%m-%d"),
                    "severity": severity,
                    "mahalanobis_distance": round(float(mahal[idx]), 2),
                    "isolation_score": round(float(iso_scores[idx]), 3),
                    "primary_driver": driver_ticker,
                    "driver_return_pct": round(driver_move, 2),
                    "summary": f"Cross-asset dislocation led by {driver_ticker} ({driver_move:+.2f}%)",
                }
            )

        # Sort most severe / recent
        alerts_sorted = sorted(
            alerts, key=lambda a: a["mahalanobis_distance"], reverse=True
        )[:25]

        # Last 90 days score series for charting
        tail_n = min(90, n)
        recent_scores = [
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "mahalanobis": round(float(mahal[i]), 2),
                "threshold": round(self.mahal_threshold_, 2),
                "is_anomaly": bool(is_anomaly[i]),
            }
            for i in range(n - tail_n, n)
        ]

        return SurveillanceResult(
            alerts=alerts_sorted,
            total_anomalies=int(np.sum(is_anomaly)),
            anomaly_rate_pct=round(float(np.mean(is_anomaly)) * 100.0, 2),
            mahalanobis_threshold=round(self.mahal_threshold_, 2),
            recent_scores=recent_scores,
        )

    def score_tick(self, return_vec: np.ndarray) -> dict[str, Any]:
        """Score a single live multi-asset return vector for WebSocket surveillance."""
        assert self.mu_ is not None and self.inv_cov_ is not None
        diff = return_vec - self.mu_
        mahal = float(np.sqrt(max(float(diff @ self.inv_cov_ @ diff), 0.0)))
        iso_score = float(-self.iso_forest.decision_function(return_vec.reshape(1, -1))[0])
        is_alert = bool(mahal > self.mahal_threshold_ or iso_score > 0.10)
        driver_idx = int(np.argmax(np.abs(return_vec)))
        return {
            "mahalanobis": round(mahal, 2),
            "threshold": round(self.mahal_threshold_, 2),
            "isolation_score": round(iso_score, 3),
            "is_anomaly": is_alert,
            "severity": "CRITICAL"
            if mahal > self.mahal_threshold_ * 1.5
            else "HIGH"
            if is_alert
            else "NORMAL",
            "primary_driver": self.tickers_[driver_idx] if self.tickers_ else "SPY",
        }
