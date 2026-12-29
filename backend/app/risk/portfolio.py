"""Hierarchical Risk Parity (HRP) & Regime-Conditional Portfolio Optimization.

Implements Marcos López de Prado (2016) Hierarchical Risk Parity:
1. Correlation-distance single-linkage clustering
2. Matrix quasi-diagonalization
3. Recursive bisection inverse-variance allocation

And extends it with Regime-Conditional Risk Budgeting (tilting smoothly toward
defensive hedges SHY/GLD/TLT as causal HMM Stress/Crisis probability rises).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf


def regularized_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Compute Ledoit-Wolf shrinkage covariance (guaranteed positive semi-definite)."""
    lw = LedoitWolf().fit(returns.values)
    cov = np.asarray(lw.covariance_, dtype=np.float64)
    # Enforce exact symmetry and minimum eigenvalue floor
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _get_quasi_diag(link: np.ndarray) -> list[int]:
    """Order clustered items by leaf traversal of the linkage tree."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    """Compute inverse-variance portfolio variance for a cluster of assets."""
    sub_cov = cov[np.ix_(items, items)]
    diag = np.maximum(np.diag(sub_cov), 1e-10)
    ivp = 1.0 / diag
    ivp /= np.sum(ivp)
    return float(ivp @ sub_cov @ ivp)


def compute_hrp_weights(returns: pd.DataFrame) -> np.ndarray:
    """Compute Hierarchical Risk Parity weights (long-only, sum to 1)."""
    n = returns.shape[1]
    if n == 1:
        return np.array([1.0])

    cov = regularized_covariance(returns)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = _get_quasi_diag(link)

    weights = np.ones(n, dtype=np.float64)
    clusters: list[list[int]] = [sort_ix]
    while len(clusters) > 0:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            alpha = 1.0 - var_left / max(var_left + var_right, 1e-12)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = np.maximum(weights, 0.0)
    weights /= np.sum(weights)
    return weights


def compute_regime_aware_hrp_weights(
    returns: pd.DataFrame,
    regime_probs: np.ndarray,
    tickers: list[str],
) -> np.ndarray:
    """Blend HRP weights with regime-conditional risk tilt.

    In Calm regimes (prob[0] high): leans into growth-balanced HRP (slight equity boost).
    In Stress (prob[1]) / Crisis (prob[2]): scales down cyclical equity/credit risk
    and shifts budget into defensive hedges (SHY, GLD, TLT).
    """
    base_hrp = compute_hrp_weights(returns)
    p_calm, p_stress, p_crisis = (
        float(regime_probs[0]),
        float(regime_probs[1]),
        float(regime_probs[2]),
    )

    # Risk-appetite multipliers per asset class across regimes
    multipliers = np.ones(len(tickers), dtype=np.float64)
    for i, t in enumerate(tickers):
        if t in ("SPY", "QQQ"):
            multipliers[i] = 1.55 * p_calm + 0.65 * p_stress + 0.20 * p_crisis
        elif t == "HYG":
            multipliers[i] = 1.25 * p_calm + 0.55 * p_stress + 0.25 * p_crisis
        elif t == "GLD":
            multipliers[i] = 0.90 * p_calm + 1.35 * p_stress + 1.65 * p_crisis
        elif t == "TLT":
            multipliers[i] = 0.85 * p_calm + 1.15 * p_stress + 1.40 * p_crisis
        elif t == "SHY":
            multipliers[i] = 0.55 * p_calm + 1.35 * p_stress + 2.20 * p_crisis

    tilted = base_hrp * multipliers
    # Cap single-asset concentration at 45% for institutional diversification
    tilted = np.minimum(tilted / np.sum(tilted), 0.45)
    tilted /= np.sum(tilted)
    return tilted


def compute_min_variance_weights(returns: pd.DataFrame) -> np.ndarray:
    """Long-only minimum-variance portfolio using regularized covariance."""
    cov = regularized_covariance(returns)
    inv_cov = np.linalg.inv(cov)
    ones = np.ones(cov.shape[0])
    w = inv_cov @ ones
    w = np.maximum(w, 0.0)
    if np.sum(w) <= 1e-12:
        return np.full(cov.shape[0], 1.0 / cov.shape[0])
    return w / np.sum(w)
