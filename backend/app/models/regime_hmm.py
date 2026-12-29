"""Gaussian Hidden Markov Model (HMM) for Market Regime Detection.

Implemented from scratch in NumPy/SciPy (log-space Baum-Welch EM, Forward-Backward,
and strictly causal online filtering) so there is zero black-box dependency and
guaranteed causal inference for walk-forward trading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp

REGIME_LABELS = {
    0: "Calm / Bull",
    1: "Elevated Stress",
    2: "Crisis",
}

REGIME_COLORS = {
    0: "#10b981",  # emerald
    1: "#f59e0b",  # amber
    2: "#ef4444",  # red
}


@dataclass
class RegimeModelResult:
    """Outputs of the fitted 3-state Gaussian HMM."""

    dates: list[str]
    causal_regime: np.ndarray  # argmax of causal filtered P(S_t | X_{1:t})
    causal_probs: np.ndarray  # shape (T, K), strictly causal
    transition_matrix: np.ndarray  # shape (K, K)
    state_means: np.ndarray  # shape (K, D) in original feature scale
    state_vols: np.ndarray  # shape (K,) mean annualized vol per state
    log_likelihood: float
    current_regime: int
    current_regime_label: str
    current_probs: dict[str, float]
    regime_stats: list[dict[str, Any]]


class GaussianHMM:
    """Diagonal-covariance Gaussian HMM trained via log-space Baum-Welch EM."""

    def __init__(
        self,
        n_states: int = 3,
        max_iter: int = 120,
        tol: float = 1e-4,
        min_var: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.min_var = min_var
        self.seed = seed

        self.pi_: np.ndarray | None = None
        self.A_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_std_: np.ndarray | None = None
        self.log_likelihood_: float = -np.inf

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.scaler_mean_ = np.mean(X, axis=0)
            self.scaler_std_ = np.maximum(np.std(X, axis=0), 1e-8)
        assert self.scaler_mean_ is not None and self.scaler_std_ is not None
        return (X - self.scaler_mean_) / self.scaler_std_

    def _log_gaussian_diag(self, X: np.ndarray) -> np.ndarray:
        """Compute log N(x_t | mu_k, diag(var_k)) for all t, k. Shape: (T, K)."""
        assert self.means_ is not None and self.vars_ is not None
        T, D = X.shape
        K = self.n_states
        log_b = np.empty((T, K), dtype=np.float64)
        const = -0.5 * D * np.log(2.0 * np.pi)
        for k in range(K):
            var_k = np.maximum(self.vars_[k], self.min_var)
            diff = X - self.means_[k]
            log_b[:, k] = const - 0.5 * np.sum(np.log(var_k) + (diff**2) / var_k, axis=1)
        return log_b

    def _forward_log(self, log_b: np.ndarray) -> tuple[np.ndarray, float]:
        """Log-space forward algorithm. Returns log_alpha (T, K) and total log-likelihood."""
        assert self.pi_ is not None and self.A_ is not None
        T, K = log_b.shape
        log_pi = np.log(np.maximum(self.pi_, 1e-12))
        log_A = np.log(np.maximum(self.A_, 1e-12))

        log_alpha = np.empty((T, K), dtype=np.float64)
        log_alpha[0] = log_pi + log_b[0]
        for t in range(1, T):
            # log_alpha[t, j] = log_b[t, j] + logsumexp_i (log_alpha[t-1, i] + log_A[i, j])
            log_alpha[t] = log_b[t] + logsumexp(
                log_alpha[t - 1][:, None] + log_A, axis=0
            )
        ll = float(logsumexp(log_alpha[-1]))
        return log_alpha, ll

    def _backward_log(self, log_b: np.ndarray) -> np.ndarray:
        """Log-space backward algorithm. Returns log_beta (T, K)."""
        assert self.A_ is not None
        T, K = log_b.shape
        log_A = np.log(np.maximum(self.A_, 1e-12))
        log_beta = np.zeros((T, K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_A + log_b[t + 1] + log_beta[t + 1], axis=1)
        return log_beta

    def fit(self, X: np.ndarray, vol_col_idx: int = 0) -> "GaussianHMM":
        """Fit HMM via Baum-Welch EM and order states by ascending volatility."""
        Xs = self._standardize(X, fit=True)
        T, D = Xs.shape
        K = self.n_states

        # Quantile-based deterministic initialization on volatility column
        vol_vals = Xs[:, vol_col_idx]
        quantiles = np.quantile(vol_vals, np.linspace(0.15, 0.85, K))
        self.means_ = np.zeros((K, D), dtype=np.float64)
        self.vars_ = np.ones((K, D), dtype=np.float64)

        # Assign initial clusters by proximity to volatility quantiles
        labels = np.argmin(np.abs(vol_vals[:, None] - quantiles[None, :]), axis=1)
        for k in range(K):
            mask = labels == k
            if np.sum(mask) > 5:
                self.means_[k] = np.mean(Xs[mask], axis=0)
                self.vars_[k] = np.maximum(np.var(Xs[mask], axis=0), self.min_var)
            else:
                self.means_[k] = np.mean(Xs, axis=0)
                self.vars_[k] = np.ones(D)

        # Sticky prior transition matrix (markets stay in regimes)
        self.pi_ = np.full(K, 1.0 / K)
        self.A_ = np.full((K, K), 0.04 / max(K - 1, 1))
        np.fill_diagonal(self.A_, 0.96)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            log_b = self._log_gaussian_diag(Xs)
            log_alpha, ll = self._forward_log(log_b)
            log_beta = self._backward_log(log_b)

            # Posterior state responsibilities gamma (T, K)
            log_gamma = log_alpha + log_beta
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            # Pairwise transition posteriors xi summed over t=0..T-2
            log_A = np.log(np.maximum(self.A_, 1e-12))
            log_xi_sum = np.full((K, K), -np.inf)
            for t in range(T - 1):
                log_xi_t = (
                    log_alpha[t][:, None]
                    + log_A
                    + log_b[t + 1][None, :]
                    + log_beta[t + 1][None, :]
                )
                log_xi_t -= logsumexp(log_xi_t)
                log_xi_sum = np.logaddexp(log_xi_sum, log_xi_t)

            # M-step with slight Dirichlet smoothing to prevent degenerate absorbing states
            self.pi_ = np.maximum(gamma[0], 1e-6)
            self.pi_ /= np.sum(self.pi_)

            xi_sum = np.exp(log_xi_sum) + 1e-4
            self.A_ = xi_sum / np.sum(xi_sum, axis=1, keepdims=True)

            gamma_sum = np.sum(gamma, axis=0) + 1e-6
            for k in range(K):
                w = gamma[:, k : k + 1]
                mu_k = np.sum(w * Xs, axis=0) / gamma_sum[k]
                diff = Xs - mu_k
                var_k = np.sum(w * (diff**2), axis=0) / gamma_sum[k]
                self.means_[k] = mu_k
                self.vars_[k] = np.maximum(var_k, self.min_var)

            if abs(ll - prev_ll) < self.tol:
                prev_ll = ll
                break
            prev_ll = ll

        self.log_likelihood_ = float(prev_ll)

        # Canonical state ordering: sort ascending by volatility feature mean
        order = np.argsort(self.means_[:, vol_col_idx])
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        return self

    def filter_causal(self, X: np.ndarray) -> np.ndarray:
        """Strictly causal online filtering: P(S_t | X_{1:t}) for each t.

        Crucially, row t depends ONLY on observations X[0..t] — zero future lookahead.
        """
        Xs = self._standardize(X, fit=False)
        log_b = self._log_gaussian_diag(Xs)
        log_alpha, _ = self._forward_log(log_b)
        log_probs = log_alpha - logsumexp(log_alpha, axis=1, keepdims=True)
        return np.exp(log_probs)

    def predict_next_step(self, current_probs: np.ndarray, x_new: np.ndarray) -> np.ndarray:
        """Single-step online Bayesian filter update for live streaming ticks."""
        assert self.A_ is not None
        Xs = self._standardize(x_new.reshape(1, -1), fit=False)
        log_b = self._log_gaussian_diag(Xs)[0]
        prior = current_probs @ self.A_
        log_post = np.log(np.maximum(prior, 1e-12)) + log_b
        log_post -= logsumexp(log_post)
        return np.exp(log_post)


def fit_market_regimes(
    features: pd.DataFrame,
    log_returns: pd.DataFrame,
    train_end_idx: int | None = None,
) -> tuple[GaussianHMM, RegimeModelResult]:
    """Fit 3-state Gaussian HMM on macro risk features and compute causal regime probabilities.

    To avoid lookahead bias in regime classification, the HMM parameters can be fitted
    on an initial training slice (or full sample for descriptive audit) and filtered strictly causally.
    """
    hmm_cols = ["rv_21d", "downside_vol_21d", "drawdown_63d", "cross_asset_dispersion"]
    X = features[hmm_cols].values
    fit_X = X[:train_end_idx] if train_end_idx is not None else X

    model = GaussianHMM(n_states=3, max_iter=120, tol=1e-4, seed=42)
    model.fit(fit_X, vol_col_idx=0)

    causal_probs = model.filter_causal(X)
    causal_regime = np.argmax(causal_probs, axis=1)

    assert model.means_ is not None and model.scaler_mean_ is not None and model.scaler_std_ is not None
    orig_means = model.means_ * model.scaler_std_ + model.scaler_mean_
    state_vols = orig_means[:, 0]

    spy_ret = log_returns["SPY"].reindex(features.index).fillna(0.0).values
    regime_stats: list[dict[str, Any]] = []
    for k in range(3):
        mask = causal_regime == k
        count = int(np.sum(mask))
        pct_time = float(count / max(len(causal_regime), 1))
        ann_ret = float(np.mean(spy_ret[mask]) * 252.0) if count > 1 else 0.0
        ann_vol = float(np.std(spy_ret[mask], ddof=1) * np.sqrt(252.0)) if count > 2 else float(state_vols[k])
        avg_dd = float(np.mean(features["drawdown_63d"].values[mask])) if count > 0 else 0.0
        expected_duration = float(1.0 / max(1.0 - model.A_[k, k], 1e-4))
        regime_stats.append(
            {
                "regime_id": k,
                "label": REGIME_LABELS[k],
                "color": REGIME_COLORS[k],
                "days": count,
                "pct_time": round(pct_time * 100.0, 1),
                "ann_spy_return_pct": round(ann_ret * 100.0, 2),
                "ann_spy_vol_pct": round(ann_vol * 100.0, 2),
                "avg_drawdown_pct": round(avg_dd * 100.0, 2),
                "expected_duration_days": round(expected_duration, 1),
            }
        )

    curr_probs_arr = causal_probs[-1]
    curr_regime = int(causal_regime[-1])

    result = RegimeModelResult(
        dates=[d.strftime("%Y-%m-%d") for d in features.index],
        causal_regime=causal_regime,
        causal_probs=causal_probs,
        transition_matrix=model.A_,
        state_means=orig_means,
        state_vols=state_vols,
        log_likelihood=model.log_likelihood_,
        current_regime=curr_regime,
        current_regime_label=REGIME_LABELS[curr_regime],
        current_probs={
            REGIME_LABELS[k]: round(float(curr_probs_arr[k]), 4) for k in range(3)
        },
        regime_stats=regime_stats,
    )
    return model, result
