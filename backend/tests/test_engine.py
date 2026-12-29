"""Unit & integration test suite verifying financial, statistical, and zero-leakage invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.backtest.engine import run_walk_forward_backtest
from app.data.pipeline import clean_and_audit_prices, generate_synthetic_market_data
from app.main import app
from app.models.regime_hmm import GaussianHMM, fit_market_regimes
from app.models.volatility import fit_garch11, run_walk_forward_volatility
from app.risk.metrics import compute_var_cvar_suite
from app.risk.portfolio import (
    compute_hrp_weights,
    compute_regime_aware_hrp_weights,
    regularized_covariance,
)


def test_data_cleaning_is_strictly_causal_and_sanitizes_bad_data() -> None:
    raw = generate_synthetic_market_data(n_days=260, seed=7)
    # Inject duplicate date, non-positive price, and missing value
    raw.iloc[10, 0] = -5.0
    raw.iloc[25, 1] = np.nan
    raw_with_dup = pd.concat([raw, raw.iloc[[-1]]])

    clean, log_rets, feats, report = clean_and_audit_prices(raw_with_dup, source="UnitTest")
    assert report.duplicate_dates_removed == 1
    assert report.invalid_prices_sanitized == 1
    assert report.imputed_cells_ffill >= 2
    assert all(v == 0 for v in report.missing_values_after.values())
    assert (clean.values > 0).all()
    assert np.isfinite(log_rets.values).all()
    assert np.isfinite(feats.values).all()
    # Verify forward-fill (never backfill): row 10 should equal row 9, NOT row 11
    assert np.isclose(clean.iloc[10, 0], clean.iloc[9, 0])


def test_hmm_invariants_and_zero_lookahead_bias() -> None:
    raw = generate_synthetic_market_data(n_days=500, seed=11)
    _, log_rets, feats, _ = clean_and_audit_prices(raw, source="UnitTest")
    hmm, res = fit_market_regimes(feats, log_rets, train_end_idx=300)

    # Transition matrix rows sum to 1
    assert np.allclose(np.sum(res.transition_matrix, axis=1), 1.0, atol=1e-6)
    # States ordered ascending by volatility
    assert res.state_vols[0] <= res.state_vols[1] <= res.state_vols[2]

    # STRICT ZERO-LOOKAHEAD TEST: mutating future observations X[t+1:] must NOT alter P(S_t | X_{1:t})
    cols = ["rv_21d", "downside_vol_21d", "drawdown_63d", "cross_asset_dispersion"]
    X = feats[cols].values.copy()
    probs_orig = hmm.filter_causal(X)

    X_mutated = X.copy()
    cutoff = 200
    X_mutated[cutoff + 1 :] *= 15.0  # massive future shock after cutoff
    probs_mutated = hmm.filter_causal(X_mutated)

    assert np.allclose(probs_orig[: cutoff + 1], probs_mutated[: cutoff + 1], atol=1e-10)


def test_garch_stationarity_and_conformal_bands() -> None:
    raw = generate_synthetic_market_data(n_days=700, seed=21)
    _, log_rets, feats, _ = clean_and_audit_prices(raw, source="UnitTest")
    omega, alpha, beta, _ = fit_garch11(log_rets["SPY"].values)
    assert omega > 0
    assert alpha >= 0 and beta >= 0
    assert alpha + beta < 1.0

    _, reg_res = fit_market_regimes(feats, log_rets, train_end_idx=400)
    vol_res = run_walk_forward_volatility(feats, reg_res.causal_probs)
    assert np.all(vol_res.conformal_lower <= vol_res.ensemble_pred + 1e-9)
    assert np.all(vol_res.ensemble_pred <= vol_res.conformal_upper + 1e-9)
    assert 60.0 <= vol_res.metrics["empirical_coverage_pct"] <= 100.0


def test_portfolio_and_risk_mathematical_invariants() -> None:
    raw = generate_synthetic_market_data(n_days=300, seed=31)
    _, log_rets, _, _ = clean_and_audit_prices(raw, source="UnitTest")

    cov = regularized_covariance(log_rets)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0), "Covariance must be positive definite"

    w_hrp = compute_hrp_weights(log_rets)
    assert np.all(w_hrp >= 0.0)
    assert np.isclose(np.sum(w_hrp), 1.0, atol=1e-8)

    w_crisis = compute_regime_aware_hrp_weights(
        log_rets, np.array([0.05, 0.15, 0.80]), list(log_rets.columns)
    )
    assert np.isclose(np.sum(w_crisis), 1.0, atol=1e-8)
    # Crisis tilt must allocate more to defensive SHY/GLD than SPY
    spy_idx = list(log_rets.columns).index("SPY")
    shy_idx = list(log_rets.columns).index("SHY")
    assert w_crisis[shy_idx] > w_crisis[spy_idx]

    risk = compute_var_cvar_suite(log_rets, w_hrp)
    for conf in ("95%", "99%"):
        for method in ("parametric", "historical", "monte_carlo_t"):
            m = risk["metrics"][conf][method]
            assert m["cvar_pct"] >= m["var_pct"] >= 0.0


def test_backtest_transaction_costs_reduce_returns() -> None:
    raw = generate_synthetic_market_data(n_days=450, seed=99)
    _, log_rets, feats, _ = clean_and_audit_prices(raw, source="UnitTest")
    _, reg_res = fit_market_regimes(feats, log_rets, train_end_idx=250)

    bt_zero = run_walk_forward_backtest(
        log_rets, reg_res.causal_probs, feats.index, tx_cost_bps=0.0
    )
    bt_high = run_walk_forward_backtest(
        log_rets, reg_res.causal_probs, feats.index, tx_cost_bps=50.0
    )
    assert bt_zero.equity_curves["regime_quant"][-1] > bt_high.equity_curves["regime_quant"][-1]


def test_fastapi_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/overview").status_code == 200
        dq = client.get("/api/data-quality")
        assert dq.status_code == 200
        assert dq.json()["clean_rows"] > 500

        assert client.get("/api/regimes").status_code == 200
        assert client.get("/api/volatility").status_code == 200
        assert client.get("/api/surveillance").status_code == 200

        bt = client.post(
            "/api/backtest",
            json={"lookback_days": 126, "rebalance_freq": 21, "tx_cost_bps": 10.0},
        )
        assert bt.status_code == 200
        assert "RegimeQuant HRP" in bt.json()["summary"]

        stress = client.post(
            "/api/risk/stress",
            json={
                "portfolio_value": 1000000,
                "horizon_days": 1,
                "custom_shocks": {"SPY": -0.2, "TLT": 0.1},
            },
        )
        assert stress.status_code == 200
        assert any(s["id"] == "custom" for s in stress.json()["stress_scenarios"])
