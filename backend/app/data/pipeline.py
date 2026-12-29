"""Institutional market data ingestion, cleaning, quality auditing, and feature engineering.

Supports:
1. Real historical daily ETF data from Yahoo Finance (cached to CSV for fast, reproducible runs).
2. Strictly causal data cleaning (no backward-fill leakage) with full audit telemetry.
3. Deterministic regime-switching synthetic fallback when offline or in unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ASSET_UNIVERSE: dict[str, dict[str, str]] = {
    "SPY": {"name": "S&P 500 Equities", "asset_class": "Equities"},
    "QQQ": {"name": "Nasdaq-100 Growth", "asset_class": "Equities"},
    "TLT": {"name": "20Y+ US Treasuries", "asset_class": "Rates"},
    "GLD": {"name": "Gold Bullion", "asset_class": "Commodities"},
    "HYG": {"name": "US High-Yield Credit", "asset_class": "Credit"},
    "SHY": {"name": "1-3Y Treasury Cash", "asset_class": "Cash"},
}

TICKERS: list[str] = list(ASSET_UNIVERSE.keys())

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CSV_PATH = DATA_DIR / "raw_market_prices.csv"
CLEAN_CSV_PATH = DATA_DIR / "clean_market_prices.csv"


@dataclass
class DataQualityReport:
    """Audit telemetry produced by the institutional cleaning pipeline."""

    source: str
    raw_rows: int
    clean_rows: int
    start_date: str
    end_date: str
    tickers: list[str]
    duplicate_dates_removed: int
    invalid_prices_sanitized: int
    missing_values_before: dict[str, int]
    missing_values_after: dict[str, int]
    imputed_cells_ffill: int
    outlier_ticks_flagged: int
    outlier_examples: list[dict[str, Any]]
    asset_diagnostics: list[dict[str, Any]]
    cleaning_steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "raw_rows": self.raw_rows,
            "clean_rows": self.clean_rows,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "tickers": self.tickers,
            "duplicate_dates_removed": self.duplicate_dates_removed,
            "invalid_prices_sanitized": self.invalid_prices_sanitized,
            "missing_values_before": self.missing_values_before,
            "missing_values_after": self.missing_values_after,
            "imputed_cells_ffill": self.imputed_cells_ffill,
            "outlier_ticks_flagged": self.outlier_ticks_flagged,
            "outlier_examples": self.outlier_examples,
            "asset_diagnostics": self.asset_diagnostics,
            "cleaning_steps": self.cleaning_steps,
        }


def fetch_yahoo_finance_data(
    tickers: list[str] | None = None,
    start_date: str = "2015-01-01",
    save_raw: bool = True,
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance."""
    import yfinance as yf

    symbols = tickers or TICKERS
    df = yf.download(
        symbols,
        start=start_date,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if df is None or df.empty:
        raise RuntimeError("Yahoo Finance returned an empty DataFrame.")

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            prices = df["Close"].copy()
        else:
            prices = df.xs(df.columns.levels[0][0], axis=1, level=0).copy()
    else:
        prices = df[["Close"]].rename(columns={"Close": symbols[0]})

    # Keep consistent column order
    available = [t for t in symbols if t in prices.columns]
    prices = prices[available]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"

    if save_raw:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_csv(RAW_CSV_PATH)

    return prices


def generate_synthetic_market_data(
    n_days: int = 2520,
    seed: int = 42,
    start_date: str = "2015-01-02",
) -> pd.DataFrame:
    """Generate calibrated multi-asset regime-switching prices with fat tails.

    Used as a deterministic offline fallback and for controlled unit testing.
    Three latent regimes:
      0: Calm / Bull (low vol, negative equity-bond correlation)
      1: Elevated Stress (medium vol, rising correlations)
      2: Crisis (high vol, correlation breakdown, flight to gold/cash)
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    transition = np.array(
        [
            [0.985, 0.013, 0.002],
            [0.035, 0.945, 0.020],
            [0.015, 0.065, 0.920],
        ]
    )

    # Daily annualized drift / 252
    mus = {
        0: np.array([0.13, 0.17, 0.03, 0.05, 0.07, 0.025]) / 252.0,
        1: np.array([-0.03, -0.05, 0.02, 0.08, -0.04, 0.030]) / 252.0,
        2: np.array([-0.38, -0.44, 0.09, 0.14, -0.26, 0.035]) / 252.0,
    }
    vols = {
        0: np.array([0.11, 0.15, 0.11, 0.11, 0.06, 0.012]) / np.sqrt(252.0),
        1: np.array([0.21, 0.27, 0.16, 0.15, 0.12, 0.018]) / np.sqrt(252.0),
        2: np.array([0.42, 0.50, 0.24, 0.22, 0.25, 0.025]) / np.sqrt(252.0),
    }
    corrs = {
        0: np.array(
            [
                [1.00, 0.88, -0.32, 0.05, 0.68, -0.08],
                [0.88, 1.00, -0.28, 0.04, 0.62, -0.06],
                [-0.32, -0.28, 1.00, 0.22, -0.15, 0.45],
                [0.05, 0.04, 0.22, 1.00, 0.10, 0.15],
                [0.68, 0.62, -0.15, 0.10, 1.00, -0.04],
                [-0.08, -0.06, 0.45, 0.15, -0.04, 1.00],
            ]
        ),
        1: np.array(
            [
                [1.00, 0.92, 0.12, 0.10, 0.78, 0.05],
                [0.92, 1.00, 0.14, 0.08, 0.74, 0.05],
                [0.12, 0.14, 1.00, 0.28, 0.18, 0.50],
                [0.10, 0.08, 0.28, 1.00, 0.12, 0.18],
                [0.78, 0.74, 0.18, 0.12, 1.00, 0.06],
                [0.05, 0.05, 0.50, 0.18, 0.06, 1.00],
            ]
        ),
        2: np.array(
            [
                [1.00, 0.96, -0.45, 0.22, 0.88, -0.25],
                [0.96, 1.00, -0.42, 0.20, 0.85, -0.22],
                [-0.45, -0.42, 1.00, 0.35, -0.35, 0.55],
                [0.22, 0.20, 0.35, 1.00, 0.25, 0.20],
                [0.88, 0.85, -0.35, 0.25, 1.00, -0.20],
                [-0.25, -0.22, 0.55, 0.20, -0.20, 1.00],
            ]
        ),
    }

    chols = {
        r: np.linalg.cholesky(np.outer(vols[r], vols[r]) * corrs[r]) for r in range(3)
    }

    regimes = np.zeros(n_days, dtype=int)
    returns = np.zeros((n_days, len(TICKERS)))
    state = 0
    df_t = 6.0  # Student-t degrees of freedom for realistic fat tails

    for t in range(n_days):
        regimes[t] = state
        # Multivariate Student-t shock
        z = rng.standard_normal(len(TICKERS))
        chi = rng.chisquare(df_t)
        scale = np.sqrt((df_t - 2.0) / chi)
        returns[t] = mus[state] + chols[state] @ (z * scale)
        state = int(rng.choice(3, p=transition[state]))

    initial_prices = np.array([205.0, 102.0, 125.0, 114.0, 89.0, 84.5])
    prices = initial_prices * np.exp(np.cumsum(returns, axis=0))
    df = pd.DataFrame(prices, index=dates, columns=TICKERS)
    df.index.name = "Date"
    return df


def clean_and_audit_prices(
    raw_df: pd.DataFrame,
    source: str = "Yahoo Finance (Real Historical ETFs)",
    ffill_limit: int = 5,
    hampel_threshold: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DataQualityReport]:
    """Run institutional-grade, strictly causal data cleaning and feature engineering.

    Returns:
        clean_prices: Cleaned aligned daily price DataFrame.
        log_returns: Daily log-return DataFrame.
        features: Strictly causal engineered feature DataFrame.
        report: DataQualityReport with full audit statistics.
    """
    steps: list[str] = []
    df = raw_df.copy()
    raw_rows = int(len(df))

    # 1. Timestamp normalization & deduplication
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    dup_mask = df.index.duplicated(keep="last")
    duplicates_removed = int(dup_mask.sum())
    if duplicates_removed > 0:
        df = df[~dup_mask]
    steps.append(
        f"Timestamp normalization & deduplication: sorted chronologically, removed {duplicates_removed} duplicate dates."
    )

    # Keep numeric columns in canonical order
    cols = [c for c in TICKERS if c in df.columns] + [
        c for c in df.columns if c not in TICKERS
    ]
    df = df[cols].apply(pd.to_numeric, errors="coerce")

    # 2. Drop all-NaN non-trading holiday rows
    all_nan_rows = int(df.isna().all(axis=1).sum())
    df = df.dropna(how="all")
    steps.append(
        f"Trading calendar alignment: dropped {all_nan_rows} all-NaN non-trading rows across {len(cols)} assets."
    )

    # 3. Sanitize invalid (non-positive or infinite) prices, excluding already-missing NaNs
    invalid_mask = np.isinf(df) | (df <= 0)
    invalid_count = int(invalid_mask.sum().sum())
    if invalid_count > 0:
        df = df.mask(invalid_mask, np.nan)
    steps.append(
        f"Corporate-action & sanity filter: sanitized {invalid_count} non-positive or infinite price cells."
    )

    # 4. Strictly causal missing-value imputation (forward-fill ONLY, never backfill)
    missing_before = {col: int(df[col].isna().sum()) for col in cols}
    df_ffilled = df.ffill(limit=ffill_limit)
    imputed_cells = int(df.isna().sum().sum() - df_ffilled.isna().sum().sum())
    # Drop any remaining leading NaNs (e.g. before an ETF's inception)
    df_clean = df_ffilled.dropna(how="any")
    missing_after = {col: int(df_clean[col].isna().sum()) for col in cols}
    steps.append(
        f"Causal imputation (zero lookahead): forward-filled {imputed_cells} cells (max gap {ffill_limit}d), zero backfill applied."
    )

    # 5. Log returns & Hampel / Modified Z-Score bad-tick audit
    log_returns = np.log(df_clean / df_clean.shift(1)).dropna()
    outlier_examples: list[dict[str, Any]] = []
    outlier_count = 0

    for col in cols:
        series = log_returns[col]
        med = float(series.median())
        mad = float(np.median(np.abs(series - med)))
        if mad > 1e-12:
            mod_z = np.abs(series - med) / (1.4826 * mad)
            flagged = mod_z[mod_z > hampel_threshold]
            outlier_count += int(len(flagged))
            for dt, z_val in flagged.sort_values(ascending=False).head(3).items():
                outlier_examples.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "ticker": col,
                        "daily_return_pct": round(float(series.loc[dt]) * 100.0, 2),
                        "modified_z": round(float(z_val), 2),
                        "classification": "Macro Tail Event (Retained)"
                        if abs(float(series.loc[dt])) < 0.25
                        else "Potential Bad Tick",
                    }
                )

    outlier_examples = sorted(
        outlier_examples, key=lambda x: x["modified_z"], reverse=True
    )[:8]
    steps.append(
        f"Tail & bad-tick audit (Hampel |z| > {hampel_threshold:.0f}): flagged {outlier_count} extreme observations; verified macro tail events preserved."
    )

    # 6. Per-asset statistical & fat-tail diagnostics
    asset_diagnostics: list[dict[str, Any]] = []
    for col in cols:
        r = log_returns[col].values
        ann_ret = float(np.mean(r) * 252.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
        skew = float(stats.skew(r))
        kurt = float(stats.kurtosis(r))  # excess kurtosis (0 for normal)
        jb_stat, jb_p = stats.jarque_bera(r)
        cum = np.exp(np.cumsum(r))
        running_max = np.maximum.accumulate(cum)
        max_dd = float(np.min(cum / running_max - 1.0))

        asset_diagnostics.append(
            {
                "ticker": col,
                "name": ASSET_UNIVERSE.get(col, {}).get("name", col),
                "asset_class": ASSET_UNIVERSE.get(col, {}).get("asset_class", "Other"),
                "ann_return_pct": round(ann_ret * 100.0, 2),
                "ann_vol_pct": round(ann_vol * 100.0, 2),
                "skewness": round(skew, 3),
                "excess_kurtosis": round(kurt, 2),
                "jarque_bera_p": round(float(jb_p), 6),
                "fat_tailed": bool(kurt > 1.5 and jb_p < 0.01),
                "max_drawdown_pct": round(max_dd * 100.0, 2),
                "last_price": round(float(df_clean[col].iloc[-1]), 2),
            }
        )

    # 7. Strictly causal engineered features (using only information available at t)
    features = build_causal_features(df_clean, log_returns)
    steps.append(
        f"Causal feature engineering: generated {features.shape[1]} stationarity-aligned risk features (HAR realized vols, cross-asset dispersion, stock-bond corr, credit spread proxy)."
    )

    report = DataQualityReport(
        source=source,
        raw_rows=raw_rows,
        clean_rows=int(len(df_clean)),
        start_date=df_clean.index[0].strftime("%Y-%m-%d"),
        end_date=df_clean.index[-1].strftime("%Y-%m-%d"),
        tickers=cols,
        duplicate_dates_removed=duplicates_removed,
        invalid_prices_sanitized=invalid_count,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        imputed_cells_ffill=imputed_cells,
        outlier_ticks_flagged=outlier_count,
        outlier_examples=outlier_examples,
        asset_diagnostics=asset_diagnostics,
        cleaning_steps=steps,
    )

    return df_clean, log_returns, features, report


def build_causal_features(
    prices: pd.DataFrame, log_returns: pd.DataFrame
) -> pd.DataFrame:
    """Construct strictly causal macro & volatility features indexed by trading date."""
    feat = pd.DataFrame(index=log_returns.index)
    spy_r = log_returns["SPY"] if "SPY" in log_returns.columns else log_returns.iloc[:, 0]

    # Realized volatility (annualized) over HAR horizons: daily, weekly (5d), monthly (21d), quarterly (63d)
    feat["spy_ret"] = spy_r
    feat["rv_1d"] = np.abs(spy_r) * np.sqrt(252.0)
    feat["rv_5d"] = spy_r.rolling(5).std() * np.sqrt(252.0)
    feat["rv_21d"] = spy_r.rolling(21).std() * np.sqrt(252.0)
    feat["rv_63d"] = spy_r.rolling(63).std() * np.sqrt(252.0)

    # Downside semi-volatility (asymmetric leverage effect)
    neg_r = spy_r.clip(upper=0.0)
    feat["downside_vol_21d"] = np.sqrt((neg_r**2).rolling(21).mean()) * np.sqrt(252.0)

    # Drawdown from rolling 63-day peak
    spy_p = prices["SPY"].reindex(log_returns.index) if "SPY" in prices.columns else prices.iloc[:, 0].reindex(log_returns.index)
    rolling_peak = spy_p.rolling(63, min_periods=1).max()
    feat["drawdown_63d"] = spy_p / rolling_peak - 1.0

    # Cross-asset rolling dispersion (std across asset returns each day, smoothed 5d)
    feat["cross_asset_dispersion"] = log_returns.std(axis=1).rolling(5).mean() * np.sqrt(252.0)

    # Stock-Bond rolling correlation (key macro regime indicator)
    if "SPY" in log_returns.columns and "TLT" in log_returns.columns:
        feat["spy_tlt_corr_21d"] = log_returns["SPY"].rolling(21).corr(log_returns["TLT"])
    else:
        feat["spy_tlt_corr_21d"] = 0.0

    # Credit spread momentum proxy: HYG vs TLT 21d cumulative return differential
    if "HYG" in log_returns.columns and "TLT" in log_returns.columns:
        feat["credit_spread_proxy_21d"] = (
            log_returns["HYG"].rolling(21).sum() - log_returns["TLT"].rolling(21).sum()
        )
    else:
        feat["credit_spread_proxy_21d"] = 0.0

    return feat.dropna()


def load_market_dataset(
    refresh: bool = False,
    start_date: str = "2015-01-01",
    allow_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DataQualityReport]:
    """Load real cached Yahoo Finance data, clean it, and save clean CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source = "Yahoo Finance (Real Historical ETFs)"

    if not refresh and RAW_CSV_PATH.exists():
        raw_df = pd.read_csv(RAW_CSV_PATH, index_col=0, parse_dates=True)
    else:
        try:
            raw_df = fetch_yahoo_finance_data(
                tickers=TICKERS, start_date=start_date, save_raw=True
            )
        except Exception:
            if not allow_synthetic_fallback:
                raise
            raw_df = generate_synthetic_market_data()
            source = "Calibrated Regime-Switching Synthetic Fallback"

    clean_prices, log_returns, features, report = clean_and_audit_prices(
        raw_df, source=source
    )
    clean_prices.to_csv(CLEAN_CSV_PATH)
    return clean_prices, log_returns, features, report
