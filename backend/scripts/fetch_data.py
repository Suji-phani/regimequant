"""CLI utility to download real Yahoo Finance ETF data and run the cleaning audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.pipeline import load_market_dataset


def main() -> None:
    print("Fetching real historical ETF data from Yahoo Finance (2015-present)...")
    clean_prices, log_returns, features, report = load_market_dataset(
        refresh=True, start_date="2015-01-01", allow_synthetic_fallback=True
    )
    print(f"Source: {report.source}")
    print(f"Date Range: {report.start_date} -> {report.end_date}")
    print(f"Raw rows: {report.raw_rows} | Clean rows: {report.clean_rows}")
    print(f"Engineered causal features: {features.shape[1]} columns x {features.shape[0]} rows")
    print("\nCleaning Audit Steps:")
    for step in report.cleaning_steps:
        print(f"  - {step}")
    print("\nAsset Diagnostics:")
    print(json.dumps(report.asset_diagnostics, indent=2))


if __name__ == "__main__":
    main()
