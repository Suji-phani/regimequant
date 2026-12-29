"""Pydantic v2 API request schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BacktestRequest(BaseModel):
    lookback_days: int = Field(default=126, ge=63, le=504)
    rebalance_freq: int = Field(default=21, ge=5, le=63)
    tx_cost_bps: float = Field(default=10.0, ge=0.0, le=100.0)


class StressTestRequest(BaseModel):
    portfolio_value: float = Field(default=1_000_000.0, ge=10_000.0, le=1_000_000_000.0)
    horizon_days: int = Field(default=1, ge=1, le=21)
    custom_shocks: dict[str, float] | None = Field(
        default=None,
        description="Optional decimal asset shocks, e.g. {'SPY': -0.20, 'TLT': 0.08}",
    )
