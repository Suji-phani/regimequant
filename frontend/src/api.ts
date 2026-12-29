import type {
  BacktestData,
  DataQualityData,
  OverviewData,
  RegimeData,
  RiskStressData,
  SurveillanceData,
  VolatilityData,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error(`API ${url} failed with status ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: () => fetchJson<OverviewData>("/api/overview"),
  getDataQuality: () => fetchJson<DataQualityData>("/api/data-quality"),
  getRegimes: () => fetchJson<RegimeData>("/api/regimes"),
  getVolatility: () => fetchJson<VolatilityData>("/api/volatility"),
  getSurveillance: () => fetchJson<SurveillanceData>("/api/surveillance"),
  runBacktest: (params: {
    lookback_days: number;
    rebalance_freq: number;
    tx_cost_bps: number;
  }) =>
    fetchJson<BacktestData>("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  runRiskStress: (params: {
    portfolio_value: number;
    horizon_days: number;
    custom_shocks?: Record<string, number>;
  }) =>
    fetchJson<RiskStressData>("/api/risk/stress", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
};
