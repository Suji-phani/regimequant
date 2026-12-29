import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Database,
  Layers,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import { api } from "./api";
import { DataSurveillanceTab } from "./components/DataSurveillanceTab";
import { PortfolioBacktestTab } from "./components/PortfolioBacktestTab";
import { RegimeVolatilityTab } from "./components/RegimeVolatilityTab";
import { RiskStressTab } from "./components/RiskStressTab";
import type {
  BacktestData,
  DataQualityData,
  OverviewData,
  RegimeData,
  RiskStressData,
  SurveillanceData,
  VolatilityData,
} from "./types";

type TabId = "regimes" | "portfolio" | "risk" | "data";

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("regimes");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [dataQuality, setDataQuality] = useState<DataQualityData | null>(null);
  const [regimes, setRegimes] = useState<RegimeData | null>(null);
  const [volatility, setVolatility] = useState<VolatilityData | null>(null);
  const [backtest, setBacktest] = useState<BacktestData | null>(null);
  const [riskStress, setRiskStress] = useState<RiskStressData | null>(null);
  const [surveillance, setSurveillance] = useState<SurveillanceData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState(false);

  useEffect(() => {
    Promise.all([
      api.getOverview(),
      api.getDataQuality(),
      api.getRegimes(),
      api.getVolatility(),
      api.runBacktest({ lookback_days: 126, rebalance_freq: 21, tx_cost_bps: 10 }),
      api.runRiskStress({ portfolio_value: 1_000_000, horizon_days: 1 }),
      api.getSurveillance(),
    ])
      .then(([ov, dq, reg, vol, bt, rs, surv]) => {
        setOverview(ov);
        setDataQuality(dq);
        setRegimes(reg);
        setVolatility(vol);
        setBacktest(bt);
        setRiskStress(rs);
        setSurveillance(surv);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const handleRunBacktest = async (params: {
    lookback_days: number;
    rebalance_freq: number;
    tx_cost_bps: number;
  }) => {
    setBusyAction(true);
    try {
      const bt = await api.runBacktest(params);
      setBacktest(bt);
    } finally {
      setBusyAction(false);
    }
  };

  const handleRunStress = async (params: {
    portfolio_value: number;
    horizon_days: number;
    custom_shocks?: Record<string, number>;
  }) => {
    setBusyAction(true);
    try {
      const rs = await api.runRiskStress(params);
      setRiskStress(rs);
    } finally {
      setBusyAction(false);
    }
  };

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6">
        <div className="terminal-card p-6 max-w-lg text-center space-y-2">
          <AlertTriangle className="w-8 h-8 text-rose-400 mx-auto" />
          <h1 className="text-lg font-semibold">Backend Connection Error</h1>
          <p className="text-sm text-slate-400">{error}</p>
          <p className="text-xs font-mono text-slate-500">
            Start FastAPI with: uvicorn app.main:app --port 8000
          </p>
        </div>
      </div>
    );
  }

  if (!overview || !regimes || !volatility || !backtest || !riskStress || !dataQuality || !surveillance) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center space-y-3">
          <div className="w-10 h-10 border-2 border-sky-400 border-t-transparent rounded-full animate-spin mx-auto" />
          <p className="text-sm font-mono text-slate-400">
            Initializing RegimeQuant Quantitative Risk Engine...
          </p>
        </div>
      </div>
    );
  }

  const regimeBadgeColor =
    overview.current_regime === 0
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : overview.current_regime === 1
      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
      : "bg-rose-500/15 text-rose-300 border-rose-500/40";

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      {/* Top Institutional Header */}
      <header className="border-b border-slate-800/80 bg-[#0a101d]/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">
                  RegimeQuant
                </h1>
                <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30">
                  Institutional ML Risk
                </span>
              </div>
              <p className="text-xs text-slate-400">
                {overview.source} · {overview.date_range} ({overview.trading_days.toLocaleString()} trading days)
              </p>
            </div>
          </div>

          <div className={`text-xs font-mono px-3 py-1.5 rounded-lg border ${regimeBadgeColor}`}>
            LIVE REGIME: <span className="font-bold">{overview.current_regime_label.toUpperCase()}</span>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Executive KPI Strip */}
        <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
          <div className="terminal-card p-4">
            <div className="text-xs text-slate-400">5D Conformal Vol Forecast</div>
            <div className="text-2xl font-bold metric-value text-sky-300 mt-1">
              {overview.vol_forecast_5d.ensemble_vol_pct}%
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              90% CI: [{overview.vol_forecast_5d.lower_90_pct}%, {overview.vol_forecast_5d.upper_90_pct}%]
            </div>
          </div>

          <div className="terminal-card p-4">
            <div className="text-xs text-slate-400">RegimeQuant Sharpe</div>
            <div className="text-2xl font-bold metric-value text-emerald-400 mt-1">
              {overview.regime_quant_sharpe}
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              vs. 60/40 Benchmark: {overview.benchmark_6040_sharpe}
            </div>
          </div>

          <div className="terminal-card p-4">
            <div className="text-xs text-slate-400">Max Drawdown (OOS)</div>
            <div className="text-2xl font-bold metric-value text-amber-300 mt-1">
              {overview.regime_quant_max_dd_pct}%
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              vs. 60/40: {overview.benchmark_6040_max_dd_pct}%
            </div>
          </div>

          <div className="terminal-card p-4">
            <div className="text-xs text-slate-400">1D 99% Expected Shortfall</div>
            <div className="text-2xl font-bold metric-value text-rose-400 mt-1">
              {overview.cvar_99_1d_pct}%
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              Student-t Monte Carlo CVaR
            </div>
          </div>

          <div className="terminal-card p-4">
            <div className="text-xs text-slate-400">Conformal Calibration</div>
            <div className="text-2xl font-bold metric-value text-indigo-300 mt-1">
              {overview.conformal_coverage_pct}%
            </div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              Target 90% · {overview.total_anomalies} Surveillance Alerts
            </div>
          </div>
        </section>

        {/* Navigation Tabs */}
        <nav className="flex flex-wrap gap-2 border-b border-slate-800 pb-3">
          {[
            { id: "regimes", label: "Regimes & Volatility", icon: Layers },
            { id: "portfolio", label: "Portfolio & Backtest", icon: TrendingUp },
            { id: "risk", label: "Tail Risk & Stress Tests", icon: ShieldAlert },
            { id: "data", label: "Data Cleaning, Live Feed & Governance", icon: Database },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id as TabId)}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition ${
                activeTab === id
                  ? "bg-sky-500/15 text-sky-300 border border-sky-500/40"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </nav>

        {/* Tab Views */}
        {activeTab === "regimes" && (
          <RegimeVolatilityTab regimes={regimes} volatility={volatility} />
        )}
        {activeTab === "portfolio" && (
          <PortfolioBacktestTab
            backtest={backtest}
            onRunBacktest={handleRunBacktest}
            loading={busyAction}
          />
        )}
        {activeTab === "risk" && (
          <RiskStressTab
            data={riskStress}
            onRunStress={handleRunStress}
            loading={busyAction}
          />
        )}
        {activeTab === "data" && (
          <DataSurveillanceTab
            dataQuality={dataQuality}
            surveillance={surveillance}
            volatility={volatility}
          />
        )}
      </main>
    </div>
  );
}

export default App;
