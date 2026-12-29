import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RiskStressData } from "../types";

interface Props {
  data: RiskStressData;
  onRunStress: (params: {
    portfolio_value: number;
    horizon_days: number;
    custom_shocks?: Record<string, number>;
  }) => Promise<void>;
  loading: boolean;
}

export const RiskStressTab: React.FC<Props> = ({ data, onRunStress, loading }) => {
  const [portfolioValue, setPortfolioValue] = useState(data.risk.portfolio_value);
  const [horizonDays, setHorizonDays] = useState(data.risk.horizon_days);
  const [spyShock, setSpyShock] = useState(-20);
  const [tltShock, setTltShock] = useState(-10);
  const [gldShock, setGldShock] = useState(8);

  const handleSimulate = () => {
    void onRunStress({
      portfolio_value: portfolioValue,
      horizon_days: horizonDays,
      custom_shocks: {
        SPY: spyShock / 100,
        QQQ: (spyShock * 1.25) / 100,
        TLT: tltShock / 100,
        GLD: gldShock / 100,
        HYG: (spyShock * 0.65) / 100,
        SHY: 0.005,
      },
    });
  };

  return (
    <div className="space-y-6">
      {/* Row 1: VaR / CVaR Comparison + Monte Carlo Distribution */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="terminal-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Value-at-Risk (VaR) & Expected Shortfall (CVaR)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Notional: ${data.risk.portfolio_value.toLocaleString()} · {data.risk.horizon_days}-Day Risk Horizon
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              <select
                value={horizonDays}
                onChange={(e) => setHorizonDays(Number(e.target.value))}
                className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-slate-200 font-mono"
              >
                <option value={1}>1-Day VaR</option>
                <option value={5}>5-Day VaR</option>
                <option value={10}>10-Day Basel VaR</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  <th className="py-2 text-left font-sans">Confidence / Method</th>
                  <th className="py-2 text-right">VaR (%)</th>
                  <th className="py-2 text-right">VaR ($)</th>
                  <th className="py-2 text-right text-rose-400">CVaR (%)</th>
                  <th className="py-2 text-right text-rose-400">CVaR ($)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {(["95%", "99%"] as const).map((conf) =>
                  (
                    [
                      ["parametric", "Parametric (Normal)"],
                      ["historical", "Historical Sim"],
                      ["monte_carlo_t", "Monte Carlo (Student-t)"],
                    ] as const
                  ).map(([key, label]) => {
                    const m = data.risk.metrics[conf][key];
                    return (
                      <tr
                        key={`${conf}-${key}`}
                        className={key === "monte_carlo_t" ? "bg-rose-500/5" : ""}
                      >
                        <td className="py-2.5 font-sans text-slate-300">
                          <span className="text-slate-500 font-mono mr-2">{conf}</span>
                          {label}
                        </td>
                        <td className="py-2.5 text-right">{m.var_pct}%</td>
                        <td className="py-2.5 text-right text-slate-400">
                          ${m.var_usd.toLocaleString()}
                        </td>
                        <td className="py-2.5 text-right text-rose-400 font-semibold">
                          {m.cvar_pct}%
                        </td>
                        <td className="py-2.5 text-right text-rose-300">
                          ${m.cvar_usd.toLocaleString()}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Monte Carlo Student-t Return Distribution */}
        <div className="terminal-card p-5">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            10,000-Path Multivariate Student-t P&L Distribution
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Fat-tailed (ν = 5) Cholesky covariance simulation capturing tail risk beyond Gaussian VaR
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.risk.mc_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bin_pct" tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" name="Simulated Paths" radius={[2, 2, 0, 0]}>
                  {data.risk.mc_distribution.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.bin_pct < -data.risk.metrics["95%"].monte_carlo_t.var_pct
                          ? "#ef4444"
                          : entry.bin_pct < 0
                          ? "#f59e0b"
                          : "#38bdf8"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: Interactive Custom Stress Simulator + Historical Shock Table */}
      <div className="terminal-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Institutional Stress Testing & Custom Shock Simulator
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Compare RegimeQuant HRP drawdown resilience vs. Institutional Static 60/40 under severe macro shocks
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-slate-400">
              Portfolio ($):
              <input
                type="number"
                step={100000}
                value={portfolioValue}
                onChange={(e) => setPortfolioValue(Number(e.target.value))}
                className="w-28 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-slate-100 font-mono"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              SPY:
              <span className="font-mono text-rose-400 w-10">{spyShock}%</span>
              <input
                type="range"
                min={-40}
                max={10}
                value={spyShock}
                onChange={(e) => setSpyShock(Number(e.target.value))}
                className="w-20 accent-rose-400"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              TLT:
              <span className="font-mono text-amber-300 w-10">{tltShock}%</span>
              <input
                type="range"
                min={-30}
                max={20}
                value={tltShock}
                onChange={(e) => setTltShock(Number(e.target.value))}
                className="w-20 accent-amber-400"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              GLD:
              <span className="font-mono text-emerald-300 w-10">{gldShock}%</span>
              <input
                type="range"
                min={-15}
                max={25}
                value={gldShock}
                onChange={(e) => setGldShock(Number(e.target.value))}
                className="w-20 accent-emerald-400"
              />
            </label>
            <button
              onClick={handleSimulate}
              disabled={loading}
              className="px-3.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold uppercase tracking-wider transition"
            >
              {loading ? "Simulating..." : "Apply Shock"}
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-400 border-b border-slate-800">
                <th className="py-2 text-left">Scenario</th>
                <th className="py-2 text-right font-mono">RegimeQuant P&L</th>
                <th className="py-2 text-right font-mono">Static 60/40 P&L</th>
                <th className="py-2 text-right font-mono">Drawdown Saved</th>
                <th className="py-2 text-left pl-4">Asset Shocks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {data.stress_scenarios.map((sc) => (
                <tr key={sc.id} className={sc.id === "custom" ? "bg-sky-500/10" : ""}>
                  <td className="py-3 pr-3">
                    <div className="font-semibold text-slate-200">{sc.name}</div>
                    <div className="text-[11px] text-slate-400">{sc.description}</div>
                  </td>
                  <td className="py-3 text-right font-mono">
                    <div
                      className={
                        sc.regime_quant_pnl_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                      }
                    >
                      {sc.regime_quant_pnl_pct >= 0 ? "+" : ""}
                      {sc.regime_quant_pnl_pct}%
                    </div>
                    <div className="text-[11px] text-slate-400">
                      ${sc.regime_quant_pnl_usd.toLocaleString()}
                    </div>
                  </td>
                  <td className="py-3 text-right font-mono">
                    <div
                      className={
                        sc.benchmark_60_40_pnl_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                      }
                    >
                      {sc.benchmark_60_40_pnl_pct >= 0 ? "+" : ""}
                      {sc.benchmark_60_40_pnl_pct}%
                    </div>
                    <div className="text-[11px] text-slate-400">
                      ${sc.benchmark_60_40_pnl_usd.toLocaleString()}
                    </div>
                  </td>
                  <td className="py-3 text-right font-mono">
                    <span
                      className={`px-2 py-0.5 rounded font-semibold ${
                        sc.drawdown_protection_pct >= 0
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-rose-500/15 text-rose-300"
                      }`}
                    >
                      {sc.drawdown_protection_pct >= 0 ? "+" : ""}
                      {sc.drawdown_protection_pct}%
                    </span>
                  </td>
                  <td className="py-3 pl-4 font-mono text-[11px] text-slate-400">
                    {Object.entries(sc.shocks)
                      .map(([k, v]) => `${k}:${v >= 0 ? "+" : ""}${v}%`)
                      .join(" · ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
