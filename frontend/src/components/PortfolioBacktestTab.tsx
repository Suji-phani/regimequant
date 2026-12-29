import React, { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BacktestData } from "../types";

interface Props {
  backtest: BacktestData;
  onRunBacktest: (params: {
    lookback_days: number;
    rebalance_freq: number;
    tx_cost_bps: number;
  }) => Promise<void>;
  loading: boolean;
}

const ASSET_COLORS: Record<string, string> = {
  SPY: "#38bdf8",
  QQQ: "#818cf8",
  TLT: "#34d399",
  GLD: "#fbbf24",
  HYG: "#fb7185",
  SHY: "#94a3b8",
};

export const PortfolioBacktestTab: React.FC<Props> = ({
  backtest,
  onRunBacktest,
  loading,
}) => {
  const [lookback, setLookback] = useState(backtest.params.lookback_days);
  const [rebalFreq, setRebalFreq] = useState(backtest.params.rebalance_freq);
  const [txBps, setTxBps] = useState(backtest.params.tx_cost_bps);

  const handleApply = () => {
    void onRunBacktest({
      lookback_days: lookback,
      rebalance_freq: rebalFreq,
      tx_cost_bps: txBps,
    });
  };

  return (
    <div className="space-y-6">
      {/* Interactive Backtest Parameter Bar */}
      <div className="terminal-card p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 flex-1 min-w-[280px]">
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-400">Covariance Lookback</span>
                <span className="font-mono text-sky-300">{lookback} days</span>
              </div>
              <input
                type="range"
                min={63}
                max={252}
                step={21}
                value={lookback}
                onChange={(e) => setLookback(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-400">Rebalance Frequency</span>
                <span className="font-mono text-sky-300">Every {rebalFreq}d</span>
              </div>
              <input
                type="range"
                min={5}
                max={63}
                step={7}
                value={rebalFreq}
                onChange={(e) => setRebalFreq(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-400">Transaction Cost + Slippage</span>
                <span className="font-mono text-sky-300">{txBps} bps</span>
              </div>
              <input
                type="range"
                min={0}
                max={50}
                step={5}
                value={txBps}
                onChange={(e) => setTxBps(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            </div>
          </div>

          <button
            onClick={handleApply}
            disabled={loading}
            className="px-4 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-xs uppercase tracking-wider transition"
          >
            {loading ? "Running Walk-Forward..." : "Re-Run Backtest"}
          </button>
        </div>
      </div>

      {/* Equity Curve + Metrics Table */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="terminal-card p-5 xl:col-span-2">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Out-of-Sample Walk-Forward Cumulative Growth ($100 Base)
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Net of {backtest.params.tx_cost_bps} bps transaction costs · Ledoit-Wolf HRP + Causal HMM Risk Tilt
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={backtest.curves}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  minTickGap={45}
                />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="$" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line
                  type="monotone"
                  dataKey="regime_quant"
                  name="RegimeQuant HRP"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="equal_weight"
                  name="Equal Weight (1/N)"
                  stroke="#a78bfa"
                  strokeWidth={1.6}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="static_60_40"
                  name="Static 60/40"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  strokeWidth={1.6}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Performance Comparison Table */}
        <div className="terminal-card p-5">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Risk-Adjusted Strategy Audit
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Annualized metrics on strictly out-of-sample walk-forward dates
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  <th className="py-2 text-left font-sans">Metric</th>
                  <th className="py-2 text-right text-sky-300">RegimeQuant</th>
                  <th className="py-2 text-right">1/N</th>
                  <th className="py-2 text-right">60/40</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {[
                  ["CAGR", "cagr_pct", "%"],
                  ["Ann. Volatility", "ann_vol_pct", "%"],
                  ["Sharpe Ratio", "sharpe", ""],
                  ["Sortino Ratio", "sortino", ""],
                  ["Max Drawdown", "max_drawdown_pct", "%"],
                  ["Calmar Ratio", "calmar", ""],
                  ["Annual Turnover", "annual_turnover_pct", "%"],
                ].map(([label, key, suffix]) => {
                  const rq = backtest.summary["RegimeQuant HRP"][key as keyof (typeof backtest.summary)[string]];
                  const eq = backtest.summary["Equal Weight"][key as keyof (typeof backtest.summary)[string]];
                  const b60 = backtest.summary["Static 60/40"][key as keyof (typeof backtest.summary)[string]];
                  return (
                    <tr key={key}>
                      <td className="py-2.5 font-sans text-slate-300">{label}</td>
                      <td className="py-2.5 text-right text-sky-300 font-semibold">
                        {rq}
                        {suffix}
                      </td>
                      <td className="py-2.5 text-right text-slate-300">
                        {eq}
                        {suffix}
                      </td>
                      <td className="py-2.5 text-right text-slate-400">
                        {b60}
                        {suffix}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Dynamic Weight Allocation History */}
      <div className="terminal-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Dynamic Regime-Aware HRP Allocation Over Time (%)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Automatically rotates from SPY/QQQ/HYG into SHY/GLD/TLT when causal HMM Stress/Crisis probability spikes
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {backtest.tickers.map((t) => (
              <span
                key={t}
                className="text-xs font-mono px-2 py-0.5 rounded bg-slate-900 border border-slate-800"
              >
                <span style={{ color: ASSET_COLORS[t] || "#cbd5e1" }}>{t}:</span>{" "}
                {((backtest.current_weights[t] || 0) * 100).toFixed(1)}%
              </span>
            ))}
          </div>
        </div>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={backtest.weight_history}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis
                dataKey="date"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                minTickGap={45}
              />
              <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} domain={[0, 100]} unit="%" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {backtest.tickers.map((ticker) => (
                <Area
                  key={ticker}
                  type="monotone"
                  dataKey={ticker}
                  stackId="1"
                  stroke={ASSET_COLORS[ticker] || "#cbd5e1"}
                  fill={ASSET_COLORS[ticker] || "#cbd5e1"}
                  fillOpacity={0.72}
                />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
