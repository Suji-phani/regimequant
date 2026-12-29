import React from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RegimeData, VolatilityData } from "../types";

interface Props {
  regimes: RegimeData;
  volatility: VolatilityData;
}

export const RegimeVolatilityTab: React.FC<Props> = ({ regimes, volatility }) => {
  return (
    <div className="space-y-6">
      {/* Row 1: Causal Regime Probabilities & SPY Trajectory */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="terminal-card p-5 xl:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Causal Gaussian HMM — Latent Market Regimes
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Online filtered P(Sₜ | X₁:ₜ) — strictly causal with zero future lookahead bias
              </p>
            </div>
            <span className="text-xs font-mono px-2.5 py-1 rounded bg-slate-800 text-sky-300 border border-slate-700">
              Log-Lik: {regimes.log_likelihood.toLocaleString()}
            </span>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={regimes.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  minTickGap={45}
                />
                <YAxis
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  domain={[0, 100]}
                  unit="%"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="p_calm"
                  stackId="1"
                  name="Calm / Bull %"
                  stroke="#10b981"
                  fill="#10b981"
                  fillOpacity={0.55}
                />
                <Area
                  type="monotone"
                  dataKey="p_stress"
                  stackId="1"
                  name="Elevated Stress %"
                  stroke="#f59e0b"
                  fill="#f59e0b"
                  fillOpacity={0.65}
                />
                <Area
                  type="monotone"
                  dataKey="p_crisis"
                  stackId="1"
                  name="Crisis %"
                  stroke="#ef4444"
                  fill="#ef4444"
                  fillOpacity={0.75}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Transition Matrix & Regime Stats */}
        <div className="terminal-card p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Markov Transition Matrix (%)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 mb-4">
              Daily probability of transitioning from row state → column state
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono border-collapse">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-800">
                    <th className="py-2 text-left">From \ To</th>
                    <th className="py-2 text-right text-emerald-400">Calm</th>
                    <th className="py-2 text-right text-amber-400">Stress</th>
                    <th className="py-2 text-right text-rose-400">Crisis</th>
                  </tr>
                </thead>
                <tbody>
                  {regimes.transition_matrix.map((row, idx) => (
                    <tr key={idx} className="border-b border-slate-800/60">
                      <td className="py-2.5 font-sans text-slate-300 font-medium">
                        {regimes.regime_labels[idx]}
                      </td>
                      {row.map((val, j) => (
                        <td
                          key={j}
                          className="py-2.5 text-right px-2 rounded"
                          style={{
                            backgroundColor: `rgba(56, 189, 248, ${Math.min(val / 100, 0.35)})`,
                          }}
                        >
                          {val.toFixed(1)}%
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-800 space-y-2.5">
            <h3 className="text-xs uppercase tracking-wider text-slate-400 font-semibold">
              Regime Characteristics (SPY)
            </h3>
            {regimes.regime_stats.map((st) => (
              <div
                key={st.regime_id}
                className="flex items-center justify-between text-xs bg-slate-900/70 px-3 py-2 rounded-lg border border-slate-800/80"
              >
                <div className="flex items-center gap-2">
                  <span
                    className="w-2.5 h-2.5 rounded-full"
                    style={{ backgroundColor: st.color }}
                  />
                  <span className="font-medium text-slate-200">{st.label}</span>
                  <span className="text-slate-500">({st.pct_time}%)</span>
                </div>
                <div className="font-mono text-right">
                  <span
                    className={
                      st.ann_spy_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                    }
                  >
                    {st.ann_spy_return_pct >= 0 ? "+" : ""}
                    {st.ann_spy_return_pct}%
                  </span>
                  <span className="text-slate-500 mx-1.5">|</span>
                  <span className="text-slate-300">{st.ann_spy_vol_pct}% vol</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Row 2: Walk-Forward Conformal Volatility Forecast */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="terminal-card p-5 xl:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Walk-Forward 5D Volatility Forecast + 90% Conformal Intervals
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Out-of-sample HAR-RV + GARCH(1,1) + GBM Ensemble with Split Conformal Prediction bands
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs font-mono">
              <span className="px-2.5 py-1 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                Empirical Coverage: {volatility.metrics.empirical_coverage_pct}% (Target{" "}
                {volatility.metrics.target_coverage_pct}%)
              </span>
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={volatility.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  minTickGap={40}
                />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="upper_90_pct"
                  name="Conformal 90% Upper"
                  stroke="none"
                  fill="#38bdf8"
                  fillOpacity={0.14}
                />
                <Line
                  type="monotone"
                  dataKey="actual_pct"
                  name="Actual 5D Realized Vol %"
                  stroke="#94a3b8"
                  dot={false}
                  strokeWidth={1.5}
                />
                <Line
                  type="monotone"
                  dataKey="ensemble_pct"
                  name="Ensemble Forecast %"
                  stroke="#38bdf8"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="lower_90_pct"
                  name="Conformal 90% Lower"
                  stroke="#0284c7"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={1}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Model Benchmark Table & GARCH Parameters */}
        <div className="terminal-card p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Out-of-Sample Model Evaluation
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 mb-4">
              Evaluated on {volatility.metrics.oos_samples} OOS trading days (lower QLIKE/RMSE is better)
            </p>
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  <th className="py-2 text-left font-sans">Model</th>
                  <th className="py-2 text-right">RMSE</th>
                  <th className="py-2 text-right">QLIKE</th>
                  <th className="py-2 text-right">R²</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(volatility.metrics.models).map(([name, m]) => (
                  <tr
                    key={name}
                    className={`border-b border-slate-800/60 ${
                      name === "Ensemble" ? "bg-sky-500/10 text-sky-300 font-semibold" : "text-slate-300"
                    }`}
                  >
                    <td className="py-2.5 font-sans">{name}</td>
                    <td className="py-2.5 text-right">{m.rmse_pct}%</td>
                    <td className="py-2.5 text-right">{m.qlike}</td>
                    <td className="py-2.5 text-right">{m.r2}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-800">
            <h3 className="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-2.5">
              MLE GARCH(1,1) Structural Parameters
            </h3>
            <div className="grid grid-cols-3 gap-2 text-center">
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-2.5">
                <div className="text-[11px] text-slate-400">α (Shock)</div>
                <div className="font-mono text-sm text-sky-300 mt-0.5">
                  {volatility.garch_params.alpha}
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-2.5">
                <div className="text-[11px] text-slate-400">β (Decay)</div>
                <div className="font-mono text-sm text-sky-300 mt-0.5">
                  {volatility.garch_params.beta}
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-2.5">
                <div className="text-[11px] text-slate-400">α + β</div>
                <div className="font-mono text-sm text-emerald-300 mt-0.5">
                  {volatility.garch_params.persistence}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
