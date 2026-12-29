import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  DataQualityData,
  LiveTick,
  SurveillanceData,
  VolatilityData,
} from "../types";

interface Props {
  dataQuality: DataQualityData;
  surveillance: SurveillanceData;
  volatility: VolatilityData;
}

export const DataSurveillanceTab: React.FC<Props> = ({
  dataQuality,
  surveillance,
  volatility,
}) => {
  const [ticks, setTicks] = useState<LiveTick[]>([]);
  const [wsStatus, setWsStatus] = useState<"connecting" | "live" | "closed">("connecting");

  useEffect(() => {
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/stream`);

    ws.onopen = () => setWsStatus("live");
    ws.onclose = () => setWsStatus("closed");
    ws.onerror = () => setWsStatus("closed");
    ws.onmessage = (event) => {
      try {
        const tick = JSON.parse(event.data as string) as LiveTick;
        setTicks((prev) => [tick, ...prev].slice(0, 12));
      } catch {
        // ignore malformed tick
      }
    };

    return () => ws.close();
  }, []);

  const latest = ticks[0];

  return (
    <div className="space-y-6">
      {/* Section 1: Institutional Data Cleaning & Quality Audit */}
      <div className="terminal-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Data Ingestion, Cleaning & Fat-Tail Quality Audit
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Source: {dataQuality.source} ({dataQuality.start_date} → {dataQuality.end_date})
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs font-mono">
            <span className="px-2.5 py-1 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
              Clean Rows: {dataQuality.clean_rows.toLocaleString()} / {dataQuality.raw_rows.toLocaleString()}
            </span>
            <span className="px-2.5 py-1 rounded bg-slate-800 text-slate-300 border border-slate-700">
              Dups Removed: {dataQuality.duplicate_dates_removed}
            </span>
            <span className="px-2.5 py-1 rounded bg-slate-800 text-slate-300 border border-slate-700">
              Causal FFill: {dataQuality.imputed_cells_ffill}
            </span>
            <span className="px-2.5 py-1 rounded bg-amber-500/10 text-amber-300 border border-amber-500/30">
              Hampel Tail Flags: {dataQuality.outlier_ticks_flagged}
            </span>
          </div>
        </div>

        {/* Cleaning Pipeline Audit Steps */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
          {dataQuality.cleaning_steps.map((step, i) => (
            <div
              key={i}
              className="text-xs bg-slate-900/70 border border-slate-800 rounded-lg px-3 py-2 text-slate-300 flex gap-2"
            >
              <span className="font-mono text-sky-400 font-semibold">0{i + 1}</span>
              <span>{step}</span>
            </div>
          ))}
        </div>

        {/* Asset Statistical Diagnostics Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="text-slate-400 border-b border-slate-800">
                <th className="py-2 text-left font-sans">Asset</th>
                <th className="py-2 text-left font-sans">Class</th>
                <th className="py-2 text-right">Last Price</th>
                <th className="py-2 text-right">Ann. Ret</th>
                <th className="py-2 text-right">Ann. Vol</th>
                <th className="py-2 text-right">Skew</th>
                <th className="py-2 text-right">Excess Kurtosis</th>
                <th className="py-2 text-right">Max DD</th>
                <th className="py-2 text-right font-sans">Jarque-Bera</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {dataQuality.asset_diagnostics.map((a) => (
                <tr key={a.ticker}>
                  <td className="py-2.5 font-sans">
                    <span className="font-mono font-semibold text-sky-300 mr-2">
                      {a.ticker}
                    </span>
                    <span className="text-slate-400">{a.name}</span>
                  </td>
                  <td className="py-2.5 font-sans text-slate-400">{a.asset_class}</td>
                  <td className="py-2.5 text-right">${a.last_price.toFixed(2)}</td>
                  <td
                    className={`py-2.5 text-right ${
                      a.ann_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {a.ann_return_pct >= 0 ? "+" : ""}
                    {a.ann_return_pct}%
                  </td>
                  <td className="py-2.5 text-right">{a.ann_vol_pct}%</td>
                  <td className="py-2.5 text-right">{a.skewness}</td>
                  <td className="py-2.5 text-right text-amber-300 font-semibold">
                    {a.excess_kurtosis}
                  </td>
                  <td className="py-2.5 text-right text-rose-400">{a.max_drawdown_pct}%</td>
                  <td className="py-2.5 text-right font-sans">
                    <span className="px-2 py-0.5 rounded text-[11px] bg-amber-500/15 text-amber-300">
                      {a.fat_tailed ? "Fat-Tailed (p < 0.01)" : "Near-Normal"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 2: Live WebSocket Surveillance + SR 11-7 Feature Governance */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="terminal-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Live WebSocket Market Surveillance Feed
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Online Bayesian HMM filter + Isolation Forest & Mahalanobis anomaly scoring
              </p>
            </div>
            <span
              className={`text-xs font-mono px-2.5 py-1 rounded flex items-center gap-1.5 ${
                wsStatus === "live"
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  wsStatus === "live" ? "bg-emerald-400 animate-pulse" : "bg-slate-500"
                }`}
              />
              {wsStatus.toUpperCase()}
            </span>
          </div>

          {latest && (
            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-3">
                <div className="text-slate-400">Online Regime</div>
                <div className="font-semibold text-sky-300 mt-1">{latest.regime_label}</div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-3">
                <div className="text-slate-400">Mahalanobis D</div>
                <div
                  className={`font-mono font-semibold mt-1 ${
                    latest.surveillance.is_anomaly ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {latest.surveillance.mahalanobis} / {latest.surveillance.threshold}
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-3">
                <div className="text-slate-400">Alert Status</div>
                <div
                  className={`font-mono font-semibold mt-1 ${
                    latest.surveillance.is_anomaly ? "text-rose-400" : "text-slate-200"
                  }`}
                >
                  {latest.surveillance.severity}
                </div>
              </div>
            </div>
          )}

          <div className="max-h-60 overflow-y-auto space-y-1.5 pr-1">
            {ticks.map((t) => (
              <div
                key={t.tick}
                className={`flex items-center justify-between text-xs font-mono px-3 py-2 rounded-lg border ${
                  t.surveillance.is_anomaly
                    ? "bg-rose-500/10 border-rose-500/40 text-rose-200"
                    : "bg-slate-900/60 border-slate-800/70 text-slate-300"
                }`}
              >
                <span className="text-slate-400">{t.timestamp}</span>
                <span>
                  SPY {t.returns_pct.SPY >= 0 ? "+" : ""}
                  {t.returns_pct.SPY}% · TLT {t.returns_pct.TLT >= 0 ? "+" : ""}
                  {t.returns_pct.TLT}%
                </span>
                <span>D={t.surveillance.mahalanobis}</span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] ${
                    t.surveillance.is_anomaly
                      ? "bg-rose-500 text-slate-950 font-bold"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {t.surveillance.is_anomaly ? `ALERT (${t.surveillance.primary_driver})` : "OK"}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* SR 11-7 Model Governance — Permutation Feature Importance */}
        <div className="terminal-card p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              SR 11-7 Model Governance — Feature Attribution
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Out-of-sample permutation importance for the GBM Volatility Forecaster + Top Historical Dislocations
            </p>
          </div>

          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={volatility.feature_importance.slice(0, 8)}
                layout="vertical"
                margin={{ left: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={135}
                  tick={{ fill: "#cbd5e1", fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="importance_pct" name="Importance %" fill="#38bdf8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-3 border-t border-slate-800">
            <div className="text-xs uppercase tracking-wider text-slate-400 font-semibold mb-2">
              Top Historical Market Surveillance Alerts ({surveillance.total_anomalies} total)
            </div>
            <div className="space-y-1.5 max-h-36 overflow-y-auto">
              {surveillance.alerts.slice(0, 5).map((al, i) => (
                <div
                  key={i}
                  className="flex items-center justify-between text-xs bg-slate-900/70 border border-slate-800 rounded px-2.5 py-1.5"
                >
                  <span className="font-mono text-slate-400">{al.date}</span>
                  <span className="text-slate-200 truncate mx-2 flex-1">{al.summary}</span>
                  <span className="font-mono text-rose-400">D={al.mahalanobis_distance}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
