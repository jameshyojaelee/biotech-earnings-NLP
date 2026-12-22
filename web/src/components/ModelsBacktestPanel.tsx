import React, { useState } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  Cell,
} from "recharts";
import type { ModelsBundle } from "../types";

interface Props {
  models: ModelsBundle;
}

export const ModelsBacktestPanel: React.FC<Props> = ({ models }) => {
  const [horizon, setHorizon] = useState<"car_m1_p1" | "car_p1_p5" | "car_p1_p20">("car_m1_p1");
  const [btKey, setBtKey] = useState<"pead20_ridge" | "pead5_ridge">("pead20_ridge");

  const wfRows = models.walkforward_summary.filter((r) => r.target === horizon);
  const topFeats = models.feature_importance
    .filter((f) => f.target === horizon)
    .sort((a, b) => Math.abs(b.ridge_std_coef_bps) - Math.abs(a.ridge_std_coef_bps))
    .slice(0, 10);

  const btCurve = models.backtest_curves[btKey] ?? [];
  const btStats = models.backtest_summary[btKey];

  return (
    <div className="space-y-5">
      {/* Walk-Forward Model Benchmark Table + Feature Effects */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 glass-card rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-sm font-bold text-white">Walk-Forward Model Benchmark (2017–2025 OOS)</h3>
              <p className="text-xs text-slate-400">Strictly chronological expanding training window — zero lookahead</p>
            </div>
            <div className="flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800 text-xs">
              {[
                { key: "car_m1_p1", label: "CAR[-1,+1]" },
                { key: "car_p1_p5", label: "Drift +5d" },
                { key: "car_p1_p20", label: "Drift +20d" },
              ].map((h) => (
                <button
                  key={h.key}
                  onClick={() => setHorizon(h.key as typeof horizon)}
                  className={`px-2.5 py-1 rounded-lg cursor-pointer transition-colors ${
                    horizon === h.key ? "bg-emerald-500 text-slate-950 font-semibold" : "text-slate-400 hover:text-white"
                  }`}
                >
                  {h.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 px-2 text-right">Spearman IC</th>
                  <th className="py-2 px-2 text-right">p-value</th>
                  <th className="py-2 px-2 text-right">Q5 − Q1</th>
                  <th className="py-2 px-2 text-right">ICIR</th>
                  <th className="py-2 pl-2 text-right">Hit Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {wfRows.map((r) => {
                  const isLegacy = r.model.includes("Legacy");
                  return (
                    <tr key={r.model} className={isLegacy ? "text-slate-400 bg-rose-500/5" : "text-slate-200 hover:bg-slate-800/30"}>
                      <td className="py-2.5 pr-3 font-sans font-medium">{r.model}</td>
                      <td className={`py-2.5 px-2 text-right font-bold ${r.spearman_ic > 0 ? "text-emerald-400" : "text-rose-400"}`}>
                        {r.spearman_ic >= 0 ? "+" : ""}{r.spearman_ic.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-400">
                        {r.spearman_p < 0.0001 ? "<1e-4" : r.spearman_p.toFixed(4)}
                      </td>
                      <td className={`py-2.5 px-2 text-right ${r.q5_minus_q1_bps >= 0 ? "text-emerald-300" : "text-rose-300"}`}>
                        {r.q5_minus_q1_bps >= 0 ? "+" : ""}{r.q5_minus_q1_bps.toFixed(0)} bps
                      </td>
                      <td className="py-2.5 px-2 text-right">{r.icir != null ? r.icir.toFixed(2) : "—"}</td>
                      <td className="py-2.5 pl-2 text-right">{(r.directional_hit_rate * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Leak-free tail risk classifiers */}
          <div className="mt-5 pt-4 border-t border-slate-800">
            <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-2.5">
              Leak-Free Tail Downside Risk Classifiers (Post-Announcement)
            </h4>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {models.tail_risk.slice(0, 4).map((t) => (
                <div key={`${t.target}-${t.model}`} className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-200">{t.model}</span>
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-sky-300">{t.target}</span>
                  </div>
                  <div className="flex items-center gap-3 mt-2 font-mono text-[11px] text-slate-400">
                    <span>AUC <strong className="text-emerald-400">{t.roc_auc.toFixed(3)}</strong></span>
                    <span>PR-AUC <strong className="text-sky-300">{t.pr_auc.toFixed(3)}</strong></span>
                    <span>Rec@20% <strong className="text-amber-300">{(t.recall_top20pct * 100).toFixed(0)}%</strong></span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Standardized Ridge Feature Drivers */}
        <div className="lg:col-span-5 glass-card rounded-2xl p-5">
          <h3 className="text-sm font-bold text-white mb-1">Standardized Feature Effects (bps / 1-SD)</h3>
          <p className="text-xs text-slate-400 mb-3">Regularized Ridge weights on {horizon}</p>
          <div className="h-[340px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topFeats} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid stroke="#1B2538" horizontal={false} strokeDasharray="3 4" />
                <ReferenceLine x={0} stroke="#475569" />
                <XAxis type="number" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} tickFormatter={(v) => `${v} bps`} />
                <YAxis type="category" dataKey="label" width={145} stroke="#64748B" tick={{ fill: "#CBD5E1", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0F172A", border: "1px solid #334155", borderRadius: 12, fontSize: 12 }}
                  formatter={(v: unknown) => [`${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)} bps`, "Effect / 1-SD"]}
                />
                <Bar dataKey="ridge_std_coef_bps" radius={[0, 4, 4, 0]}>
                  {topFeats.map((entry) => (
                    <Cell key={entry.feature} fill={entry.ridge_std_coef_bps >= 0 ? "#10B981" : "#F43F5E"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Out-of-Sample Event Backtest Equity Curve */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-bold text-white">Strictly Tradeable Long Q5 / Short Q1 Post-Earnings Event Portfolio</h3>
            <p className="text-xs text-slate-400">
              Entered at t+1 close using expanding historical quintile cutoffs (5% per trade, 10 bps round-trip cost)
            </p>
          </div>
          <div className="flex items-center gap-2">
            {(["pead20_ridge", "pead5_ridge"] as const).map((k) => (
              <button
                key={k}
                onClick={() => setBtKey(k)}
                className={`px-3 py-1 rounded-xl text-xs font-medium cursor-pointer ${
                  btKey === k ? "bg-sky-500 text-slate-950 font-semibold" : "bg-slate-900 text-slate-300 border border-slate-800"
                }`}
              >
                {k === "pead20_ridge" ? "20-Day Drift [+1,+20]" : "5-Day Drift [+1,+5]"}
              </button>
            ))}
          </div>
        </div>

        {btStats && (
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-4">
            {[
              { l: "OOS Trades", v: `${btStats.n_trades}` },
              { l: "Mean Q5−Q1", v: `${btStats.mean_ls_spread_bps >= 0 ? "+" : ""}${btStats.mean_ls_spread_bps.toFixed(0)} bps` },
              { l: "Net Return", v: `${btStats.cum_return_net >= 0 ? "+" : ""}${(btStats.cum_return_net * 100).toFixed(1)}%` },
              { l: "Net Sharpe", v: btStats.sharpe_net.toFixed(2) },
              { l: "Max Drawdown", v: `${(btStats.max_drawdown_net * 100).toFixed(1)}%` },
            ].map((k) => (
              <div key={k.l} className="rounded-xl bg-slate-900/75 border border-slate-800 px-3 py-2">
                <div className="text-[10px] uppercase text-slate-400">{k.l}</div>
                <div className="font-mono text-base font-bold text-white mt-0.5">{k.v}</div>
              </div>
            ))}
          </div>
        )}

        <div className="h-[290px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={btCurve} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
              <defs>
                <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#10B981" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="#10B981" stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
              <ReferenceLine y={0} stroke="#475569" />
              <XAxis dataKey="date" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} minTickGap={40} />
              <YAxis stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} tickFormatter={(v) => `${Number(v).toFixed(0)}%`} />
              <Tooltip
                contentStyle={{ backgroundColor: "#0F172A", border: "1px solid #334155", borderRadius: 12, fontSize: 12 }}
                formatter={(v: unknown, name: string) => [`${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`, name]}
              />
              <Area type="monotone" dataKey="cum_gross_pct" name="Gross Cumulative" stroke="#38BDF8" strokeDasharray="4 4" fill="none" strokeWidth={1.6} />
              <Area type="monotone" dataKey="cum_net_pct" name="Net Cumulative" stroke="#10B981" fill="url(#eqGrad)" strokeWidth={2.4} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
