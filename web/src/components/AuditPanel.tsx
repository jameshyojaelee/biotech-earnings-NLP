import React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  Legend,
} from "recharts";
import { ShieldCheck, AlertTriangle } from "lucide-react";
import type { AuditData } from "../types";

interface Props {
  audit: AuditData;
}

export const AuditPanel: React.FC<Props> = ({ audit }) => {
  const rows = [
    {
      dimension: "Prepared / Q&A Transcript Split",
      before: `${audit.legacy_valid_split_pct}% valid (split on opening boilerplate)`,
      after: `${audit.v2_valid_split_pct}% valid (speaker-turn role parser)`,
    },
    {
      dimension: "FinBERT Aggregation",
      before: `Top-1 label mean (${audit.legacy_zero_spike_pct}% exact zeros, +0.75 artifact)`,
      after: `Full softmax E[P+ − P−] (${audit.v2_zero_spike_pct}% zeros, MPS GPU)`,
    },
    {
      dimension: "OLS Design Matrix",
      before: `Singular! Cond. No = ${audit.legacy_ols_cond_no}`,
      after: `Orthogonalized + Year FE + Clustered SEs (Max VIF = ${audit.v2_max_vif})`,
    },
    {
      dimension: "Target Leakage Control",
      before: "beat_miss_flag = sign(ret_1d) leaked into abn_ret_5d",
      after: "Strictly non-overlapping CAR[-1,+1] vs. CAR[+1,+5/+20]",
    },
    {
      dimension: "Event-Study Benchmark",
      before: "Calendar days; XBI subtracted from UNH / HCA / MDT",
      after: "Trading days; rolling β market model (IBB / IHI / IHF / XLV)",
    },
    {
      dimension: "Announcement Signal (Spearman IC)",
      before: `${audit.legacy_ic_car1 >= 0 ? "+" : ""}${audit.legacy_ic_car1.toFixed(3)} (noise)`,
      after: `${audit.v2_surprise_ic_car1 >= 0 ? "+" : ""}${audit.v2_surprise_ic_car1.toFixed(3)} (firm-relative Q&A tone surprise)`,
    },
  ];

  return (
    <div className="space-y-5">
      {/* Side-by-side audit table */}
      <div className="glass-card rounded-2xl p-5 overflow-x-auto">
        <div className="flex items-center gap-2 mb-3">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <h3 className="text-sm font-bold text-white">v1 → v2 Methodological Overhaul Audit</h3>
        </div>
        <table className="w-full text-left text-xs border-collapse">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400 uppercase tracking-wider text-[10px]">
              <th className="py-2.5 pr-4">Pipeline Stage</th>
              <th className="py-2.5 px-4 text-rose-400">Before (Legacy v1)</th>
              <th className="py-2.5 pl-4 text-emerald-400">After (Overhauled v2)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {rows.map((r) => (
              <tr key={r.dimension} className="hover:bg-slate-800/30">
                <td className="py-2.5 pr-4 font-semibold text-slate-200">{r.dimension}</td>
                <td className="py-2.5 px-4 text-rose-300/90 font-mono text-[11px]">
                  <span className="inline-flex items-center gap-1.5">
                    <AlertTriangle className="w-3 h-3 text-rose-400 shrink-0" />
                    {r.before}
                  </span>
                </td>
                <td className="py-2.5 pl-4 text-emerald-300 font-mono text-[11px]">{r.after}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Charts: Distribution recovery + Decile signal recovery */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="glass-card rounded-2xl p-5">
          <h4 className="text-sm font-bold text-white mb-1">FinBERT Score Distribution Recovery</h4>
          <p className="text-xs text-slate-400 mb-4">Eliminating the artificial 0.0 and +0.75 spikes from top-1 chunk aggregation</p>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={audit.hist_comparison}>
                <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
                <XAxis dataKey="bin" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} />
                <YAxis stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0F172A", border: "1px solid #334155", borderRadius: 12, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="legacy" name="Legacy v1 (Broken)" fill="#F43F5E" fillOpacity={0.6} radius={[3, 3, 0, 0]} />
                <Bar dataKey="v2" name="Overhauled v2 (Full Softmax)" fill="#10B981" fillOpacity={0.85} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h4 className="text-sm font-bold text-white mb-1">Announcement CAR[-1,+1] by Sentiment Decile</h4>
          <p className="text-xs text-slate-400 mb-4">Monotonic market-reaction gradient emerges after fixing Q&A boundary & softmax</p>
          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={audit.deciles}>
                <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
                <ReferenceLine y={0} stroke="#475569" />
                <XAxis dataKey="decile" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} tickFormatter={(d) => `D${d}`} />
                <YAxis stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} tickFormatter={(v) => `${Number(v).toFixed(1)}%`} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0F172A", border: "1px solid #334155", borderRadius: 12, fontSize: 12 }}
                  formatter={(v: unknown) => [`${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`]}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="legacy_pct" name="Legacy v1 Q&A" fill="#F43F5E" fillOpacity={0.55} radius={[3, 3, 0, 0]} />
                <Bar dataKey="v2_pct" name="v2 Q&A Tone Surprise" fill="#10B981" fillOpacity={0.9} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
