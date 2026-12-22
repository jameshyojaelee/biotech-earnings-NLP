import React, { useState } from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  Tooltip,
  CartesianGrid,
  AreaChart,
  Area,
  Line,
  ComposedChart,
} from "recharts";
import type { CompanyPoint, RegimePoint } from "../types";

interface Props {
  companies: CompanyPoint[];
  regimes: RegimePoint[];
}

const SUB_COLORS: Record<string, string> = {
  biopharma: "#10B981",
  medtech: "#38BDF8",
  tools: "#A78BFA",
  services: "#F59E0B",
};

export const SectorLandscapePanel: React.FC<Props> = ({ companies, regimes }) => {
  const [selectedSub, setSelectedSub] = useState("all");
  const filtered = selectedSub === "all" ? companies : companies.filter((c) => c.subsector === selectedSub);

  return (
    <div className="space-y-5">
      {/* 11-year Quarterly Regime Timeline */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-bold text-white">2014–2024 Health Care & Biotech Sentiment Regimes</h3>
            <p className="text-xs text-slate-400">
              Quarterly full-softmax Q&A polarity (Biopharma vs. Broad Health Care) overlaid with regulatory/clinical risk density
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs">
            <span className="flex items-center gap-1.5 text-emerald-400">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Biopharma Q&A
            </span>
            <span className="flex items-center gap-1.5 text-sky-400">
              <span className="w-2.5 h-2.5 rounded-full bg-sky-400" /> All Health Care
            </span>
            <span className="flex items-center gap-1.5 text-amber-400">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Risk / 1k Words
            </span>
          </div>
        </div>
        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={regimes} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
              <XAxis dataKey="qtr" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} minTickGap={24} />
              <YAxis yAxisId="left" stroke="#64748B" tick={{ fill: "#94A3B8", fontSize: 10 }} />
              <YAxis yAxisId="right" orientation="right" stroke="#F59E0B" tick={{ fill: "#F59E0B", fontSize: 10 }} />
              <Tooltip contentStyle={{ backgroundColor: "#0F172A", border: "1px solid #334155", borderRadius: 12, fontSize: 12 }} />
              <Area yAxisId="right" type="monotone" dataKey="risk_per_1k" name="Risk Terms / 1k Words" fill="#F59E0B" fillOpacity={0.14} stroke="#F59E0B" strokeWidth={1.4} />
              <Line yAxisId="left" type="monotone" dataKey="qa_polarity" name="All Health Care Polarity" stroke="#38BDF8" strokeWidth={2} dot={false} />
              <Line yAxisId="left" type="monotone" dataKey="biopharma_polarity" name="Biopharma Polarity" stroke="#10B981" strokeWidth={2.6} dot={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Issuer Landscape Scatter */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-bold text-white">61-Issuer Earnings Tone vs. Risk Language Map</h3>
            <p className="text-xs text-slate-400">Bubble size reflects earnings-announcement volatility (SD of CAR[-1,+1])</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              { k: "all", l: "All (61)" },
              { k: "biopharma", l: "Biopharma" },
              { k: "medtech", l: "MedTech" },
              { k: "tools", l: "Life Sci Tools" },
              { k: "services", l: "Managed Care" },
            ].map((s) => (
              <button
                key={s.k}
                onClick={() => setSelectedSub(s.k)}
                className={`px-2.5 py-1 rounded-xl text-xs cursor-pointer ${
                  selectedSub === s.k ? "bg-emerald-500 text-slate-950 font-semibold" : "bg-slate-900 text-slate-300 border border-slate-800"
                }`}
              >
                {s.l}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[340px]">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 14, right: 20, bottom: 18, left: 6 }}>
              <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
              <XAxis
                type="number"
                dataKey="mean_qa_polarity"
                name="Mean Q&A Polarity"
                stroke="#64748B"
                tick={{ fill: "#94A3B8", fontSize: 10 }}
                label={{ value: "Mean Q&A FinBERT Polarity", position: "insideBottom", offset: -10, fill: "#94A3B8", fontSize: 11 }}
              />
              <YAxis
                type="number"
                dataKey="mean_risk_1k"
                name="Risk Density"
                stroke="#64748B"
                tick={{ fill: "#94A3B8", fontSize: 10 }}
                label={{ value: "Risk Terms / 1k Words", angle: -90, position: "insideLeft", fill: "#94A3B8", fontSize: 11 }}
              />
              <ZAxis type="number" dataKey="vol_car_m1_p1" range={[55, 380]} name="Event Volatility (%)" />
              <Tooltip
                cursor={{ strokeDasharray: "3 3", stroke: "#475569" }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const c = payload[0].payload as CompanyPoint;
                  return (
                    <div className="rounded-xl bg-slate-900 border border-slate-700 p-3 text-xs shadow-xl">
                      <div className="font-mono font-bold text-white">
                        {c.ticker} <span className="font-sans font-normal text-slate-400">· {c.company}</span>
                      </div>
                      <div className="text-[11px] text-emerald-400 mt-0.5">{c.subsector_label} ({c.n_calls} calls)</div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 mt-2 font-mono text-[11px] text-slate-300">
                        <span>Q&A Tone: {c.mean_qa_polarity >= 0 ? "+" : ""}{c.mean_qa_polarity.toFixed(3)}</span>
                        <span>Tone Shift: {c.mean_tone_shift >= 0 ? "+" : ""}{c.mean_tone_shift.toFixed(3)}</span>
                        <span>Risk/1k: {c.mean_risk_1k.toFixed(2)}</span>
                        <span>CAR Vol: {c.vol_car_m1_p1?.toFixed(2) ?? "—"}%</span>
                      </div>
                    </div>
                  );
                }}
              />
              {(["biopharma", "medtech", "tools", "services"] as const).map((sub) => {
                const pts = filtered.filter((c) => c.subsector === sub);
                if (!pts.length) return null;
                return <Scatter key={sub} name={sub} data={pts} fill={SUB_COLORS[sub]} fillOpacity={0.82} />;
              })}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
