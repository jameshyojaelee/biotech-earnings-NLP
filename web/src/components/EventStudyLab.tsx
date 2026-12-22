import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  ReferenceArea,
  CartesianGrid,
} from "recharts";
import type { CarCurvesBundle } from "../types";

interface Props {
  bundle: CarCurvesBundle;
}

const SUBSECTORS = [
  { key: "all", label: "All Health Care (61)" },
  { key: "biopharma", label: "Biotech & Biopharma (15)" },
  { key: "medtech", label: "MedTech & Devices (20)" },
  { key: "tools", label: "Life Sciences Tools (12)" },
  { key: "services", label: "Managed Care (14)" },
];

const BENCHMARKS = [
  { key: "market_model", label: "Subsector Market-Model (β-adj)" },
  { key: "xlv", label: "vs. XLV (Health Care)" },
  { key: "xbi", label: "vs. XBI (Biotech ETF)" },
];

export const EventStudyLab: React.FC<Props> = ({ bundle }) => {
  const [subsector, setSubsector] = useState("all");
  const [signal, setSignal] = useState(bundle.signals[0]?.key ?? "qa_tone_surprise_4q");
  const [benchmark, setBenchmark] = useState("market_model");

  const data = bundle.curves[subsector]?.[signal]?.[benchmark] ?? [];
  const last = data[data.length - 1];
  const day1 = data.find((d) => d.day === 1);

  const spreadDay1 = day1 ? day1.top_mean - day1.bot_mean : 0;
  const spreadDay20 = last ? last.top_mean - last.bot_mean : 0;
  const pureDriftSpread = spreadDay20 - spreadDay1;

  // Prepare CI ribbon bounds for Recharts
  const chartData = data.map((d) => ({
    ...d,
    top_band: [d.top_lo, d.top_hi],
    bot_band: [d.bot_lo, d.bot_hi],
  }));

  return (
    <div className="space-y-5">
      {/* Control strip */}
      <div className="glass-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-1.5">
          {SUBSECTORS.map((s) => (
            <button
              key={s.key}
              onClick={() => setSubsector(s.key)}
              className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-all cursor-pointer ${
                subsector === s.key
                  ? "bg-emerald-500 text-slate-950 font-semibold shadow-sm"
                  : "bg-slate-900/70 text-slate-300 hover:bg-slate-800 border border-slate-800"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={signal}
            onChange={(e) => setSignal(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
          >
            {bundle.signals.map((s) => (
              <option key={s.key} value={s.key}>
                Signal: {s.label}
              </option>
            ))}
          </select>

          <select
            value={benchmark}
            onChange={(e) => setBenchmark(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-emerald-500"
          >
            {BENCHMARKS.map((b) => (
              <option key={b.key} value={b.key}>
                {b.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* KPI Spread Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {[
          {
            title: "Announcement Spread (t = +1)",
            value: `${spreadDay1 >= 0 ? "+" : ""}${spreadDay1.toFixed(2)}%`,
            sub: "Top Quartile − Bottom Quartile CAR[-1,+1]",
            color: spreadDay1 >= 0 ? "text-emerald-400" : "text-rose-400",
          },
          {
            title: "Post-Earnings Drift (+1 → +20)",
            value: `${pureDriftSpread >= 0 ? "+" : ""}${pureDriftSpread.toFixed(2)}%`,
            sub: "Strictly post-announcement incremental spread",
            color: pureDriftSpread >= 0 ? "text-sky-400" : "text-rose-400",
          },
          {
            title: "Cumulative 20-Day Spread",
            value: `${spreadDay20 >= 0 ? "+" : ""}${spreadDay20.toFixed(2)}%`,
            sub: "Total CAR[-1,+20] quartile divergence",
            color: spreadDay20 >= 0 ? "text-emerald-400" : "text-rose-400",
          },
        ].map((card) => (
          <motion.div
            key={card.title}
            layout
            className="glass-card rounded-2xl p-4"
          >
            <div className="text-xs text-slate-400">{card.title}</div>
            <div className={`font-mono text-2xl font-extrabold mt-1 ${card.color}`}>{card.value}</div>
            <div className="text-[11px] text-slate-500 mt-1">{card.sub}</div>
          </motion.div>
        ))}
      </div>

      {/* Animated Event-Study CAR Chart */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-bold text-white">Cumulative Abnormal Return Trajectory (Trading Days t = −5 to +20)</h3>
            <p className="text-xs text-slate-400">Anchored at t = −1 close · Shaded ribbons denote 95% bootstrap confidence intervals</p>
          </div>
          <div className="flex items-center gap-4 text-xs">
            <span className="flex items-center gap-1.5 text-emerald-400">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Top Quartile
            </span>
            <span className="flex items-center gap-1.5 text-slate-400">
              <span className="w-2.5 h-0.5 bg-slate-400" /> Middle 50%
            </span>
            <span className="flex items-center gap-1.5 text-rose-400">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-400" /> Bottom Quartile
            </span>
          </div>
        </div>

        <div className="h-[390px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 14, right: 20, left: 6, bottom: 10 }}>
              <CartesianGrid stroke="#1B2538" strokeDasharray="3 4" />
              <ReferenceArea x1={-1} x2={1} fill="#38BDF8" fillOpacity={0.09} />
              <ReferenceLine x={0} stroke="#38BDF8" strokeDasharray="4 4" strokeOpacity={0.7} />
              <ReferenceLine y={0} stroke="#475569" strokeWidth={1.1} />
              <XAxis
                dataKey="day"
                stroke="#64748B"
                tick={{ fill: "#94A3B8", fontSize: 11 }}
                tickFormatter={(v) => (v === 0 ? "t=0" : v > 0 ? `+${v}d` : `${v}d`)}
              />
              <YAxis
                stroke="#64748B"
                tick={{ fill: "#94A3B8", fontSize: 11 }}
                tickFormatter={(v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}%`}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0F172A",
                  border: "1px solid #334155",
                  borderRadius: "12px",
                  fontSize: "12px",
                }}
                labelFormatter={(d) => `Trading Day t = ${Number(d) >= 0 ? "+" : ""}${d}`}
                formatter={(val: unknown, name: string) => {
                  if (Array.isArray(val)) return null;
                  const num = Number(val);
                  return [`${num >= 0 ? "+" : ""}${num.toFixed(2)}%`, name];
                }}
              />
              <Area type="monotone" dataKey="top_band" stroke="none" fill="#10B981" fillOpacity={0.16} isAnimationActive />
              <Area type="monotone" dataKey="bot_band" stroke="none" fill="#F43F5E" fillOpacity={0.16} isAnimationActive />
              <Line
                type="monotone"
                dataKey="mid_mean"
                name="Middle 50%"
                stroke="#94A3B8"
                strokeDasharray="4 4"
                strokeWidth={1.5}
                dot={false}
                animationDuration={500}
              />
              <Line
                type="monotone"
                dataKey="top_mean"
                name="Top Quartile (Bullish)"
                stroke="#10B981"
                strokeWidth={2.8}
                dot={{ r: 2.5, fill: "#34D399" }}
                animationDuration={500}
              />
              <Line
                type="monotone"
                dataKey="bot_mean"
                name="Bottom Quartile (Bearish)"
                stroke="#F43F5E"
                strokeWidth={2.8}
                dot={{ r: 2.5, fill: "#FB7185" }}
                animationDuration={500}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
