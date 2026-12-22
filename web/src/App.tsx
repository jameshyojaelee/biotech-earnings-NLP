import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, LineChart, ShieldCheck, BarChart3, Globe2, Dna } from "lucide-react";
import { CallWaveformPlayer } from "./components/CallWaveformPlayer";
import { EventStudyLab } from "./components/EventStudyLab";
import { AuditPanel } from "./components/AuditPanel";
import { ModelsBacktestPanel } from "./components/ModelsBacktestPanel";
import { SectorLandscapePanel } from "./components/SectorLandscapePanel";
import type { CarCurvesBundle, CompanyPoint, FeaturedCall, ModelsBundle, OverviewData, RegimePoint } from "./types";

type TabKey = "waveform" | "event_study" | "audit" | "models" | "landscape";

const TABS: { key: TabKey; label: string; icon: React.ReactNode }[] = [
  { key: "waveform", label: "Call Waveform Replay", icon: <Activity className="w-4 h-4" /> },
  { key: "event_study", label: "Event-Study Lab", icon: <LineChart className="w-4 h-4" /> },
  { key: "audit", label: "v1 → v2 Overhaul Audit", icon: <ShieldCheck className="w-4 h-4" /> },
  { key: "models", label: "Walk-Forward ML & Backtest", icon: <BarChart3 className="w-4 h-4" /> },
  { key: "landscape", label: "Regimes & 61 Issuers", icon: <Globe2 className="w-4 h-4" /> },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>("waveform");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [carCurves, setCarCurves] = useState<CarCurvesBundle | null>(null);
  const [calls, setCalls] = useState<FeaturedCall[]>([]);
  const [models, setModels] = useState<ModelsBundle | null>(null);
  const [regimes, setRegimes] = useState<RegimePoint[]>([]);
  const [companies, setCompanies] = useState<CompanyPoint[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      fetch("./data/overview.json").then((r) => r.json()),
      fetch("./data/car_curves.json").then((r) => r.json()),
      fetch("./data/featured_calls.json").then((r) => r.json()),
      fetch("./data/models.json").then((r) => r.json()),
      fetch("./data/regimes.json").then((r) => r.json()),
      fetch("./data/company_landscape.json").then((r) => r.json()),
    ])
      .then(([ov, cc, fc, md, rg, co]) => {
        setOverview(ov);
        setCarCurves(cc);
        setCalls(fc);
        setModels(md);
        setRegimes(rg);
        setCompanies(co);
      })
      .catch((e) => setError(String(e)));
  }, []);

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center p-8 text-rose-400 font-mono text-sm">
        Failed to load precomputed data bundles: {error}
      </div>
    );
  }

  if (!overview || !carCurves || !models) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center gap-3 text-slate-400">
        <div className="w-8 h-8 rounded-full border-2 border-emerald-500 border-t-transparent animate-spin" />
        <span className="font-mono text-xs">Loading 2,537 FinBERT-scored earnings calls…</span>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#080C14] text-slate-100">
      {/* Subtle radial glow header */}
      <div className="border-b border-slate-800/80 bg-[radial-gradient(ellipse_at_top,_rgba(16,185,129,0.12),_transparent_58%)]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-7">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-[11px] font-semibold mb-2.5">
                <Dna className="w-3.5 h-3.5" />
                Biotech Earnings NLP · v2.0 Complete Research Overhaul
              </div>
              <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-white">
                Health Care & Biotech Earnings Signal Studio
              </h1>
              <p className="text-sm text-slate-400 mt-1 max-w-2xl">
                Turn-by-turn full-softmax FinBERT polarity, directional FDA/clinical catalyst extraction, and leak-free
                trading-day market-model event studies across {overview.n_tickers} S&P 500 Health Care issuers ({overview.date_min.slice(0, 4)}–{overview.date_max.slice(0, 4)}).
              </p>
            </div>

            {/* Hero KPI Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {[
                { label: "Earnings Calls", value: overview.n_events.toLocaleString(), accent: "text-white" },
                { label: "Turns Scored", value: `${(overview.n_turns_scored / 1000).toFixed(1)}k`, accent: "text-emerald-400" },
                { label: "Valid Q&A Splits", value: `${overview.audit.v2_valid_split_pct}%`, accent: "text-sky-400" },
                { label: "Tone Surprise IC", value: `+${overview.audit.v2_surprise_ic_car1.toFixed(3)}`, accent: "text-amber-300" },
              ].map((kpi) => (
                <div key={kpi.label} className="glass-card rounded-xl px-3.5 py-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400">{kpi.label}</div>
                  <div className={`font-mono text-lg font-extrabold mt-0.5 ${kpi.accent}`}>{kpi.value}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Animated Pill Tab Bar */}
          <div className="flex flex-wrap items-center gap-1.5 mt-6">
            {TABS.map((t) => {
              const active = tab === t.key;
              return (
                <button
                  key={t.key}
                  onClick={() => setTab(t.key)}
                  className={`relative inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-colors cursor-pointer ${
                    active ? "text-slate-950" : "text-slate-300 hover:text-white hover:bg-slate-800/50"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="activeTabPill"
                      transition={{ type: "spring", stiffness: 420, damping: 32 }}
                      className="absolute inset-0 rounded-xl bg-emerald-400 shadow-lg shadow-emerald-500/20"
                    />
                  )}
                  <span className="relative z-10 flex items-center gap-2">
                    {t.icon}
                    {t.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={tab}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18 }}
          >
            {tab === "waveform" && <CallWaveformPlayer calls={calls} />}
            {tab === "event_study" && <EventStudyLab bundle={carCurves} />}
            {tab === "audit" && <AuditPanel audit={overview.audit} />}
            {tab === "models" && <ModelsBacktestPanel models={models} />}
            {tab === "landscape" && <SectorLandscapePanel companies={companies} regimes={regimes} />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
