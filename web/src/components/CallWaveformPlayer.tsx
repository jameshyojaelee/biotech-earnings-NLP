import React, { useEffect, useMemo, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Play, Pause, RotateCcw, Sparkles, Activity, Search } from "lucide-react";
import type { FeaturedCall } from "../types";

interface Props {
  calls: FeaturedCall[];
}

const CATALYST_LABELS: Record<string, { label: string; tone: "bull" | "bear" }> = {
  bullish_regulatory: { label: "FDA / Regulatory Win", tone: "bull" },
  bullish_clinical: { label: "Positive Clinical Data", tone: "bull" },
  guidance_raise: { label: "Guidance Raised", tone: "bull" },
  bearish_regulatory: { label: "Regulatory Risk / CRL", tone: "bear" },
  bearish_clinical: { label: "Clinical / Safety Risk", tone: "bear" },
  guidance_cut: { label: "Guidance Cut", tone: "bear" },
};

export const CallWaveformPlayer: React.FC<Props> = ({ calls }) => {
  const [selectedId, setSelectedId] = useState<string>(calls[0]?.event_id ?? "");
  const [search, setSearch] = useState("");
  const [subFilter, setSubFilter] = useState<string>("all");
  const [isPlaying, setIsPlaying] = useState(true);
  const [speedMs, setSpeedMs] = useState(210);
  const [activeIdx, setActiveIdx] = useState(0);

  const filteredCalls = useMemo(() => {
    const q = search.trim().toLowerCase();
    return calls.filter((c) => {
      if (subFilter !== "all" && c.subsector !== subFilter) return false;
      if (!q) return true;
      return c.ticker.toLowerCase().includes(q) || c.company.toLowerCase().includes(q) || c.date.includes(q);
    });
  }, [calls, search, subFilter]);

  const call = useMemo(
    () => calls.find((c) => c.event_id === selectedId) ?? filteredCalls[0] ?? calls[0],
    [calls, filteredCalls, selectedId]
  );

  useEffect(() => {
    setActiveIdx(0);
    setIsPlaying(true);
  }, [call?.event_id]);

  useEffect(() => {
    if (!isPlaying || !call || call.turns.length === 0) return;
    const timer = window.setInterval(() => {
      setActiveIdx((prev) => {
        if (prev >= call.turns.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speedMs, call]);

  if (!call) return null;

  const turns = call.turns;
  const currentTurn = turns[Math.min(activeIdx, turns.length - 1)];
  const qaSplitIdx = turns.findIndex((t) => t.section === "qa");

  // SVG Waveform geometry
  const W = 860;
  const H = 260;
  const padL = 44;
  const padR = 18;
  const padT = 22;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const xFor = (i: number) => padL + (i / Math.max(turns.length - 1, 1)) * plotW;
  const yFor = (val: number) => padT + ((1 - Math.max(-1, Math.min(1, val))) / 2) * plotH;
  const yZero = yFor(0);

  const visibleTurns = turns.slice(0, activeIdx + 1);
  const smoothPath = visibleTurns
    .map((t, i) => `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(t.smooth).toFixed(1)}`)
    .join(" ");

  const fullGhostPath = turns
    .map((t, i) => `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(t.smooth).toFixed(1)}`)
    .join(" ");

  const areaPath =
    visibleTurns.length > 1
      ? `${smoothPath} L ${xFor(visibleTurns.length - 1).toFixed(1)} ${yZero.toFixed(1)} L ${xFor(0).toFixed(1)} ${yZero.toFixed(1)} Z`
      : "";

  const splitX = qaSplitIdx > 0 ? xFor(qaSplitIdx - 0.5) : padL;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left rail: Call selector */}
      <div className="lg:col-span-4 glass-card rounded-2xl p-4 flex flex-col max-h-[620px]">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Activity className="w-4 h-4 text-emerald-400" />
            High-Impact Calls ({filteredCalls.length})
          </div>
          <select
            value={subFilter}
            onChange={(e) => setSubFilter(e.target.value)}
            className="bg-slate-900/90 border border-slate-700/70 rounded-lg px-2 py-1 text-xs text-slate-300 focus:outline-none focus:border-emerald-500"
          >
            <option value="all">All Subsectors</option>
            <option value="biopharma">Biopharma</option>
            <option value="medtech">MedTech</option>
            <option value="tools">Life Sci Tools</option>
            <option value="services">Managed Care</option>
          </select>
        </div>

        <div className="relative mb-3">
          <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter ticker, company, year..."
            className="w-full bg-slate-900/80 border border-slate-700/60 rounded-xl pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-emerald-500"
          />
        </div>

        <div className="overflow-y-auto space-y-1.5 pr-1 flex-1">
          {filteredCalls.map((c) => {
            const active = c.event_id === call.event_id;
            const posMove = c.car_m1_p1_pct >= 0;
            return (
              <button
                key={c.event_id}
                onClick={() => setSelectedId(c.event_id)}
                className={`w-full text-left p-2.5 rounded-xl border transition-all ${
                  active
                    ? "bg-emerald-500/12 border-emerald-500/50 shadow-sm"
                    : "bg-slate-900/40 border-slate-800/70 hover:bg-slate-800/50 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-bold text-sm text-white">{c.ticker}</span>
                    <span className="text-[11px] text-slate-400">{c.date}</span>
                    {c.is_showcase && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        Featured
                      </span>
                    )}
                  </div>
                  <span
                    className={`font-mono text-xs font-semibold ${
                      posMove ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {posMove ? "+" : ""}
                    {c.car_m1_p1_pct.toFixed(1)}%
                  </span>
                </div>
                <div className="text-xs text-slate-400 truncate mt-0.5">{c.company}</div>
                <div className="flex items-center gap-3 mt-1.5 text-[10px] font-mono text-slate-500">
                  <span>Shift: {c.tone_shift >= 0 ? "+" : ""}{c.tone_shift.toFixed(2)}</span>
                  <span>{c.turns.length} turns</span>
                  <span className="text-emerald-400/80">+{c.bullish_catalysts}</span>
                  <span className="text-rose-400/80">−{c.bearish_catalysts}</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right panel: Animated SVG Waveform + Live Transcript Replay */}
      <div className="lg:col-span-8 glass-card rounded-2xl p-5 flex flex-col justify-between">
        <div>
          {/* Header KPI row */}
          <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
            <div>
              <div className="flex items-center gap-2.5">
                <span className="font-mono text-xl font-extrabold text-white">{call.ticker}</span>
                <span className="text-sm text-slate-300 font-medium">{call.company}</span>
                <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                  {call.subsector_label}
                </span>
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Earnings Call: <span className="font-mono text-slate-200">{call.date}</span> · {turns.length} FinBERT-scored speaker turns
              </div>
            </div>

            <div className="flex items-center gap-2">
              <div className="px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-right">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">CAR [-1,+1]</div>
                <div className={`font-mono text-sm font-bold ${call.car_m1_p1_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  {call.car_m1_p1_pct >= 0 ? "+" : ""}{call.car_m1_p1_pct.toFixed(2)}%
                </div>
              </div>
              <div className="px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-right">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">Drift [+1,+20]</div>
                <div className={`font-mono text-sm font-bold ${(call.car_p1_p20_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  {call.car_p1_p20_pct != null ? `${call.car_p1_p20_pct >= 0 ? "+" : ""}${call.car_p1_p20_pct.toFixed(2)}%` : "n/a"}
                </div>
              </div>
              <div className="px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-right">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">Tone Shift</div>
                <div className={`font-mono text-sm font-bold ${call.tone_shift >= 0 ? "text-sky-400" : "text-amber-400"}`}>
                  {call.tone_shift >= 0 ? "+" : ""}{call.tone_shift.toFixed(3)}
                </div>
              </div>
            </div>
          </div>

          {/* Animated SVG Sentiment Heartbeat */}
          <div className="relative rounded-xl bg-[#070B12] border border-slate-800/80 p-2 overflow-hidden">
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto select-none">
              <defs>
                <linearGradient id="waveArea" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#10B981" stopOpacity="0.32" />
                  <stop offset="50%" stopColor="#38BDF8" stopOpacity="0.06" />
                  <stop offset="100%" stopColor="#F43F5E" stopOpacity="0.32" />
                </linearGradient>
              </defs>

              {/* Prepared region tint */}
              {qaSplitIdx > 0 && (
                <rect x={padL} y={padT} width={Math.max(0, splitX - padL)} height={plotH} fill="#38BDF8" fillOpacity={0.05} />
              )}

              {/* Horizontal gridlines */}
              {[-0.8, -0.4, 0, 0.4, 0.8].map((tick) => (
                <g key={tick}>
                  <line
                    x1={padL}
                    x2={W - padR}
                    y1={yFor(tick)}
                    y2={yFor(tick)}
                    stroke={tick === 0 ? "#475569" : "#1E293B"}
                    strokeWidth={tick === 0 ? 1.1 : 0.7}
                    strokeDasharray={tick === 0 ? undefined : "3 4"}
                  />
                  <text x={padL - 8} y={yFor(tick) + 3.5} textAnchor="end" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono">
                    {tick > 0 ? `+${tick.toFixed(1)}` : tick.toFixed(1)}
                  </text>
                </g>
              ))}

              {/* Q&A boundary divider */}
              {qaSplitIdx > 0 && (
                <g>
                  <line x1={splitX} x2={splitX} y1={padT} y2={H - padB} stroke="#F59E0B" strokeWidth={1.3} strokeDasharray="4 4" />
                  <text x={padL + (splitX - padL) / 2} y={padT + 12} textAnchor="middle" fill="#38BDF8" fontSize="9.5" fontWeight="700">
                    PREPARED
                  </text>
                  <text x={splitX + (W - padR - splitX) / 2} y={padT + 12} textAnchor="middle" fill="#F59E0B" fontSize="9.5" fontWeight="700">
                    Q&A SESSION
                  </text>
                </g>
              )}

              {/* Ghost full trajectory */}
              <path d={fullGhostPath} fill="none" stroke="#1E293B" strokeWidth={1.5} />

              {/* Revealed gradient fill + glowing curve */}
              {areaPath && <path d={areaPath} fill="url(#waveArea)" />}
              <path d={smoothPath} fill="none" stroke="#F8FAFC" strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round" />

              {/* Turn dots clickable */}
              {visibleTurns.map((t, i) => {
                const cx = xFor(i);
                const cy = yFor(t.polarity);
                const fill = t.role === "analyst" ? "#38BDF8" : t.role === "management" ? "#34D399" : "#94A3B8";
                const hasCat = t.catalysts.length > 0;
                return (
                  <g key={t.idx} className="cursor-pointer" onClick={() => { setActiveIdx(i); setIsPlaying(false); }}>
                    {hasCat && <circle cx={cx} cy={cy} r={7.5} fill="none" stroke="#F59E0B" strokeWidth={1.4} opacity={0.9} />}
                    <circle cx={cx} cy={cy} r={i === activeIdx ? 5.2 : 3.1} fill={fill} stroke="#080C14" strokeWidth={0.9} />
                  </g>
                );
              })}

              {/* Active pulsing playhead */}
              {currentTurn && (
                <g>
                  <line
                    x1={xFor(activeIdx)}
                    x2={xFor(activeIdx)}
                    y1={padT}
                    y2={H - padB}
                    stroke="#10B981"
                    strokeOpacity={0.35}
                    strokeWidth={1.2}
                  />
                  <circle cx={xFor(activeIdx)} cy={yFor(currentTurn.polarity)} r={12} fill="#10B981" fillOpacity={0.22} />
                </g>
              )}
            </svg>
          </div>

          {/* Playback Controls + Scrubber */}
          <div className="flex flex-wrap items-center gap-3 mt-3">
            <button
              onClick={() => {
                if (activeIdx >= turns.length - 1) setActiveIdx(0);
                setIsPlaying((p) => !p);
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs transition-colors cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? "Pause" : "Replay Call"}
            </button>
            <button
              onClick={() => { setActiveIdx(0); setIsPlaying(true); }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>

            <input
              type="range"
              min={0}
              max={Math.max(0, turns.length - 1)}
              value={activeIdx}
              onChange={(e) => { setActiveIdx(Number(e.target.value)); setIsPlaying(false); }}
              className="flex-1 accent-emerald-400 cursor-pointer"
            />

            <div className="flex items-center gap-1 text-[11px] font-mono text-slate-400">
              {[340, 210, 110].map((ms, idx) => (
                <button
                  key={ms}
                  onClick={() => setSpeedMs(ms)}
                  className={`px-2 py-0.5 rounded-md border cursor-pointer ${
                    speedMs === ms ? "bg-slate-700 text-white border-slate-500" : "border-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {idx === 0 ? "0.6x" : idx === 1 ? "1x" : "2x"}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Live Synchronized Speaker Turn Card */}
        <AnimatePresence mode="wait">
          {currentTurn && (
            <motion.div
              key={`${call.event_id}-${currentTurn.idx}`}
              initial={{ opacity: 0.4, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0.4, y: -4 }}
              transition={{ duration: 0.14 }}
              className="mt-4 rounded-xl bg-slate-900/80 border border-slate-700/70 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] text-slate-400">
                    TURN {currentTurn.idx + 1}/{turns.length}
                  </span>
                  <span
                    className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                      currentTurn.role === "analyst"
                        ? "bg-sky-500/15 text-sky-300 border-sky-500/40"
                        : "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                    }`}
                  >
                    {currentTurn.role.toUpperCase()}
                  </span>
                  <span className="text-sm font-semibold text-white">{currentTurn.speaker}</span>
                  <span className="text-[11px] text-slate-500">({currentTurn.section})</span>
                </div>

                <div className="flex items-center gap-2 font-mono text-xs">
                  <span className="text-slate-400">Polarity:</span>
                  <span className={currentTurn.polarity >= 0 ? "text-emerald-400 font-bold" : "text-rose-400 font-bold"}>
                    {currentTurn.polarity >= 0 ? "+" : ""}{currentTurn.polarity.toFixed(3)}
                  </span>
                  <span className="text-slate-600">|</span>
                  <span className="text-emerald-400/80">P+ {(currentTurn.p_pos * 100).toFixed(0)}%</span>
                  <span className="text-rose-400/80">P− {(currentTurn.p_neg * 100).toFixed(0)}%</span>
                </div>
              </div>

              <p className="text-xs leading-relaxed text-slate-300 italic">“{currentTurn.snippet}…”</p>

              {currentTurn.catalysts.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 mt-2.5">
                  <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                  {currentTurn.catalysts.map((cat) => {
                    const meta = CATALYST_LABELS[cat] ?? { label: cat.replace(/_/g, " "), tone: "bull" };
                    return (
                      <span
                        key={cat}
                        className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border ${
                          meta.tone === "bull"
                            ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                            : "bg-rose-500/15 text-rose-300 border-rose-500/40"
                        }`}
                      >
                        {meta.label}
                      </span>
                    );
                  })}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
};
