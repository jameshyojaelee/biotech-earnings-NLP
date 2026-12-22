"""Render cinematic 30fps MP4 & palette-optimized GitHub GIF animations.

Produces 4 rich, data-driven editorial motion graphics:
1. event_study_car_evolution — animated CAR[-5..+20] divergence by Q&A Tone Surprise
2. biotech_regime_timeline   — animated 2014–2025 Biotech & Health Care sentiment timeline
3. call_sentiment_waveform   — live turn-by-turn FinBERT ECG replay of an iconic biotech call
4. walkforward_alpha_backtest — animated OOS Long-Short equity curve + rolling metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from .plots import _compute_car_curves_by_group, pick_showcase_biotech_call
from .theme import PALETTE, add_figure_header, apply_editorial_theme, style_axes


def _ease_out_cubic(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def _render_frames_to_mp4_and_gif(
    fig: plt.Figure,
    draw_frame: Callable[[int, int], None],
    n_frames: int,
    fps: int,
    out_stem: Path,
    gif_width: int = 960,
    gif_fps: int = 20,
) -> None:
    """Pipe RGB frames straight into ffmpeg H.264 MP4, then convert to crisp 2-pass palettegen GIF."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")

    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    # Ensure even pixel dimensions for H.264 yuv420p
    pad_w = width % 2
    pad_h = height % 2

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgba",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        f"pad={width + pad_w}:{height + pad_h}:0:0:color=0x080C14",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        for f_idx in range(n_frames):
            draw_frame(f_idx, n_frames)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()

    # High-quality 2-pass palettegen GIF for smooth GitHub README playback
    palette_filter = (
        f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4_path), "-vf", palette_filter, "-loop", "0", str(gif_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    plt.close(fig)
    print(f"  Rendered {mp4_path.name} ({mp4_path.stat().st_size/1e6:.2f} MB) + {gif_path.name} ({gif_path.stat().st_size/1e6:.2f} MB)")


def animate_event_study_car(events: pd.DataFrame, car_panel: pd.DataFrame, out_stem: Path) -> None:
    """Animation 1: Smooth day-by-day CAR[-5..+20] divergence between Top & Bottom Tone Surprise quartiles."""
    apply_editorial_theme()
    curves = _compute_car_curves_by_group(events, car_panel, signal_col="qa_tone_surprise_4q", subsector="all")
    days = np.arange(-5, 21, dtype=float)
    # Upsample smoothly with cubic-like linear interpolation for silky 30fps sweep
    dense_days = np.linspace(-5.0, 20.0, 151)

    def _interp(grp_name: str):
        g = curves[curves["group"] == grp_name].sort_values("rel_day")
        d = g["rel_day"].to_numpy(dtype=float)
        return (
            np.interp(dense_days, d, g["mean"].to_numpy() * 100.0),
            np.interp(dense_days, d, g["ci_lo"].to_numpy() * 100.0),
            np.interp(dense_days, d, g["ci_hi"].to_numpy() * 100.0),
        )

    hi_m, hi_lo, hi_hi = _interp("Top Quartile (Bullish Tone)")
    mid_m, _, _ = _interp("Middle 50%")
    lo_m, lo_lo, lo_hi = _interp("Bottom Quartile (Bearish Tone)")

    ymin = min(lo_lo.min(), hi_lo.min()) - 0.55
    ymax = max(lo_hi.max(), hi_hi.max()) + 0.75

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=130)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.14)
    add_figure_header(
        fig,
        "Animated Event-Study: How Q&A Tone Surprise Drives Abnormal Returns",
        "Market-model Cumulative Abnormal Return (CAR) sweeping from t = −5 to t = +20 trading days (95% bootstrap CI)",
    )

    n_sweep = 110
    n_hold = 40
    n_total = n_sweep + n_hold

    def draw(frame: int, total: int) -> None:
        ax.clear()
        style_axes(ax, "both")
        prog = _ease_out_cubic(min(frame / max(n_sweep - 1, 1), 1.0))
        k = max(2, int(round(prog * (len(dense_days) - 1))) + 1)
        xs = dense_days[:k]
        cur_day = xs[-1]

        ax.axvspan(-1, 1, color=PALETTE["sky"], alpha=0.09, zorder=0)
        ax.axvline(0, color=PALETTE["sky"], ls="--", lw=1.1, alpha=0.7)
        ax.axhline(0, color=PALETTE["slate_line"], lw=0.9)

        # Bands and glowing curves
        ax.fill_between(xs, hi_lo[:k], hi_hi[:k], color=PALETTE["emerald"], alpha=0.18, lw=0)
        ax.fill_between(xs, lo_lo[:k], lo_hi[:k], color=PALETTE["rose"], alpha=0.18, lw=0)
        ax.plot(xs, mid_m[:k], color=PALETTE["text_muted"], ls="--", lw=1.4, alpha=0.7, label="Middle 50%")
        ax.plot(xs, hi_m[:k], color=PALETTE["emerald"], lw=2.8, label="Top Quartile (Bullish Q&A Surprise)")
        ax.plot(xs, lo_m[:k], color=PALETTE["rose"], lw=2.8, label="Bottom Quartile (Bearish Q&A Surprise)")

        # Animated leading pulse dots
        ax.scatter([cur_day], [hi_m[k - 1]], s=110, color=PALETTE["emerald"], alpha=0.28, zorder=5)
        ax.scatter([cur_day], [hi_m[k - 1]], s=36, color=PALETTE["emerald_soft"], edgecolors=PALETTE["text"], lw=0.8, zorder=6)
        ax.scatter([cur_day], [lo_m[k - 1]], s=110, color=PALETTE["rose"], alpha=0.28, zorder=5)
        ax.scatter([cur_day], [lo_m[k - 1]], s=36, color=PALETTE["rose_soft"], edgecolors=PALETTE["text"], lw=0.8, zorder=6)

        # Live HUD readout
        spread = hi_m[k - 1] - lo_m[k - 1]
        day_lbl = f"t = {cur_day:+.1f}d" if abs(cur_day - round(cur_day)) > 0.08 else f"t = {int(round(cur_day)):+d}d"
        phase = "PRE-EVENT" if cur_day < -1 else ("EARNINGS WINDOW" if cur_day <= 1 else "POST-EARNINGS DRIFT")
        phase_col = PALETTE["text_muted"] if cur_day < -1 else (PALETTE["sky"] if cur_day <= 1 else PALETTE["emerald_soft"])

        hud = f"{phase}  ({day_lbl})\nTop Q4: {hi_m[k-1]:+.2f}%  |  Bot Q1: {lo_m[k-1]:+.2f}%\nLong–Short Spread: {spread:+.2f}%"
        ax.text(
            0.98,
            0.95,
            hud,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["surface_alt"], edgecolor=phase_col, lw=1.1),
        )

        ax.set_xlim(-5.2, 20.8)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks([-5, -1, 0, 1, 5, 10, 15, 20])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f}%"))
        ax.set_xlabel("Trading Days Relative to Earnings Call")
        ax.set_ylabel("Cumulative Abnormal Return (CAR)")
        ax.legend(loc="upper left", frameon=True)

    _render_frames_to_mp4_and_gif(fig, draw, n_frames=n_total, fps=30, out_stem=out_stem)


def animate_biotech_regime_timeline(events: pd.DataFrame, out_stem: Path) -> None:
    """Animation 2: 12-year quarterly sentiment & regulatory risk sweep across Biotech macro regimes (2014–2025)."""
    apply_editorial_theme()
    df = events.copy()
    df["earnings_date"] = pd.to_datetime(df["earnings_date"], errors="coerce")
    df = df[(df["earnings_date"] >= "2014-01-01") & (df["earnings_date"] <= "2024-12-31")].copy()
    df["qtr"] = df["earnings_date"].dt.to_period("Q").dt.to_timestamp()

    q_all = df.groupby("qtr").agg(
        qa_pol=("qa_sent_score", "mean"),
        prep_pol=("prep_sent_score", "mean"),
        risk=("qa_risk_rate", lambda s: s.mean() * 1000),
        n_calls=("ticker", "count"),
    ).reset_index().sort_values("qtr")

    q_bio = (
        df[df["subsector"] == "biopharma"]
        .groupby("qtr")["qa_sent_score"]
        .mean()
        .reindex(q_all["qtr"])
        .interpolate()
        .bfill()
        .ffill()
        .to_numpy()
    )
    dates = q_all["qtr"].to_numpy()
    x_num = np.arange(len(dates), dtype=float)
    qa_all = q_all["qa_pol"].to_numpy()
    risk_all = q_all["risk"].to_numpy()

    # Smooth 3-quarter EMA for clean visual readability
    qa_s = pd.Series(qa_all).ewm(span=3).mean().to_numpy()
    bio_s = pd.Series(q_bio).ewm(span=3).mean().to_numpy()
    risk_s = pd.Series(risk_all).ewm(span=3).mean().to_numpy()

    dense_x = np.linspace(0, len(x_num) - 1, 140)
    d_qa = np.interp(dense_x, x_num, qa_s)
    d_bio = np.interp(dense_x, x_num, bio_s)
    d_risk = np.interp(dense_x, x_num, risk_s)

    # Locate key regime indices
    q_labels = [pd.Timestamp(d).strftime("%Y Q") + str((pd.Timestamp(d).month - 1) // 3 + 1) for d in dates]
    year_ticks = [i for i, d in enumerate(dates) if pd.Timestamp(d).month == 1]
    year_lbls = [str(pd.Timestamp(dates[i]).year) for i in year_ticks]

    regimes = [
        (24, 29, "COVID Vaccine\nBoom", PALETTE["emerald"]),
        (32, 36, "Rate-Hike\nBiotech Winter", PALETTE["rose"]),
        (37, 43, "GLP-1 / Obesity\nSurge", PALETTE["sky"]),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.8, 6.2), dpi=130, gridspec_kw={"height_ratios": [2.4, 1.1]}, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.12, hspace=0.12)
    add_figure_header(
        fig,
        "11 Years of Health Care & Biotech Earnings Tone (2014–2024)",
        "Quarterly FinBERT Q&A Polarity (Biopharma vs. Broad Health Care) and Regulatory/Clinical Risk Density",
    )

    n_sweep = 115
    n_hold = 35

    def draw(frame: int, total: int) -> None:
        ax1.clear()
        ax2.clear()
        style_axes(ax1, "y")
        style_axes(ax2, "y")

        prog = _ease_out_cubic(min(frame / max(n_sweep - 1, 1), 1.0))
        k = max(2, int(round(prog * (len(dense_x) - 1))) + 1)
        xs = dense_x[:k]
        cur_x = xs[-1]

        for r_s, r_e, r_lbl, r_col in regimes:
            if cur_x >= r_s:
                hi_r = min(cur_x, r_e)
                ax1.axvspan(r_s, hi_r, color=r_col, alpha=0.10, zorder=0)
                ax2.axvspan(r_s, hi_r, color=r_col, alpha=0.08, zorder=0)
                if cur_x >= (r_s + r_e) * 0.45:
                    ax1.text((r_s + r_e) / 2, float(max(d_bio.max(), d_qa.max())) + 0.025, r_lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=r_col)

        ax1.plot(xs, d_qa[:k], color=PALETTE["sky"], lw=2.0, alpha=0.85, label="All Health Care Q&A")
        ax1.plot(xs, d_bio[:k], color=PALETTE["emerald"], lw=2.6, label="Biotech & Biopharma Q&A")
        ax1.fill_between(xs, d_qa[:k], d_bio[:k], color=PALETTE["emerald"], alpha=0.12)
        ax1.scatter([cur_x], [d_bio[k - 1]], s=90, color=PALETTE["emerald"], alpha=0.3)
        ax1.scatter([cur_x], [d_bio[k - 1]], s=32, color=PALETTE["emerald_soft"], edgecolors=PALETTE["text"], lw=0.7, zorder=5)

        q_idx = min(int(round(cur_x)), len(q_labels) - 1)
        ax1.text(
            0.98,
            0.10,
            f"Quarter: {q_labels[q_idx]}\nBiopharma Tone: {d_bio[k-1]:+.3f}\nRisk Density: {d_risk[k-1]:.2f} / 1k words",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["surface_alt"], edgecolor=PALETTE["border"], lw=0.9),
        )
        ax1.set_ylim(min(d_bio.min(), d_qa.min()) - 0.04, max(d_bio.max(), d_qa.max()) + 0.09)
        ax1.set_ylabel("Q&A Polarity")
        ax1.legend(loc="upper left", ncol=2)

        ax2.fill_between(xs, 0, d_risk[:k], color=PALETTE["amber"], alpha=0.25)
        ax2.plot(xs, d_risk[:k], color=PALETTE["amber"], lw=2.0)
        ax2.scatter([cur_x], [d_risk[k - 1]], s=30, color=PALETTE["amber"], edgecolors=PALETTE["text"], lw=0.7)
        ax2.set_ylim(0, d_risk.max() * 1.25)
        ax2.set_xlim(-0.5, len(x_num) - 0.3)
        ax2.set_xticks(year_ticks)
        ax2.set_xticklabels(year_lbls)
        ax2.set_ylabel("Risk / 1k w")
        ax2.set_xlabel("Earnings Quarter")

    _render_frames_to_mp4_and_gif(fig, draw, n_frames=n_sweep + n_hold, fps=30, out_stem=out_stem)


def animate_call_waveform(events: pd.DataFrame, trajectories: pd.DataFrame, out_stem: Path, event_id: Optional[str] = None) -> None:
    """Animation 3: Live turn-by-turn FinBERT sentiment waveform sweeping across an iconic biotech call."""
    apply_editorial_theme()
    eid = event_id or pick_showcase_biotech_call(events, trajectories)
    ev = events[events["event_id"] == eid].iloc[0]
    tr = trajectories[trajectories["event_id"] == eid].sort_values("turn_idx").reset_index(drop=True)

    x_turns = np.arange(len(tr), dtype=float)
    pol = tr["polarity"].to_numpy(dtype=float)
    smooth = pd.Series(pol).rolling(5, min_periods=1, center=True).mean().to_numpy()
    qa_starts = tr.index[tr["section"] == "qa"].tolist()
    qa_split_x = qa_starts[0] - 0.5 if qa_starts else len(tr) * 0.35

    dt_str = pd.Timestamp(ev["earnings_date"]).strftime("%b %d, %Y")
    car1 = ev.get("car_m1_p1", np.nan) * 100.0
    role_colors = {"management": PALETTE["emerald_soft"], "analyst": PALETTE["sky"], "other": PALETTE["text_muted"]}

    fig, ax = plt.subplots(figsize=(10.8, 5.8), dpi=130)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.20)
    add_figure_header(
        fig,
        f"Live Earnings Call Sentiment Replay: {ev['ticker']} ({dt_str})",
        f"Turn-by-turn FinBERT polarity waveform · Announcement CAR[-1,+1]: {car1:+.2f}% · {len(tr)} turns",
    )

    n_sweep = 120
    n_hold = 30

    def draw(frame: int, total: int) -> None:
        ax.clear()
        style_axes(ax, "y")

        prog = min(frame / max(n_sweep - 1, 1), 1.0)
        cur_idx = min(int(prog * (len(tr) - 1)), len(tr) - 1)
        k = cur_idx + 1

        ax.axvspan(-0.5, qa_split_x, color=PALETTE["sky"], alpha=0.06, zorder=0)
        ax.axvline(qa_split_x, color=PALETTE["amber"], ls="--", lw=1.3)
        ax.axhline(0, color=PALETTE["slate_line"], lw=0.9)

        xs = x_turns[:k]
        sm = smooth[:k]
        ax.fill_between(xs, 0, sm, where=(sm >= 0), interpolate=True, color=PALETTE["emerald"], alpha=0.22)
        ax.fill_between(xs, 0, sm, where=(sm < 0), interpolate=True, color=PALETTE["rose"], alpha=0.24)
        ax.plot(xs, sm, color=PALETTE["text"], lw=2.3, zorder=4)

        sub_tr = tr.iloc[:k]
        for role, lbl in [("management", "Management"), ("analyst", "Analyst")]:
            m = sub_tr["speaker_role"] == role
            if m.any():
                ax.scatter(xs[m], pol[:k][m], s=34, color=role_colors[role], alpha=0.85, edgecolors=PALETTE["bg"], lw=0.4, label=lbl, zorder=5)

        # Glowing active speaker dot
        row_cur = tr.iloc[cur_idx]
        c_now = role_colors.get(row_cur["speaker_role"], PALETTE["text"])
        ax.scatter([cur_idx], [pol[cur_idx]], s=160, color=c_now, alpha=0.28, zorder=6)
        ax.scatter([cur_idx], [pol[cur_idx]], s=55, color=c_now, edgecolors=PALETTE["text"], lw=1.0, zorder=7)

        # Catalyst pulse markers encountered so far
        cat_so_far = sub_tr[sub_tr["catalysts"].fillna("") != ""]
        if not cat_so_far.empty:
            ax.scatter(
                cat_so_far.index.to_numpy(),
                cat_so_far["polarity"].to_numpy(),
                s=85,
                facecolors="none",
                edgecolors=PALETTE["amber"],
                lw=1.6,
                label="Catalyst Mention",
                zorder=8,
            )

        ax.text(qa_split_x * 0.5, 0.90, "PREPARED", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["sky"])
        ax.text(qa_split_x + (len(tr) - qa_split_x) * 0.5, 0.90, "Q&A SESSION", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["amber"])

        # Live ticker tape of current speaker turn at bottom
        snippet = str(row_cur["snippet"])[:108].strip()
        if len(str(row_cur["snippet"])) > 108:
            snippet += "…"
        cat_badge = f"  |  CATALYST: {row_cur['catalysts'].split(',')[0].replace('_', ' ').upper()}" if row_cur["catalysts"] else ""
        caption = f"Turn {cur_idx+1}/{len(tr)} · [{row_cur['speaker_role'].upper()}] {row_cur['speaker_name'][:26]} · Polarity {pol[cur_idx]:+.2f}{cat_badge}\n\"{snippet}\""
        ax.text(
            0.0,
            -0.21,
            caption,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.3,
            color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["surface_alt"], edgecolor=c_now, lw=0.9),
        )

        ax.set_xlim(-1, len(tr) + 0.5)
        ax.set_ylim(-1.02, 1.02)
        ax.set_ylabel("FinBERT Polarity")
        ax.legend(loc="lower right", ncol=3, fontsize=8.3)

    _render_frames_to_mp4_and_gif(fig, draw, n_frames=n_sweep + n_hold, fps=30, out_stem=out_stem)


def animate_walkforward_backtest(trades_df: pd.DataFrame, bt_stats: dict, out_stem: Path) -> None:
    """Animation 4: Out-of-sample Long-Short Quintile equity curve & drawdown build-up (2017–2025)."""
    apply_editorial_theme()
    df = trades_df.sort_values("earnings_date").reset_index(drop=True)
    dates = pd.to_datetime(df["earnings_date"])
    net = df["cum_net"].to_numpy() * 100.0
    gross = df["cum_gross"].to_numpy() * 100.0
    dd = df["drawdown"].to_numpy() * 100.0
    hits = (df["gross_trade_ret"].to_numpy() > 0).astype(float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.0), dpi=130, gridspec_kw={"height_ratios": [2.7, 1.05]}, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.12, hspace=0.10)
    add_figure_header(
        fig,
        "Walk-Forward Out-of-Sample Event Backtest (Long Q5 / Short Q1)",
        "Strictly causal post-earnings drift CAR[+1, +20] trades entered at t+1 close (2017–2025)",
    )

    n_sweep = 115
    n_hold = 35
    ymin = min(net.min(), gross.min(), -2.0) - 2.0
    ymax = max(net.max(), gross.max(), 4.0) + 3.0
    dd_min = min(dd.min(), -3.0) - 1.5

    def draw(frame: int, total: int) -> None:
        ax1.clear()
        ax2.clear()
        style_axes(ax1, "both")
        style_axes(ax2, "both")

        prog = _ease_out_cubic(min(frame / max(n_sweep - 1, 1), 1.0))
        k = max(2, int(round(prog * (len(df) - 1))) + 1)

        d_sub = dates.iloc[:k]
        g_sub = gross[:k]
        n_sub = net[:k]
        dd_sub = dd[:k]

        ax1.axhline(0, color=PALETTE["slate_line"], lw=0.9)
        ax1.plot(d_sub, g_sub, color=PALETTE["sky"], lw=1.4, ls="--", alpha=0.75, label="Gross Spread")
        ax1.plot(d_sub, n_sub, color=PALETTE["emerald"], lw=2.5, label="Net Spread (10 bps RT)")
        ax1.fill_between(d_sub, 0, n_sub, where=(n_sub >= 0), interpolate=True, color=PALETTE["emerald"], alpha=0.16)
        ax1.fill_between(d_sub, 0, n_sub, where=(n_sub < 0), interpolate=True, color=PALETTE["rose"], alpha=0.16)
        ax1.scatter([d_sub.iloc[-1]], [n_sub[-1]], s=95, color=PALETTE["emerald"], alpha=0.3)
        ax1.scatter([d_sub.iloc[-1]], [n_sub[-1]], s=34, color=PALETTE["emerald_soft"], edgecolors=PALETTE["text"], lw=0.8)

        cur_hit = hits[:k].mean() * 100.0
        cur_dt = d_sub.iloc[-1].strftime("%Y-%m")
        hud = f"Date: {cur_dt}  ·  Trades: {k}\nNet Return: {n_sub[-1]:+.1f}%\nHit Rate: {cur_hit:.1f}%  |  Max DD: {dd_sub.min():.1f}%"
        ax1.text(
            0.98,
            0.08,
            hud,
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["surface_alt"], edgecolor=PALETTE["emerald"], lw=0.9),
        )
        ax1.set_xlim(dates.iloc[0], dates.iloc[-1] + pd.Timedelta(days=60))
        ax1.set_ylim(ymin, ymax)
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
        ax1.set_ylabel("Cumulative Return")
        ax1.legend(loc="upper left")

        ax2.fill_between(d_sub, 0, dd_sub, color=PALETTE["rose"], alpha=0.35)
        ax2.plot(d_sub, dd_sub, color=PALETTE["rose"], lw=1.4)
        ax2.set_ylim(dd_min, 0.5)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax2.set_ylabel("Drawdown")
        ax2.set_xlabel("Out-of-Sample Earnings Date")

    _render_frames_to_mp4_and_gif(fig, draw, n_frames=n_sweep + n_hold, fps=30, out_stem=out_stem)


def generate_all_animations(
    tables_dir: Path = Path("data_processed"),
    anim_dir: Path = Path("assets/animations"),
    showcase_event_id: Optional[str] = None,
) -> None:
    events = pd.read_parquet(tables_dir / "events_with_features.parquet")
    events["earnings_date"] = pd.to_datetime(events["earnings_date"], errors="coerce")
    car_panel = pd.read_parquet(tables_dir / "event_car_panel.parquet")
    trajectories = pd.read_parquet(tables_dir / "call_trajectories.parquet")
    bt_stats = json.loads((tables_dir / "backtest_summary.json").read_text())

    anim_dir.mkdir(parents=True, exist_ok=True)
    print("Rendering 4 studio-grade MP4 + GIF animations...")
    animate_event_study_car(events, car_panel, anim_dir / "event_study_car_evolution")
    animate_biotech_regime_timeline(events, anim_dir / "biotech_regime_timeline")
    animate_call_waveform(events, trajectories, anim_dir / "call_sentiment_waveform", event_id=showcase_event_id)

    bt_path = tables_dir / "backtest_pead20_ridge.parquet"
    if bt_path.exists():
        trades = pd.read_parquet(bt_path)
        animate_walkforward_backtest(trades, bt_stats.get("pead20_ridge", {}), anim_dir / "walkforward_alpha_backtest")
    print(f"All animations saved to {anim_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-dir", default="data_processed")
    parser.add_argument("--anim-dir", default="assets/animations")
    args = parser.parse_args()
    generate_all_animations(Path(args.tables_dir), Path(args.anim_dir))
