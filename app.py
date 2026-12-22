"""Modern Plotly-powered Streamlit dashboard for Biotech Earnings NLP v2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

st.set_page_config(
    page_title="Biotech Earnings NLP · Signal Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "bg": "#080C14",
    "surface": "#0F1623",
    "border": "#1E293B",
    "emerald": "#10B981",
    "rose": "#F43F5E",
    "sky": "#38BDF8",
    "amber": "#F59E0B",
    "violet": "#A78BFA",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}

SUBSECTOR_COLORS = {
    "biopharma": PALETTE["emerald"],
    "medtech": PALETTE["sky"],
    "tools": PALETTE["violet"],
    "services": PALETTE["amber"],
}


@st.cache_data
def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_datasets(config: dict):
    events = pd.read_parquet(config.get("events_with_features_path", "data_processed/events_with_features.parquet"))
    events["earnings_date"] = pd.to_datetime(events["earnings_date"], errors="coerce")
    car_panel_path = Path(config.get("car_panel_path", "data_processed/event_car_panel.parquet"))
    car_panel = pd.read_parquet(car_panel_path) if car_panel_path.exists() else pd.DataFrame()
    traj_path = Path(config.get("trajectories_path", "data_processed/call_trajectories.parquet"))
    trajectories = pd.read_parquet(traj_path) if traj_path.exists() else pd.DataFrame()
    return events, car_panel, trajectories


def _plotly_layout(title: str = "", height: int = 380) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=14, color=PALETTE["text"])),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=46, b=40),
        xaxis=dict(gridcolor="#1B2538", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#1B2538", zerolinecolor="#334155"),
        legend=dict(bgcolor="rgba(15,22,35,0.8)", bordercolor=PALETTE["border"], borderwidth=1),
    )


def main() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #080C14; color: #F1F5F9; }
        div[data-testid="stMetric"] {
            background: #0F1623;
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 14px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    config = load_config(Path("config/config.yaml"))
    events, car_panel, trajectories = load_datasets(config)

    st.title("Biotech Earnings NLP · Signal & Event-Study Studio (v2)")
    st.caption(
        "Turn-by-turn full-softmax FinBERT polarity, directional FDA/clinical catalyst extraction, and trading-day market-model event studies across S&P 500 Health Care."
    )

    # Sidebar filters
    st.sidebar.header("Universe Filters")
    subsectors = sorted(events["subsector_label"].dropna().unique().tolist()) if "subsector_label" in events.columns else []
    sel_subs = st.sidebar.multiselect("GICS Subsector", subsectors, default=subsectors)
    filtered = events[events["subsector_label"].isin(sel_subs)] if sel_subs else events.copy()

    tickers = sorted(filtered["ticker"].dropna().unique().tolist())
    sel_tickers = st.sidebar.multiselect("Tickers (optional)", tickers, default=[])
    if sel_tickers:
        filtered = filtered[filtered["ticker"].isin(sel_tickers)]

    dmin, dmax = events["earnings_date"].min().date(), events["earnings_date"].max().date()
    drange = st.sidebar.date_input("Earnings Date Range", (dmin, dmax))
    if isinstance(drange, tuple) and len(drange) == 2:
        filtered = filtered[
            (filtered["earnings_date"].dt.date >= drange[0]) & (filtered["earnings_date"].dt.date <= drange[1])
        ]

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Calls", f"{len(filtered):,}")
    c2.metric("Mean Q&A Polarity", f"{filtered['qa_sent_score'].mean():+.3f}")
    c3.metric("Mean Tone Shift", f"{filtered['tone_shift'].mean():+.3f}")
    c4.metric(
        "Median |CAR[-1,+1]|",
        f"{filtered['car_m1_p1'].abs().median() * 100:.2f}%" if "car_m1_p1" in filtered.columns else "n/a",
    )

    tab_wave, tab_car, tab_catalysts, tab_models = st.tabs(
        ["Call Waveform Explorer", "Event-Study CAR[-5,+20]", "Catalysts & Regimes", "Walk-Forward ML & Backtest"]
    )

    with tab_wave:
        if filtered.empty:
            st.warning("No calls match your current filters.")
        else:
            sorted_f = filtered.sort_values("earnings_date", ascending=False).copy()
            sorted_f["label"] = (
                sorted_f["ticker"]
                + " | "
                + sorted_f["earnings_date"].dt.strftime("%Y-%m-%d")
                + " | "
                + sorted_f["company"].fillna("")
            )
            chosen_lbl = st.selectbox("Select an Earnings Call", sorted_f["label"].tolist())
            row = sorted_f[sorted_f["label"] == chosen_lbl].iloc[0]
            eid = row.get("event_id", "")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("CAR [-1, +1]", f"{row.get('car_m1_p1', np.nan)*100:+.2f}%" if pd.notna(row.get("car_m1_p1")) else "n/a")
            m2.metric("Drift [+1, +20]", f"{row.get('car_p1_p20', np.nan)*100:+.2f}%" if pd.notna(row.get("car_p1_p20")) else "n/a")
            m3.metric("Tone Shift (Q&A−Prep)", f"{row.get('tone_shift', np.nan):+.3f}")
            m4.metric("Q&A Tone Surprise (4Q)", f"{row.get('qa_tone_surprise_4q', np.nan):+.3f}" if pd.notna(row.get("qa_tone_surprise_4q")) else "n/a")

            if not trajectories.empty and eid:
                tr = trajectories[trajectories["event_id"] == eid].sort_values("turn_idx").reset_index(drop=True)
                if not tr.empty:
                    tr["smooth"] = tr["polarity"].rolling(5, min_periods=1, center=True).mean()
                    fig = go.Figure()
                    qa_idx = tr.index[tr["section"] == "qa"].tolist()
                    if qa_idx:
                        fig.add_vline(x=qa_idx[0] - 0.5, line_dash="dash", line_color=PALETTE["amber"], annotation_text="Q&A Start")
                    fig.add_hline(y=0, line_color="#475569", line_width=1)
                    fig.add_trace(
                        go.Scatter(
                            x=tr.index,
                            y=tr["smooth"],
                            mode="lines",
                            name="5-Turn Smooth Polarity",
                            line=dict(color="#F8FAFC", width=2.5),
                        )
                    )
                    for role, col in [("management", PALETTE["emerald"]), ("analyst", PALETTE["sky"])]:
                        sub_r = tr[tr["speaker_role"] == role]
                        fig.add_trace(
                            go.Scatter(
                                x=sub_r.index,
                                y=sub_r["polarity"],
                                mode="markers",
                                name=role.title(),
                                marker=dict(size=8, color=col, line=dict(width=1, color=PALETTE["bg"])),
                                customdata=np.stack([sub_r["speaker_name"], sub_r["catalysts"], sub_r["snippet"]], axis=-1),
                                hovertemplate="<b>%{customdata[0]}</b><br>Polarity: %{y:+.3f}<br>Catalysts: %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
                            )
                        )
                    fig.update_layout(**_plotly_layout(f"{row['ticker']} Turn-by-Turn FinBERT Polarity Waveform ({len(tr)} turns)", height=400))
                    fig.update_yaxes(range=[-1.05, 1.05], title="FinBERT Polarity")
                    fig.update_xaxes(title="Speaker Turn Index")
                    st.plotly_chart(fig, use_container_width=True)

            col_p, col_q = st.columns(2)
            with col_p:
                with st.expander("Prepared Remarks"):
                    st.write(row.get("prepared_text", "")[:8000])
            with col_q:
                with st.expander("Unscripted Q&A"):
                    st.write(row.get("qa_text", "")[:8000])

    with tab_car:
        if not car_panel.empty and not filtered.empty:
            sig = st.selectbox(
                "Stratify Event-Study CAR by Signal",
                ["qa_tone_surprise_4q", "qa_sent_score", "tone_shift", "analyst_q_polarity", "qa_tail_neg_p10", "net_catalyst_rate"],
            )
            sub_ev = filtered.dropna(subset=[sig, "event_id"]).copy()
            q75, q25 = sub_ev[sig].quantile(0.75), sub_ev[sig].quantile(0.25)
            sub_ev["Quartile"] = np.where(sub_ev[sig] >= q75, "Top Quartile", np.where(sub_ev[sig] <= q25, "Bottom Quartile", "Middle 50%"))
            merged = car_panel.merge(sub_ev[["event_id", "Quartile"]], on="event_id", how="inner")
            agg = merged.groupby(["Quartile", "rel_day"])["car_mm"].mean().reset_index()
            agg["car_pct"] = agg["car_mm"] * 100.0

            fig = px.line(
                agg,
                x="rel_day",
                y="car_pct",
                color="Quartile",
                color_discrete_map={"Top Quartile": PALETTE["emerald"], "Middle 50%": PALETTE["muted"], "Bottom Quartile": PALETTE["rose"]},
            )
            fig.add_vrect(x0=-1, x1=1, fillcolor=PALETTE["sky"], opacity=0.08, line_width=0)
            fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["sky"])
            fig.add_hline(y=0, line_color="#475569")
            fig.update_layout(**_plotly_layout(f"Market-Model CAR[-5, +20] by {sig}", height=430))
            fig.update_yaxes(title="Cumulative Abnormal Return (%)")
            fig.update_xaxes(title="Trading Days Relative to Earnings Call")
            st.plotly_chart(fig, use_container_width=True)

    with tab_catalysts:
        if not filtered.empty:
            q_df = filtered.copy()
            q_df["qtr"] = q_df["earnings_date"].dt.to_period("Q").astype(str)
            q_agg = q_df.groupby("qtr").agg(
                qa_polarity=("qa_sent_score", "mean"),
                risk_1k=("qa_risk_rate", lambda s: s.mean() * 1000.0),
            ).reset_index()
            fig = px.line(q_agg, x="qtr", y="qa_polarity", markers=True, color_discrete_sequence=[PALETTE["emerald"]])
            fig.update_layout(**_plotly_layout("Quarterly Health Care Q&A Polarity Regime Timeline", height=370))
            st.plotly_chart(fig, use_container_width=True)

    with tab_models:
        wf_path = Path("data_processed/walkforward_model_summary.csv")
        if wf_path.exists():
            st.subheader("Expanding-Window Walk-Forward Model Summary (2017–2025 OOS)")
            st.dataframe(pd.read_csv(wf_path), use_container_width=True)
        bt_path = Path("data_processed/backtest_pead20_ridge.parquet")
        if bt_path.exists():
            bt = pd.read_parquet(bt_path).sort_values("earnings_date")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bt["earnings_date"], y=bt["cum_gross"] * 100, name="Gross Spread", line=dict(color=PALETTE["sky"], dash="dash")))
            fig.add_trace(go.Scatter(x=bt["earnings_date"], y=bt["cum_net"] * 100, name="Net Spread (10 bps RT)", line=dict(color=PALETTE["emerald"], width=2.5)))
            fig.update_layout(**_plotly_layout("Out-of-Sample Long Q5 / Short Q1 Post-Earnings Drift (+20d)", height=380))
            fig.update_yaxes(title="Cumulative Return (%)")
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
