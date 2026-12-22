"""Export compact, web-ready JSON datasets for the interactive React dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from ..finance.taxonomy import SUBSECTORS
from .plots import _compute_car_curves_by_group, pick_showcase_biotech_call


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else round(float(obj), 5)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if pd.isna(obj):
        return None
    return obj


def export_web_bundles(
    tables_dir: Path = Path("data_processed"),
    out_dir: Path = Path("web/public/data"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(tables_dir / "events_with_features.parquet")
    events["earnings_date"] = pd.to_datetime(events["earnings_date"], errors="coerce")
    car_panel = pd.read_parquet(tables_dir / "event_car_panel.parquet")
    trajectories = pd.read_parquet(tables_dir / "call_trajectories.parquet")

    wf_summary = pd.read_csv(tables_dir / "walkforward_model_summary.csv")
    imp_df = pd.read_csv(tables_dir / "walkforward_feature_importance.csv")
    screen_df = pd.read_csv(tables_dir / "univariate_signal_screen.csv")
    tail_df = pd.read_csv(tables_dir / "walkforward_tail_risk.csv")
    vif_df = pd.read_csv(tables_dir / "vif_diagnostics.csv")
    ols_contemp = pd.read_csv(tables_dir / "ols_contemp_coeffs.csv")
    bt_stats = json.loads((tables_dir / "backtest_summary.json").read_text())

    # 1. Overview + Methodological Audit (Before vs After)
    legacy_path = tables_dir / "legacy_nlp_snapshot.csv"
    audit = {}
    if legacy_path.exists():
        legacy = pd.read_csv(legacy_path)
        legacy["earnings_date"] = pd.to_datetime(legacy["earnings_date"], errors="coerce")
        merged = events[["ticker", "earnings_date", "qa_sent_score", "qa_tone_surprise_4q", "car_m1_p1"]].merge(
            legacy[["ticker", "earnings_date", "qa_sent_score", "old_prep_len", "old_qa_len"]].rename(
                columns={"qa_sent_score": "old_qa_sent"}
            ),
            on=["ticker", "earnings_date"],
            how="inner",
        ).dropna(subset=["car_m1_p1", "old_qa_sent", "qa_tone_surprise_4q"])

        old_ic = float(stats.spearmanr(merged["old_qa_sent"], merged["car_m1_p1"]).statistic)
        new_ic = float(stats.spearmanr(merged["qa_tone_surprise_4q"], merged["car_m1_p1"]).statistic)
        new_qa_ic = float(stats.spearmanr(merged["qa_sent_score"], merged["car_m1_p1"]).statistic)

        # Decile comparison curves
        deciles = []
        tmp = merged.copy()
        tmp["d_old"] = pd.qcut(tmp["old_qa_sent"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        tmp["d_new"] = pd.qcut(tmp["qa_tone_surprise_4q"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        g_old = tmp.groupby("d_old")["car_m1_p1"].mean()
        g_new = tmp.groupby("d_new")["car_m1_p1"].mean()
        for d in range(1, 11):
            deciles.append({"decile": d, "legacy_pct": float(g_old.loc[d] * 100), "v2_pct": float(g_new.loc[d] * 100)})

        # Distribution histograms (24 bins from -0.9 to +0.9)
        bins = np.linspace(-0.9, 0.9, 25)
        h_old, _ = np.histogram(legacy["qa_sent_score"].dropna(), bins=bins)
        h_new, _ = np.histogram(events["qa_sent_score"].dropna(), bins=bins)
        hist_comp = [
            {"bin": round(float((bins[i] + bins[i + 1]) / 2), 2), "legacy": int(h_old[i]), "v2": int(h_new[i])}
            for i in range(len(h_old))
        ]

        audit = {
            "legacy_valid_split_pct": round(float(((legacy["old_prep_len"] > 500) & (legacy["old_qa_len"] > 500)).mean() * 100), 1),
            "v2_valid_split_pct": round(float(((events["prepared_text"].str.len() > 500) & (events["qa_text"].str.len() > 500)).mean() * 100), 1),
            "legacy_zero_spike_pct": round(float((legacy["qa_sent_score"] == 0).mean() * 100), 1),
            "v2_zero_spike_pct": round(float((events["qa_sent_score"].abs() < 1e-6).mean() * 100), 2),
            "legacy_ic_car1": old_ic,
            "v2_qa_ic_car1": new_qa_ic,
            "v2_surprise_ic_car1": new_ic,
            "legacy_ols_cond_no": "2.78e+14 (Singular!)",
            "v2_max_vif": round(float(vif_df["vif"].max()), 2),
            "deciles": deciles,
            "hist_comparison": hist_comp,
        }

    overview = {
        "n_events": int(len(events)),
        "n_events_with_car": int(events["car_m1_p1"].notna().sum()),
        "n_tickers": int(events["ticker"].nunique()),
        "n_turns_scored": int(len(trajectories)),
        "date_min": events["earnings_date"].min().strftime("%Y-%m-%d"),
        "date_max": events["earnings_date"].max().strftime("%Y-%m-%d"),
        "subsectors": [
            {
                "key": k,
                "label": s.label,
                "short_label": s.short_label,
                "benchmark": s.benchmark_etf,
                "color": s.color,
                "n_tickers": int(events[events["subsector"] == k]["ticker"].nunique()),
                "n_events": int((events["subsector"] == k).sum()),
            }
            for k, s in SUBSECTORS.items()
        ],
        "audit": audit,
        "backtest_summary": bt_stats,
    }
    (out_dir / "overview.json").write_text(json.dumps(_clean_json(overview)))

    # 2. Precomputed Event-Study CAR[-5..+20] curves for interactive Lab (subsector x signal x benchmark)
    car_curves: Dict[str, Any] = {}
    signals_for_lab = [
        ("qa_tone_surprise_4q", "Q&A Tone Surprise (vs. 4Q)"),
        ("qa_sent_score", "Q&A Polarity (Full Softmax)"),
        ("tone_shift", "Mgmt Tone Shift (Q&A − Prep)"),
        ("analyst_q_polarity", "Analyst Question Tone"),
        ("qa_tail_neg_p10", "Q&A Tail Negativity (P10)"),
        ("net_catalyst_rate", "Net Biotech Catalyst Rate"),
    ]
    for sub_key in ["all", "biopharma", "medtech", "tools", "services"]:
        car_curves[sub_key] = {}
        for sig_col, _ in signals_for_lab:
            car_curves[sub_key][sig_col] = {}
            for bench_col, bench_key in [("car_mm", "market_model"), ("car_xlv", "xlv"), ("car_xbi", "xbi")]:
                cdf = _compute_car_curves_by_group(events, car_panel, signal_col=sig_col, subsector=sub_key, metric_col=bench_col)
                piv = {}
                for day in range(-5, 21):
                    dsub = cdf[cdf["rel_day"] == day]
                    rec = {"day": day}
                    for g_name, prefix in [
                        ("Top Quartile (Bullish Tone)", "top"),
                        ("Middle 50%", "mid"),
                        ("Bottom Quartile (Bearish Tone)", "bot"),
                    ]:
                        r = dsub[dsub["group"] == g_name]
                        if not r.empty:
                            rec[f"{prefix}_mean"] = float(r["mean"].iloc[0] * 100.0)
                            rec[f"{prefix}_lo"] = float(r["ci_lo"].iloc[0] * 100.0)
                            rec[f"{prefix}_hi"] = float(r["ci_hi"].iloc[0] * 100.0)
                    piv[day] = rec
                car_curves[sub_key][sig_col][bench_key] = [piv[d] for d in range(-5, 21)]

    (out_dir / "car_curves.json").write_text(
        json.dumps(_clean_json({"signals": [{"key": k, "label": l} for k, l in signals_for_lab], "curves": car_curves}))
    )

    # 3. Quarterly Regime Timeline (2014–2024)
    ev_q = events[(events["earnings_date"] >= "2014-01-01") & (events["earnings_date"] <= "2024-12-31")].copy()
    ev_q["qtr"] = ev_q["earnings_date"].dt.to_period("Q").astype(str)
    q_all = ev_q.groupby("qtr").agg(
        qa_polarity=("qa_sent_score", "mean"),
        prep_polarity=("prep_sent_score", "mean"),
        tone_shift=("tone_shift", "mean"),
        risk_per_1k=("qa_risk_rate", lambda s: s.mean() * 1000.0),
        hedge_per_1k=("qa_hedge_rate", lambda s: s.mean() * 1000.0),
        bull_cat=("bullish_catalyst_rate", "mean"),
        bear_cat=("bearish_catalyst_rate", "mean"),
        n_calls=("ticker", "count"),
    ).reset_index()
    q_bio = ev_q[ev_q["subsector"] == "biopharma"].groupby("qtr")["qa_sent_score"].mean().rename("biopharma_polarity")
    q_all = q_all.merge(q_bio, on="qtr", how="left").sort_values("qtr")
    (out_dir / "regimes.json").write_text(json.dumps(_clean_json(q_all.to_dict(orient="records"))))

    # 4. Company Landscape (61 issuers)
    comp = events.groupby(["ticker", "company", "subsector", "subsector_label"]).agg(
        n_calls=("event_id", "count"),
        mean_qa_polarity=("qa_sent_score", "mean"),
        mean_prep_polarity=("prep_sent_score", "mean"),
        mean_tone_shift=("tone_shift", "mean"),
        mean_risk_1k=("qa_risk_rate", lambda s: s.mean() * 1000.0),
        mean_bull_cat=("bullish_catalyst_rate", "mean"),
        mean_bear_cat=("bearish_catalyst_rate", "mean"),
        mean_car_m1_p1=("car_m1_p1", lambda s: s.mean() * 100.0),
        vol_car_m1_p1=("car_m1_p1", lambda s: s.std() * 100.0),
        mean_car_p1_p20=("car_p1_p20", lambda s: s.mean() * 100.0),
    ).reset_index().sort_values("mean_qa_polarity", ascending=False)
    (out_dir / "company_landscape.json").write_text(json.dumps(_clean_json(comp.to_dict(orient="records"))))

    # 5. Models, Econometrics, Signal Matrix & Backtest Curves
    bt_curves = {}
    for key in ["pead20_ridge", "pead5_ridge", "contemp_ridge"]:
        p = tables_dir / f"backtest_{key}.parquet"
        if p.exists():
            bdf = pd.read_parquet(p).sort_values("earnings_date")
            bt_curves[key] = [
                {
                    "date": pd.Timestamp(r.earnings_date).strftime("%Y-%m-%d"),
                    "ticker": r.ticker,
                    "position": int(r.position),
                    "trade_ret_pct": float(r.gross_trade_ret * 100.0),
                    "cum_gross_pct": float(r.cum_gross * 100.0),
                    "cum_net_pct": float(r.cum_net * 100.0),
                    "drawdown_pct": float(r.drawdown * 100.0),
                }
                for r in bdf.itertuples(index=False)
            ]

    models_payload = {
        "walkforward_summary": wf_summary.to_dict(orient="records"),
        "feature_importance": imp_df.to_dict(orient="records"),
        "univariate_screen": screen_df.to_dict(orient="records"),
        "tail_risk": tail_df.to_dict(orient="records"),
        "ols_contemp": ols_contemp.to_dict(orient="records"),
        "vif": vif_df.to_dict(orient="records"),
        "backtest_summary": bt_stats,
        "backtest_curves": bt_curves,
    }
    (out_dir / "models.json").write_text(json.dumps(_clean_json(models_payload)))

    # 6. Featured Calls + Full Turn-by-Turn Trajectories for Interactive Waveform Player (60 diverse high-impact calls)
    showcase_eid = pick_showcase_biotech_call(events, trajectories)
    turn_counts = trajectories.groupby("event_id").size().rename("n_traj_turns")
    ev_m = events.merge(turn_counts, on="event_id", how="inner")
    ev_m = ev_m[ev_m["n_traj_turns"].between(20, 120) & ev_m["car_m1_p1"].notna()].copy()
    ev_m["impact"] = ev_m["car_m1_p1"].abs() * 4.0 + ev_m["tone_shift"].abs() * 1.5

    # Pick showcase call + top diverse calls across all 4 subsectors (weighted toward biopharma)
    featured_ids: List[str] = [showcase_eid]
    for sub_k, take_n in [("biopharma", 28), ("medtech", 14), ("tools", 9), ("services", 9)]:
        cand = ev_m[(ev_m["subsector"] == sub_k) & (~ev_m["event_id"].isin(featured_ids))]
        # Diversify by taking top 2 calls per ticker first
        top_per_tk = cand.sort_values("impact", ascending=False).groupby("ticker").head(2)
        featured_ids.extend(top_per_tk.sort_values("impact", ascending=False).head(take_n)["event_id"].tolist())

    featured_ev = ev_m[ev_m["event_id"].isin(featured_ids)].copy()
    featured_ev["is_showcase"] = featured_ev["event_id"] == showcase_eid
    featured_ev = featured_ev.sort_values(["is_showcase", "impact"], ascending=[False, False])

    traj_sub = trajectories[trajectories["event_id"].isin(featured_ids)].sort_values(["event_id", "turn_idx"])
    traj_by_id: Dict[str, List[dict]] = {}
    for eid, grp in traj_sub.groupby("event_id", sort=False):
        pols = grp["polarity"].to_numpy(dtype=float)
        smooth = pd.Series(pols).rolling(5, min_periods=1, center=True).mean().to_numpy()
        turns = []
        for idx_i, (r, sm_val) in enumerate(zip(grp.itertuples(index=False), smooth)):
            turns.append(
                {
                    "idx": idx_i,
                    "section": r.section,
                    "speaker": r.speaker_name,
                    "role": r.speaker_role,
                    "words": int(r.word_count),
                    "polarity": float(r.polarity),
                    "smooth": float(sm_val),
                    "p_pos": float(r.p_pos),
                    "p_neg": float(r.p_neg),
                    "catalysts": [c for c in str(r.catalysts).split(",") if c],
                    "snippet": str(r.snippet)[:240],
                }
            )
        traj_by_id[str(eid)] = turns

    featured_list = []
    for r in featured_ev.itertuples(index=False):
        eid = str(r.event_id)
        featured_list.append(
            {
                "event_id": eid,
                "ticker": r.ticker,
                "company": r.company,
                "subsector": r.subsector,
                "subsector_label": r.subsector_label,
                "date": pd.Timestamp(r.earnings_date).strftime("%Y-%m-%d"),
                "is_showcase": bool(r.is_showcase),
                "prep_polarity": float(r.prep_sent_score),
                "qa_polarity": float(r.qa_sent_score),
                "mgmt_qa_polarity": float(r.mgmt_qa_polarity),
                "analyst_q_polarity": float(r.analyst_q_polarity),
                "tone_shift": float(r.tone_shift),
                "qa_tone_surprise_4q": float(r.qa_tone_surprise_4q) if pd.notna(r.qa_tone_surprise_4q) else None,
                "car_m1_p1_pct": float(r.car_m1_p1 * 100.0),
                "car_p1_p5_pct": float(r.car_p1_p5 * 100.0) if pd.notna(r.car_p1_p5) else None,
                "car_p1_p20_pct": float(r.car_p1_p20 * 100.0) if pd.notna(r.car_p1_p20) else None,
                "bullish_catalysts": int(r.bullish_catalyst_count),
                "bearish_catalysts": int(r.bearish_catalyst_count),
                "turns": traj_by_id.get(eid, []),
            }
        )

    (out_dir / "featured_calls.json").write_text(json.dumps(_clean_json(featured_list)))
    print(f"Exported all web JSON bundles to {out_dir} ({len(featured_list)} full turn-by-turn featured calls)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-dir", default="data_processed")
    parser.add_argument("--out-dir", default="web/public/data")
    args = parser.parse_args()
    export_web_bundles(Path(args.tables_dir), Path(args.out_dir))
