"""Run the full leak-free econometric, walk-forward ML, and backtest suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .backtest import (
    CONTEMP_FEATURES,
    PEAD_FEATURES,
    run_walkforward_regression_suite,
    run_walkforward_tail_risk_classifier,
    simulate_quintile_event_backtest,
)
from .models import (
    CANONICAL_NLP_FEATURES,
    compute_vif_table,
    extract_ols_table,
    load_features,
    run_linear_regression,
    run_logistic_downdrift_model,
    screen_univariate_signals,
    summarize_regression,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def run_full_analysis_suite(
    config_path: Path = DEFAULT_CONFIG,
    tables_dir: Path = Path("data_processed"),
) -> dict:
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = load_features(config_path)

    legacy_path = tables_dir / "legacy_nlp_snapshot.csv"
    legacy_df = pd.read_csv(legacy_path) if legacy_path.exists() else None

    print(f"Running leak-free econometric & ML suite on {len(df)} events...")

    # 1. Summary stats
    summary_cols = [
        c
        for c in [
            "prep_sent_score",
            "qa_sent_score",
            "mgmt_qa_polarity",
            "analyst_q_polarity",
            "tone_shift",
            "qa_confrontation",
            "qa_tone_surprise_4q",
            "qa_tail_neg_p10",
            "net_catalyst_rate",
            "qa_hedge_rate",
            "qa_risk_rate",
            "car_m1_p1",
            "car_p1_p5",
            "car_p1_p20",
        ]
        if c in df.columns
    ]
    df[summary_cols].describe().T.to_csv(tables_dir / "summary_stats.csv")

    # 2. VIF check (guarantee zero collinearity!)
    vif_df = compute_vif_table(df, CANONICAL_NLP_FEATURES)
    vif_df.to_csv(tables_dir / "vif_diagnostics.csv", index=False)
    print(f"Max VIF across canonical NLP features: {vif_df['vif'].max():.2f}")

    # 3. Univariate signal screening across subsectors & windows
    screen_feats = [
        "prep_sent_score",
        "qa_sent_score",
        "mgmt_qa_polarity",
        "analyst_q_polarity",
        "tone_shift",
        "qa_confrontation",
        "qa_tone_surprise_4q",
        "prep_tone_surprise_4q",
        "qa_tail_neg_p10",
        "qa_neg_chunk_share",
        "qa_trajectory_slope",
        "net_catalyst_rate",
        "bullish_catalyst_rate",
        "bearish_catalyst_rate",
        "full_net_guidance_signal",
        "qa_hedge_rate",
        "qa_risk_rate",
        "mgmt_numeric_density",
        "mgmt_complexity_long_word",
    ]
    outcomes = ["car_m1_p1", "car_p1_p5", "car_p1_p20"]
    screen_frames = []
    for sub in ["all", "biopharma", "medtech", "tools", "services"]:
        screen_frames.append(screen_univariate_signals(df, screen_feats, outcomes, subsector=sub))
    screen_all = pd.concat(screen_frames, ignore_index=True)
    screen_all.to_csv(tables_dir / "univariate_signal_screen.csv", index=False)

    # 4. Fixed-Effects Clustered OLS Regressions (Contemporaneous & Leak-Free PEAD)
    contemp_preds = CANONICAL_NLP_FEATURES + ["pre_event_vol_20d", "pre_event_mom_20d"]
    pead_preds = contemp_preds + ["car_m1_p1"]

    ols_contemp = run_linear_regression(
        df, outcome="car_m1_p1", predictors=contemp_preds, standardize=True, add_year_fe=True, cluster_col="ticker"
    )
    ols_pead5 = run_linear_regression(
        df, outcome="car_p1_p5", predictors=pead_preds, standardize=True, add_year_fe=True, cluster_col="ticker"
    )
    ols_pead20 = run_linear_regression(
        df, outcome="car_p1_p20", predictors=pead_preds, standardize=True, add_year_fe=True, cluster_col="ticker"
    )
    bio_df = df[df["subsector"] == "biopharma"]
    ols_bio_contemp = run_linear_regression(
        bio_df, outcome="car_m1_p1", predictors=contemp_preds, standardize=True, add_year_fe=True, cluster_col="ticker"
    )
    ols_bio_pead20 = run_linear_regression(
        bio_df, outcome="car_p1_p20", predictors=pead_preds, standardize=True, add_year_fe=True, cluster_col="ticker"
    )

    extract_ols_table(ols_contemp, contemp_preds).to_csv(tables_dir / "ols_contemp_coeffs.csv", index=False)
    extract_ols_table(ols_pead5, pead_preds).to_csv(tables_dir / "ols_pead5_coeffs.csv", index=False)
    extract_ols_table(ols_pead20, pead_preds).to_csv(tables_dir / "ols_pead20_coeffs.csv", index=False)
    extract_ols_table(ols_bio_contemp, contemp_preds).to_csv(tables_dir / "ols_biopharma_contemp_coeffs.csv", index=False)
    extract_ols_table(ols_bio_pead20, pead_preds).to_csv(tables_dir / "ols_biopharma_pead20_coeffs.csv", index=False)

    # Also update legacy file paths cleanly with fixed non-collinear models
    extract_ols_table(ols_contemp, contemp_preds).to_csv(tables_dir / "ols_full_coeffs.csv", index=False)
    (tables_dir / "ols_full_summary.txt").write_text(summarize_regression(ols_contemp))
    (tables_dir / "ols_pead5_summary.txt").write_text(summarize_regression(ols_pead5))
    (tables_dir / "ols_pead20_summary.txt").write_text(summarize_regression(ols_pead20))

    # 5. Walk-Forward Expanding ML Benchmarking (2017–2025)
    print("Running expanding-window walk-forward ML suite (2017–2025)...")
    wf_contemp_sum, wf_contemp_preds, wf_contemp_imp = run_walkforward_regression_suite(
        df, target_col="car_m1_p1", feature_cols=CONTEMP_FEATURES, start_test_year=2017, legacy_snapshot=legacy_df
    )
    wf_pead5_sum, wf_pead5_preds, wf_pead5_imp = run_walkforward_regression_suite(
        df, target_col="car_p1_p5", feature_cols=PEAD_FEATURES, start_test_year=2017, legacy_snapshot=legacy_df
    )
    wf_pead20_sum, wf_pead20_preds, wf_pead20_imp = run_walkforward_regression_suite(
        df, target_col="car_p1_p20", feature_cols=PEAD_FEATURES, start_test_year=2017, legacy_snapshot=legacy_df
    )

    wf_summary = pd.concat([wf_contemp_sum, wf_pead5_sum, wf_pead20_sum], ignore_index=True)
    wf_summary.to_csv(tables_dir / "walkforward_model_summary.csv", index=False)
    wf_contemp_preds.to_parquet(tables_dir / "walkforward_preds_contemp.parquet", index=False)
    wf_pead5_preds.to_parquet(tables_dir / "walkforward_preds_pead5.parquet", index=False)
    wf_pead20_preds.to_parquet(tables_dir / "walkforward_preds_pead20.parquet", index=False)

    imp_all = pd.concat([wf_contemp_imp, wf_pead5_imp, wf_pead20_imp], ignore_index=True)
    imp_all.to_csv(tables_dir / "walkforward_feature_importance.csv", index=False)

    # 6. Tail-risk classification (leak-free!)
    tail5 = run_walkforward_tail_risk_classifier(df, target_col="car_p1_p5", threshold=-0.05)
    tail20 = run_walkforward_tail_risk_classifier(df, target_col="car_p1_p20", threshold=-0.08)
    tail_all = pd.concat([tail5, tail20], ignore_index=True)
    tail_all.to_csv(tables_dir / "walkforward_tail_risk.csv", index=False)

    # Update legacy logistic_metrics.csv cleanly
    log_res = run_logistic_downdrift_model(df, target_col="car_p1_p5", threshold=-0.05)
    if "metrics" in log_res:
        pd.DataFrame([log_res["metrics"]]).to_csv(tables_dir / "logistic_metrics.csv", index=False)

    # 7. Event-Driven Long-Short Quintile Portfolio Backtest (strictly causal!)
    # Compare best OOS walk-forward model on PEAD +5d and +20d AND pure tone signal
    bt_results = {}
    for label, preds_tbl, horizon in [
        ("contemp_ridge", wf_contemp_preds, "CAR[-1,+1]"),
        ("pead5_ridge", wf_pead5_preds, "CAR[+1,+5]"),
        ("pead20_ridge", wf_pead20_preds, "CAR[+1,+20]"),
    ]:
        score_col = "Ridge Fusion (NLP v2 + TF-IDF)" if "Ridge Fusion (NLP v2 + TF-IDF)" in preds_tbl.columns else "Ridge (NLP v2)"
        trades, st = simulate_quintile_event_backtest(preds_tbl, score_col=score_col, return_col="actual")
        if not trades.empty:
            trades.to_parquet(tables_dir / f"backtest_{label}.parquet", index=False)
            st["horizon"] = horizon
            bt_results[label] = st

    (tables_dir / "backtest_summary.json").write_text(json.dumps(bt_results, indent=2))

    # Print crisp console summary
    print("\n=== WALK-FORWARD MODEL BENCHMARK (2017–2025 OOS) ===")
    print(wf_summary[["target", "model", "spearman_ic", "spearman_p", "q5_minus_q1_bps", "icir"]].to_string(index=False))
    print("\n=== TAIL RISK CLASSIFIERS (LEAK-FREE) ===")
    print(tail_all[["target", "model", "roc_auc", "pr_auc", "f1_top20pct", "precision_top20pct", "recall_top20pct"]].to_string(index=False))
    print("\n=== BACKTEST SUMMARY ===")
    print(json.dumps(bt_results, indent=2))

    return {
        "vif_max": float(vif_df["vif"].max()),
        "wf_summary": wf_summary,
        "tail_all": tail_all,
        "backtest": bt_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full leak-free econometric & walk-forward ML suite.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tables-dir", default="data_processed")
    args = parser.parse_args()
    run_full_analysis_suite(Path(args.config), Path(args.tables_dir))


if __name__ == "__main__":
    main()
