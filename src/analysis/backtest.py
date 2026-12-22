"""Expanding-window walk-forward ML benchmarking & quintile event backtest.

All models are trained strictly chronologically (train < test_year) with all
imputers, scalers, TF-IDF vectorizers, and SVD transformers fit strictly inside
each training fold (zero lookahead).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import CANONICAL_NLP_FEATURES, FEATURE_LABELS

CONTEMP_FEATURES = CANONICAL_NLP_FEATURES + [
    "mgmt_qa_polarity",
    "analyst_q_polarity",
    "qa_polarity_std",
    "qa_neg_chunk_share",
    "qa_late_minus_early",
    "prep_tail_neg_p10",
    "bullish_catalyst_rate",
    "bearish_catalyst_rate",
    "hedge_shift",
    "risk_shift",
    "mgmt_fwd_rate",
    "qa_to_prep_len_ratio",
    "pre_event_vol_20d",
    "pre_event_mom_20d",
]

PEAD_FEATURES = CONTEMP_FEATURES + ["car_m1_p1", "scar_m1_p1"]


def _build_text_svd_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    n_components: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=10,
        max_df=0.85,
        stop_words="english",
        sublinear_tf=True,
    )
    X_tr_tf = vec.fit_transform(train_texts.fillna("").astype(str))
    X_te_tf = vec.transform(test_texts.fillna("").astype(str))
    k = min(n_components, max(2, X_tr_tf.shape[1] - 1))
    svd = TruncatedSVD(n_components=k, random_state=42)
    return svd.fit_transform(X_tr_tf), svd.transform(X_te_tf)


def run_walkforward_regression_suite(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    start_test_year: int = 2017,
    include_text_fusion: bool = True,
    legacy_snapshot: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window annual walk-forward models on `target_col`.

    Returns:
        summary_df: per-model OOS metrics (Spearman IC, Pearson r, ICIR, Q5-Q1 bps, t-stat)
        preds_df: event-level out-of-sample predictions across all test years
        importance_df: permutation importance on final OOS fold for the best tabular model
    """
    work = df.copy()
    work["earnings_date"] = pd.to_datetime(work["earnings_date"], errors="coerce")
    work["year_int"] = work["earnings_date"].dt.year
    usable_feats = [c for c in feature_cols if c in work.columns]
    work = work.dropna(subset=[target_col, "year_int"]).sort_values("earnings_date").reset_index(drop=True)

    # Merge legacy v1 features if provided for honest before/after comparison
    if legacy_snapshot is not None:
        leg = legacy_snapshot.copy()
        leg["earnings_date"] = pd.to_datetime(leg["earnings_date"], errors="coerce")
        leg = leg.rename(
            columns={
                "qa_sent_score": "legacy_qa_sent",
                "prep_sent_score": "legacy_prep_sent",
                "qa_hedge_rate": "legacy_hedge",
                "qa_risk_rate": "legacy_risk",
            }
        )
        leg_cols = ["ticker", "earnings_date", "legacy_qa_sent", "legacy_prep_sent", "legacy_hedge", "legacy_risk"]
        leg = leg[[c for c in leg_cols if c in leg.columns]].drop_duplicates(subset=["ticker", "earnings_date"])
        work = work.merge(leg, on=["ticker", "earnings_date"], how="left")

    years = sorted(y for y in work["year_int"].dropna().unique() if y >= start_test_year)
    model_names = ["Ridge (NLP v2)", "ElasticNet (NLP v2)", "HistGBR (NLP v2)"]
    if include_text_fusion:
        model_names.append("Ridge Fusion (NLP v2 + TF-IDF)")
    if "legacy_qa_sent" in work.columns:
        model_names.insert(0, "Legacy v1 Baseline")

    oof_rows: List[dict] = []
    last_ridge_pipe = None
    last_X_te = None
    last_y_te = None

    for test_yr in years:
        tr = work[work["year_int"] < test_yr]
        te = work[work["year_int"] == test_yr]
        if len(tr) < 200 or len(te) < 10:
            continue

        X_tr = tr[usable_feats].to_numpy(dtype=float)
        y_tr = tr[target_col].to_numpy(dtype=float)
        X_te = te[usable_feats].to_numpy(dtype=float)
        y_te = te[target_col].to_numpy(dtype=float)

        # Clip training target at +/- 3 SD to stabilize linear regression against extreme binary drug readouts
        y_cap = 3.0 * float(np.std(y_tr))
        y_tr_fit = np.clip(y_tr, -y_cap, y_cap)

        preds_map: Dict[str, np.ndarray] = {}

        if "Legacy v1 Baseline" in model_names:
            leg_feats = ["legacy_qa_sent", "legacy_prep_sent", "legacy_hedge", "legacy_risk"]
            pipe_leg = Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=50.0))]
            )
            pipe_leg.fit(tr[leg_feats].to_numpy(dtype=float), y_tr_fit)
            preds_map["Legacy v1 Baseline"] = pipe_leg.predict(te[leg_feats].to_numpy(dtype=float))

        pipe_ridge = Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=150.0))]
        )
        pipe_ridge.fit(X_tr, y_tr_fit)
        preds_map["Ridge (NLP v2)"] = pipe_ridge.predict(X_te)

        pipe_enet = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", ElasticNet(alpha=0.002, l1_ratio=0.3, max_iter=3000, random_state=42)),
            ]
        )
        pipe_enet.fit(X_tr, y_tr_fit)
        preds_map["ElasticNet (NLP v2)"] = pipe_enet.predict(X_te)

        hgb = HistGradientBoostingRegressor(
            max_iter=120, max_depth=3, learning_rate=0.03, min_samples_leaf=30, l2_regularization=5.0, random_state=42
        )
        hgb.fit(X_tr, y_tr_fit)
        preds_map["HistGBR (NLP v2)"] = hgb.predict(X_te)

        if include_text_fusion and "qa_text" in tr.columns:
            tr_svd, te_svd = _build_text_svd_features(tr["qa_text"], te["qa_text"], n_components=24)
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr_tab = sc.fit_transform(imp.fit_transform(X_tr))
            X_te_tab = sc.transform(imp.transform(X_te))
            reg_f = Ridge(alpha=250.0)
            reg_f.fit(np.hstack([X_tr_tab, tr_svd]), y_tr_fit)
            preds_map["Ridge Fusion (NLP v2 + TF-IDF)"] = reg_f.predict(np.hstack([X_te_tab, te_svd]))

        if len(te) >= 50:
            last_ridge_pipe = pipe_ridge
            last_X_te = X_te
            last_y_te = y_te

        for idx_local, row in enumerate(te.itertuples(index=False)):
            rec = {
                "event_id": getattr(row, "event_id", ""),
                "ticker": row.ticker,
                "subsector": getattr(row, "subsector", ""),
                "earnings_date": row.earnings_date,
                "test_year": int(test_yr),
                "target": target_col,
                "actual": float(y_te[idx_local]),
            }
            for m_name, p_arr in preds_map.items():
                rec[m_name] = float(p_arr[idx_local])
            oof_rows.append(rec)

    preds_df = pd.DataFrame(oof_rows)
    summary_rows = []
    for m_name in model_names:
        if m_name not in preds_df.columns:
            continue
        sub = preds_df[["test_year", "actual", m_name]].dropna()
        if len(sub) < 30:
            continue
        rho, p_rho = stats.spearmanr(sub[m_name], sub["actual"])
        r_pear, p_pear = stats.pearsonr(sub[m_name], sub["actual"])

        # Annual IC & ICIR
        annual_ics = []
        for yr, grp in sub.groupby("test_year"):
            if len(grp) >= 20 and grp[m_name].nunique() > 3:
                annual_ics.append(float(stats.spearmanr(grp[m_name], grp["actual"]).statistic))
        mean_ic = float(np.mean(annual_ics)) if annual_ics else np.nan
        icir = float(mean_ic / (np.std(annual_ics, ddof=1) + 1e-12)) if len(annual_ics) > 1 else np.nan

        # Quintile spread
        q_bins = pd.qcut(sub[m_name].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        q5 = sub.loc[q_bins == 5, "actual"]
        q1 = sub.loc[q_bins == 1, "actual"]
        spread_bps = float((q5.mean() - q1.mean()) * 10_000)
        t_sp, p_sp = stats.ttest_ind(q5, q1, equal_var=False)
        hit_rate = float(np.mean(np.sign(sub[m_name] - sub[m_name].median()) == np.sign(sub["actual"])))

        summary_rows.append(
            {
                "target": target_col,
                "model": m_name,
                "n_oos": int(len(sub)),
                "spearman_ic": float(rho),
                "spearman_p": float(p_rho),
                "pearson_r": float(r_pear),
                "mean_annual_ic": mean_ic,
                "icir": icir,
                "q5_minus_q1_bps": spread_bps,
                "q5_minus_q1_t": float(t_sp),
                "q5_minus_q1_p": float(p_sp),
                "directional_hit_rate": hit_rate,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # Permutation importance on held-out test year
    imp_rows = []
    if last_ridge_pipe is not None and last_X_te is not None:
        perm = permutation_importance(last_ridge_pipe, last_X_te, last_y_te, n_repeats=15, random_state=42, scoring="r2")
        coefs = last_ridge_pipe.named_steps["reg"].coef_
        for feat, mean_i, std_i, coef in zip(usable_feats, perm.importances_mean, perm.importances_std, coefs):
            imp_rows.append(
                {
                    "target": target_col,
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "perm_importance": float(mean_i),
                    "perm_std": float(std_i),
                    "ridge_std_coef_bps": float(coef * 10_000),
                }
            )
    importance_df = pd.DataFrame(imp_rows).sort_values("perm_importance", ascending=False) if imp_rows else pd.DataFrame()
    return summary_df, preds_df, importance_df


def run_walkforward_tail_risk_classifier(
    df: pd.DataFrame,
    target_col: str = "car_p1_p5",
    threshold: float = -0.05,
    start_test_year: int = 2017,
) -> pd.DataFrame:
    """Walk-forward OOS evaluation of tail downside risk (CAR < -5%) classifiers."""
    work = df.copy()
    work["earnings_date"] = pd.to_datetime(work["earnings_date"], errors="coerce")
    work["year_int"] = work["earnings_date"].dt.year
    usable = [c for c in PEAD_FEATURES if c in work.columns]
    work = work.dropna(subset=[target_col, "year_int"]).sort_values("earnings_date").reset_index(drop=True)
    work["y_tail"] = (work[target_col] < threshold).astype(int)

    years = sorted(y for y in work["year_int"].dropna().unique() if y >= start_test_year)
    all_y: List[int] = []
    probs_log: List[float] = []
    probs_hgb: List[float] = []

    for yr in years:
        tr = work[work["year_int"] < yr]
        te = work[work["year_int"] == yr]
        if len(tr) < 200 or len(te) < 15 or tr["y_tail"].sum() < 15:
            continue
        X_tr, y_tr = tr[usable].to_numpy(dtype=float), tr["y_tail"].to_numpy()
        X_te, y_te = te[usable].to_numpy(dtype=float), te["y_tail"].to_numpy()

        pipe_log = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1)),
            ]
        )
        pipe_log.fit(X_tr, y_tr)
        p_log = pipe_log.predict_proba(X_te)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=30, class_weight="balanced", random_state=42
        )
        hgb.fit(X_tr, y_tr)
        p_hgb = hgb.predict_proba(X_te)[:, 1]

        all_y.extend(y_te.tolist())
        probs_log.extend(p_log.tolist())
        probs_hgb.extend(p_hgb.tolist())

    if not all_y:
        return pd.DataFrame()

    y_arr = np.asarray(all_y)
    rows = []
    for name, p_list in [("Balanced Logistic (NLP v2)", probs_log), ("Balanced HistGBC (NLP v2)", probs_hgb)]:
        p = np.asarray(p_list)
        # Threshold at top 20% predicted risk (actionable risk-flagging rule)
        cut = float(np.quantile(p, 0.80))
        preds = (p >= cut).astype(int)
        rows.append(
            {
                "target": f"{target_col} < {threshold:.0%}",
                "model": name,
                "n_oos": int(len(y_arr)),
                "base_rate": float(y_arr.mean()),
                "roc_auc": float(roc_auc_score(y_arr, p)),
                "pr_auc": float(average_precision_score(y_arr, p)),
                "f1_top20pct": float(f1_score(y_arr, preds, zero_division=0)),
                "precision_top20pct": float(y_arr[preds == 1].mean()) if preds.sum() > 0 else 0.0,
                "recall_top20pct": float(preds[y_arr == 1].mean()) if y_arr.sum() > 0 else 0.0,
                "brier_score": float(brier_score_loss(y_arr, p)),
            }
        )
    return pd.DataFrame(rows)


def simulate_quintile_event_backtest(
    preds_df: pd.DataFrame,
    score_col: str,
    return_col: str = "actual",
    n_quantiles: int = 5,
    cost_bps_per_side: float = 5.0,
) -> Tuple[pd.DataFrame, dict]:
    """Simulate a strictly causal expanding-threshold Long Q5 / Short Q1 event portfolio."""
    sub = preds_df.dropna(subset=[score_col, return_col, "earnings_date"]).sort_values("earnings_date").copy()
    if len(sub) < 40:
        return pd.DataFrame(), {}

    # Compute strictly causal expanding thresholds (using prior scores only, after 40-event burn-in)
    scores = sub[score_col].to_numpy(dtype=float)
    q_hi_cut = np.full(len(sub), np.nan)
    q_lo_cut = np.full(len(sub), np.nan)
    burn = min(50, len(sub) // 4)
    for i in range(burn, len(sub)):
        hist = scores[:i]
        q_hi_cut[i] = np.quantile(hist, 1.0 - 1.0 / n_quantiles)
        q_lo_cut[i] = np.quantile(hist, 1.0 / n_quantiles)

    sub["q_hi_cut"] = q_hi_cut
    sub["q_lo_cut"] = q_lo_cut
    sub["position"] = 0
    sub.loc[sub[score_col] >= sub["q_hi_cut"], "position"] = 1
    sub.loc[sub[score_col] <= sub["q_lo_cut"], "position"] = -1

    trades = sub[sub["position"] != 0].copy()
    if trades.empty:
        return pd.DataFrame(), {}

    # Round-trip transaction cost in decimal (entry + exit)
    tc = 2.0 * cost_bps_per_side / 10_000.0
    trades["gross_trade_ret"] = trades["position"] * trades[return_col]
    trades["net_trade_ret"] = trades["gross_trade_ret"] - tc

    # Scale each single-name event position to 5% portfolio weight (max ~20 concurrent names per earnings season)
    pos_weight = 0.05
    trades["port_ret_gross"] = pos_weight * trades["gross_trade_ret"]
    trades["port_ret_net"] = pos_weight * trades["net_trade_ret"]
    trades["cum_gross"] = (1.0 + trades["port_ret_gross"]).cumprod() - 1.0
    trades["cum_net"] = (1.0 + trades["port_ret_net"]).cumprod() - 1.0

    # Separate long-only Q5 and short-only Q1 cumulative averages
    long_trades = trades[trades["position"] == 1]
    short_trades = trades[trades["position"] == -1]

    eq_curve = 1.0 + trades["cum_net"].to_numpy()
    running_max = np.maximum.accumulate(eq_curve)
    drawdown = (eq_curve - running_max) / running_max
    trades["drawdown"] = drawdown

    years_span = max(
        (trades["earnings_date"].max() - trades["earnings_date"].min()).days / 365.25,
        1.0,
    )
    trades_per_yr = len(trades) / years_span
    mean_r = float(trades["port_ret_net"].mean())
    std_r = float(trades["port_ret_net"].std(ddof=1))
    sharpe_net = float((mean_r / (std_r + 1e-12)) * np.sqrt(trades_per_yr))

    mean_g = float(trades["port_ret_gross"].mean())
    std_g = float(trades["port_ret_gross"].std(ddof=1))
    sharpe_gross = float((mean_g / (std_g + 1e-12)) * np.sqrt(trades_per_yr))

    stats_dict = {
        "score_col": score_col,
        "n_trades": int(len(trades)),
        "n_long": int(len(long_trades)),
        "n_short": int(len(short_trades)),
        "mean_long_bps": float(long_trades[return_col].mean() * 10_000) if len(long_trades) else np.nan,
        "mean_short_bps": float(short_trades[return_col].mean() * 10_000) if len(short_trades) else np.nan,
        "mean_ls_spread_bps": float((long_trades[return_col].mean() - short_trades[return_col].mean()) * 10_000)
        if (len(long_trades) and len(short_trades))
        else np.nan,
        "hit_rate_gross": float((trades["gross_trade_ret"] > 0).mean()),
        "cum_return_gross": float(trades["cum_gross"].iloc[-1]),
        "cum_return_net": float(trades["cum_net"].iloc[-1]),
        "sharpe_gross": sharpe_gross,
        "sharpe_net": sharpe_net,
        "max_drawdown_net": float(drawdown.min()),
    }
    return trades, stats_dict
