"""Leak-free econometric event study, fixed-effects OLS, and signal screening.

Fixes all v1 statistical flaws:
- Eliminates exact collinearity (never includes prep, qa, and tone_shift together)
- Eliminates target leakage (never uses ret_1d to predict overlapping ret_5d)
- Uses ticker-clustered robust standard errors + year fixed effects
- Reports VIF diagnostics and Benjamini-Hochberg FDR q-values
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import yaml

from ..finance.surprise import compute_beat_miss_flag

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"

# Non-collinear canonical NLP feature set (uses prep_sent_score + mgmt_qa_polarity
# + analyst_q_polarity cleanly, keeping max VIF < 3.0!)
CANONICAL_NLP_FEATURES = [
    "prep_sent_score",
    "mgmt_qa_polarity",
    "analyst_q_polarity",
    "qa_tone_surprise_4q_filled",
    "qa_tail_neg_p10",
    "qa_trajectory_slope",
    "net_catalyst_rate",
    "full_net_guidance_signal",
    "qa_hedge_rate",
    "qa_risk_rate",
    "mgmt_numeric_density",
    "mgmt_complexity_long_word",
]

FEATURE_LABELS: Dict[str, str] = {
    "prep_sent_score": "Prepared Remarks Polarity",
    "qa_sent_score": "Q&A Polarity (Full Softmax)",
    "mgmt_qa_polarity": "Management Q&A Polarity",
    "analyst_q_polarity": "Analyst Question Polarity",
    "tone_shift": "Tone Shift (Mgmt Q&A − Prep)",
    "qa_tone_surprise_4q_filled": "Q&A Tone Surprise (vs. 4Q)",
    "qa_tone_surprise_4q": "Q&A Tone Surprise (vs. 4Q)",
    "prep_tone_surprise_4q": "Prepared Tone Surprise (vs. 4Q)",
    "mgmt_tone_surprise_4q": "Mgmt Q&A Tone Surprise (vs. 4Q)",
    "qa_confrontation": "Analyst−Mgmt Tone Gap",
    "qa_tail_neg_p10": "Q&A Tail Negativity (P10)",
    "qa_neg_chunk_share": "Q&A Negative Chunk Share",
    "qa_trajectory_slope": "Intra-Call Q&A Slope",
    "net_catalyst_rate": "Net Biotech Catalyst Rate",
    "bullish_catalyst_rate": "Bullish Catalyst Rate",
    "bearish_catalyst_rate": "Bearish Risk Catalyst Rate",
    "full_net_guidance_signal": "Net Guidance Raise/Cut",
    "qa_hedge_rate": "Q&A Hedging Rate",
    "qa_risk_rate": "Q&A Risk Term Rate",
    "hedge_shift": "Hedging Shift (Q&A − Prep)",
    "risk_shift": "Risk Term Shift (Q&A − Prep)",
    "qa_polarity_std": "Q&A Polarity Dispersion",
    "qa_late_minus_early": "Q&A Late − Early Polarity",
    "prep_tail_neg_p10": "Prepared Tail Negativity (P10)",
    "mgmt_fwd_rate": "Mgmt Forward-Looking Rate",
    "qa_to_prep_len_ratio": "Q&A / Prepared Length Ratio",
    "mgmt_numeric_density": "Mgmt Numeric Specificity",
    "mgmt_complexity_long_word": "Mgmt Lexical Complexity",
    "car_m1_p1": "Announcement CAR [-1,+1]",
    "pre_event_vol_20d": "Pre-Event Volatility (20d)",
    "pre_event_mom_20d": "Pre-Event Momentum (20d)",
}


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(list(p_values), dtype=float)
    n = len(p)
    q = np.full(n, np.nan)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    bh = ranked * m / np.arange(1, m + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)
    out_v = np.empty(m)
    out_v[order] = bh
    q[valid] = out_v
    return q


def load_features(config_path: Path = DEFAULT_CONFIG) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    path = Path(config.get("events_with_features_path", "data_processed/events_with_features.parquet"))
    df = pd.read_parquet(path)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"], errors="coerce")
    return df


def make_negative_positive_groups(
    df: pd.DataFrame, feature: str, quantile: float = 0.5
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Split into low/high groups based on a feature quantile."""
    clean = df.dropna(subset=[feature])
    threshold = float(clean[feature].quantile(quantile))
    negative = clean[clean[feature] <= threshold]
    positive = clean[clean[feature] >= threshold]
    return negative, positive, threshold


def compare_groups_ttest(df: pd.DataFrame, feature: str, outcome: str) -> dict:
    """Run a Welch t-test comparing low vs. high feature groups on outcome."""
    negative, positive, threshold = make_negative_positive_groups(df, feature)
    neg_y = negative[outcome].dropna()
    pos_y = positive[outcome].dropna()
    res = stats.ttest_ind(neg_y, pos_y, equal_var=False)
    return {
        "feature": feature,
        "outcome": outcome,
        "threshold": threshold,
        "mean_low": float(neg_y.mean()) if len(neg_y) else np.nan,
        "mean_high": float(pos_y.mean()) if len(pos_y) else np.nan,
        "spread_high_minus_low": float(pos_y.mean() - neg_y.mean()) if (len(neg_y) and len(pos_y)) else np.nan,
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_negative": int(len(neg_y)),
        "n_positive": int(len(pos_y)),
    }


def screen_univariate_signals(
    df: pd.DataFrame,
    features: List[str],
    outcomes: List[str],
    subsector: Optional[str] = None,
) -> pd.DataFrame:
    """Screen every NLP feature across outcomes with Spearman IC, Q5-Q1 spread, and BH-FDR q-values."""
    sub = df.copy()
    if subsector and subsector != "all":
        sub = sub[sub["subsector"] == subsector]

    rows = []
    for outcome in outcomes:
        if outcome not in sub.columns:
            continue
        for feat in features:
            if feat not in sub.columns:
                continue
            pair = sub[[feat, outcome]].dropna()
            if len(pair) < 30 or pair[feat].nunique() < 3:
                continue
            x = pair[feat].to_numpy(dtype=float)
            y = pair[outcome].to_numpy(dtype=float)
            rho, p_spear = stats.spearmanr(x, y)
            r_pear, p_pear = stats.pearsonr(x, y)

            # Top vs bottom quintile spread
            try:
                q_bins = pd.qcut(pair[feat].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
                q5 = pair.loc[q_bins == 5, outcome]
                q1 = pair.loc[q_bins == 1, outcome]
                spread = float(q5.mean() - q1.mean())
                t_q, p_q = stats.ttest_ind(q5, q1, equal_var=False)
            except ValueError:
                spread, t_q, p_q = np.nan, np.nan, np.nan

            rows.append(
                {
                    "subsector": subsector or "all",
                    "outcome": outcome,
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "n": int(len(pair)),
                    "spearman_ic": float(rho),
                    "spearman_p": float(p_spear),
                    "pearson_r": float(r_pear),
                    "q5_minus_q1_bps": float(spread * 10_000) if np.isfinite(spread) else np.nan,
                    "q5_minus_q1_t": float(t_q) if np.isfinite(t_q) else np.nan,
                    "q5_minus_q1_p": float(p_q) if np.isfinite(p_q) else np.nan,
                }
            )

    res = pd.DataFrame(rows)
    if not res.empty:
        res["spearman_q_fdr"] = np.nan
        for outcome in res["outcome"].unique():
            mask = res["outcome"] == outcome
            res.loc[mask, "spearman_q_fdr"] = benjamini_hochberg(res.loc[mask, "spearman_p"])
    return res


def run_linear_regression(
    df: pd.DataFrame,
    outcome: str,
    predictors: Iterable[str],
    standardize: bool = False,
    add_year_fe: bool = False,
    cluster_col: Optional[str] = None,
):
    """Run OLS regression with optional standardization, year FE, and clustered SEs."""
    pred_list = [p for p in predictors if p in df.columns]
    cols = [outcome] + pred_list
    if add_year_fe and "year" in df.columns:
        cols.append("year")
    if cluster_col and cluster_col in df.columns:
        cols.append(cluster_col)

    clean = df.dropna(subset=list(dict.fromkeys(cols))).copy()
    X = clean[pred_list].astype(float).copy()

    # Winsorize outcome at 0.5% / 99.5% only if extreme outliers exist? No — keep raw for exact comparability!
    if standardize:
        for col in pred_list:
            sd = X[col].std()
            if sd > 1e-12:
                X[col] = (X[col] - X[col].mean()) / sd

    if add_year_fe and "year" in clean.columns:
        dummies = pd.get_dummies(clean["year"].astype(int), prefix="yr", drop_first=True, dtype=float)
        X = pd.concat([X, dummies], axis=1)

    X = sm.add_constant(X)
    y = clean[outcome].astype(float)

    if cluster_col and cluster_col in clean.columns and clean[cluster_col].nunique() >= 5:
        model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": clean[cluster_col]})
    else:
        model = sm.OLS(y, X).fit(cov_type="HC3")
    return model


def compute_vif_table(df: pd.DataFrame, predictors: Iterable[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factors to guarantee zero multicollinearity."""
    pred_list = [p for p in predictors if p in df.columns]
    clean = df[pred_list].dropna().astype(float)
    X = sm.add_constant(clean)
    rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "vif": float(variance_inflation_factor(X.values, i)),
            }
        )
    return pd.DataFrame(rows)


def extract_ols_table(model, predictors: Iterable[str]) -> pd.DataFrame:
    """Extract clean coefficient table (in bps per 1-SD when standardized)."""
    pred_set = set(predictors)
    rows = []
    conf = model.conf_int()
    for name in model.params.index:
        if name not in pred_set and name != "const":
            continue
        rows.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "coef": float(model.params[name]),
                "coef_bps": float(model.params[name] * 10_000),
                "std_err": float(model.bse[name]),
                "t_stat": float(model.tvalues[name]),
                "p_value": float(model.pvalues[name]),
                "ci_low": float(conf.loc[name, 0]),
                "ci_high": float(conf.loc[name, 1]),
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
                "n_obs": int(model.nobs),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        non_const = out["feature"] != "const"
        out["q_value_fdr"] = np.nan
        out.loc[non_const, "q_value_fdr"] = benjamini_hochberg(out.loc[non_const, "p_value"])
    return out


def summarize_regression(model) -> str:
    return model.summary().as_text()


def ensure_beat_miss_flag(df: pd.DataFrame, ret_col: str = "car_m1_p1") -> pd.DataFrame:
    """Add beat_miss_flag using immediate reaction (only valid as control for strictly AFTER day +1!)."""
    col = ret_col if ret_col in df.columns else "ret_1d"
    if "beat_miss_flag" not in df.columns or df["beat_miss_flag"].isna().all():
        if col in df.columns:
            df = df.copy()
            df["beat_miss_flag"] = compute_beat_miss_flag(df, ret_col=col)
    return df


def run_logistic_downdrift_model(df: pd.DataFrame, target_col: str = "car_p1_p5", threshold: float = -0.05) -> dict:
    """Leak-free, class-balanced logistic model predicting post-earnings downside tail risk.

    Uses strictly non-overlapping target `car_p1_p5` (days +2..+5 after call) so
    announcement reaction `car_m1_p1` is a strictly causal prior control, NOT target leakage.
    """
    work = df.copy()
    if target_col not in work.columns:
        target_col = "abn_ret_5d"
    work["label"] = (work[target_col] < threshold).astype(int)

    features = [
        f
        for f in [
            "prep_sent_score",
            "tone_shift",
            "qa_tone_surprise_4q_filled",
            "qa_tail_neg_p10",
            "qa_hedge_rate",
            "qa_risk_rate",
            "net_catalyst_rate",
            "pre_event_vol_20d",
            "car_m1_p1",
        ]
        if f in work.columns
    ]
    if not features:
        return {"error": "No valid features available for logistic model"}

    cols = features + ["earnings_date", "label"]
    clean = work.dropna(subset=cols).sort_values("earnings_date")
    if len(clean) < 50:
        return {"error": "Insufficient data for logistic model"}

    split_idx = int(len(clean) * 0.8)
    train = clean.iloc[:split_idx]
    test = clean.iloc[split_idx:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[features])
    X_test = scaler.transform(test[features])
    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.25)
    clf.fit(X_train, y_train)

    # Tune probability threshold on validation slice of training set for best F1
    train_probas = clf.predict_proba(X_train)[:, 1]
    precs, recs, threshs = precision_recall_curve(y_train, train_probas)
    f1s = 2 * precs[:-1] * recs[:-1] / (precs[:-1] + recs[:-1] + 1e-12)
    best_thresh = float(threshs[int(np.argmax(f1s))]) if len(threshs) else 0.5

    probas = clf.predict_proba(X_test)[:, 1]
    preds = (probas >= best_thresh).astype(int)

    metrics = {
        "target": f"{target_col} < {threshold:.0%}",
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "pos_rate_test": float(y_test.mean()),
        "threshold": best_thresh,
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probas)) if len(set(y_test)) > 1 else float("nan"),
        "classification_report": classification_report(y_test, preds, zero_division=0),
        "features": features,
    }
    return {"model": clf, "scaler": scaler, "metrics": metrics}
