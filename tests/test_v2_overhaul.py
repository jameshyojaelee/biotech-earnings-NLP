"""Comprehensive regression tests for the v2 overhaul fixes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.analysis.models import CANONICAL_NLP_FEATURES, compute_vif_table
from src.features.sentiment_finbert import _summarize_prob_matrix, add_causal_tone_surprises
from src.features.signal_extraction import extract_signal_features
from src.finance.returns import compute_trading_day_event_study
from src.finance.taxonomy import get_subsector_benchmark, get_subsector_key
from src.preprocess.segment_transcripts import aggregate_role_texts, segment_transcript_text
from src.preprocess.transcript_splitter import split_prepared_and_qa


def test_splitter_ignores_opening_qa_boilerplate():
    """Opening operator line mentioning future Q&A must NOT trigger a premature split."""
    intro = (
        "Operator : Ladies and gentlemen, thank you for standing by. Later, we will conduct a "
        "question-and-answer session and instructions will be given at that time. "
        "Dave Ricks : " + ("We delivered strong revenue growth across oncology and immunology. " * 40)
    )
    qa = (
        "Operator : [Operator Instructions] Our first question comes from Geoff Meacham with Bank of America. "
        "Geoff Meacham : Thanks for taking my question on Mounjaro pricing and capacity? "
        "Dave Ricks : Great question, Geoff. Demand continues to outstrip supply across all doses."
    )
    prep, qa_out = split_prepared_and_qa(intro + " " + qa)
    assert len(prep) > 1500
    assert "strong revenue growth" in prep
    assert "Geoff Meacham" in qa_out
    assert "Geoff Meacham" not in prep


def test_speaker_role_attribution_separates_analyst_and_management():
    transcript = (
        "Operator : Welcome to the call. Later, we will conduct a question-and-answer session. "
        "Dave Ricks : " + ("Our Phase 3 trial met its primary endpoint with compelling efficacy. " * 35)
        + " Operator : Our first question comes from Tycho Peterson with JPMorgan. "
        "Tycho Peterson : Could you comment on FDA review timelines and any safety signals? "
        "Dave Ricks : We received priority review from the FDA with no unexpected adverse events."
    )
    segs = segment_transcript_text(transcript)
    agg = aggregate_role_texts(segs)
    assert "Tycho Peterson" not in agg["prepared_text"]
    assert "FDA review timelines" in agg["qa_analyst_text"]
    assert "priority review" in agg["qa_mgmt_text"]


def test_full_softmax_aggregation_eliminates_top1_artifact():
    # 19 neutral chunks + 1 mildly positive chunk should NOT yield polarity = +0.80!
    probs = np.tile([0.05, 0.05, 0.90], (19, 1))
    probs = np.vstack([probs, [0.80, 0.05, 0.15]])
    stats = _summarize_prob_matrix(probs)
    assert 0.0 < stats["polarity"] < 0.08
    assert stats["tail_neg_p10"] <= stats["polarity"]


def test_causal_tone_surprise_uses_only_prior_calls():
    df = pd.DataFrame(
        {
            "ticker": ["LLY"] * 4,
            "earnings_date": pd.to_datetime(["2023-02-01", "2023-05-01", "2023-08-01", "2023-11-01"]),
            "qa_sent_score": [0.10, 0.20, 0.30, 0.50],
        }
    )
    out = add_causal_tone_surprises(df, window=4)
    assert pd.isna(out.loc[0, "qa_tone_surprise_4q"])
    assert abs(out.loc[1, "qa_tone_surprise_4q"] - (0.20 - 0.10)) < 1e-6
    assert abs(out.loc[3, "qa_tone_surprise_4q"] - (0.50 - 0.20)) < 1e-6


def test_directional_catalysts_separate_bullish_and_bearish():
    bull_txt = "The FDA granted breakthrough therapy designation and our Phase 3 trial met its primary endpoint. We raised full-year guidance."
    bear_txt = "We received a complete response letter and placed the trial on clinical hold due to a safety signal. We lowered guidance."
    fb = extract_signal_features(bull_txt)
    fr = extract_signal_features(bear_txt)
    assert fb["bullish_catalyst_count"] >= 3
    assert fb["bearish_catalyst_count"] == 0
    assert fb["net_catalyst_rate"] > 0
    assert fr["bearish_catalyst_count"] >= 3
    assert fr["net_catalyst_rate"] < 0


def test_trading_day_event_study_non_overlapping_windows():
    dates = pd.bdate_range("2022-01-03", periods=220)
    rng = np.random.default_rng(7)
    bench_r = rng.normal(0.0005, 0.01, size=len(dates))
    stock_r = 1.2 * bench_r + rng.normal(0.0, 0.005, size=len(dates))
    # Inject +8% surprise on event day (idx=160) and +4% drift on day+3 (idx=163)
    stock_r[160] += 0.08
    stock_r[163] += 0.04
    prices = pd.DataFrame(
        {
            "LLY": 100.0 * np.cumprod(1.0 + stock_r),
            "IBB": 100.0 * np.cumprod(1.0 + bench_r),
            "XLV": 100.0 * np.cumprod(1.0 + bench_r),
            "XBI": 100.0 * np.cumprod(1.0 + bench_r),
        },
        index=dates,
    )
    events = pd.DataFrame({"ticker": ["LLY"], "earnings_date": [dates[160]]})
    out, panel = compute_trading_day_event_study(events, prices)
    assert get_subsector_key("LLY") == "biopharma"
    assert get_subsector_benchmark("LLY") == "IBB"
    assert out.loc[0, "car_m1_p1"] > 0.06
    assert out.loc[0, "car_p1_p5"] > 0.025
    assert len(panel) == 26  # rel_day -5..+20


def test_canonical_features_no_exact_collinearity():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({c: rng.normal(size=120) for c in CANONICAL_NLP_FEATURES})
    vif = compute_vif_table(df, CANONICAL_NLP_FEATURES)
    assert vif["vif"].max() < 3.0
