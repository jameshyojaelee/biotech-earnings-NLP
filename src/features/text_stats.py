"""Pragmatic linguistics, hedging, risk, complexity, and specificity features.

Implements financial NLP cues grounded in the earnings-call literature:
- Loughran-McDonald uncertainty & modal hedging (excluding high-frequency boilerplate)
- Pure downside biotech/regulatory risk language (excluding bullish FDA wins)
- Numeric specificity density (concrete quantitative answers vs. qualitative evasion)
- Linguistic complexity (long-word share & mean word length — Li 2008 obfuscation)
- Management-to-analyst verbosity ratio and question density
"""

from __future__ import annotations

import re
from typing import Iterable, List

import numpy as np
import pandas as pd

# Focused uncertainty / hedging vocabulary (boilerplate like "can", "expect" removed)
HEDGE_TERMS = [
    "uncertain",
    "uncertainty",
    "uncertainties",
    "may",
    "might",
    "could",
    "potentially",
    "possible",
    "possibly",
    "approximately",
    "roughly",
    "depends",
    "dependent",
    "contingent",
    "unpredictable",
    "unclear",
    "cautious",
    "cautiously",
    "volatile",
    "volatility",
    "tentative",
    "visibility",
    "assume",
    "assumption",
    "speculate",
    "premature",
    "too early",
]

# Pure downside biotech & regulatory risk vocabulary (bullish approvals excluded!)
RISK_TERMS = [
    "trial hold",
    "clinical hold",
    "partial hold",
    "enrollment delay",
    "enrollment delays",
    "enrollment paused",
    "adverse event",
    "adverse events",
    "serious adverse event",
    "serious adverse events",
    "safety events",
    "safety signal",
    "safety concern",
    "black box",
    "boxed warning",
    "warning letter",
    "recall",
    "delay",
    "delays",
    "delayed",
    "setback",
    "crl",
    "complete response letter",
    "dropout",
    "discontinuation",
    "discontinued",
    "toxicity",
    "toxicities",
    "headwind",
    "headwinds",
    "shortfall",
    "erosion",
    "litigation",
    "patent cliff",
    "impairment",
    "restructuring",
    "write down",
]

FORWARD_LOOKING_TERMS = [
    "will",
    "expect",
    "expects",
    "expected",
    "anticipate",
    "guidance",
    "outlook",
    "forecast",
    "pipeline",
    "upcoming",
    "next year",
    "next quarter",
    "second half",
    "long term",
    "trajectory",
    "target",
    "milestone",
]

_NUMERIC_TOKEN_RE = re.compile(r"(?:\$\s*\d[\d,\.]*|\b\d[\d,\.]*\s*(?:%|percent|billion|million|bps|basis\s+points)\b)", re.IGNORECASE)


def preprocess_text(text: str) -> List[str]:
    """Lowercase and tokenize, normalizing punctuation and hyphens."""
    if not text:
        return []
    normalized = str(text).lower()
    normalized = re.sub(r"[-–—]+", " ", normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.findall(r"[a-z0-9]+", normalized)


def _build_term_regex(term_list: Iterable[str]) -> re.Pattern:
    escaped = []
    for term in term_list:
        toks = preprocess_text(term)
        if toks:
            escaped.append(re.escape(" ".join(toks)))
    # Sort longer phrases first so multi-word phrases match cleanly
    escaped.sort(key=len, reverse=True)
    return re.compile(r"(?<!\S)(?:" + "|".join(escaped) + r")(?!\S)")


_HEDGE_RE = _build_term_regex(HEDGE_TERMS)
_RISK_RE = _build_term_regex(RISK_TERMS)
_FWD_RE = _build_term_regex(FORWARD_LOOKING_TERMS)


def count_terms(text: str, term_list: Iterable[str]) -> int:
    """Count occurrences allowing hyphenated and multi-word matches."""
    tokens = preprocess_text(text)
    if not tokens:
        return 0
    joined = " ".join(tokens)
    count = 0
    for term in term_list:
        term_tokens = preprocess_text(term)
        if not term_tokens:
            continue
        pattern = r"(?<!\S)" + re.escape(" ".join(term_tokens)) + r"(?!\S)"
        count += len(re.findall(pattern, joined))
    return count


def _fast_count(joined_tokens: str, compiled: re.Pattern) -> int:
    if not joined_tokens:
        return 0
    return len(compiled.findall(joined_tokens))


def compute_qa_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute hedging, risk, specificity, complexity, and Q&A intensity features."""
    out = df.copy()
    n = len(out)

    qa_texts = out["qa_text"].fillna("").astype(str).tolist() if "qa_text" in out else [""] * n
    prep_texts = out["prepared_text"].fillna("").astype(str).tolist() if "prepared_text" in out else [""] * n
    mgmt_qa_texts = out["qa_mgmt_text"].fillna("").astype(str).tolist() if "qa_mgmt_text" in out else qa_texts
    analyst_texts = out["qa_analyst_text"].fillna("").astype(str).tolist() if "qa_analyst_text" in out else [""] * n

    records = []
    for prep_t, qa_t, mgmt_t, an_t in zip(prep_texts, qa_texts, mgmt_qa_texts, analyst_texts):
        qa_toks = preprocess_text(qa_t)
        prep_toks = preprocess_text(prep_t)
        mgmt_toks = preprocess_text(mgmt_t) if mgmt_t else qa_toks
        an_toks = preprocess_text(an_t)

        qa_wc = len(qa_toks)
        prep_wc = len(prep_toks)
        mgmt_wc = len(mgmt_toks)
        an_wc = len(an_toks)

        qa_joined = " ".join(qa_toks)
        prep_joined = " ".join(prep_toks)
        mgmt_joined = " ".join(mgmt_toks)

        qa_hedge = _fast_count(qa_joined, _HEDGE_RE)
        qa_risk = _fast_count(qa_joined, _RISK_RE)
        prep_hedge = _fast_count(prep_joined, _HEDGE_RE)
        prep_risk = _fast_count(prep_joined, _RISK_RE)
        mgmt_fwd = _fast_count(mgmt_joined, _FWD_RE)

        qa_hedge_rate = qa_hedge / qa_wc if qa_wc > 0 else 0.0
        qa_risk_rate = qa_risk / qa_wc if qa_wc > 0 else 0.0
        prep_hedge_rate = prep_hedge / prep_wc if prep_wc > 0 else 0.0
        prep_risk_rate = prep_risk / prep_wc if prep_wc > 0 else 0.0

        # Concrete numeric specificity in management Q&A answers (per 1k words)
        num_matches = len(_NUMERIC_TOKEN_RE.findall(mgmt_t or qa_t))
        numeric_density = 1000.0 * num_matches / max(mgmt_wc, 1)

        # Linguistic complexity (long-word >= 8 chars share in management answers)
        long_word_ratio = float(np.mean([len(w) >= 8 for w in mgmt_toks])) if mgmt_wc > 0 else 0.0
        mean_word_len = float(np.mean([len(w) for w in mgmt_toks])) if mgmt_wc > 0 else 0.0

        # Management-to-analyst verbosity ratio & analyst question count
        mgmt_analyst_ratio = float(np.clip(mgmt_wc / max(an_wc, 1), 0.0, 20.0)) if an_wc > 0 else np.nan
        analyst_q_marks = an_t.count("?") if an_t else qa_t.count("?")

        records.append(
            {
                "prep_word_count": prep_wc,
                "qa_word_count": qa_wc,
                "mgmt_qa_word_count": mgmt_wc,
                "analyst_qa_word_count": an_wc,
                "qa_to_prep_len_ratio": float(qa_wc / max(prep_wc, 1)),
                "qa_hedge_terms": qa_hedge,
                "qa_risk_terms": qa_risk,
                "qa_hedge_rate": qa_hedge_rate,
                "qa_risk_rate": qa_risk_rate,
                "prep_hedge_rate": prep_hedge_rate,
                "prep_risk_rate": prep_risk_rate,
                "hedge_shift": qa_hedge_rate - prep_hedge_rate,
                "risk_shift": qa_risk_rate - prep_risk_rate,
                "mgmt_numeric_density": numeric_density,
                "mgmt_fwd_rate": 1000.0 * mgmt_fwd / max(mgmt_wc, 1),
                "mgmt_complexity_long_word": long_word_ratio,
                "mgmt_mean_word_len": mean_word_len,
                "mgmt_analyst_word_ratio": mgmt_analyst_ratio,
                "analyst_question_count": analyst_q_marks,
            }
        )

    feat_df = pd.DataFrame(records, index=out.index)
    overlap = [c for c in feat_df.columns if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    return pd.concat([out, feat_df], axis=1)
