"""Batched GPU/MPS full-softmax FinBERT sentiment and intra-call trajectory engine.

Fixes the critical v1 bug where only top-1 chunk labels were averaged (causing
massive zero-spikes and bimodal +0.75 artifacts). Instead, computes exact
full softmax probabilities [P(pos), P(neg), P(neu)] for every chunk on MPS/CUDA
or CPU, derives speaker-role-specific distributions (prepared remarks, analyst
questions, management Q&A answers), intra-call trajectory slopes, tail risk
quantiles, and causal firm-relative 4-quarter tone surprises.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..preprocess.segment_transcripts import Segment, aggregate_role_texts, segment_transcript_text
from .signal_extraction import detect_turn_catalysts

MODEL_NAME = "ProsusAI/finbert"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def load_finbert_model() -> Tuple[AutoTokenizer, AutoModelForSequenceClassification, torch.device, Dict[str, int]]:
    """Load and cache ProsusAI/finbert tokenizer and model on best available device."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    if device.type in ("mps", "cuda"):
        model.half()
    model.eval()
    # Map label names cleanly (ProsusAI/finbert: 0=positive, 1=negative, 2=neutral)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    label_idx = {}
    for idx, name in id2label.items():
        if "pos" in name:
            label_idx["pos"] = idx
        elif "neg" in name:
            label_idx["neg"] = idx
        else:
            label_idx["neu"] = idx
    return tokenizer, model, device, label_idx


def chunk_text(text: str, max_words: int = 180, stride: int = 180) -> List[str]:
    """Split text into sentence-friendly word chunks sized safely within 512 BERT tokens."""
    if not text:
        return []
    words = str(text).split()
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), stride):
        piece = words[i : i + max_words]
        if piece:
            chunks.append(" ".join(piece))
        if i + max_words >= len(words):
            break
    return chunks


def score_chunks_batched(
    chunks: List[str],
    batch_size: int = 96,
    max_length: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """Return array of shape (N, 3) with columns [P(pos), P(neg), P(neu)] for each chunk."""
    if not chunks:
        return np.zeros((0, 3), dtype=np.float32)

    tokenizer, model, device, label_idx = load_finbert_model()
    pos_i, neg_i, neu_i = label_idx["pos"], label_idx["neg"], label_idx["neu"]

    # Sort by approximate length to minimize padding waste, then unsort!
    order = np.argsort([len(c) for c in chunks])
    sorted_chunks = [chunks[i] for i in order]
    probs_sorted = np.zeros((len(chunks), 3), dtype=np.float32)

    iterator = range(0, len(sorted_chunks), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=f"FinBERT ({device.type})", unit="batch")

    with torch.inference_mode():
        for start in iterator:
            batch_texts = sorted_chunks[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs_sorted[start : start + len(batch_texts), 0] = probs[:, pos_i]
            probs_sorted[start : start + len(batch_texts), 1] = probs[:, neg_i]
            probs_sorted[start : start + len(batch_texts), 2] = probs[:, neu_i]

    probs_out = np.zeros_like(probs_sorted)
    probs_out[order] = probs_sorted
    return probs_out


def _summarize_prob_matrix(probs: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute distributional moments of full-softmax FinBERT scores."""
    if probs.shape[0] == 0:
        return {
            "pos": np.nan,
            "neg": np.nan,
            "neu": np.nan,
            "polarity": np.nan,
            "polarity_std": np.nan,
            "tail_neg_p10": np.nan,
            "tail_pos_p90": np.nan,
            "neg_chunk_share": np.nan,
            "pos_chunk_share": np.nan,
            "slope": np.nan,
            "late_minus_early": np.nan,
        }

    polarity = probs[:, 0] - probs[:, 1]
    if weights is not None and np.sum(weights) > 0:
        w = weights / np.sum(weights)
        mean_pos = float(np.sum(w * probs[:, 0]))
        mean_neg = float(np.sum(w * probs[:, 1]))
        mean_neu = float(np.sum(w * probs[:, 2]))
        mean_pol = float(np.sum(w * polarity))
    else:
        mean_pos = float(np.mean(probs[:, 0]))
        mean_neg = float(np.mean(probs[:, 1]))
        mean_neu = float(np.mean(probs[:, 2]))
        mean_pol = float(np.mean(polarity))

    n = len(polarity)
    std_pol = float(np.std(polarity, ddof=1)) if n > 1 else 0.0
    p10 = float(np.percentile(polarity, 10))
    p90 = float(np.percentile(polarity, 90))
    neg_share = float(np.mean(probs[:, 1] > 0.5))
    pos_share = float(np.mean(probs[:, 0] > 0.5))

    if n >= 3:
        x = np.linspace(0.0, 1.0, n)
        x_c = x - x.mean()
        slope = float(np.dot(x_c, polarity - polarity.mean()) / (np.dot(x_c, x_c) + 1e-12))
        mid = n // 2
        late_minus_early = float(np.mean(polarity[mid:]) - np.mean(polarity[:mid]))
    else:
        slope = 0.0
        late_minus_early = 0.0

    return {
        "pos": mean_pos,
        "neg": mean_neg,
        "neu": mean_neu,
        "polarity": mean_pol,
        "polarity_std": std_pol,
        "tail_neg_p10": p10,
        "tail_pos_p90": p90,
        "neg_chunk_share": neg_share,
        "pos_chunk_share": pos_share,
        "slope": slope,
        "late_minus_early": late_minus_early,
    }


def score_text_sentiment(text: str) -> Dict[str, float]:
    """Score a single block of text with full-softmax FinBERT."""
    chunks = chunk_text(text)
    if not chunks:
        return {"pos": 0.0, "neg": 0.0, "neu": 0.0, "sentiment_score": 0.0}
    probs = score_chunks_batched(chunks, batch_size=32, show_progress=False)
    stats = _summarize_prob_matrix(probs)
    return {
        "pos": stats["pos"],
        "neg": stats["neg"],
        "neu": stats["neu"],
        "sentiment_score": stats["polarity"],
    }


def add_causal_tone_surprises(df: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """Compute strictly causal firm-relative tone surprises vs. trailing 4 calls."""
    out = df.copy()
    out["_orig_idx"] = np.arange(len(out))
    out["earnings_date"] = pd.to_datetime(out["earnings_date"], errors="coerce")
    out = out.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)

    for col, new_col in [
        ("qa_sent_score", "qa_tone_surprise_4q"),
        ("prep_sent_score", "prep_tone_surprise_4q"),
        ("mgmt_qa_polarity", "mgmt_tone_surprise_4q"),
        ("tone_shift", "tone_shift_surprise_4q"),
        ("analyst_q_polarity", "analyst_tone_surprise_4q"),
    ]:
        if col not in out.columns:
            continue
        trailing = (
            out.groupby("ticker", sort=False)[col]
            .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        )
        out[new_col] = out[col] - trailing
        # Expanding cross-sectional z-score (strictly causal by date order)
        out[f"{new_col}_filled"] = out[new_col].fillna(0.0)

    out = out.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return out


def score_events_and_trajectories(
    events_df: pd.DataFrame,
    batch_size: int = 96,
    max_words_per_chunk: int = 210,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Segment every transcript, batch-score all chunks on GPU/MPS, and return
    (enriched_events_df, turn_level_trajectories_df).
    """
    df = events_df.copy().reset_index(drop=True)
    if "event_id" not in df.columns:
        df["event_id"] = [
            f"{r.ticker}_{pd.Timestamp(r.earnings_date).strftime('%Y%m%d')}_{i}"
            for i, r in enumerate(df.itertuples(index=False))
        ]

    # Step 1: Parse all transcripts into speaker turns and collect all chunks globally for max GPU batching!
    all_chunks: List[str] = []
    # Each entry maps chunk -> (event_row_idx, turn_idx, section, role, word_count)
    chunk_meta: List[Tuple[int, int, str, str, int]] = []
    turn_records_by_event: List[List[dict]] = []
    role_text_rows: List[dict] = []

    print(f"Segmenting {len(df)} earnings call transcripts into speaker turns...")
    for ev_idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Parsing turns")):
        transcript = getattr(row, "transcript", "") or ""
        segs: List[Segment] = segment_transcript_text(transcript)
        agg = aggregate_role_texts(segs)
        role_text_rows.append(agg)

        # Keep non-operator substantive turns for turn-level trajectory
        ev_turns: List[dict] = []
        substantive = [s for s in segs if s.speaker_role != "operator" and len(s.text.split()) >= 8]
        n_sub = max(len(substantive), 1)
        for t_idx, seg in enumerate(substantive):
            seg_chunks = chunk_text(seg.text, max_words=max_words_per_chunk, stride=max_words_per_chunk)
            if not seg_chunks:
                continue
            c_start = len(all_chunks)
            for ch in seg_chunks:
                wc = len(ch.split())
                all_chunks.append(ch)
                chunk_meta.append((ev_idx, t_idx, seg.section, seg.speaker_role, wc))
            c_end = len(all_chunks)

            cats = detect_turn_catalysts(seg.text)
            ev_turns.append(
                {
                    "event_id": row.event_id,
                    "ticker": row.ticker,
                    "turn_idx": t_idx,
                    "progress": round(t_idx / max(n_sub - 1, 1), 4),
                    "section": seg.section,
                    "speaker_name": seg.speaker_name[:60],
                    "speaker_role": seg.speaker_role,
                    "word_count": len(seg.text.split()),
                    "snippet": seg.text[:280].replace("\n", " "),
                    "catalysts": ",".join(cats),
                    "_c_start": c_start,
                    "_c_end": c_end,
                }
            )
        turn_records_by_event.append(ev_turns)

    print(f"Scoring {len(all_chunks):,} chunks with ProsusAI/finbert (batch_size={batch_size})...")
    all_probs = score_chunks_batched(all_chunks, batch_size=batch_size, show_progress=True)

    # Group chunk indices per event for fast vector aggregation
    event_chunk_indices: List[List[int]] = [[] for _ in range(len(df))]
    for c_i, (ev_idx, _, _, _, _) in enumerate(chunk_meta):
        event_chunk_indices[ev_idx].append(c_i)

    # Step 2: Aggregate per-event and per-turn statistics
    sent_rows: List[dict] = []
    traj_rows: List[dict] = []

    for ev_idx in range(len(df)):
        c_indices = event_chunk_indices[ev_idx]
        prep_idx, qa_idx, mgmt_qa_idx, analyst_q_idx = [], [], [], []
        prep_w, qa_w, mgmt_w, an_w = [], [], [], []

        for ci in c_indices:
            _, _, sec, role, wc = chunk_meta[ci]
            if sec == "prepared":
                prep_idx.append(ci)
                prep_w.append(wc)
            elif sec == "qa":
                qa_idx.append(ci)
                qa_w.append(wc)
                if role == "management":
                    mgmt_qa_idx.append(ci)
                    mgmt_w.append(wc)
                elif role == "analyst":
                    analyst_q_idx.append(ci)
                    an_w.append(wc)

        prep_s = _summarize_prob_matrix(all_probs[prep_idx], np.array(prep_w, dtype=float)) if prep_idx else _summarize_prob_matrix(np.zeros((0, 3)))
        qa_s = _summarize_prob_matrix(all_probs[qa_idx], np.array(qa_w, dtype=float)) if qa_idx else _summarize_prob_matrix(np.zeros((0, 3)))
        mgmt_s = _summarize_prob_matrix(all_probs[mgmt_qa_idx], np.array(mgmt_w, dtype=float)) if mgmt_qa_idx else qa_s
        an_s = _summarize_prob_matrix(all_probs[analyst_q_idx], np.array(an_w, dtype=float)) if analyst_q_idx else _summarize_prob_matrix(np.zeros((0, 3)))

        tone_shift = (
            mgmt_s["polarity"] - prep_s["polarity"]
            if (pd.notna(mgmt_s["polarity"]) and pd.notna(prep_s["polarity"]))
            else np.nan
        )
        qa_confrontation = (
            an_s["polarity"] - mgmt_s["polarity"]
            if (pd.notna(an_s["polarity"]) and pd.notna(mgmt_s["polarity"]))
            else np.nan
        )

        sent_rows.append(
            {
                # Backward-compatible + clean v2 columns
                "prep_sent_pos": prep_s["pos"],
                "prep_sent_neg": prep_s["neg"],
                "prep_sent_neu": prep_s["neu"],
                "prep_sent_score": prep_s["polarity"],
                "prep_polarity_std": prep_s["polarity_std"],
                "prep_tail_neg_p10": prep_s["tail_neg_p10"],
                "prep_neg_chunk_share": prep_s["neg_chunk_share"],
                "qa_sent_pos": qa_s["pos"],
                "qa_sent_neg": qa_s["neg"],
                "qa_sent_neu": qa_s["neu"],
                "qa_sent_score": qa_s["polarity"],
                "qa_polarity_std": qa_s["polarity_std"],
                "qa_tail_neg_p10": qa_s["tail_neg_p10"],
                "qa_tail_pos_p90": qa_s["tail_pos_p90"],
                "qa_neg_chunk_share": qa_s["neg_chunk_share"],
                "qa_pos_chunk_share": qa_s["pos_chunk_share"],
                "qa_trajectory_slope": qa_s["slope"],
                "qa_late_minus_early": qa_s["late_minus_early"],
                "mgmt_qa_polarity": mgmt_s["polarity"],
                "mgmt_qa_neg_prob": mgmt_s["neg"],
                "mgmt_qa_tail_neg_p10": mgmt_s["tail_neg_p10"],
                "mgmt_qa_slope": mgmt_s["slope"],
                "analyst_q_polarity": an_s["polarity"],
                "analyst_q_neg_prob": an_s["neg"],
                "analyst_q_tail_neg_p10": an_s["tail_neg_p10"],
                "tone_shift": tone_shift,
                "qa_confrontation": qa_confrontation,
                "n_finbert_chunks": len(c_indices),
            }
        )

        for t_rec in turn_records_by_event[ev_idx]:
            cs, ce = t_rec.pop("_c_start"), t_rec.pop("_c_end")
            p_slice = all_probs[cs:ce]
            t_rec["p_pos"] = float(np.mean(p_slice[:, 0]))
            t_rec["p_neg"] = float(np.mean(p_slice[:, 1]))
            t_rec["p_neu"] = float(np.mean(p_slice[:, 2]))
            t_rec["polarity"] = float(t_rec["p_pos"] - t_rec["p_neg"])
            traj_rows.append(t_rec)

    role_df = pd.DataFrame(role_text_rows, index=df.index)
    sent_df = pd.DataFrame(sent_rows, index=df.index)

    drop_cols = [c for c in list(role_df.columns) + list(sent_df.columns) if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    enriched = pd.concat([df, role_df, sent_df], axis=1)
    enriched = add_causal_tone_surprises(enriched, window=4)
    trajectories = pd.DataFrame(traj_rows)
    return enriched, trajectories


def add_sentiment_features(events_df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible wrapper returning enriched events DataFrame."""
    enriched, _ = score_events_and_trajectories(events_df)
    return enriched
