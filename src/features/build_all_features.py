"""End-to-end NLP feature builder: speaker segmentation, GPU FinBERT, linguistics & catalysts."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd
import yaml

from .sentiment_finbert import score_events_and_trajectories
from .signal_extraction import add_signal_features
from .text_stats import compute_qa_text_features

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_all_features(
    config_path: Path = DEFAULT_CONFIG,
    batch_size: int = 64,
) -> pd.DataFrame:
    t0 = time.time()
    config = load_config(config_path)
    in_path = Path(config.get("events_with_returns_path", "data_processed/events_with_returns.parquet"))
    out_path = Path(config.get("events_with_features_path", "data_processed/events_with_features.parquet"))
    traj_path = Path(config.get("trajectories_path", "data_processed/call_trajectories.parquet"))

    events = pd.read_parquet(in_path)
    print(f"Loaded {len(events)} events from {in_path}")

    enriched, trajectories = score_events_and_trajectories(events, batch_size=batch_size)
    print("Computing pragmatic linguistics & uncertainty metrics...")
    enriched = compute_qa_text_features(enriched)
    print("Extracting directional biotech clinical/regulatory catalysts...")
    enriched = add_signal_features(enriched, text_column="qa_text")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(out_path, index=False)
    trajectories.to_parquet(traj_path, index=False)

    elapsed = time.time() - t0
    print(
        f"Done in {elapsed:.1f}s! Saved {len(enriched)} events ({len(enriched.columns)} cols) to {out_path} "
        f"and {len(trajectories):,} turn trajectories to {traj_path}"
    )
    print("\nQuick FinBERT v2 distribution QC:")
    for col in ["prep_sent_score", "qa_sent_score", "mgmt_qa_polarity", "analyst_q_polarity", "tone_shift", "qa_tone_surprise_4q"]:
        s = enriched[col].dropna()
        print(f"  {col:22s}: mean={s.mean():+.4f}, std={s.std():.4f}, q10={s.quantile(0.1):+.4f}, med={s.median():+.4f}, q90={s.quantile(0.9):+.4f}")
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all v2 NLP features with MPS FinBERT.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    build_all_features(Path(args.config), batch_size=args.batch_size)


if __name__ == "__main__":
    main()
