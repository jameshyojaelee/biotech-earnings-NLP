"""Compute trading-day market-model event-study returns for all earnings events."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from .returns import compute_trading_day_event_study, download_price_history
from .taxonomy import BENCHMARK_ETFS

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_event_returns(config_path: Path = DEFAULT_CONFIG, refresh_cache: bool = False) -> pd.DataFrame:
    config = load_config(config_path)
    base_path = Path(config.get("events_base_path", "data_processed/events_base.parquet"))
    out_path = Path(config.get("events_with_returns_path", "data_processed/events_with_returns.parquet"))
    panel_path = Path(config.get("car_panel_path", "data_processed/event_car_panel.parquet"))
    cache_dir = Path(config.get("price_cache_dir", "data_raw/prices"))

    events = pd.read_parquet(base_path)
    events["earnings_date"] = pd.to_datetime(events["earnings_date"], errors="coerce")

    start_date = config.get("price_start_date", "2012-06-01")
    end_date = config.get("price_end_date", "2025-06-30")
    # Ensure at least 200 days of pre-event history before the earliest earnings date
    min_ev = events["earnings_date"].min()
    if pd.notna(min_ev):
        needed_start = (min_ev - pd.Timedelta(days=230)).strftime("%Y-%m-%d")
        if needed_start < start_date:
            start_date = needed_start

    tickers = sorted(events["ticker"].dropna().astype(str).str.upper().unique().tolist())
    all_symbols = list(dict.fromkeys(tickers + BENCHMARK_ETFS))

    print(f"Downloading/loading daily prices for {len(all_symbols)} symbols ({start_date} to {end_date})...")
    prices = download_price_history(
        all_symbols,
        start=start_date,
        end=end_date,
        price_cache_dir=cache_dir,
        refresh_cache=refresh_cache,
    )
    missing_tickers = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing_tickers:
        print(f"Warning: missing price history for {len(missing_tickers)} tickers: {missing_tickers}")

    enriched, car_panel = compute_trading_day_event_study(events, prices)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(out_path, index=False)
    car_panel.to_parquet(panel_path, index=False)

    valid_m1_p1 = enriched["car_m1_p1"].notna().sum()
    valid_p1_p5 = enriched["car_p1_p5"].notna().sum()
    valid_p1_p20 = enriched["car_p1_p20"].notna().sum()
    print(
        f"Saved {len(enriched)} events to {out_path} and {len(car_panel):,} CAR rows to {panel_path}\n"
        f"Coverage: CAR[-1,+1]={valid_m1_p1}/{len(enriched)}, CAR[+1,+5]={valid_p1_p5}/{len(enriched)}, "
        f"CAR[+1,+20]={valid_p1_p20}/{len(enriched)}"
    )
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute trading-day market-model returns for earnings events.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()
    run_event_returns(Path(args.config), refresh_cache=args.refresh_cache)


if __name__ == "__main__":
    main()
