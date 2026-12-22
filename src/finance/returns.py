"""Trading-day market-model event study and price caching utilities.

Replaces naive calendar-day offsets with exact trading-day event alignment,
rolling pre-event market-model beta estimation ([-130, -11] trading days),
subsector-matched benchmarks (IBB / IHI / IHF / XLV / XBI), and strictly
non-overlapping announcement vs. post-earnings drift (PEAD) windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from .taxonomy import BENCHMARK_ETFS, add_taxonomy_columns, get_subsector_benchmark

CAR_MIN_DAY = -5
CAR_MAX_DAY = 20
EST_START_OFFSET = -130
EST_END_OFFSET = -11
MIN_EST_OBS = 40


def _normalize_price_df(data, tickers: List[str]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = set(data.columns.get_level_values(0))
            if "Close" in lvl0:
                prices = data["Close"].copy()
            elif "Adj Close" in lvl0:
                prices = data["Adj Close"].copy()
            else:
                prices = data.xs(data.columns.get_level_values(0)[0], axis=1, level=0).copy()
        else:
            if len(tickers) == 1 and tickers[0] in data.columns:
                prices = data[[tickers[0]]]
            elif "Close" in data.columns:
                prices = data["Close"].to_frame(name=tickers[0])
            elif "Adj Close" in data.columns:
                prices = data["Adj Close"].to_frame(name=tickers[0])
            else:
                prices = data.copy()
    else:
        prices = data.to_frame(name=tickers[0])

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index()
    return prices


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    return cache_dir / f"{ticker}.parquet"


def _load_cached_prices(cache_dir: Path, ticker: str) -> Optional[pd.DataFrame]:
    path = _cache_path(cache_dir, ticker)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    if ticker not in df.columns and len(df.columns) == 1:
        df = df.rename(columns={df.columns[0]: ticker})
    return df[[ticker]].sort_index()


def _save_prices_to_cache(cache_dir: Path, ticker: str, prices: pd.DataFrame) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    prices[[ticker]].dropna().to_parquet(_cache_path(cache_dir, ticker))


def download_price_history(
    tickers: Iterable[str],
    start: str,
    end: str,
    price_cache_dir: Optional[Path] = None,
    refresh_cache: bool = False,
) -> pd.DataFrame:
    """Download adjusted close prices for tickers using yfinance with per-ticker caching."""
    tickers = list(dict.fromkeys([str(t).upper().strip() for t in tickers if t]))
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    cache_dir = Path(price_cache_dir) if price_cache_dir else None

    cached_frames: List[pd.DataFrame] = []
    missing: List[str] = []

    if cache_dir and not refresh_cache:
        for ticker in tickers:
            cached = _load_cached_prices(cache_dir, ticker)
            if cached is not None and not cached.empty:
                # Allow 10-day holiday/listing tolerance at boundaries
                coverage_ok = (cached.index.min() <= start_dt + pd.Timedelta(days=10)) and (
                    cached.index.max() >= end_dt - pd.Timedelta(days=10)
                )
                if coverage_ok:
                    cached_frames.append(cached)
                    continue
            missing.append(ticker)
    else:
        missing = tickers.copy()

    downloaded_frames: List[pd.DataFrame] = []
    batch_size = 20
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        data = yf.download(
            batch,
            start=start_dt,
            end=end_dt + pd.Timedelta(days=1),
            auto_adjust=True,
            progress=False,
        )
        if data is None or len(data) == 0:
            continue
        norm = _normalize_price_df(data, batch)
        downloaded_frames.append(norm)
        if cache_dir:
            for ticker in batch:
                if ticker in norm.columns and not norm[ticker].dropna().empty:
                    _save_prices_to_cache(cache_dir, ticker, norm)

    downloaded = pd.concat(downloaded_frames, axis=1) if downloaded_frames else pd.DataFrame()

    all_frames = []
    if not downloaded.empty:
        all_frames.append(downloaded)
    all_frames.extend(cached_frames)
    if not all_frames:
        return pd.DataFrame()

    prices = pd.concat(all_frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.loc[(prices.index >= start_dt) & (prices.index <= end_dt)]
    prices = prices.sort_index()
    return prices


def _price_on_or_before(prices: pd.DataFrame, ticker: str, date: pd.Timestamp) -> Optional[float]:
    if ticker not in prices.columns:
        return None
    series = prices[ticker].dropna().sort_index()
    available = series.loc[series.index <= date]
    if available.empty:
        return None
    return float(available.iloc[-1])


def _price_on_or_after(
    prices: pd.DataFrame,
    ticker: str,
    date: pd.Timestamp,
    offset_to_next_business_day: bool = False,
) -> Optional[float]:
    if offset_to_next_business_day:
        date = pd.Timestamp(date) + pd.offsets.BDay()
    if ticker not in prices.columns:
        return None
    series = prices[ticker].dropna().sort_index()
    available = series.loc[series.index >= date]
    if available.empty:
        return None
    return float(available.iloc[0])


def compute_event_window_returns(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark_ticker: str = "XBI",
    window_days: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Backward-compatible forward window return helper (plus trading-day snapping)."""
    window_days = window_days or [1, 5]
    events = events.copy()
    events["earnings_date"] = pd.to_datetime(events["earnings_date"], errors="coerce")

    for window in window_days:
        ret_col = f"ret_{window}d"
        bench_col = f"bench_ret_{window}d"
        abn_col = f"abn_ret_{window}d"
        stock_returns: List[float] = []
        bench_returns: List[float] = []
        abn_returns: List[float] = []

        for row in events.itertuples():
            event_date = pd.to_datetime(row.earnings_date)
            end_date = event_date + pd.Timedelta(days=window)

            base_price = _price_on_or_before(prices, row.ticker, event_date)
            end_price = _price_on_or_after(prices, row.ticker, end_date)
            bench_base = _price_on_or_before(prices, benchmark_ticker, event_date)
            bench_end = _price_on_or_after(prices, benchmark_ticker, end_date)

            s_ret = np.nan if (base_price is None or end_price is None or base_price == 0) else (end_price - base_price) / base_price
            b_ret = np.nan if (bench_base is None or bench_end is None or bench_base == 0) else (bench_end - bench_base) / bench_base
            stock_returns.append(s_ret)
            bench_returns.append(b_ret)
            abn_returns.append(np.nan if (pd.isna(s_ret) or pd.isna(b_ret)) else s_ret - b_ret)

        events[ret_col] = stock_returns
        events[bench_col] = bench_returns
        events[abn_col] = abn_returns

    return events


def _estimate_market_model(
    stock_rets: np.ndarray,
    bench_rets: np.ndarray,
) -> Tuple[float, float, float]:
    """Estimate (alpha, beta, idio_vol) over pre-event estimation window."""
    mask = np.isfinite(stock_rets) & np.isfinite(bench_rets)
    if mask.sum() < MIN_EST_OBS:
        return 0.0, 1.0, float(np.nanstd(stock_rets[mask])) if mask.sum() >= 5 else np.nan
    x = bench_rets[mask]
    y = stock_rets[mask]
    var_x = float(np.var(x))
    if var_x < 1e-12:
        return 0.0, 1.0, float(np.std(y))
    cov_xy = float(np.cov(x, y, ddof=0)[0, 1])
    beta = float(np.clip(cov_xy / var_x, -0.5, 3.0))
    alpha = float(np.mean(y) - beta * np.mean(x))
    resid = y - (alpha + beta * x)
    idio_vol = float(np.std(resid, ddof=1)) if len(resid) > 2 else np.nan
    return alpha, beta, idio_vol


def compute_trading_day_event_study(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    default_benchmark: str = "XLV",
    car_min_day: int = CAR_MIN_DAY,
    car_max_day: int = CAR_MAX_DAY,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run a full trading-day market-model event study.

    Returns:
        enriched_events: events DataFrame with strictly non-overlapping windows:
            - car_m1_p1: [-1, +1] trading-day market-model CAR (immediate reaction)
            - car_0_p1:  [0, +1] trading-day market-model CAR
            - car_p1_p5: [+1, +5] trading-day market-model CAR (pure 5d PEAD, strictly post-reaction!)
            - car_p1_p10: [+1, +10] trading-day market-model CAR (pure 10d PEAD)
            - car_p1_p20: [+1, +20] trading-day market-model CAR (pure 20d PEAD)
            - raw_ret_m1_p1, raw_ret_p1_p5, raw_ret_p1_p20
            - xbi_abn_m1_p1, xbi_abn_p1_p5, xlv_abn_m1_p1, xlv_abn_p1_p5
            - pre_event_beta, pre_event_vol_20d, pre_event_mom_20d, standardized_car_m1_p1
            - plus backward-compatible ret_1d, abn_ret_1d, ret_5d, abn_ret_5d (trading-day aligned)
        car_panel: long-format daily CAR panel (event_id, ticker, earnings_date, subsector,
            rel_day in [-5..+20], ar_mm, car_mm, ar_xlv, car_xlv, ar_xbi, car_xbi, raw_cum_ret)
    """
    out = add_taxonomy_columns(events.copy())
    out["earnings_date"] = pd.to_datetime(out["earnings_date"], errors="coerce")
    if "event_id" not in out.columns:
        out["event_id"] = [
            f"{r.ticker}_{pd.Timestamp(r.earnings_date).strftime('%Y%m%d')}_{i}"
            for i, r in enumerate(out.itertuples(index=False))
        ]

    # Precompute daily simple returns on aligned trading-day calendar
    prices = prices.sort_index()
    daily_rets = prices.pct_change(fill_method=None)
    trading_dates = daily_rets.index
    n_dates = len(trading_dates)
    rel_days = np.arange(car_min_day, car_max_day + 1)

    # Pre-extract numpy arrays for speed
    ret_arrays: Dict[str, np.ndarray] = {col: daily_rets[col].to_numpy(dtype=float) for col in daily_rets.columns}
    px_arrays: Dict[str, np.ndarray] = {col: prices[col].to_numpy(dtype=float) for col in prices.columns}

    metrics_rows: List[dict] = []
    panel_chunks: List[dict] = []

    for row in out.itertuples(index=False):
        ticker = str(row.ticker).upper().strip()
        event_date = pd.Timestamp(row.earnings_date)
        sub_bench = get_subsector_benchmark(ticker)
        if sub_bench not in ret_arrays:
            sub_bench = default_benchmark if default_benchmark in ret_arrays else next(iter(ret_arrays))

        empty_row = {
            "event_trading_date": pd.NaT,
            "market_model_alpha": np.nan,
            "market_model_beta": np.nan,
            "pre_event_idio_vol": np.nan,
            "pre_event_vol_20d": np.nan,
            "pre_event_mom_20d": np.nan,
            "car_m1_p1": np.nan,
            "car_0_p1": np.nan,
            "car_p1_p5": np.nan,
            "car_p1_p10": np.nan,
            "car_p1_p20": np.nan,
            "scar_m1_p1": np.nan,
            "scar_p1_p5": np.nan,
            "raw_ret_m1_p1": np.nan,
            "raw_ret_p1_p5": np.nan,
            "raw_ret_p1_p20": np.nan,
            "xlv_car_m1_p1": np.nan,
            "xlv_car_p1_p5": np.nan,
            "xlv_car_p1_p20": np.nan,
            "xbi_car_m1_p1": np.nan,
            "xbi_car_p1_p5": np.nan,
            "xbi_car_p1_p20": np.nan,
            "ret_1d": np.nan,
            "bench_ret_1d": np.nan,
            "abn_ret_1d": np.nan,
            "ret_5d": np.nan,
            "bench_ret_5d": np.nan,
            "abn_ret_5d": np.nan,
        }

        if pd.isna(event_date) or ticker not in ret_arrays:
            metrics_rows.append(empty_row)
            continue

        # Snap to first trading day on or after earnings_date
        t0 = int(trading_dates.searchsorted(event_date, side="left"))
        if t0 >= n_dates or t0 < 2:
            metrics_rows.append(empty_row)
            continue

        s_arr = ret_arrays[ticker]
        b_arr = ret_arrays[sub_bench]
        xlv_arr = ret_arrays.get("XLV", b_arr)
        xbi_arr = ret_arrays.get("XBI", b_arr)
        s_px = px_arrays[ticker]

        # Pre-event estimation window [-130, -11]
        est_s = max(0, t0 + EST_START_OFFSET)
        est_e = max(0, t0 + EST_END_OFFSET)
        if est_e > est_s:
            alpha, beta, idio_vol = _estimate_market_model(s_arr[est_s:est_e], b_arr[est_s:est_e])
        else:
            alpha, beta, idio_vol = 0.0, 1.0, np.nan

        # Pre-event 20d realized volatility and momentum [-21, -2] (strictly before [-1, +1]!)
        mom_s = max(0, t0 - 22)
        mom_e = max(0, t0 - 1)
        pre_slice = s_arr[mom_s:mom_e]
        valid_pre = pre_slice[np.isfinite(pre_slice)]
        pre_vol_20d = float(np.std(valid_pre, ddof=1) * np.sqrt(252)) if len(valid_pre) >= 5 else np.nan
        pre_mom_20d = float(np.prod(1.0 + valid_pre) - 1.0) if len(valid_pre) >= 5 else np.nan

        # Compute daily abnormal returns for rel_day in [car_min_day..car_max_day]
        # Note: daily return at index (t0 + k) is price(t0+k)/price(t0+k-1) - 1.
        ar_mm_map: Dict[int, float] = {}
        ar_xlv_map: Dict[int, float] = {}
        ar_xbi_map: Dict[int, float] = {}
        raw_map: Dict[int, float] = {}

        for d in rel_days:
            idx = t0 + int(d)
            if 0 <= idx < n_dates:
                sr = s_arr[idx]
                br = b_arr[idx]
                xr = xlv_arr[idx]
                bi = xbi_arr[idx]
                if np.isfinite(sr):
                    raw_map[int(d)] = float(sr)
                    ar_mm_map[int(d)] = float(sr - (alpha + beta * br)) if np.isfinite(br) else np.nan
                    ar_xlv_map[int(d)] = float(sr - xr) if np.isfinite(xr) else np.nan
                    ar_xbi_map[int(d)] = float(sr - bi) if np.isfinite(bi) else np.nan

        def _window_sum(mp: Dict[int, float], d_start: int, d_end: int) -> float:
            vals = [mp.get(d, np.nan) for d in range(d_start, d_end + 1)]
            if any(pd.isna(v) for v in vals):
                return np.nan
            return float(np.sum(vals))

        def _window_comp(mp: Dict[int, float], d_start: int, d_end: int) -> float:
            vals = [mp.get(d, np.nan) for d in range(d_start, d_end + 1)]
            if any(pd.isna(v) for v in vals):
                return np.nan
            return float(np.prod([1.0 + v for v in vals]) - 1.0)

        # Windows:
        #   Immediate reaction: days 0 and +1 (t-1 close to t+1 close) -> captures BMO (moves on day 0) & AMC (moves on day +1)!
        #   Wait: day 0 return is P(t0)/P(t0-1)-1, day +1 return is P(t0+1)/P(t0)-1.
        #   So summing daily AR on d in {0, 1} equals exact cumulative abnormal return from close(t0-1) to close(t0+1)!
        #   And strictly post-announcement drift [+1 close to +5 close] sums d in {2, 3, 4, 5}!
        car_m1_p1 = _window_sum(ar_mm_map, 0, 1)
        car_0_p1 = _window_sum(ar_mm_map, 1, 1)
        car_p1_p5 = _window_sum(ar_mm_map, 2, 5)
        car_p1_p10 = _window_sum(ar_mm_map, 2, 10)
        car_p1_p20 = _window_sum(ar_mm_map, 2, 20)

        raw_m1_p1 = _window_comp(raw_map, 0, 1)
        raw_p1_p5 = _window_comp(raw_map, 2, 5)
        raw_p1_p20 = _window_comp(raw_map, 2, 20)

        # Standardized CAR (Patell-style volatility scaling)
        scar_m1_p1 = car_m1_p1 / (idio_vol * np.sqrt(2)) if (pd.notna(car_m1_p1) and pd.notna(idio_vol) and idio_vol > 1e-6) else np.nan
        scar_p1_p5 = car_p1_p5 / (idio_vol * np.sqrt(4)) if (pd.notna(car_p1_p5) and pd.notna(idio_vol) and idio_vol > 1e-6) else np.nan

        # Backward-compatible trading-day ret_1d / ret_5d (from t0 close to t0+1 / t0+5)
        ret_1d = _window_comp(raw_map, 1, 1)
        ret_5d = _window_comp(raw_map, 1, 5)
        b_1d = float(xbi_arr[t0 + 1]) if (t0 + 1 < n_dates and np.isfinite(xbi_arr[t0 + 1])) else np.nan
        b_5d_slice = xbi_arr[t0 + 1 : min(n_dates, t0 + 6)]
        b_5d = float(np.prod(1.0 + b_5d_slice) - 1.0) if (len(b_5d_slice) == 5 and np.all(np.isfinite(b_5d_slice))) else np.nan

        metrics_rows.append(
            {
                "event_trading_date": trading_dates[t0],
                "market_model_alpha": alpha,
                "market_model_beta": beta,
                "pre_event_idio_vol": idio_vol,
                "pre_event_vol_20d": pre_vol_20d,
                "pre_event_mom_20d": pre_mom_20d,
                "car_m1_p1": car_m1_p1,
                "car_0_p1": car_0_p1,
                "car_p1_p5": car_p1_p5,
                "car_p1_p10": car_p1_p10,
                "car_p1_p20": car_p1_p20,
                "scar_m1_p1": scar_m1_p1,
                "scar_p1_p5": scar_p1_p5,
                "raw_ret_m1_p1": raw_m1_p1,
                "raw_ret_p1_p5": raw_p1_p5,
                "raw_ret_p1_p20": raw_p1_p20,
                "xlv_car_m1_p1": _window_sum(ar_xlv_map, 0, 1),
                "xlv_car_p1_p5": _window_sum(ar_xlv_map, 2, 5),
                "xlv_car_p1_p20": _window_sum(ar_xlv_map, 2, 20),
                "xbi_car_m1_p1": _window_sum(ar_xbi_map, 0, 1),
                "xbi_car_p1_p5": _window_sum(ar_xbi_map, 2, 5),
                "xbi_car_p1_p20": _window_sum(ar_xbi_map, 2, 20),
                "ret_1d": ret_1d,
                "bench_ret_1d": b_1d,
                "abn_ret_1d": ret_1d - b_1d if (pd.notna(ret_1d) and pd.notna(b_1d)) else np.nan,
                "ret_5d": ret_5d,
                "bench_ret_5d": b_5d,
                "abn_ret_5d": ret_5d - b_5d if (pd.notna(ret_5d) and pd.notna(b_5d)) else np.nan,
            }
        )

        # Build cumulative CAR trajectory anchored at rel_day = -1 (CAR(-1) = 0)
        # Forward cumsum from d=0..car_max_day; backward cumsum for d=-2..-5
        car_mm_curve: Dict[int, float] = {-1: 0.0}
        car_xlv_curve: Dict[int, float] = {-1: 0.0}
        car_xbi_curve: Dict[int, float] = {-1: 0.0}
        raw_curve: Dict[int, float] = {-1: 0.0}

        running_mm = running_xlv = running_xbi = running_raw = 0.0
        for d in range(0, car_max_day + 1):
            v_mm = ar_mm_map.get(d, np.nan)
            v_xlv = ar_xlv_map.get(d, np.nan)
            v_xbi = ar_xbi_map.get(d, np.nan)
            v_raw = raw_map.get(d, np.nan)
            running_mm = running_mm + v_mm if np.isfinite(v_mm) else np.nan
            running_xlv = running_xlv + v_xlv if np.isfinite(v_xlv) else np.nan
            running_xbi = running_xbi + v_xbi if np.isfinite(v_xbi) else np.nan
            running_raw = (1.0 + running_raw) * (1.0 + v_raw) - 1.0 if (np.isfinite(running_raw) and np.isfinite(v_raw)) else np.nan
            car_mm_curve[d] = running_mm
            car_xlv_curve[d] = running_xlv
            car_xbi_curve[d] = running_xbi
            raw_curve[d] = running_raw

        running_mm = running_xlv = running_xbi = running_raw = 0.0
        for d in range(-2, car_min_day - 1, -1):
            # Subtract the return of day (d+1) to step backward from t=-1
            v_mm = ar_mm_map.get(d + 1, np.nan)
            v_xlv = ar_xlv_map.get(d + 1, np.nan)
            v_xbi = ar_xbi_map.get(d + 1, np.nan)
            v_raw = raw_map.get(d + 1, np.nan)
            running_mm = running_mm - v_mm if np.isfinite(v_mm) else np.nan
            running_xlv = running_xlv - v_xlv if np.isfinite(v_xlv) else np.nan
            running_xbi = running_xbi - v_xbi if np.isfinite(v_xbi) else np.nan
            running_raw = (1.0 + running_raw) / (1.0 + v_raw) - 1.0 if (np.isfinite(running_raw) and np.isfinite(v_raw) and (1.0 + v_raw) != 0) else np.nan
            car_mm_curve[d] = running_mm
            car_xlv_curve[d] = running_xlv
            car_xbi_curve[d] = running_xbi
            raw_curve[d] = running_raw

        for d in rel_days:
            d_int = int(d)
            panel_chunks.append(
                {
                    "event_id": row.event_id,
                    "ticker": ticker,
                    "subsector": row.subsector,
                    "rel_day": d_int,
                    "ar_mm": ar_mm_map.get(d_int, np.nan),
                    "car_mm": car_mm_curve.get(d_int, np.nan),
                    "car_xlv": car_xlv_curve.get(d_int, np.nan),
                    "car_xbi": car_xbi_curve.get(d_int, np.nan),
                    "raw_cum_ret": raw_curve.get(d_int, np.nan),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows, index=out.index)
    # Drop overlapping legacy columns before joining
    overlap = [c for c in metrics_df.columns if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    out = pd.concat([out, metrics_df], axis=1)
    car_panel = pd.DataFrame(panel_chunks)
    return out, car_panel
