export interface SubsectorInfo {
  key: string;
  label: string;
  short_label: string;
  benchmark: string;
  color: string;
  n_tickers: number;
  n_events: number;
}

export interface AuditData {
  legacy_valid_split_pct: number;
  v2_valid_split_pct: number;
  legacy_zero_spike_pct: number;
  v2_zero_spike_pct: number;
  legacy_ic_car1: number;
  v2_qa_ic_car1: number;
  v2_surprise_ic_car1: number;
  legacy_ols_cond_no: string;
  v2_max_vif: number;
  deciles: { decile: number; legacy_pct: number; v2_pct: number }[];
  hist_comparison: { bin: number; legacy: number; v2: number }[];
}

export interface BacktestStats {
  score_col: string;
  horizon?: string;
  n_trades: number;
  n_long: number;
  n_short: number;
  mean_long_bps: number;
  mean_short_bps: number;
  mean_ls_spread_bps: number;
  hit_rate_gross: number;
  cum_return_gross: number;
  cum_return_net: number;
  sharpe_gross: number;
  sharpe_net: number;
  max_drawdown_net: number;
}

export interface OverviewData {
  n_events: number;
  n_events_with_car: number;
  n_tickers: number;
  n_turns_scored: number;
  date_min: string;
  date_max: string;
  subsectors: SubsectorInfo[];
  audit: AuditData;
  backtest_summary: Record<string, BacktestStats>;
}

export interface CarPoint {
  day: number;
  top_mean: number;
  top_lo: number;
  top_hi: number;
  mid_mean: number;
  bot_mean: number;
  bot_lo: number;
  bot_hi: number;
}

export interface CarCurvesBundle {
  signals: { key: string; label: string }[];
  curves: Record<string, Record<string, Record<string, CarPoint[]>>>;
}

export interface CallTurn {
  idx: number;
  section: "prepared" | "qa";
  speaker: string;
  role: "management" | "analyst" | "other";
  words: number;
  polarity: number;
  smooth: number;
  p_pos: number;
  p_neg: number;
  catalysts: string[];
  snippet: string;
}

export interface FeaturedCall {
  event_id: string;
  ticker: string;
  company: string;
  subsector: string;
  subsector_label: string;
  date: string;
  is_showcase: boolean;
  prep_polarity: number;
  qa_polarity: number;
  mgmt_qa_polarity: number;
  analyst_q_polarity: number;
  tone_shift: number;
  qa_tone_surprise_4q: number | null;
  car_m1_p1_pct: number;
  car_p1_p5_pct: number | null;
  car_p1_p20_pct: number | null;
  bullish_catalysts: number;
  bearish_catalysts: number;
  turns: CallTurn[];
}

export interface RegimePoint {
  qtr: string;
  qa_polarity: number;
  prep_polarity: number;
  biopharma_polarity: number;
  tone_shift: number;
  risk_per_1k: number;
  hedge_per_1k: number;
  bull_cat: number;
  bear_cat: number;
  n_calls: number;
}

export interface CompanyPoint {
  ticker: string;
  company: string;
  subsector: string;
  subsector_label: string;
  n_calls: number;
  mean_qa_polarity: number;
  mean_prep_polarity: number;
  mean_tone_shift: number;
  mean_risk_1k: number;
  mean_bull_cat: number;
  mean_bear_cat: number;
  mean_car_m1_p1: number;
  vol_car_m1_p1: number;
  mean_car_p1_p20: number;
}

export interface ModelsBundle {
  walkforward_summary: {
    target: string;
    model: string;
    n_oos: number;
    spearman_ic: number;
    spearman_p: number;
    pearson_r: number;
    mean_annual_ic: number;
    icir: number;
    q5_minus_q1_bps: number;
    q5_minus_q1_t: number;
    q5_minus_q1_p: number;
    directional_hit_rate: number;
  }[];
  feature_importance: {
    target: string;
    feature: string;
    label: string;
    perm_importance: number;
    ridge_std_coef_bps: number;
  }[];
  univariate_screen: {
    subsector: string;
    outcome: string;
    feature: string;
    label: string;
    n: number;
    spearman_ic: number;
    spearman_p: number;
    spearman_q_fdr: number;
    q5_minus_q1_bps: number;
  }[];
  tail_risk: {
    target: string;
    model: string;
    n_oos: number;
    base_rate: number;
    roc_auc: number;
    pr_auc: number;
    f1_top20pct: number;
    precision_top20pct: number;
    recall_top20pct: number;
  }[];
  ols_contemp: {
    feature: string;
    label: string;
    coef_bps: number;
    t_stat: number;
    p_value: number;
    q_value_fdr: number | null;
  }[];
  vif: { feature: string; label: string; vif: number }[];
  backtest_summary: Record<string, BacktestStats>;
  backtest_curves: Record<
    string,
    {
      date: string;
      ticker: string;
      position: number;
      trade_ret_pct: number;
      cum_gross_pct: number;
      cum_net_pct: number;
      drawdown_pct: number;
    }[]
  >;
}
