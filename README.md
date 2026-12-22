# Biotech Earnings NLP (v2.0)

> **Turn-by-turn FinBERT sentiment waveforms, directional FDA/clinical catalyst extraction, and leak-free trading-day market-model event studies across 2,537 S&P 500 Health Care earnings calls (2013–2025).**

### Animated Signal & Event-Study Previews

| Event-Study CAR[-5, +20] Evolution | Live Earnings Call Waveform Replay (Biogen Q3 2019 · Aducanumab) |
| :---: | :---: |
| ![Event-study CAR evolution](assets/animations/event_study_car_evolution.gif) | ![Call sentiment waveform](assets/animations/call_sentiment_waveform.gif) |

| 11-Year Biotech & Health Care Tone Regimes (2014–2024) | Out-of-Sample Walk-Forward Long–Short Backtest (2017–2025) |
| :---: | :---: |
| ![Biotech regime timeline](assets/animations/biotech_regime_timeline.gif) | ![Walk-forward alpha backtest](assets/animations/walkforward_alpha_backtest.gif) |

*(Crisp 30fps H.264 `.mp4` masters of all four motion graphics are also saved in `assets/animations/`.)*

---

## What Changed in the v2.0 Complete Overhaul

The original prototype suffered from several hidden data-engineering and econometric bugs that buried real linguistic signal beneath artifacts. Version 2.0 rebuilds every layer from scratch:

| Pipeline Layer | Legacy v1 | Overhauled v2.0 |
| :--- | :--- | :--- |
| **Transcript Splitting** | Naive `q&a` regex triggered on opening boilerplate (`"Later, we will conduct a Q&A..."`), corrupting ~50% of calls | Speaker-turn parser with role attribution (`prepared`, `analyst`, `management`, `operator`): **99.7% valid Prep+Q&A splits** (2,529 / 2,537) and **123,932 scored turns** |
| **FinBERT Scoring** | Averaged only top-1 chunk confidences (`16.6%` exact zeros, `19.7%` artificial `>0.5` spike) | Batched FP16 GPU/MPS **full-softmax** `E[P(pos) − P(neg)]` (`0.0%` zero-spike artifact), tail P10 negativity, intra-call slope, and **causal 4-quarter firm-relative tone surprise** |
| **Biotech Catalysts** | Counted `"FDA-approved"` and `"breakthrough designation"` as *risk terms* | Directional separation of **Bullish Catalysts** (approvals, breakthrough/fast-track, primary endpoint met, guidance raises) vs. **Bearish Risks** (CRL, clinical hold, adverse events/DLT, guidance cuts) |
| **Event Study & Benchmarks** | Calendar-day offsets; high-beta `XBI` subtracted from insurers/hospitals (`UNH`, `HCA`) | Exact **trading-day** `[-5, +20]` market-model CAR with rolling `[-130, -11]` beta against GICS subsector ETFs (`IBB`, `IHI`, `IHF`, `XLV`) |
| **Econometrics & Leakage** | Exact collinearity (`Cond. No = 2.78e+14`); `beat_miss_flag = sign(ret_1d)` leaked into overlapping `abn_ret_5d` | Orthogonalized canonical features (**Max VIF = 2.17**), ticker-clustered SEs + year FE, and strictly non-overlapping `CAR[-1,+1]` vs. post-announcement drift `CAR[+1,+5/+20]` |
| **Walk-Forward Signal (`CAR[-1,+1]`)** | OOS Spearman IC = **`+0.060`** (`p = 0.011`, ICIR `0.73`) | OOS Spearman IC = **`+0.193`** (`p = 7.2e-17`, **ICIR `3.13`**, **+295 to +302 bps** Q5−Q1 spread) — **3.24× higher IC** |
| **Graphics & Apps** | Static dark neon-cyan matplotlib plots + basic single-page Streamlit | **6 publication-grade 300-DPI figures**, **4 30fps MP4/GIF animations**, a **React + Framer Motion Signal Studio (`web/`)**, and a **Plotly-powered Streamlit app** |

---

## Key Empirical Findings (2,448 Matched Events · 61 S&P 500 Health Care Issuers)

1. **Fixing the NLP pipeline unlocks strong, consistent announcement-window information content (`CAR[-1, +1]`)**:
   - In strict chronological walk-forward validation (`2017–2025`, `n = 1,833` out-of-sample calls), **Ridge Fusion (NLP v2 + TF-IDF SVD)** achieves **Spearman IC = `+0.193` (`p = 7.2e-17`)**, **Annual ICIR = `3.13`**, and a **+295 to +302 bps Q5 − Q1 abnormal return spread** (vs. `+0.060` IC for the v1 baseline).
   - **Strongest independent drivers** in ticker-clustered, year-FE OLS (all BH-FDR `q < 0.02`): **Firm-Relative Q&A Tone Surprise vs. 4Q**, **Analyst Question Polarity** (analysts are on average `0.201` polarity points more skeptical than management answers), **Prepared Remarks Polarity**, **Net Guidance Raise/Cut**, and **Intra-Call Q&A Slope**.
2. **Large-cap Health Care markets price most call language immediately — residual post-earnings drift is modest and realistic**:
   - Entered strictly **after** `t+1` close (zero overlap with the announcement return), 20-trading-day post-earnings drift (`CAR[+1, +20]`) shows modest positive out-of-sample predictability (**ElasticNet IC = `+0.041`, ICIR = `0.72`**, **Q5−Q1 = `+54` to `+81 bps`** across models).
   - A strictly causal expanding-threshold Long Q5 / Short Q1 20-day drift portfolio (`802` OOS trades, 5% per trade) yields **+9.8% gross / +5.5% net** after 10 bps round-trip costs (**Net Sharpe = `0.22`**, Gross Sharpe = `0.37`, Max DD = `-5.5%`).
3. **Subsector stratification matters**:
   - Across GICS subsectors, **Life Sciences Tools** (`IC = +0.24***` for Prepared Tone Surprise, `+0.22***` for Analyst Tone) and **MedTech** (`+0.17***`) exhibit the sharpest contemporaneous tone alignment, while **Biotech & Biopharma** carries higher event volatility driven by binary clinical/regulatory readouts (e.g., Biogen's Q3 2019 aducanumab call: `+23.5%` `CAR[-1,+1]`).

---

## Publication Figures (`assets/plots/`)

| Methodological Overhaul Audit (v1 vs. v2) | Event-Study CAR[-5, +20] by Tone Surprise |
| :---: | :---: |
| ![v1 vs v2 audit](assets/plots/fig2_old_vs_new_nlp_audit.png) | ![Event study CAR](assets/plots/fig1_event_study_car.png) |

| Subsector × NLP Signal Heatmap | Iconic Call Anatomy (Biogen Q3 2019) |
| :---: | :---: |
| ![Subsector heatmap](assets/plots/fig3_subsector_catalyst_heatmap.png) | ![Call anatomy](assets/plots/fig4_call_anatomy_showcase.png) |

| Walk-Forward ML Benchmark & Drivers | Out-of-Sample Drift Portfolio Backtest |
| :---: | :---: |
| ![Walk-forward models](assets/plots/fig5_walkforward_models_and_ic.png) | ![Quintile backtest](assets/plots/fig6_quintile_portfolio_backtest.png) |

---

## Interactive Apps

### 1. Animated React + Framer Motion Signal Studio (`web/`)
Features an interactive **Turn-by-Turn Call Waveform Player** (press Play to scrub through real FinBERT polarity & FDA/clinical catalysts turn-by-turn), an **Event-Study Lab** (toggle subsector, signal, and benchmark ETF), **v1 → v2 Audit**, **Walk-Forward ML Explorer**, and **61-Issuer Landscape**.

```bash
cd web
npm install
npm run dev
```

### 2. Plotly-Powered Streamlit Dashboard (`app.py`)
```bash
streamlit run app.py
```

---

## Reproducible Pipeline

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Ingest S&P 500 Health Care transcripts (cached in data_processed/events_base.parquet)
python -m src.ingest.hf_ingest --config config/config.yaml

# 3. Compute trading-day market-model event study (CAR[-5..+20] + subsector benchmarks)
python -m src.finance.compute_returns_for_events --config config/config.yaml

# 4. Run speaker-turn parser + FP16 GPU/MPS Full-Softmax FinBERT + linguistics + catalysts
python -m src.features.build_all_features --config config/config.yaml --batch-size 96

# 5. Run leak-free econometrics, walk-forward ML, 6 plots, 4 MP4/GIF animations, and React JSON export
python -m src.analysis.save_figs_and_tables --config config/config.yaml

# 6. Run unit & regression test suite
pytest -q
```

---

## Repository Structure

```text
.
├── assets/
│   ├── animations/          # 30fps H.264 MP4s + GitHub-ready palettegen GIFs
│   └── plots/               # 6 publication-grade 300-DPI editorial PNGs
├── config/config.yaml       # Universe, subsector benchmarks, and artifact paths
├── src/
│   ├── ingest/              # HuggingFace S&P 500 transcript ingestion
│   ├── preprocess/          # High-precision speaker-turn & Q&A boundary parser
│   ├── finance/             # GICS taxonomy + trading-day market-model event study
│   ├── features/            # FP16 GPU/MPS full-softmax FinBERT, linguistics & directional catalysts
│   ├── analysis/            # Clustered FE OLS, VIF diagnostics, walk-forward ML & backtest
│   └── viz/                 # Editorial theme, 6 static figures, 4 animations, web JSON exporter
├── web/                     # Vite + React + TypeScript + Tailwind + Framer Motion studio
├── app.py                   # Modern Plotly-powered Streamlit dashboard
└── tests/                   # 22 unit & regression tests (pytest)
```
