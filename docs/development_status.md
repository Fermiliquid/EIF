# Enhanced Index Funds — Development Status

Last updated: 2026-12-08  
Checkpoint: **57-feature data generation complete (researcher-confirmed); statistical factor research next.**

## 1. Research objective

Develop a quantitative enhanced-index strategy for the Chinese A-share market using historical L2 market data, machine learning and benchmark-relative portfolio optimization. Benchmark: CSI 300.

The objective is both a reproducible research project and systematic learning of quantitative finance, statistics, SQL, Python and software engineering.

## 2. Status and evidence

| Milestone | Status | Evidence / remaining verification |
|---|---|---|
| L2 preprocessing and Parquet primitives | Completed | Historical audit, 2026-11-24 |
| DuckDB DataCatalog | Implemented | Prior development checkpoint |
| Provisional equity universe filtering | Implemented | Official point-in-time membership still unresolved |
| Corporate-action-aware reference-price history | Implemented | Independent verification still unresolved; invalid transitions segment history |
| CSI 300 benchmark ingestion | Implemented | Calendar coverage reconciled to primitive history; independent price verification pending |
| 57 active feature definitions and modules | Implemented, synthetically validated | Previous feature tests; benchmark features additionally checked on 600519.SH |
| FeatureEngine / persistent feature generation | Completed operationally, researcher-confirmed | Latest code, integration test logs and storage layout to be reconciled against fresh source export |
| Generated historical 57-feature panel | Completed, researcher-confirmed | Exact row counts, date span, schema, missingness, universe and final storage metadata not yet supplied in this checkpoint |
| Full-panel empirical audit | Pending documented results | Do not equate successful generation with verified research readiness |
| Factor research dataset and forward labels | Next prerequisite; not confirmed implemented | Validate return alignment before target-dependent analysis |
| Statistical factor analysis | Next milestone; proposed | No empirical IC, ICIR or other factor results recorded yet |
| Predictive model training and portfolio backtesting | Not started / not confirmed | Subsequent milestones |

The researcher confirmed on 2026-12-08 that the data containing 57 features has been generated. This supersedes the 2026-12-03 checkpoint's pending FeatureEngine implementation status. It does not independently establish that every integration test passed or that every expected trading date is present. The most recent available prior snapshot is dated 2026-12-03; use the new server-side export as the authoritative implementation record.

## 3. Data engineering and conventions

- Primitive history: 2017-01-03 to 2026-11-19; 2,398 observed sessions.
- Daily primitives, five-minute intraday states and spread distributions stored in Parquet.
- DuckDB-based catalog and SQL feature query builders.
- Provisional equity universe filtering and reference-price return history implemented; invalid price transitions trigger independent price-history segments.
- Missing observations preserved by design. Verify this in final output.
- Prices: CNY/share convention; volume: shares; traded notional: CNY. Volume/notional conversion factors provisionally 1.0; absolute depth units remain unverified.

CSI 300 historical price index:

- Path: `data/reference/csi300_daily.parquet`.
- Source: Sina Finance via AKShare.
- Period: 2002-01-04 to 2026-11-19; 6,034 observations.
- Calendar coverage against primitive history: 100% (prior checkpoint).
- Catalog registration implemented; pre-2017 observations retained for warm-up.

See `data_dictionary.md` for schemas, historical audit evidence and feature-panel inventory.

## 4. Feature engineering

Original design: 64 features. Baseline: 57 active features, retaining original identifiers.

| Feature family | Active | Original |
|---|---:|---:|
| Price and momentum | 12 | 12 |
| Volatility and statistics | 10 | 10 |
| Trading activity | 6 | 8 |
| Liquidity | 6 | 7 |
| Microstructure | 7 | 7 |
| Market context | 16 | 20 |
| Total | 57 | 64 |

Deferred: F25 (free-float turnover), F30 (free-float capitalization), F33 (normalized five-level depth), F52 (market turnover activity surprise), F61 (industry daily return), F62 (20-day industry excess momentum), F64 (industry momentum percentile). Free-float acquisition was deferred because the available public dataset ends on 2026-03-03. Do not renumber features or silently change mathematical definitions.

Statistical classification (from research definitions):

- 46 stock-varying features: F01–F44 excluding F25, F30, F33; plus F57–F60 and F63.
- 11 common market-state features: F45–F51 and F53–F56. A daily cross-sectional IC is undefined for a constant feature, not zero. Investigate time-series and regime-conditioning information separately.

Known feature modules from the prior checkpoint: `features/daily.py`, `features/rolling.py`, `features/distribution.py`, `features/intraday.py`, `features/market.py`. The previously proposed engine/test locations were `src/eif/engine.py` and `tests/test_feature_engine.py`. Confirm current module names, storage format and interfaces from the fresh source snapshot rather than assuming proposed architecture was implemented verbatim.

## 5. Current milestone — Statistical factor research

Objective: establish statistical evidence and economic interpretation of the generated features before production model training. Retain all 57 features initially; low standalone IC is not sufficient grounds for removing interaction, risk or context variables.

### Phase A — Research-ready panel and experimental design (first task)

- Inspect fresh source export, generated Parquet metadata and recent validation logs.
- Verify actual feature columns and IDs, unique `(date, wind_code)` keys, data types, observed dates, universe membership, stock counts by date, missing/NaN/Inf ratios, and common-market-feature constancy within each day.
- Audit chronological feature availability, rolling warm-up, price-history segmentation and universe rules. Preserve missing observations and distinguish warm-up from invalid or absent observations.
- Construct next-session stock log return labels using verified reference-price transitions and an exchange-session calendar. Do not use a naive next observed stock row when a session is missing. No label on invalid transitions; final unavailable forward labels remain missing.
- Distinguish close-to-close statistical target from returns attainable after full-session features become available. Decide execution timing separately; no assumption of execution at a close already used in features.
- Freeze chronological discovery/training, validation and untouched final test periods before inspecting predictive relationships. Candidate only: 2017–2022 / 2023–2024 / 2025–2026, subject to actual coverage, warm-up and researcher approval. Prevent target horizons crossing split boundaries; past input history can be used across boundaries if available at prediction time.

### Phase B — First statistical implementation (after Phase A confirmed)

For the 46 stock-varying features, calculate on discovery data only initially:

- Feature descriptive statistics, missingness, daily dispersion and distribution drift.
- Daily Pearson IC and Spearman Rank IC across eligible stocks with valid feature–label pairs; record paired sample counts, ties, exclusions and undefined correlations.
- Mean IC, sample standard deviation, unannualized ICIR = mean(IC)/SD(IC), positive-IC fraction, time-series stability and valid-day count. Report Pearson and Rank IC variants separately.
- HAC/Newey–West standard errors, t-statistics and confidence intervals for mean IC; document bandwidth choice. Multiple-testing adjustment for a prespecified primary hypothesis family (e.g. Holm, or an appropriate FDR procedure). Do not treat stock-day rows as independent replicates.
- Quantile forward returns, top-minus-bottom spread and coverage; initial diagnostic portfolios are not executable backtests.

Output: date-by-feature IC panel, feature summary table and quantile-return panel; proposed formats are Parquet/CSV plus a reproducible research report. Exact filenames and implementation architecture to be chosen after source inspection.

### Phase C — Further research (proposed, not implemented)

- Yearly / rolling IC stability; block bootstrap of trading dates, shared blocks for joint comparisons; signal decay across prespecified horizons, accounting for overlapping returns.
- Cross-sectional feature correlations, redundancy and collinearity diagnostics; partial correlations and Fama–MacBeth regressions; risk exposures/neutralization once point-in-time controls are available.
- Quantile response shapes and nonlinear information; PCA for diagnostics, not automatic feature elimination.
- Common market-state features: time-series relationships with future market return, volatility and cross-sectional dispersion; conditional factor IC and interactions using observable-at-t regimes.
- Validation-period confirmation and later baseline model comparisons / ablations. Keep final test untouched until research decisions are frozen. Track all tested transformations, horizons and specifications.

No IC/ICIR results, significance claims, feature exclusions or chosen hyperparameters have yet been established. Finish and validate one phase at a time.

## 6. Subsequent milestones

1. Complete Phase A (panel/label audit and research split).
2. Implement and validate Phase B (descriptive statistics, IC/ICIR, inference, quantiles).
3. Extend to Phase C robustness, dependence, redundancy and market-state analyses.
4. Decide normalization, missing-value treatment and supervised dataset construction using discovery data; implement leakage-safe chronological splits.
5. Train simple baseline alpha models (e.g. linear/Ridge and tree-based models); compare out-of-sample.
6. Develop Transformer/RAVEN only after baseline validation.
7. Build CSI 300-relative portfolio optimization, realistic costs and tradability constraints; backtest.
8. Conduct feature ablation studies and final evaluation.

## 7. Training data design (existing research intention)

- Daily panel granularity: security × trading session.
- Historical input window: 120 trading sessions; 57 feature dimensions, configurable.
- Per-stock input tensor: `120 × 57` (before any optional masks or auxiliary data).
- Target: next-session stock log return, subject to valid transitions.
- Store daily observations; construct overlapping training windows dynamically rather than duplicating them in persistent storage.
- Exact label column, tensor API and normalization not yet fixed by this checkpoint.

## 8. Open methodological and engineering issues

- Official point-in-time ordinary-equity universe, instrument classification and official exchange calendar.
- Independent corporate-action / reference-price and benchmark price verification.
- Final feature panel audit, missingness and actual coverage; runtime/memory and storage metadata not recorded here.
- Exact feature availability, label alignment, suspensions and price limits; execution-time convention.
- Historical benchmark constituent weights, free-float and industry data.
- Missing-value handling and normalization; risk/industry controls.
- Research split selection, inference settings and feature selection policy.

## 9. Handoff and development workflow

At the start of any new AI session, provide `enhanced_index_fund_research_notes.tex`, `data_dictionary.md`, `development_status.md`, and a freshly exported `eif_source_snapshot.txt`. Read all before proposing implementation. The latest actual code takes precedence over older proposals; research definitions and documented data conventions must not be silently changed. Include the panel audit output and test logs where available. If source and docs conflict, report the conflict and reconcile rather than guessing.

The researcher manually transfers code and runs tests on the Linux server. Prefer complete Python files when practical; explain objective, mathematical definitions/economic intuition, input/output, architecture, code and validation methodology. Work incrementally, preserving existing interfaces and missing values. Avoid leakage, look-ahead and survivorship bias. Do not progress to the next phase until the researcher confirms the current implementation works. Update this status after each milestone, distinguishing proposed, implemented, executed and validated work.
