# EIF — Data Dictionary & Audit Summary

**Documentation updated:** 2026-12-08  
**Historical primitive audit date:** 2026-11-24  
**Source:** `venvoo/china-a-share-l2-level2-limit-order-book-tick-data` (Hugging Face); extracted using `scripts/build_eif_primitives.py`. Source revision not recorded in the supplied audit log.  
**Audit:** `scripts/audit_data.py` — full daily history; sampled intraday and spread data on 2017-01-03, 2021-12-08 and 2026-11-19.

## 1. Historical primitive dataset inventory (2026-11-24 audit)

All three datasets are stored as daily Parquet files (`date=YYYYMMDD.parquet`), spanning **2017-01-03 to 2026-11-19**.

| Dataset | Relative path | Columns | Files | Size (GiB) | Granularity |
|---|---|---:|---:|---:|---|
| Daily primitives | `data/daily/primitives/` | 33 | 2,398 | 1.760 | Security × date |
| Intraday states | `data/intraday/5min/` | 15 | 2,398 | 16.850 | Security × date × session × bar |
| Spread distribution | `data/intraday/spread_distribution/` | 4 | 2,398 | 28.213 | Security × date × distinct spread |
| **Total** | | | **7,194** | **46.823** | |

- All three datasets share the same 2,398 observed dates; no invalid filenames or date mismatches.
- Daily panel: **12,630,778 security-day records**, 45,014 distinct `wind_code` values; no duplicate `(date, wind_code)` keys.
- **Universe warning:** 2024 alone contains 39,219 distinct codes, versus 7,517 in 2023 and 9,811 in 2025. The dataset must not be treated as an exclusively ordinary A-share equity universe without instrument classification and identifier validation. Observed dates are not yet reconciled with an official exchange calendar.

## 2. Schema and feature lineage

### 2.1 Daily primitives

Primary key: `(date, wind_code)` (empirically unique).

| Group | Columns | Definition / use |
|---|---|---|
| Identifiers | `date`, `wind_code`, `ex_code` | Trading date, security code, exchange code |
| Prices | `open`, `high`, `low`, `close`, `prev_close` | Daily OHLC and provider reference previous close |
| Activity | `volume`, `notional`, `close30_notional` | Daily traded quantity, turnover and late-session turnover |
| Snapshot diagnostics | `snapshot_count`, `first_time`, `last_time` | Number and time bounds of raw observations |
| Spread | `spread_mean`, `spread_p90`, `spread_coverage_seconds` | Duration-weighted mean, p90 and valid observation duration |
| Depth | `depth5_mean`, `depth5_mean_sq`, `depth_coverage_seconds` | First and second moments of five-level two-sided notional depth; valid duration |
| Book imbalance | `imbalance1_mean`, `imbalance5_mean`, `close30_positive_imbalance` | Mean L1/L5 quantity imbalance; late-session positive imbalance time share |
| Book shape | `top_concentration_mean`, `slope_asymmetry_mean`, `microprice_deviation_mean` | Top-level quantity share, bid/ask slope asymmetry, relative microprice deviation |
| Intraday risk | `rv_5m`, `downside_rv_5m`, `valid_return_intervals` | Sum of squared log returns, downside squared returns, valid interval count |
| Direction | `direction_notional`, `direction_total_notional` | Turnover signed by return direction and corresponding total turnover; not actual aggressor flow |
| Persistence / resilience | `imbalance5_autocorr`, `replenishment_candidate_mean` | Lag-one imbalance correlation and depth recovery proxy |

Types: `date`, `first_time`, `last_time` are UINTEGER; identifiers are VARCHAR; `snapshot_count` and `valid_return_intervals` are BIGINT; remaining quantities are DOUBLE.

### 2.2 Five-minute states

Key: `(date, wind_code, session_id, bar_id)` (unique on sampled dates).

| Columns | Definition |
|---|---|
| `date`, `wind_code`, `session_id`, `bar_id`, `bar_end_sec` | Identifiers and bar-end timestamp |
| `mid`, `spread`, `depth5`, `imbalance1`, `imbalance5` | Sampled order-book state |
| `volume_5m`, `notional_5m` | Differences of successive cumulative trading counters |
| `snapshots_in_bar`, `mid_age_seconds`, `depth_age_seconds` | Snapshot count and observation freshness diagnostics |

Session 1: 09:30–11:30; session 2: 13:00–15:00. Each has 24 regular bars plus an opening anchor (`bar_id=0`), giving up to 50 states/day. Freshness threshold: 30 seconds. The daily realized-variance calculation excludes cross-session returns and the final afternoon bar; maximum 47 return intervals.

Types: date UINTEGER; code VARCHAR; session/bar/end time INTEGER; snapshot count BIGINT; other fields DOUBLE.

### 2.3 Spread distribution

| Column | Definition |
|---|---|
| `date`, `wind_code` | Trading date and security code |
| `spread` | Relative spread: `(ask1 - bid1) / mid` (dimensionless) |
| `observed_seconds` | Cumulative valid duration at that distinct spread |

A duration-weighted empirical distribution, not a chronological time series. Quote duration is capped at 15 seconds; the extraction excludes 14:57–15:00 from continuous-session statistics (maximum 14,220 seconds/day). This is a preprocessing convention, not a verification of historical auction rules. Supports weighted quantiles, spread-tail probabilities and F37.

## 3. Data conventions and unit verification

| Quantity | Current convention / evidence | Status |
|---|---|---|
| OHLC prices | Raw prices divided by 10,000 during extraction; expected CNY/share | Defined by code; absolute units not independently verified |
| `volume` | Expected shares | Absolute unit unverified |
| `notional` | Expected CNY | Absolute unit unverified |
| `depth5_mean` | Price × displayed quantity, summed across five bid and ask levels | Absolute quantity/monetary units unverified |
| VWAP | `notional / volume` | Relative unit ratio strongly supported |
| Spread / imbalance / returns | Dimensionless; RV is variance, not volatility | Defined by code |
| Time | Raw `HHMMSSmmm`; bar endpoints in seconds from midnight | Defined by code |
| `prev_close` | Provider-supplied reference previous close | Corporate-action convention unresolved |

**VWAP audit:** Among 12,170,141 eligible observations, the unit ratio 1 yields VWAP inside the daily OHLC range in 96.7064% of cases (96.9997% with ±0.01 tolerance). The next-best candidate, 0.1, yields 2.8262%. Year/exchange median implied ratios range from 0.998839 to 1.000407.

This strongly supports a notional-to-volume conversion ratio of 1, conditional on the price convention. It does **not** independently identify the absolute volume and turnover multipliers. Investigate the roughly 3% out-of-range observations before production use.

## 4. Data quality findings

### 4.1 Daily history (12,630,778 rows)

| Measure | Result |
|---|---:|
| Non-null OHLC (each of O/H/L; close separately) | 98.44%; 98.53% |
| Non-null `prev_close` | 99.96% |
| Non-null volume / notional | 100% |
| Non-null spread / depth | 98.28%; 97.89% |
| Non-null realized variance | 97.53% |
| Non-null replenishment proxy | 86.07% |
| Missing any OHLC | 197,479 (1.56%) |
| Inconsistent OHLC range | 781 (0.006%) |
| Nonpositive/nonfinite prices detected | 0 |
| Invalid volume / notional | 10 / 3,010 |
| Zero volume | 457,331 (3.62%) |
| Invalid `close30_notional` (<0 or > daily notional) | 265,527 (2.10%) |

Non-null coverage is not equivalent to validity. Zero volume may reflect nontrading states; missing replenishment may reflect no qualifying event. Do not replace missing values with zero indiscriminately.

**Previous-close audit:** Of 12,369,310 comparable consecutive-session observations, 421,245 differ by more than 0.005 price units (3.41%); 61,296 differ by more than 1% (0.50%); 32,568 differ by more than 10% (0.26%). Median absolute relative difference is zero.

Extreme example: `160632.SZ` on 2026-06-25 has previous observed close 0.246, provider `prev_close=100`, and current close 0.250. This implies +1.626% using the observed prior close versus −99.750% using the reference. Such discrepancies require instrument and corporate-action investigation; the reference is not globally verified.

### 4.2 Intraday and spread samples

| Date | 5-min rows | Missing mid / depth | Spread rows |
|---|---:|---:|---:|
| 2017-01-03 | 141,445 | 3,843 / 3,885 | 428,448 |
| 2021-12-08 | 247,398 | 10,953 / 11,695 | 1,955,815 |
| 2026-11-19 | 390,542 | 12,161 / 13,657 | 3,147,546 |

No duplicate intraday keys, stale non-null mid/depth (>30 seconds), invalid bar IDs, out-of-range L5 imbalance or negative intraday activity were detected on these dates. Median/max states per security-day: 50/50.

For matched spread records, reconstructed daily mean error ≤4.39e-16; p90 and coverage errors were zero. No excessive coverage detected. This establishes internal consistency on the three sampled dates only.

## 5. Historical implications for feature engineering (2026-11-24; retained for provenance)

| Features | Decision |
|---|---|
| F05, F07, F13, F16–F17, F19, F31–F32, F34, F38–F44 | Retain existing implementations with validity and coverage checks |
| F28–F29 | Retain guarded ratios; investigate invalid late-session turnover, report coverage |
| F26–F27 | Relative activity ratios; require consistent units over time and valid rolling windows |
| F12 | VWAP ratio supported; provisional use with OHLC/VWAP consistency filtering |
| F23–F24, F33 | Keep absolute unit configuration pending independent verification |
| F01–F04 and historical returns / labels | Keep `prev_close_verified=False` until instrument filtering and corporate-action validation |
| F36 | Reconcile replenishment-event definition before enabling |
| F37 | Spread distribution supports calculation; validate rolling threshold implementation |

**Priority before training:** (1) identify eligible ordinary equities using point-in-time security metadata; (2) inspect anomalous prices, turnover and reference closes; (3) independently verify units and corporate-action conventions; (4) build a clean adjusted-return history and validate the exchange calendar. Preserve original primitives and record cleaning rules in the feature pipeline rather than silently overwriting data.


## 6. Subsequent development and derived feature panel (2026-12-08 checkpoint)

The researcher confirms generation of the cross-sectional time-series data containing 57 active features. The older audit in Sections 1–5 concerns source primitives, not the generated feature panel. It must not be interpreted as a fresh audit of derived features. The 2026-12-03 development checkpoint records provisional equity filtering, corporate-action-aware reference-price history, segmentation on invalid transitions, and synthetic validation of all 57 active features. This supersedes the older implementation recommendations where applicable (including the original F37 validation-pending and return-history development recommendations); independent verification of corporate actions and absolute units remains outstanding.

### 6.1 Supplementary benchmark dataset

| Field | Recorded convention |
|---|---|
| Dataset | CSI 300 historical price index |
| Relative path | `data/reference/csi300_daily.parquet` |
| Source | Sina Finance via AKShare |
| Period | 2002-01-04 to 2026-11-19 |
| Observations | 6,034 |
| Calendar coverage | 100% against primitive dates, per 2026-12-03 checkpoint |
| Warm-up | Pre-2017 benchmark history retained |
| Schema / physical types | Verify latest source and Parquet metadata |
| Independent price verification | Pending |

### 6.2 Generated feature panel — logical schema

| Property | Status / convention |
|---|---|
| Dataset | Daily 57-feature panel; generation completed (researcher-confirmed) |
| Granularity | Security × trading session |
| Logical primary key | `(date, wind_code)`; uniqueness of final panel to verify |
| `date` | Trading date; expected YYYYMMDD convention; verify stored type |
| `wind_code` | Security identifier; verify stored type and universe rules |
| Feature values | 57 active identifiers from original F01–F64 registry; verify actual physical names and types |
| Expected logical width | 59 columns (two keys + 57 features); any auxiliary columns to be documented from actual schema |
| Missingness | Preserve missing values; verify actual representation (NULL/NaN) and Inf counts |
| Availability | End-of-session features, subject to actual implementation and input availability |
| Expected source period | 2017-01-03 to 2026-11-19 (primitive history, not confirmed derived-panel extent) |
| Physical path / partitioning / compression | Pending fresh source snapshot and server metadata |
| Actual row count / dates / securities / file count / disk size | Pending final-panel audit; do not reuse primitive totals |
| Integration test logs | Pending attachment / reconciliation |

### 6.3 Feature inventory

Names below follow the mathematical research notes (`enhanced_index_fund_research_notes.tex`), not an independently inspected output schema. Preserve original IDs. Stock-varying means potentially different across securities on one date; market-common values should be constant across eligible securities for a date where present.

| ID | Research definition (name) | Statistical scope | Status |
|---|---|---|---|
| F01 | Normalized open | Stock-varying | Active |
| F02 | Normalized high | Stock-varying | Active |
| F03 | Normalized low | Stock-varying | Active |
| F04 | Daily log return | Stock-varying | Active |
| F05 | Intraday return | Stock-varying | Active |
| F06 | 20-day price efficiency ratio | Stock-varying | Active |
| F07 | Close location value | Stock-varying | Active |
| F08 | 5-day momentum | Stock-varying | Active |
| F09 | 20-day momentum | Stock-varying | Active |
| F10 | 60-day momentum | Stock-varying | Active |
| F11 | Moving-average deviation | Stock-varying | Active |
| F12 | Close versus daily VWAP | Stock-varying | Active |
| F13 | Daily log range | Stock-varying | Active |
| F14 | 5-day return volatility | Stock-varying | Active |
| F15 | 20-day return volatility | Stock-varying | Active |
| F16 | Intraday realized volatility | Stock-varying | Active |
| F17 | Intraday downside variation | Stock-varying | Active |
| F18 | 20-day overnight-gap volatility | Stock-varying | Active |
| F19 | Intraday downside share | Stock-varying | Active |
| F20 | 60-day return skewness | Stock-varying | Active |
| F21 | 20-day maximum drawdown | Stock-varying | Active |
| F22 | 20-day return autocorrelation | Stock-varying | Active |
| F23 | Log daily share volume | Stock-varying | Active |
| F24 | Log daily traded notional | Stock-varying | Active |
| F25 | Free-float turnover ratio | Stock-varying | Deferred |
| F26 | Relative share volume | Stock-varying | Active |
| F27 | Relative traded notional | Stock-varying | Active |
| F28 | Late-session activity share | Stock-varying | Active |
| F29 | Intraday volume-direction pressure | Stock-varying | Active |
| F30 | Log free-float capitalization | Stock-varying | Deferred |
| F31 | Mean relative quoted spread | Stock-varying | Active |
| F32 | 90th-percentile relative spread | Stock-varying | Active |
| F33 | Normalized five-level depth | Stock-varying | Deferred |
| F34 | Depth coefficient of variation | Stock-varying | Active |
| F35 | 20-day Amihud illiquidity | Stock-varying | Active |
| F36 | Depth replenishment proxy | Stock-varying | Active |
| F37 | High-spread time fraction | Stock-varying | Active |
| F38 | Mean top-level imbalance | Stock-varying | Active |
| F39 | Mean five-level imbalance | Stock-varying | Active |
| F40 | Five-level imbalance persistence | Stock-varying | Active |
| F41 | Late-session positive imbalance share | Stock-varying | Active |
| F42 | Top-level depth concentration | Stock-varying | Active |
| F43 | Bid--ask book slope asymmetry | Stock-varying | Active |
| F44 | Spread-weighted microprice deviation | Stock-varying | Active |
| F45 | CSI 300 daily return | Market-common | Active |
| F46 | CSI 300 5-day return | Market-common | Active |
| F47 | CSI 300 20-day return | Market-common | Active |
| F48 | CSI 300 20-day volatility | Market-common | Active |
| F49 | Advancing-stock fraction | Market-common | Active |
| F50 | Fraction at 20-day highs | Market-common | Active |
| F51 | Fraction above 20-day average | Market-common | Active |
| F52 | Market turnover activity surprise | Market-common | Deferred |
| F53 | Equal-weight market return | Market-common | Active |
| F54 | Cross-sectional return dispersion | Market-common | Active |
| F55 | Market median relative spread | Market-common | Active |
| F56 | Market median Amihud illiquidity | Market-common | Active |
| F57 | Daily benchmark-relative return | Stock-varying | Active |
| F58 | 20-day benchmark-relative momentum | Stock-varying | Active |
| F59 | 60-day market beta | Stock-varying | Active |
| F60 | 60-day residual volatility | Stock-varying | Active |
| F61 | Industry daily return | Industry-common | Deferred |
| F62 | 20-day industry excess momentum | Industry-common | Deferred |
| F63 | Market momentum percentile | Stock-varying | Active |
| F64 | Industry momentum percentile | Stock-varying | Deferred |

Active totals: 46 stock-varying and 11 market-common features. Common market features do not have a defined within-date Pearson or Spearman IC when constant. Deferred features are not part of the baseline panel. The definitive formulae, windows, units and guards remain in the research notes and latest implementation; investigate any discrepancy rather than redefining the feature.

### 6.4 Research labels (proposed, not confirmed stored)

| Field | Logical meaning |
|---|---|
| Feature date `t` | Date when all input features are available (confirm timing) |
| Label date | Next official trading session, not necessarily the next observed row for a stock |
| Next-session log return | Valid reference-price-based return for that next session, using the established corporate-action-aware history |
| Label validity | False/missing for unavailable future prices, invalid transitions or incompatible history segments; no artificial zero returns |
| Optional metadata | Research split, valid-pair indicators, universe membership and execution constraints; exact schema pending |

The label is not counted among the 57 features. Prevent target leakage and label horizons crossing research split boundaries. The final close-to-close statistical target is not automatically an executable holding-period return.

## 7. Required final-panel audit for the next milestone

Record the following from the actual server output before target-dependent research. No values are imputed or estimated in this checkpoint.

| Audit item | Required evidence | Recorded result |
|---|---|---|
| Storage | Actual path(s), filenames, partition scheme, compression, bytes, row groups | Pending |
| Schema | Physical column names and types; expected IDs and unexpected columns | Pending |
| Overall inventory | Rows, distinct sessions and stocks, min/max dates | Pending |
| Keys | Null keys, duplicate stock-date count | Pending |
| Coverage | Daily/yearly row counts, stocks per day and observations per ticker | Pending |
| Per-feature validity | Non-null, NaN, Inf, finite and zero counts, quantiles; denominator documented | Pending |
| Temporal coverage | Warm-up and date gaps; history segments; exchange calendar reconciliation | Pending |
| Market features | Within-date distinct finite values and missingness by feature | Pending |
| Universe | Exact filtering rules from code; point-in-time limitations | Pending |
| Label readiness | Next-session alignment, invalid transitions, missing final labels, timing | Pending |
| Reproducibility | Source snapshot date/hash, git commit if available, environment versions, execution/test logs | Pending |

Retain historical primitive audit statistics separately from empirical panel statistics. After running the audit, update this section with measured values, commands and evidence dates.
