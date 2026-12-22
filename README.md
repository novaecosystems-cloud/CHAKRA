# Test Subject 1 (v2.0) — Glass-Box Systemic Risk & Crash-Shield Terminal

A **pure-Rust, zero-external-crate, multi-core systemic risk engine** and **Bloomberg-style web terminal** covering **26 years (`2000–2026`, `6,616` trading days)** across **US (`S&P 500`) + India (`Nifty 50` / pre-2007 `BSE Sensex`) + Safe Havens (`VIX`, `10Y Treasury*`, `Gold`, `USD`)**.

## Core Capabilities
1. **RiskMetrics EWMA Crash Shield (`TS1`):** Combines J.P. Morgan EWMA volatility ($\lambda = 0.94$) inverse-vol sizing with continuous `200d-Trend` & `VIX` panic brakes + a `15%` rebalance deadband to minimize broker fees.
2. **200,000-Path Multi-Core Stress Engine:** Runs across all CPU threads (`3–15M paths/sec`) using a **Huber $\epsilon$-contamination mixture** (real historical blocks + Student-$t$ $\nu=4$ shocks with stressed correlations).
3. **Bloomberg-Style Web Terminal (`web/`):**
   - `<GO>` Command Bar (`NVDA`, `RELIANCE.NS`, `TCS.NS`, `NIFTY`, `SPX`, `PDF`),
   - Live 6-Market Watchlist, Real-Money Crash Stress Test (`₹` / `\$`),
   - **Zerodha Kite / Custom CSV Real Holdings Upload** (per-stock crash attribution + concentration/correlation warnings),
   - **Live US & Indian Company Lookup + News**,
   - **Read-Only Plain-English Risk Explainer** (reads only verified engine numbers — supports local open-source `llama.cpp` / `LM Studio` / `Ollama` or deterministic fallback),
   - **1-Click Executive PDF Tear-Sheet (`EXPORT PDF`)**.
4. **Live Timestamped Champion vs. Challenger Ledger (`ledger/live_calls.csv`):** Append-only daily calls graded automatically on real future market closes with a strict 60-day promotion gate.

## Verified 26-Year Net-of-Fee Walk-Forward Results (`2000–2026`, `0.10%` Fee, Zero Lookahead)
| Portfolio | Buy & Hold (Sharpe / Sortino / MaxDD) | 200-DMA (Sharpe / Sortino / MaxDD) | **TS1 v2.0 (Sharpe / Sortino / MaxDD)** |
| :--- | :---: | :---: | :---: |
| **US+India Mix (35/25/20/15/5)** | `0.82` / `1.16` / `-34.2%` | `0.85` / `1.21` / `-26.1%` | **`0.97` / `1.37` / `-21.0%`** |
| **100% India (Nifty / Sensex)** | `0.65` / `0.91` / `-59.9%` | `0.65` / `0.93` / `-39.7%` | **`0.77` / `1.09` / `-35.0%`** |
| **100% S&P 500 (US)** | `0.41` / `0.58` / `-56.8%` | `0.44` / `0.60` / `-31.6%` | **`0.47` / `0.65` / `-39.5%`** |
| **60/40 Classic (US)** | `0.44` / `0.62` / `-34.6%` | `0.37` / `0.51` / `-22.2%` | **`0.44` / `0.60` / `-24.8%`** |

### All 5 Real Crisis Drawdowns — US+India Mix (Net of `0.10%` Fees)
| Crisis | Buy & Hold | 200-DMA | **TS1 v2.0** |
| :--- | :---: | :---: | :---: |
| **2000–2002 Dot-Com Crash** | `-23.3%` | `-20.7%` | **`-21.0%`** |
| **2008 Global Financial Crisis** | `-34.2%` | `-17.9%` | **`-17.8%`** |
| **2011 Euro Debt Crisis** | `-7.5%` | `-8.1%` | **`-5.6%`** |
| **2020 COVID Crash** | `-21.5%` | `-11.9%` | **`-8.3%`** |
| **2022 Rate Shock** | `-13.2%` | `-10.3%` | **`-8.8%`** |

## Quick Start
```powershell
# 1. Build & run all unit tests (zero external Rust crates)
cargo test
cargo build --release

# 2. Launch Bloomberg-style terminal (http://127.0.0.1:8765)
.\start_terminal.ps1

# 3. Daily live update + Champion vs Challenger grading
.\update_and_log.ps1
```

*Disclaimer: Informational risk & stress analytics only — not investment advice.*
