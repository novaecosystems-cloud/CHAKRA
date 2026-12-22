---
title: CHAKRA Risk Terminal
emoji: 🟠
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
---

# CHAKRA — Cross-asset Hedging, Allocation & Kinetic Risk Analytics

> **Glass-Box Systemic Risk & Crash-Shield Terminal** — pure Rust, zero external crates, multi-core stress engine + Bloomberg-style web terminal covering **26 years (`2000–2026`, `6,616` trading days)** across **US (`S&P 500`) + India (`Nifty 50` / pre-2007 `BSE Sensex`) + Safe Havens (`VIX`, `10Y Treasury*`, `Gold`, `USD`)**.

## Core Capabilities
1. **RiskMetrics EWMA Crash Shield:** Combines J.P. Morgan EWMA volatility ($\lambda = 0.94$) inverse-vol sizing with continuous `200d-Trend` & `VIX` panic brakes + a `15%` rebalance deadband to minimize broker fees.
2. **200,000-Path Multi-Core Stress Engine:** Runs across all CPU threads (`3–15M paths/sec`) using a **Huber $\epsilon$-contamination mixture** (real historical blocks + Student-$t$ $\nu=4$ shocks with stressed correlations).
3. **Bloomberg-Style Risk Terminal (`web/`):**
   - `<GO>` Command Bar (`NVDA`, `RELIANCE.NS`, `TCS.NS`, `NIFTY`, `SPX`, `PDF`),
   - Live 6-Market Watchlist & Real-Money Crash Stress Test (`₹` / `\$`),
   - **Zerodha Kite / Custom CSV Real Holdings Upload** (per-stock crash attribution + concentration & fake-diversification warnings),
   - **Live US & Indian Company Lookup + News**,
   - **Strictly Read-Only Plain-English Explainer** (reads only verified engine JSON — never alters math; supports local open-source `llama.cpp` / `LM Studio` / `Ollama` or deterministic verified fallback),
   - **1-Click Executive PDF Tear-Sheet (`EXPORT PDF`)**.
4. **Live Timestamped Champion vs. Challenger Ledger (`ledger/live_calls.csv`):** Append-only daily calls graded automatically on real future market closes with a strict 60-day promotion gate.

## Verified 26-Year Net-of-Fee Walk-Forward Results (`2000–2026`, `0.10%` Fee, Zero Lookahead)
| Portfolio | Buy & Hold (Sharpe / Sortino / MaxDD) | 200-DMA (Sharpe / Sortino / MaxDD) | **CHAKRA v2.0 (Sharpe / Sortino / MaxDD)** |
| :--- | :---: | :---: | :---: |
| **US+India Mix (35/25/20/15/5)** | `0.82` / `1.16` / `-34.2%` | `0.85` / `1.21` / `-26.1%` | **`0.97` / `1.37` / `-21.0%`** |
| **100% India (Nifty / Sensex)** | `0.65` / `0.91` / `-59.9%` | `0.65` / `0.93` / `-39.7%` | **`0.77` / `1.09` / `-35.0%`** |
| **100% S&P 500 (US)** | `0.41` / `0.58` / `-56.8%` | `0.44` / `0.60` / `-31.6%` | **`0.47` / `0.65` / `-39.5%`** |
| **60/40 Classic (US)** | `0.44` / `0.62` / `-34.6%` | `0.37` / `0.51` / `-22.2%` | **`0.44` / `0.60` / `-24.8%`** |

### All 5 Real Crisis Drawdowns — US+India Mix (Net of `0.10%` Fees)
| Crisis | Buy & Hold | 200-DMA | **CHAKRA v2.0** |
| :--- | :---: | :---: | :---: |
| **2000–2002 Dot-Com Crash** | `-23.3%` | `-20.7%` | **`-21.0%`** |
| **2008 Global Financial Crisis** | `-34.2%` | `-17.9%` | **`-17.8%`** |
| **2011 Euro Debt Crisis** | `-7.5%` | `-8.1%` | **`-5.6%`** |
| **2020 COVID Crash** | `-21.5%` | `-11.9%` | **`-8.3%`** |
| **2022 Rate Shock** | `-13.2%` | `-10.3%` | **`-8.8%`** |

## Architecture (6 Clean Rust Modules, Zero External Crates)
- `src/data.rs` — Multi-asset CSV loader & return builder
- `src/regimes.rs` — RiskMetrics EWMA volatility, scale-free Bayes filter, stock–bond hedge check
- `src/strategies.rs` — CHAKRA v2.0 shield, Moreira–Muir VolMgr, Purged Walk-Forward LogReg, fees & Sortino/Calmar
- `src/monte_carlo.rs` — Multi-core Gaussian, Block Bootstrap & Huber Hybrid stress simulator
- `src/ledger.rs` — Append-only live call logger + Champion vs. Challenger grader (`--score-ledger`)
- `src/json_out.rs` — Deterministic JSON bridge for the Bloomberg-style terminal

## Quick Start
```powershell
# 1. Run all unit tests & build release binary
cargo test
cargo build --release

# 2. Launch CHAKRA Risk Terminal (http://127.0.0.1:8765)
.\start_terminal.ps1

# 3. Daily live update + Champion vs Challenger grading
.\update_and_log.ps1
```

*Disclaimer: Informational risk & stress analytics only — not investment advice.*
