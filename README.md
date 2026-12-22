# Test Subject 1 — Glass-Box Systemic Risk & Regime Engine

Pure-Rust, zero-dependency, multi-core systemic risk & portfolio stress engine covering **US (`S&P 500`) + India (`Nifty 50`) + Safe Havens (`VIX`, `10Y Treasury*`, `Gold`, `DXY`)**.

## Key Architecture
- **TS1 v1.0 Risk Sizing:** Moreira–Muir (2017) volatility-managed inverse-vol sizing combined with continuous `200d-Trend` and `VIX` panic brakes (the 3 signals independently validated by purged walk-forward L2 Logistic Regression) + a `15%` turnover deadband.
- **Aladdin-Style Multi-Core Stress Engine:** `200,000` 10-day paths across all CPU cores comparing **Gaussian (A)**, **Block Bootstrap (B)**, and **Huber $\epsilon$-Contamination Hybrid Mixture (D)** (real historical blocks mixed with Student-$t$ $\nu=4$ shocks and stressed correlations).
- **Zero Lookahead & Realistic Fees:** Every decision on day $t$ uses only data through $t-1$, evaluated net of `0.10%` (`10 bps`) trading fees per dollar of turnover.

## Verified Net-of-Fee Walk-Forward Results (`2007–2026`, `0.10%` Fee)
| Portfolio | Buy & Hold Sharpe | 200-DMA Sharpe | **TS1 v1.0 Sharpe** | Turnover (`TS1` vs `200-DMA`) |
| :--- | :---: | :---: | :---: | :---: |
| **Default (35/25/20/15/5)** | `0.80` | `0.89` | **`0.97`** | `3.3x/yr` vs `4.3x/yr` |
| **100% Nifty 50 (India)** | `0.55` | `0.51` | **`0.58`** | `3.9x/yr` vs `5.6x/yr` |
| **100% S&P 500 (US)** | `0.52` | `0.55` | **`0.59`** | `2.8x/yr` vs `4.3x/yr` |
| **60/40 Classic (US)** | `0.53` | `0.53` | **`0.60`** | `3.2x/yr` vs `4.6x/yr` |

## Daily Live Timestamped Track Record
Run once per day (after market close / before next open) to append unedited live calls to `ledger/live_calls.csv`:
```powershell
.\update_and_log.ps1
git add ledger/live_calls.csv
git commit -m "Live call"
```
