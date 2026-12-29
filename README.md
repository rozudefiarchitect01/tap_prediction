![PERPTools Tap Prediction Audit Summary](tap_audit_exec_summary.png)

## 1. Objective
Quantitative audit of **PERPTools Tap Prediction** short-horizon (`+3s` to `+33s`) multipliers using **44,000 continuous 1s ETHUSDT Binance candles** (`0` missing seconds).

## 2. Key Findings
- **Fat-Tail Pricing Failure:** 1s Excess Kurtosis = `229.67` (vs `0.00` Normal), causing standard Gaussian pricing to break severely on outer wing buckets at `3s`–`6s`.
- **House Edge Distribution (176 cells):**
  - **174** `TOO HARSH` (`HE > 15%`)
  - **1** `ELEVATED EDGE` (`HE 8%–15%`) (`6s [+0.000%, +0.015%]`, `HE +11.80%`)
  - **1** `EXPLOITABLE (+EV)` (`3s [+0.000%, +0.015%]`, hit rate `51.40%`, fair `1.95x` vs live `2.34x`, `+20.27% EV`)

## 3. Caveats (Honest Scope)
This analysis uses a static 12h snapshot and approximate UI multipliers; a live backend prices dynamically with volatility and liquidity. This repo is intended as a reproducible research template where exact live rules (`touch` vs `expiry` and real-time odds feeds) can be plugged in.

## 4. How to Reproduce
```bash
python tap_prediction_audit.py
python generate_report.py
```
