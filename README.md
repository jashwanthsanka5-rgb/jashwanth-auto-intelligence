# JASH AI Trading Intelligence

Indian-market research dashboard built with FastAPI and daily historical data via Yahoo Finance/yfinance.

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 10000
```
Open http://localhost:10000.

## Render
Runtime: Python · Build: `pip install -r requirements.txt` · Start: `uvicorn app:app --host 0.0.0.0 --port $PORT` · Region: Singapore.

## Safety and limitations
- Educational research and paper journal only. No broker connection or real-money execution.
- Yahoo Finance/yfinance data may be delayed, incomplete, rate-limited or unavailable; it is not an official exchange feed.
- Factor score is a transparent rule-based technical indicator, not a trained AI model or calibrated probability of profit.
- Backtest is a basic EMA20/EMA50 diagnostic, not a fully audited institutional backtest. It omits taxes, realistic fills, liquidity, market impact, full corporate-action checks and walk-forward validation.
- Paper journal entries are stored in browser local storage on that device only.
- No strategy guarantees profit.
