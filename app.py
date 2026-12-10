from datetime import datetime, timezone
import math
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pathlib import Path

BASE = Path(__file__).parent
app = FastAPI(title="JASH AI Trading Intelligence", version="1.0.0")
SYMBOLS = {"NIFTY 50":"^NSEI","BANK NIFTY":"^NSEBANK","RELIANCE":"RELIANCE.NS","TCS":"TCS.NS","INFY":"INFY.NS","HDFCBANK":"HDFCBANK.NS","ICICIBANK":"ICICIBANK.NS","ITC":"ITC.NS","SBIN":"SBIN.NS","LT":"LT.NS"}

def history(symbol, period="1y"):
    ticker = SYMBOLS.get(symbol.upper())
    if not ticker:
        raise HTTPException(400, "Unsupported symbol. Select an instrument from the watchlist.")
    try:
        d = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
        if d is None or d.empty:
            raise ValueError("No history returned by the data provider.")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.dropna(subset=["Close"])
        if len(d) < 55:
            raise ValueError("Insufficient daily history for indicators.")
        return d
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, "Market data unavailable: " + str(e)[:150])

def indicators(d):
    d=d.copy(); c=d["Close"].astype(float)
    d["ema20"]=c.ewm(span=20,adjust=False).mean()
    d["ema50"]=c.ewm(span=50,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    d["rsi"]=(100-100/(1+gain/loss.replace(0,float("nan")))).fillna(50)
    d["ret"]=c.pct_change(); d["volatility"]=d["ret"].rolling(20).std()*math.sqrt(252)*100
    d["volume_ratio"]=d["Volume"]/d["Volume"].rolling(20).mean() if "Volume" in d else float("nan")
    return d.dropna(subset=["ema50","rsi","volatility"])

@app.get("/",response_class=HTMLResponse)
def home():
    return (BASE/"index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    return {"status":"ok","mode":"paper-only","utc":datetime.now(timezone.utc).isoformat()}

@app.get("/api/watchlist")
def watchlist():
    rows=[]
    for s in SYMBOLS:
        try:
            d=indicators(history(s,"6mo")); a,b=d.iloc[-1],d.iloc[-2]
            score=50+(18 if a.ema20>a.ema50 else -18)+(12 if a.Close>a.ema20 else -12)+max(-10,min(10,(a.rsi-50)*.4))
            rows.append({"symbol":s,"price":round(float(a.Close),2),"change_pct":round(float((a.Close/b.Close-1)*100),2),"score":round(score),"rsi":round(float(a.rsi),1),"stance":"POSITIVE BIAS" if score>=65 else "NEGATIVE BIAS" if score<=35 else "NEUTRAL","date":str(d.index[-1].date())})
        except Exception as e: rows.append({"symbol":s,"error":str(e)[:100]})
    return {"data":rows,"source":"Yahoo Finance via yfinance","note":"May be delayed, incomplete or unavailable; not an exchange-certified feed."}

@app.get("/api/analysis")
def analysis(symbol:str=Query("NIFTY 50")):
    d=indicators(history(symbol,"1y")); a,b=d.iloc[-1],d.iloc[-2]
    trend=1 if a.ema20>a.ema50 else -1; price=1 if a.Close>a.ema20 else -1
    momentum=max(-1,min(1,(float(a.rsi)-50)/20))
    volume=float(a.volume_ratio) if pd.notna(a.volume_ratio) else 1
    score=round(max(0,min(100,50+20*trend+15*price+10*momentum+5*max(-1,min(1,(volume-1)*1.5)))))
    factors=[{"name":"EMA 20 vs EMA 50 trend","value":"Bullish" if trend>0 else "Bearish"},{"name":"Close vs EMA 20","value":"Above" if price>0 else "Below"},{"name":"RSI (14)","value":round(float(a.rsi),1)},{"name":"20-day annualized volatility","value":round(float(a.volatility),1)},{"name":"Volume vs 20-day average","value":round(volume,2) if math.isfinite(volume) else None}]
    return {"symbol":symbol,"ticker":SYMBOLS[symbol.upper()],"price":round(float(a.Close),2),"day_change_pct":round(float((a.Close/b.Close-1)*100),2),"score":score,"stance":"POSITIVE BIAS" if score>=65 else "NEGATIVE BIAS" if score<=35 else "NEUTRAL / WAIT","factors":factors,"history":[{"date":str(i.date()),"close":round(float(r.Close),2)} for i,r in d.tail(90).iterrows()],"as_of":str(d.index[-1].date()),"source":"Yahoo Finance via yfinance","disclaimer":"Rule-based educational indicator score, not an AI probability or prediction of profit. Data may be delayed or inaccurate."}

@app.get("/api/backtest")
def backtest(symbol:str="NIFTY 50",period:str="2y",fee_pct:float=0.25):
    if period not in ("1y","2y","5y"): raise HTTPException(400,"Period must be 1y, 2y or 5y.")
    if not 0<=fee_pct<=2: raise HTTPException(400,"Friction must be between 0 and 2 percent.")
    d=indicators(history(symbol,period))
    position=(d.ema20>d.ema50).astype(float).shift(1).fillna(0)
    turnover=position.diff().abs().fillna(position.abs())
    strat=position*d.Close.pct_change().fillna(0)-turnover*(fee_pct/100)
    equity=(1+strat).cumprod(); dd=equity/equity.cummax()-1
    total=float(equity.iloc[-1]-1); days=max(1,len(strat))
    annual=float(equity.iloc[-1]**(252/days)-1) if equity.iloc[-1]>0 else -1
    vol=float(strat.std()*math.sqrt(252)); sharpe=float(strat.mean()*252/vol) if vol>0 else 0
    active=strat[position>0]
    return {"symbol":symbol,"period":period,"sessions":len(d),"strategy_return_pct":round(total*100,2),"annualized_return_pct":round(annual*100,2),"benchmark_return_pct":round((float(d.Close.iloc[-1]/d.Close.iloc[0])-1)*100,2),"max_drawdown_pct":round(float(dd.min())*100,2),"sharpe_annualized":round(sharpe,2),"position_changes":int((turnover>0).sum()),"positive_days_in_market_pct":round(float((active>0).mean()*100),1) if len(active) else 0,"fee_pct_per_turnover":fee_pct,"method":"EMA20/EMA50 trend filter; position shifted one session; turnover-based friction applied.","warning":"Basic historical diagnostic only. No full walk-forward validation, corporate-action audit, taxes, market impact or liquidity model. Past results do not predict future performance."}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("app:app",host="0.0.0.0",port=10000)
