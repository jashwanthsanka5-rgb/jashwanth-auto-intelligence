from datetime import datetime, timezone
from functools import lru_cache
import math, re, time, xml.etree.ElementTree as ET
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pathlib import Path

BASE=Path(__file__).parent
app=FastAPI(title="JASH India Market Intelligence",version="2.0.0")
INDEXES={"NIFTY 50":"^NSEI","BANK NIFTY":"^NSEBANK","NIFTY IT":"^CNXIT","NIFTY NEXT 50":"^NSMIDCP"}
CORE=["RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","ITC","SBIN","LT","BHARTIARTL","AXISBANK","KOTAKBANK","HINDUNILVR","SUNPHARMA","BAJFINANCE","MARUTI","TATAMOTORS","TATASTEEL","WIPRO","ADANIENT","ONGC","NTPC","POWERGRID","COALINDIA","BEL","HAL","TRENT","ZOMATO","JIOFIN","DMART","ASIANPAINT","ULTRACEMCO","TITAN","M&M","JSWSTEEL","HCLTECH","TECHM","INDUSINDBK","BANKBARODA","PNB","IRCTC","DLF","VEDL","IOC","HINDALCO","GRASIM","CIPLA","DRREDDY","EICHERMOT","TVSMOTOR","PIDILITIND"]
ALIAS={k:k+".NS" for k in CORE}
CACHE={"universe":None,"universe_at":0}
HISTORY_CACHE={}
WATCHLIST_CACHE={"rows":None,"at":0}

def ticker_for(raw):
    s=raw.strip().upper()
    if s in INDEXES:return INDEXES[s]
    s=re.sub(r"[^A-Z0-9&_-]","",s.replace(".NS",""))
    if not s or len(s)>30: raise HTTPException(400,"Enter a valid NSE symbol.")
    return s+".NS"

def get_universe():
    if CACHE["universe"] and time.time()-CACHE["universe_at"]<21600:return CACHE["universe"]
    try:
        url="https://www.niftyindices.com/Index_Constituent_Data/Nifty_500.csv"
        r=requests.get(url,headers={"User-Agent":"Mozilla/5.0"},timeout=12);r.raise_for_status()
        from io import StringIO
        df=pd.read_csv(StringIO(r.text)); col=next((c for c in df.columns if "symbol" in c.lower()),None)
        if col:
            vals=sorted(set(str(x).strip().upper() for x in df[col].dropna() if re.fullmatch(r"[A-Z0-9&_-]{1,30}",str(x).strip().upper())))
            if len(vals)>100:CACHE.update(universe=vals,universe_at=time.time());return vals
    except Exception: pass
    vals=sorted(set(CORE))
    CACHE.update(universe=vals,universe_at=time.time())
    return vals

def history(symbol,period="1y",interval="1d"):
    ticker=ticker_for(symbol)
    key=(ticker,period,interval)
    cached=HISTORY_CACHE.get(key)
    if cached and time.time()-cached[0]<300:return cached[1].copy()
    try:
        d=yf.download(ticker,period=period,interval=interval,auto_adjust=True,progress=False,threads=False)
        if d is None or d.empty: raise ValueError("The market-data provider returned no candles.")
        if isinstance(d.columns,pd.MultiIndex):d.columns=d.columns.get_level_values(0)
        d=d.dropna(subset=["Close"])
        if len(d)<25:raise ValueError("Not enough price history for reliable indicators.")
        HISTORY_CACHE[key]=(time.time(),d.copy())
        return d
    except Exception as e:
        if cached:return cached[1].copy()
        raise HTTPException(502,"Market data unavailable: "+str(e)[:180])

def enrich(d):
    d=d.copy();c=d.Close.astype(float);delta=c.diff()
    d["ema20"]=c.ewm(span=20,adjust=False).mean();d["ema50"]=c.ewm(span=50,adjust=False).mean()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    d["rsi"]=100-100/(1+gain/loss.replace(0,float("nan")));d["rsi"]=d.rsi.fillna(50)
    prev=c.shift(1);tr=pd.concat([(d.High-d.Low),(d.High-prev).abs(),(d.Low-prev).abs()],axis=1).max(axis=1)
    d["atr"]=tr.rolling(14).mean();d["volatility"]=c.pct_change().rolling(20).std()*math.sqrt(252)*100
    d["volume_ratio"]=d.Volume/d.Volume.rolling(20).mean()
    return d.dropna(subset=["ema50","atr","volatility"])

def score_row(symbol,d):
    a=d.iloc[-1];b=d.iloc[-2]
    trend=1 if a.ema20>a.ema50 else -1
    price=1 if a.Close>a.ema20 else -1
    momentum=max(-1,min(1,(float(a.rsi)-50)/20))
    vol=float(a.volume_ratio) if pd.notna(a.volume_ratio) else 1
    score=round(max(0,min(100,50+20*trend+15*price+10*momentum+5*max(-1,min(1,(vol-1)*1.5)))))
    return {"symbol":symbol,"price":round(float(a.Close),2),"change_pct":round(float((a.Close/b.Close-1)*100),2),"score":score,"rsi":round(float(a.rsi),1),"atr":round(float(a.atr),2),"volatility_pct":round(float(a.volatility),1),"volume_ratio":round(vol,2) if math.isfinite(vol) else None,"bias":"Positive momentum" if score>=65 else "Negative momentum" if score<=35 else "Mixed / wait","as_of":str(d.index[-1].date())}

@app.get("/",response_class=HTMLResponse)
def home():return (BASE/"index.html").read_text(encoding="utf-8")
@app.get("/api/health")
def health():return {"status":"ok","version":"2.0.0","mode":"educational-paper-only","utc":datetime.now(timezone.utc).isoformat()}
@app.get("/api/universe")
def universe(q:str=""):
    vals=get_universe();q=q.strip().upper()
    filtered=[s for s in vals if q in s][:100] if q else vals
    return {"count":len(vals),"symbols":filtered,"universe":"Official Nifty 500 constituent list when available; otherwise curated liquid-symbol fallback","source":"Nifty Indices"}
@app.get("/api/watchlist")
def watchlist():
    cached=WATCHLIST_CACHE.get("rows")
    if cached and time.time()-WATCHLIST_CACHE["at"]<300:
        return {"data":cached,"source":"Yahoo Finance via yfinance","note":"Cached daily market data; may be delayed."}
    symbols=["NIFTY 50","BANK NIFTY","RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","SBIN","ITC","LT"]
    tickers=[ticker_for(s) for s in symbols]
    try:
        data=yf.download(tickers,period="6mo",interval="1d",auto_adjust=True,progress=False,group_by="ticker",threads=False)
        rows=[]
        for s,t in zip(symbols,tickers):
            try:
                x=data[t].dropna(subset=["Close"]) if isinstance(data.columns,pd.MultiIndex) else data.dropna(subset=["Close"])
                if len(x)>=55: rows.append(score_row(s,enrich(x)))
            except Exception: continue
        if not rows: raise ValueError("No usable candles returned by the market-data provider.")
        WATCHLIST_CACHE.update(rows=rows,at=time.time())
        return {"data":rows,"source":"Yahoo Finance via yfinance","note":"Batch-cached daily data; may be delayed."}
    except Exception as e:
        if cached:return {"data":cached,"source":"Cached Yahoo Finance data","note":"Provider is temporarily unavailable; showing the last cached result."}
        raise HTTPException(502,"Watchlist data unavailable: "+str(e)[:150])
@app.get("/api/quote")
def quote(symbol:str=Query("RELIANCE"),period:str="1y"):
    d=enrich(history(symbol,period));return {**score_row(symbol.upper(),d),"history":[{"date":str(i.date()),"close":round(float(r.Close),2),"high":round(float(r.High),2),"low":round(float(r.Low),2),"volume":int(r.Volume) if pd.notna(r.Volume) else 0} for i,r in d.tail(180).iterrows()],"source":"Yahoo Finance via yfinance","feed_note":"Usually delayed daily data; not an exchange-certified real-time feed."}
@app.get("/api/analysis")
def analysis(symbol:str=Query("NIFTY 50")):
    d=enrich(history(symbol,"2y"));a=d.iloc[-1];row=score_row(symbol.upper(),d)
    support=float(d.Low.tail(20).min());resistance=float(d.High.tail(20).max())
    atr=float(a.atr);price=float(a.Close)
    factors=[{"name":"EMA20 vs EMA50","value":"Uptrend" if a.ema20>a.ema50 else "Downtrend"},{"name":"Price vs EMA20","value":"Above" if price>a.ema20 else "Below"},{"name":"RSI (14)","value":round(float(a.rsi),1)},{"name":"ATR (14)","value":round(atr,2)},{"name":"Annualized volatility (20d)","value":round(float(a.volatility),1)+"%"},{"name":"Volume / 20d average","value":round(float(a.volume_ratio),2) if pd.notna(a.volume_ratio) else None}]
    return {**row,"ticker":ticker_for(symbol),"factors":factors,"levels":{"recent_support":round(support,2),"recent_resistance":round(resistance,2),"atr_lower_scenario":round(price-atr,2),"atr_upper_scenario":round(price+atr,2)},"scenario_note":"ATR band and recent support/resistance are descriptive risk scenarios, not forecasts, entry instructions or targets.","source":"Yahoo Finance via yfinance","disclaimer":"Rule-based indicators only; no calibrated probability or guaranteed return."}
@app.get("/api/scan")
def scan(limit:int=Query(40,ge=5,le=100),offset:int=Query(0,ge=0)):
    symbols=get_universe()[offset:offset+limit]
    if not symbols: return {"data":[],"note":"No symbols in this range."}
    rows=[]
    try:
        data=yf.download([s+".NS" for s in symbols],period="6mo",interval="1d",auto_adjust=True,progress=False,group_by="ticker",threads=True)
        for s in symbols:
            try:
                x=data[s+".NS"].dropna(subset=["Close"]) if isinstance(data.columns,pd.MultiIndex) else data.dropna(subset=["Close"])
                if len(x)<55:continue
                rows.append(score_row(s,enrich(x)))
            except Exception:continue
    except Exception as e:raise HTTPException(502,"Bulk scan unavailable: "+str(e)[:150])
    rows.sort(key=lambda x:x["score"],reverse=True)
    return {"data":rows,"offset":offset,"requested":len(symbols),"returned":len(rows),"as_of":max([r["as_of"] for r in rows],default=None),"source":"Yahoo Finance via yfinance","note":"Universe scan is a technical-indicator screen, not a buy list; prices may be delayed."}
@app.get("/api/news")
def news(q:str="Indian stock market"):
    term=q.strip()[:100] or "Indian stock market"
    url="https://news.google.com/rss/search?q="+requests.utils.quote(term+" when:7d")+"+India&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r=requests.get(url,headers={"User-Agent":"Mozilla/5.0"},timeout=12);r.raise_for_status()
        root=ET.fromstring(r.text);items=[]
        for it in root.findall(".//item")[:20]:
            items.append({"title":it.findtext("title"),"link":it.findtext("link"),"published":it.findtext("pubDate"),"source":(it.findtext("source") or "News source")})
        return {"query":term,"items":items,"source":"Google News RSS","note":"Headlines are third-party reporting. Verify facts with company filings and exchange announcements."}
    except Exception as e:raise HTTPException(502,"News feed unavailable: "+str(e)[:120])
@app.get("/api/fundamentals")
def fundamentals(symbol:str="RELIANCE"):
    try:
        info=yf.Ticker(ticker_for(symbol)).get_info()
        keys=["longName","sector","industry","marketCap","trailingPE","forwardPE","priceToBook","returnOnEquity","profitMargins","dividendYield","debtToEquity","revenueGrowth","earningsGrowth","website"]
        return {"symbol":symbol.upper(),"data":{k:info.get(k) for k in keys if info.get(k) is not None},"source":"Yahoo Finance company profile; fields may be missing or stale","note":"Not a substitute for audited filings."}
    except Exception as e:raise HTTPException(502,"Fundamentals unavailable: "+str(e)[:120])
@app.get("/api/costs")
def costs(buy:float=Query(...,gt=0),sell:float=Query(...,gt=0),qty:int=Query(1,ge=1,le=1000000),mode:str="delivery"):
    if mode not in ("delivery","intraday"):raise HTTPException(400,"mode must be delivery or intraday")
    bv=buy*qty;sv=sell*qty
    # Public Angel One NSE equity schedule; estimates may vary by plan, exchange and current tariff.
    brokerage=lambda v:max(5,min(20,v*.001))
    brok=brokerage(bv)+brokerage(sv)
    txn=(bv+sv)*0.000030699
    sebi=(bv+sv)*0.000001
    stamp=bv*(.00015 if mode=="delivery" else .00003)
    stt=(bv+sv)*.001 if mode=="delivery" else sv*.00025
    dp=(23.6 if mode=="delivery" else 0)
    gst=(brok+txn+sebi)*.18
    total=brok+txn+sebi+stamp+stt+dp+gst
    gross=(sell-buy)*qty
    return {"mode":mode,"buy_value":round(bv,2),"sell_value":round(sv,2),"gross_pnl":round(gross,2),"estimated_charges":round(total,2),"estimated_net_pnl":round(gross-total,2),"break_even_sell_price":round((bv+total)/qty,2),"charge_breakdown":{k:round(v,2) for k,v in {"brokerage":brok,"NSE_transaction":txn,"SEBI":sebi,"stamp_duty":stamp,"STT":stt,"DP_charge":dp,"GST":gst}.items()},"note":"Indicative estimate using published Angel One NSE equity tariff assumptions. Excludes slippage, spread, taxes/levies that may vary, plan discounts and order-specific differences. Check current Angel One contract note/calculator."}
@app.get("/api/backtest")
def backtest(symbol:str="NIFTY 50",period:str="2y",fee_pct:float=.25):
    if period not in ("1y","2y","5y") or not 0<=fee_pct<=2:raise HTTPException(400,"Invalid period or friction.")
    d=enrich(history(symbol,period));pos=(d.ema20>d.ema50).astype(float).shift(1).fillna(0);turn=pos.diff().abs().fillna(pos.abs())
    strat=pos*d.Close.pct_change().fillna(0)-turn*fee_pct/100;eq=(1+strat).cumprod();dd=eq/eq.cummax()-1
    n=max(1,len(strat));vol=float(strat.std()*math.sqrt(252));return {"symbol":symbol,"sessions":len(d),"strategy_return_pct":round((float(eq.iloc[-1])-1)*100,2),"benchmark_return_pct":round((float(d.Close.iloc[-1]/d.Close.iloc[0])-1)*100,2),"max_drawdown_pct":round(float(dd.min())*100,2),"sharpe":round(float(strat.mean()*252/vol),2) if vol else 0,"method":"EMA20/EMA50; next-session position; turnover friction","warning":"Basic historical diagnostic only. No full walk-forward validation, point-in-time constituents, taxes, impact or liquidity model."}
