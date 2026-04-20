# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 14:33:20 2025

@author: matti
"""

"""
Yahoo-only Flip Scanner 

- Samples ~500 tickers (S&P 500 list scraped from Wikipedia as a practical 500-stock sample)
- Downloads 1 year of history from Yahoo Finance via yfinance
- Computes technical   indicators (SMA50, SMA200, RSI, MACD, Bollinger, ATR, avg30vol)
- Uses live fundamentals (trailing P/E) from yfinance Ticker.info
- Scores each stock on tech & fundamental signals
- Classifies buy reason into exactly one of: "good fundamentals", "good technical look up", "both"
- Writes detailed Excel output with reasons and indicators

Requirements:
pip install yfinance pandas numpy openpyxl requests beautifulsoup4
"""

import time
import math
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

# ---------------------------
# CONFIG
# ---------------------------
SAMPLE_SIZE = 500              # target number of tickers to analyze
HISTORY_DAYS = 90            # 1 year of history
RSI_PERIOD = 14 
ATR_PERIOD = 14
MIN_AVG_VOL = 200_000         # liquidity threshold (adjustable)
OUTPUT_FILE = "yahoo_flip_candidates_D12_M12.xlsx"
DOWNLOAD_CHUNK = 80           # how many tickers to pass to yfinance.download at once
SLEEP_BETWEEN_CHUNKS = 1.0    # seconds
SIMULATION_OFFSET_MONTHS = 0
# ---------------------------
# Utility / Indicator functions
# ---------------------------
def sma(series, window):
    return series.rolling(window=window, min_periods=1).mean()

def ema(series, span):
    return series.ewm(span=span, adjust=False, min_periods=1).mean()

def compute_rsi(close, period=14):
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    ma_up = up.rolling(window=period, min_periods=1).mean()
    ma_down = down.rolling(window=period, min_periods=1).mean()
    rs = ma_up / ma_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(close):
    ema12 = ema(close, 12)
    ema26 = ema(close, 26)
    macd_line = ema12 - ema26
    signal = ema(macd_line, 9)
    hist = macd_line - signal
    return macd_line, signal, hist

def bollinger_bands(close, window=20, n_std=2):
    mid = sma(close, window)
    std = close.rolling(window=window, min_periods=1).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    return mid, upper, lower

def compute_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=1).mean()
    return atr

# ---------------------------
# Get ~500 tickers (S&P 500 list via Wikipedia)
# ---------------------------
def get_sp500_tickers():
    """
    Scrapes the S&P 500 tickers from Wikipedia.
    Uses a browser-like User-Agent to avoid 403 errors.
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        )
    }

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.find("table", {"id": "constituents"})
        tickers = []
        if table:
            rows = table.find_all("tr")
            for r in rows[1:]:
                cols = r.find_all("td")
                if len(cols) >= 1:
                    ticker = cols[0].text.strip()
                    ticker = ticker.replace(".", "-").replace("/", "-")
                    tickers.append(ticker)
        if not tickers:
            raise ValueError("No tickers found in table.")
        print(f"✅ Successfully fetched {len(tickers)} S&P 500 tickers.")
        return tickers[:SAMPLE_SIZE]
    except Exception as e:
        print(f"⚠️ Could not fetch S&P 500 tickers from Wikipedia: {e}")
        # fallback: small S&P 100-like list to keep script running
        fallback = [
            "AAPL","MSFT","NVDA","GOOGL","AMZN","META","TSLA","BRK-B","JPM","JNJ",
            "XOM","PG","UNH","V","MA","HD","KO","PFE","ABBV","PEP","NFLX","DIS",
            "CVX","BAC","ADBE","ORCL","INTC","CSCO","MCD","ABT","NKE","DHR","WMT",
            "MRK","TMO","TXN","UPS","AMD","COST","LLY","NEE","BMY","CRM","AMGN",
            "HON","CAT","GS","PM","SBUX","QCOM","LIN","GE","MDLZ","CVS","IBM",
            "DE","LOW","SPGI","INTU","ISRG","PLD","AXP","CB","C","MS","RTX",
            "BLK","NOW","ADP","LRCX","T","BKNG","MMC","DUK","AMT","MO","ELV","SO",
            "PNC","CI","PGR","CSX","F","GM","BA","ZTS","MDT","TGT","APD","FDX",
            "MMM","CL","EOG","REGN"
        ]
        print(f"Using fallback list of {len(fallback)} tickers.")
        return fallback[:SAMPLE_SIZE]

def analyze_tickers(tickers):
    """
    Main analysis. Downloads data in chunks and computes indicators per ticker.
    Returns a DataFrame with one row per ticker and columns required for export.
    """
        # Pretend we are running the backtest 3 months ago
    end = datetime.utcnow() - relativedelta(months=SIMULATION_OFFSET_MONTHS)
    
    # Keep the same historical window length
    start = end - timedelta(days=HISTORY_DAYS)

    results = []

    # chunk tickers to avoid giant download calls
    for i in range(0, len(tickers), DOWNLOAD_CHUNK):
        chunk = tickers[i:i+DOWNLOAD_CHUNK]
        print(f"Downloading chunk {i//DOWNLOAD_CHUNK + 1} ({len(chunk)} tickers)...")
        try:
            # use group_by='ticker' to get a multi-column DataFrame
            data = yf.download(
                tickers=chunk,
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                progress=False,
                group_by='ticker',
                threads=True,
                auto_adjust=False  # keep raw OHLC
            )
        except Exception as e:
            print("Download chunk failed:", e)
            # fallback: try per-ticker
            data = {}
            for t in chunk:
                try:
                    data[t] = yf.download(t, start=start.strftime("%Y-%m-%d"),
                                         end=end.strftime("%Y-%m-%d"), progress=False)
                    time.sleep(0.1)
                except Exception:
                    data[t] = pd.DataFrame()

        # process each ticker in the chunk
        for t in chunk:
            try:
                if isinstance(data, dict):
                    df = data.get(t, pd.DataFrame()).copy()
                else:
                    # yfinance multi-ticker returns columns like ('Adj Close','AAPL') etc.
                    if t in data.columns.get_level_values(0):
                        df = data[t].dropna(how="all").copy()
                    else:
                        
                        df = data.xs(t, level=1, axis=1, drop_level=True).dropna(how="all").copy()
                if df.empty or "Close" not in df.columns:
                    print(f" - {t}: no data, skipping")
                    results.append({"Ticker": t, "Error": "No data"})
                    continue

                # Compute indicators
                df = df.sort_index()
                close = df["Close"].astype(float)
                high = df["High"].astype(float)
                low = df["Low"].astype(float)
                vol = df["Volume"].astype(float)
                df["SMA50"] = sma(close, 50)
                df["SMA200"] = sma(close, 200)
                df["RSI"] = compute_rsi(close, RSI_PERIOD)
                macd_line, macd_signal, macd_hist = compute_macd(close)
                df["MACD"] = macd_line
                df["MACD_signal"] = macd_signal
                mid, upper, lower = bollinger_bands(close)
                df["BB_mid"] = mid
                df["BB_upper"] = upper
                df["BB_lower"] = lower
                df["ATR"] = compute_atr(df, ATR_PERIOD)
                df["avg30vol"] = vol.rolling(30, min_periods=1).mean()

                latest = df.iloc[-1]
                price = float(latest["Close"])
                sma50 = float(latest["SMA50"]) if not pd.isna(latest["SMA50"]) else np.nan
                sma200 = float(latest["SMA200"]) if not pd.isna(latest["SMA200"]) else np.nan
                macd = float(latest["MACD"]) if not pd.isna(latest["MACD"]) else np.nan
                macd_signal = float(latest["MACD_signal"]) if not pd.isna(latest["MACD_signal"]) else np.nan
                rsi = float(latest["RSI"]) if not pd.isna(latest["RSI"]) else np.nan
                bb_mid = float(latest["BB_mid"]) if not pd.isna(latest["BB_mid"]) else np.nan
                atr = float(latest["ATR"]) if not pd.isna(latest["ATR"]) else np.nan
                avg_vol = float(latest["avg30vol"]) if not pd.isna(latest["avg30vol"]) else 0.0

                # fundamental via yfinance Ticker.info (catch exceptions)
                pe = np.nan
                try:
                    info = yf.Ticker(t).info
                    pe = info.get("trailingPE", np.nan)
                except Exception:
                    pe = np.nan
                
                
                eps = np.nan
                # Scoring - TECHNICAL
                tech_score = 0
                tech_reasons = []
                # MACD bullish or recent crossover
                if not math.isnan(macd) and not math.isnan(macd_signal):
                    if macd > macd_signal:
                        tech_score += 15
                        tech_reasons.append("MACD bullish")
                    # detect recent MACD crossover in last 5 sessions
                    recent_df = df.tail(6)
                    macd_recent = recent_df["MACD"]
                    sig_recent = recent_df["MACD_signal"]
                    # simple crossover detection: last MACD > last signal and previous MACD <= previous signal
                    if len(macd_recent) >= 2 and macd_recent.iloc[-1] > sig_recent.iloc[-1] and macd_recent.iloc[-2] <= sig_recent.iloc[-2]:
                        tech_score += 10
                        tech_reasons.append("Recent MACD crossover")

                # SMA proximity / trend
                if not math.isnan(sma50):
                    if price > sma50:
                        tech_score += 10
                        tech_reasons.append("Above SMA50")
                    else:
                        # price is slightly below SMA50 -> potential near-term entry (allowed)
                        pct_below_sma50 = (sma50 - price) / sma50
                        if pct_below_sma50 <= 0.03:  # within 3% below SMA50
                            tech_score += 6
                            tech_reasons.append("Near SMA50 (within 3%)")

                if not math.isnan(sma200) and price > sma200:
                    tech_score += 6
                    tech_reasons.append("Above SMA200")

                # RSI
                if not math.isnan(rsi):
                    if 30 <= rsi <= 65:
                        tech_score += 8
                        tech_reasons.append("RSI in buy zone")
                    elif rsi < 30:
                        tech_score += 4
                        tech_reasons.append("RSI oversold")
                    elif rsi > 70:
                        tech_score -= 6
                        tech_reasons.append("RSI overbought")

                # Bollinger mid
                if not math.isnan(bb_mid) and price > bb_mid:
                    tech_score += 4
                    tech_reasons.append("Price > BB mid")

                # ATR-based volatility - good for flips
                if not math.isnan(atr) and price > 0 and (atr / price) > 0.01:
                    tech_score += 3
                    tech_reasons.append("Healthy ATR/price")

                # liquidity check as tech factor (affects execution)
                if avg_vol >= MIN_AVG_VOL:
                    tech_score += 3
                    tech_reasons.append("Liquidity OK")
                else:
                    tech_score -= 4
                    tech_reasons.append("Low liquidity")

                # Scoring - FUNDAMENTAL
                fund_score = 0
                fund_reasons = []
                if not math.isnan(pe):
                    # reasonable P/E range for flip candidates (not too stretched)
                    try:
                        if pe > 0 and pe <= 25:
                            fund_score += 8
                            fund_reasons.append(f"Reasonable PE {pe:.1f}")
                        elif 25 < pe <= 60:
                            fund_score += 3
                            fund_reasons.append(f"Elevated PE {pe:.1f}")
                        elif pe > 100:
                            fund_score -= 4
                            fund_reasons.append(f"Very high PE {pe:.0f}")
                    except Exception:
                        pass
                else:
                    fund_reasons.append("PE missing")

                # Volume is also a 'fundamental' liquidity indicator here
                if avg_vol >= MIN_AVG_VOL:
                    fund_score += 4
                else:
                    fund_score -= 3
                # EPS growth
                # EPS growth rate (from Yahoo Finance info)
                eps_growth = np.nan
                try:
                    info = yf.Ticker(t).info
                    eps_growth = info.get("earningsQuarterlyGrowth", np.nan)
                    if not math.isnan(eps_growth):
                        eps_growth_pct = eps_growth * 100  # convert to %
                        if eps_growth_pct >= 15:
                            fund_score += 4
                            fund_reasons.append(f"EPS growth {eps_growth_pct:.1f}% (strong)")
                        else:
                            fund_reasons.append(f"EPS growth {eps_growth_pct:.1f}% (weak)")
                    else:
                        fund_reasons.append("EPS growth missing")
                except Exception:
                    fund_reasons.append("EPS growth fetch error")

                # Combine and decide 'entry next week' signal
                overall = tech_score + fund_score
                reasons = tech_reasons + fund_reasons

                # Next-week entry heuristic (one of):
                #  - recent MACD crossover OR
                #  - price above SMA50 OR price within 3% below SMA50 with RSI in buy zone
                entry_next_week = False
                if "Recent MACD crossover" in tech_reasons:
                    entry_next_week = True
                elif (not math.isnan(sma50) and price >= sma50):
                    entry_next_week = True
                elif (not math.isnan(sma50) and (sma50 - price)/sma50 <= 0.03 and 30 <= rsi <= 65):
                    entry_next_week = True

                # Determine the categorical "Reason" per your exact requirement (one of three)
                # thresholds chosen: tech >= 15 considered "good technical", fund >= 8 considered "good fundamental"
                tech_good = tech_score >= 20
                fund_good = fund_score >= 8

                if tech_good and fund_good:
                    entry_reason = "both"
                else:
                        entry_reason = "none"

                results.append({
                    "Ticker": t,
                    "Close": round(price, 4),
                    "SMA50": round(sma50, 4) if not math.isnan(sma50) else np.nan,
                    "SMA200": round(sma200, 4) if not math.isnan(sma200) else np.nan,
                    "RSI": round(rsi, 2) if not math.isnan(rsi) else np.nan,
                    "MACD": round(macd, 6) if not math.isnan(macd) else np.nan,
                    "MACD_signal": round(macd_signal, 6) if not math.isnan(macd_signal) else np.nan,
                    "BB_mid": round(bb_mid, 4) if not math.isnan(bb_mid) else np.nan,
                    "ATR": round(atr, 6) if not math.isnan(atr) else np.nan,
                    "AvgVol": int(avg_vol),
                    "PE": round(pe, 2) if not math.isnan(pe) else np.nan,
                    "TechScore": round(tech_score, 2),
                    "FundScore": round(fund_score, 2),
                    "OverallScore": round(overall, 2),
                    "EntryNextWeek": entry_next_week,
                    "EntryReason": entry_reason,   # one of 'good fundamentals', 'good technical look up', 'both', or 'none'
                    "Reasons": "; ".join(reasons)
                })

            except Exception as e:
                print(f"Error analyzing {t}: {e}")
                results.append({"Ticker": t, "Error": str(e)})

        # be polite to Yahoo / avoid rate limiting
        time.sleep(SLEEP_BETWEEN_CHUNKS)

    df_out = pd.DataFrame(results)
    return df_out

# ---------------------------
# Post-process and save to Excel
# ---------------------------
def filter_and_export(df):
    # Keep only successful analyses (no 'Error' column or NaN overall scores)
    df_valid = df[df.get("Ticker").notna()].copy()

    # Keep only tickers with a buy reason of interest
    df_buy = df_valid[df_valid["EntryReason"].isin(["good fundamentals", "good technical look up", "both"])].copy()
    # Sort by OverallScore
    df_buy = df_buy.sort_values(by="OverallScore", ascending=False)

    # add some helpful helper columns: horizon months, recommended action
    df_buy["TargetHorizonMonths"] = 3
    df_buy["RecommendedAction"] = df_buy["EntryReason"].map({
        "good fundamentals": "Buy (fundamental)",
        "good technical look up": "Buy (technical)",
        "both": "Buy (fund+tech)"
    }).fillna("Hold")

    # export all results and the filtered buys as separate sheets
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        df_valid.to_excel(writer, sheet_name="AllAnalyzed", index=False)
        df_buy.to_excel(writer, sheet_name="BuyCandidates", index=False)
    print(f"Saved workbook: {OUTPUT_FILE} (AllAnalyzed: {len(df_valid)}, BuyCandidates: {len(df_buy)})")

# --------------------------- 
# Main
# ---------------------------
def main():
    print("Starting Yahoo Flip Scanner...")
    try:
        tickers = get_sp500_tickers()
        if not tickers:
            raise RuntimeError("Failed to load tickers from Wikipedia. Please provide a ticker list.")
        print(f"Loaded {len(tickers)} tickers (S&P 500 sample).")
    except Exception as e:
        print("Could not fetch S&P 500 tickers:", e)
        # fallback list - minimal; you can replace with your own list
        tickers = ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA"]
        print(f"Fallback tickers: {tickers}")

    # Cap to SAMPLE_SIZE just in case
    tickers = tickers[:SAMPLE_SIZE]

    df = analyze_tickers(tickers)
    filter_and_export(df)
    print("Scan complete.")

if __name__ == "__main__":
    main()
