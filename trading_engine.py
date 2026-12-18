"""Core trading analytics, risk sizing, option helper, and intraday backtester."""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from candle_patterns import detect_candle_patterns

IST = ZoneInfo("Asia/Kolkata")

MACRO_MAP = {
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW": "^DJI",
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX",
    "CRUDE OIL": "CL=F",
    "GOLD_USD": "GC=F",
    "USD/INR": "INR=X",
}

SECTOR_MAP = {
    "METAL": "^CNXMETAL",
    "BANK": "^NSEBANK",
    "IT": "^CNXIT",
    "ENERGY": "^CNXENERGY",
    "FMCG": "^CNXFMCG",
    "AUTO": "^CNXAUTO",
    "PHARMA": "^CNXPHARMA",
}

STOCKS: dict[str, tuple[str, str]] = {
    "SBI": ("SBIN.NS", "BANK"),
    "HDFC Bank": ("HDFCBANK.NS", "BANK"),
    "ICICI Bank": ("ICICIBANK.NS", "BANK"),
    "Axis Bank": ("AXISBANK.NS", "BANK"),
    "Kotak Bank": ("KOTAKBANK.NS", "BANK"),
    "IndusInd Bank": ("INDUSINDBK.NS", "BANK"),
    "Bank of Baroda": ("BANKBARODA.NS", "BANK"),
    "PNB": ("PNB.NS", "BANK"),
    "Bajaj Finance": ("BAJFINANCE.NS", "BANK"),
    "Bajaj Finserv": ("BAJAJFINSV.NS", "BANK"),
    "Infosys": ("INFY.NS", "IT"),
    "TCS": ("TCS.NS", "IT"),
    "Wipro": ("WIPRO.NS", "IT"),
    "HCL Tech": ("HCLTECH.NS", "IT"),
    "Tech Mahindra": ("TECHM.NS", "IT"),
    "LTIMindtree": ("LTM.NS", "IT"),
    "Reliance": ("RELIANCE.NS", "ENERGY"),
    "ONGC": ("ONGC.NS", "ENERGY"),
    "Coal India": ("COALINDIA.NS", "ENERGY"),
    "Power Grid": ("POWERGRID.NS", "ENERGY"),
    "NTPC": ("NTPC.NS", "ENERGY"),
    "IOC": ("IOC.NS", "ENERGY"),
    "BPCL": ("BPCL.NS", "ENERGY"),
    "Tata Power": ("TATAPOWER.NS", "ENERGY"),
    "Tata Steel": ("TATASTEEL.NS", "METAL"),
    "JSW Steel": ("JSWSTEEL.NS", "METAL"),
    "Hindalco": ("HINDALCO.NS", "METAL"),
    "Vedanta": ("VEDL.NS", "METAL"),
    "NMDC": ("NMDC.NS", "METAL"),
    "Maruti": ("MARUTI.NS", "AUTO"),
    "Tata Motors": ("TATAMOTORS.NS", "AUTO"),
    "M&M": ("M&M.NS", "AUTO"),
    "Bajaj Auto": ("BAJAJ-AUTO.NS", "AUTO"),
    "Eicher Motors": ("EICHERMOT.NS", "AUTO"),
    "Hero MotoCorp": ("HEROMOTOCO.NS", "AUTO"),
    "Sun Pharma": ("SUNPHARMA.NS", "PHARMA"),
    "Dr Reddy": ("DRREDDY.NS", "PHARMA"),
    "Cipla": ("CIPLA.NS", "PHARMA"),
    "Lupin": ("LUPIN.NS", "PHARMA"),
    "Divi's Labs": ("DIVISLAB.NS", "PHARMA"),
    "ITC": ("ITC.NS", "FMCG"),
    "HUL": ("HINDUNILVR.NS", "FMCG"),
    "Nestle India": ("NESTLEIND.NS", "FMCG"),
    "Britannia": ("BRITANNIA.NS", "FMCG"),
    "Trent": ("TRENT.NS", "FMCG"),
    "BEL": ("BEL.NS", "OTHER"),
    "HAL": ("HAL.NS", "OTHER"),
    "L&T": ("LT.NS", "OTHER"),
    "Bharti Airtel": ("BHARTIARTL.NS", "OTHER"),
    "Adani Ports": ("ADANIPORTS.NS", "OTHER"),
    "Adani Enterprises": ("ADANIENT.NS", "OTHER"),
    "Titan": ("TITAN.NS", "OTHER"),
}


def sf(v, default: float = 0.0) -> float:
    """Safely convert scalar/Series/array tail to float."""
    try:
        if isinstance(v, pd.Series):
            if v.empty:
                return default
            v = v.iloc[-1]
        elif isinstance(v, (np.ndarray, list, tuple)):
            if len(v) == 0:
                return default
            v = v[-1]
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def extract_ticker_df(batch_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extract a single ticker's OHLCV DataFrame from a single or MultiIndex yf.download result."""
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = batch_df.columns.get_level_values(0)
        lvl1 = batch_df.columns.get_level_values(1)
        if ticker in lvl0:
            return batch_df[ticker].copy()
        if ticker in lvl1:
            return batch_df.xs(ticker, axis=1, level=1).copy()
        return pd.DataFrame()
    return batch_df.copy()


def normalize_ohlcv(df: pd.DataFrame, to_ist: bool = True) -> pd.DataFrame:
    """Normalize OHLCV columns, drop missing rows, and convert DatetimeIndex to IST."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    req_cols = ["Open", "High", "Low", "Close"]
    if any(c not in out.columns for c in req_cols):
        return pd.DataFrame()

    out = out.dropna(subset=req_cols).copy()
    if out.empty:
        return pd.DataFrame()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    else:
        out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)

    for col in req_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=req_cols)

    if to_ist and isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is None:
            out.index = out.index.tz_localize(IST)
        else:
            out.index = out.index.tz_convert(IST)

    return out.sort_index()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Wilder ADX, +DI, and -DI."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr

    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def add_intraday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute intraday EMA9/20, RSI14, IST session VWAP, VolAvg20, ATR14, ADX14."""
    out = normalize_ohlcv(df, to_ist=True)
    if out.empty:
        return out

    out["EMA9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["EMA20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["RSI"] = compute_rsi(out["Close"], 14)

    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    if isinstance(out.index, pd.DatetimeIndex):
        session = pd.Series(out.index.date, index=out.index)
    else:
        session = pd.Series(0, index=out.index)
    pv = tp * out["Volume"]
    cum_pv = pv.groupby(session).cumsum()
    cum_vol = out["Volume"].groupby(session).cumsum()
    out["VWAP"] = (cum_pv / cum_vol.replace(0.0, np.nan)).fillna(out["Close"])

    out["VolAvg20"] = out["Volume"].rolling(20, min_periods=1).mean()
    out["ATR14"] = compute_atr(out, 14)
    adx, plus_di, minus_di = compute_adx(out, 14)
    out["ADX14"] = adx
    out["PlusDI"] = plus_di
    out["MinusDI"] = minus_di
    out = detect_candle_patterns(out)
    return out


def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily EMA20/50/200, RSI14, ATR14, ADX14, OBV, and 52W high."""
    out = normalize_ohlcv(df, to_ist=False)
    if out.empty:
        return out

    close = out["Close"]
    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA200"] = close.ewm(span=200, adjust=False).mean()
    out["RSI"] = compute_rsi(close, 14)
    out["ATR14"] = compute_atr(out, 14)
    adx, _, _ = compute_adx(out, 14)
    out["ADX14"] = adx
    out["VolAvg20"] = out["Volume"].rolling(20, min_periods=1).mean()

    direction = np.sign(close.diff().fillna(0.0))
    out["OBV"] = (direction * out["Volume"]).cumsum()
    out["OBV_EMA20"] = out["OBV"].ewm(span=20, adjust=False).mean()
    out["High52W"] = out["High"].rolling(252, min_periods=20).max()
    return out


def get_market_session_status(now_ist: datetime | None = None) -> dict:
    """Return Indian NSE market timing guard status."""
    now = now_ist or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    else:
        now = now.astimezone(IST)

    is_weekday = now.weekday() < 5
    t = now.time()

    if not is_weekday or t < time(9, 15) or t > time(15, 30):
        return {
            "phase": "CLOSED",
            "allow_new_intraday": True,  # Allows reviewing EOD/last session setups with clear banner
            "is_live_market": False,
            "label": "⏸️ मार्केट बंद (शेवटच्या सत्राचा डेटा)",
            "warning": "मार्केट सध्या बंद आहे; खालील लेव्हल्स शेवटच्या सत्रावर आधारित आहेत.",
        }
    if time(9, 15) <= t < time(9, 30):
        return {
            "phase": "OPENING_VOLATILITY",
            "allow_new_intraday": False,
            "is_live_market": True,
            "label": "⚠️ सुरुवातीची अस्थिरता (09:15–09:30)",
            "warning": "पहिल्या 15 मिनिटांत मोठे चढ-उतार असतात; 09:30 नंतर Opening Range तयार झाल्यावर ट्रेड घ्या.",
        }
    if time(9, 30) <= t < time(14, 45):
        return {
            "phase": "PRIME",
            "allow_new_intraday": True,
            "is_live_market": True,
            "label": "🟢 सर्वोत्तम इंट्राडे वेळ (09:30–14:45)",
            "warning": "",
        }
    return {
        "phase": "CLOSING_SQUAREOFF",
        "allow_new_intraday": False,
        "is_live_market": True,
        "label": "🛑 Square-Off वेळ (14:45 नंतर नवीन Intraday टाळा)",
        "warning": "14:45 नंतर नवीन Intraday ट्रेड घेऊ नका; चालू पोझिशन सुरक्षित करा.",
    }


def extract_session_levels(df: pd.DataFrame) -> dict:
    """Extract today's session stats, 15m ORB, PDH/PDL/PDC without mixing yesterday's bars."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        p = sf(df["Close"].iloc[-1]) if not df.empty else 0.0
        return {
            "today_open": p, "today_high": p, "today_low": p,
            "orb_high": p, "orb_low": p,
            "pdh": p, "pdl": p, "pdc": p,
            "today_pct": 0.0, "today_bars": 0,
        }

    dates = pd.Series(df.index.date, index=df.index)
    unique_dates = sorted(dates.unique())
    today_date = unique_dates[-1]
    today_df = df[dates == today_date]

    today_open = sf(today_df["Open"].iloc[0])
    today_high = sf(today_df["High"].max())
    today_low = sf(today_df["Low"].min())
    last_close = sf(today_df["Close"].iloc[-1])

    # First 3 bars of 5m = 15-minute Opening Range (09:15 - 09:30)
    orb_slice = today_df.iloc[:3]
    orb_high = sf(orb_slice["High"].max(), today_high)
    orb_low = sf(orb_slice["Low"].min(), today_low)

    if len(unique_dates) >= 2:
        prev_date = unique_dates[-2]
        prev_df = df[dates == prev_date]
        pdh = sf(prev_df["High"].max(), today_high)
        pdl = sf(prev_df["Low"].min(), today_low)
        pdc = sf(prev_df["Close"].iloc[-1], today_open)
    else:
        pdh, pdl, pdc = today_high, today_low, today_open

    today_pct = ((last_close - pdc) / pdc * 100.0) if pdc > 0 else 0.0
    return {
        "today_open": round(today_open, 2),
        "today_high": round(today_high, 2),
        "today_low": round(today_low, 2),
        "orb_high": round(orb_high, 2),
        "orb_low": round(orb_low, 2),
        "pdh": round(pdh, 2),
        "pdl": round(pdl, 2),
        "pdc": round(pdc, 2),
        "today_pct": round(today_pct, 2),
        "today_bars": len(today_df),
    }


def select_confirmation_bar(df: pd.DataFrame, now_ist: datetime | None = None, interval_mins: int = 5) -> tuple[pd.Series, pd.Series, datetime | None, bool]:
    """
    Separate live LTP bar from closed confirmation bar to prevent repainting during live hours.
    Returns: (live_bar, confirm_bar, last_candle_ist, used_closed_prev_bar)
    """
    live_bar = df.iloc[-1]
    last_ts = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else None
    now = now_ist or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    else:
        now = now.astimezone(IST)

    used_prev = False
    if len(df) >= 2 and last_ts is not None:
        last_ist = last_ts.tz_convert(IST) if last_ts.tzinfo else last_ts.replace(tzinfo=IST)
        is_market_day = now.weekday() < 5 and time(9, 15) <= now.time() <= time(15, 30)
        age_seconds = (now - last_ist).total_seconds()
        # If bar timestamp is recent (< interval_mins) during live market, it's still forming
        if is_market_day and 0 <= age_seconds < interval_mins * 60:
            used_prev = True
            return live_bar, df.iloc[-2], last_ist, used_prev
        return live_bar, live_bar, last_ist, used_prev

    return live_bar, live_bar, None, used_prev


def _safe_df(df: object) -> pd.DataFrame:
    """Return a valid DataFrame or an empty DataFrame when None/non-DataFrame."""
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def pct_change_from_daily_df(df: pd.DataFrame | None) -> tuple[float, float]:
    """Compute latest close and daily % change from a normalized daily dataframe."""
    safe_df = _safe_df(df)
    if safe_df.empty or "Close" not in safe_df.columns or len(safe_df) < 2:
        if not safe_df.empty and "Close" in safe_df.columns and len(safe_df) == 1:
            return round(sf(safe_df["Close"].iloc[-1]), 2), 0.0
        return 0.0, 0.0
    cur = sf(safe_df["Close"].iloc[-1])
    prev = sf(safe_df["Close"].iloc[-2])
    pct = ((cur - prev) / prev * 100.0) if prev else 0.0
    return round(cur, 2), round(pct, 2)


def _evaluate_index_price_action(
    label: str,
    df_5m_raw: pd.DataFrame | None,
    macro_entry: dict | None,
    live_quote: dict | None = None,
    df_15m_raw: pd.DataFrame | None = None,
) -> dict:
    """Evaluate live/intraday % change, VWAP position, and 15m/5m structure alignment for an index."""
    macro_safe = macro_entry if isinstance(macro_entry, dict) else {}
    quote_safe = live_quote if isinstance(live_quote, dict) else {}
    price = sf(macro_safe.get("price"), 0.0)
    chg = sf(macro_safe.get("change"), 0.0)
    has_live_q = bool(quote_safe and sf(quote_safe.get("ltp"), 0.0) > 0)
    if has_live_q:
        price = round(sf(quote_safe.get("ltp"), price), 2)
        chg = round(sf(quote_safe.get("change"), chg), 2)

    vwap = 0.0
    vwap_pos = "UNKNOWN"
    structure_5m = "UNKNOWN"
    structure_15m = "UNKNOWN"

    df_5m_clean = _safe_df(df_5m_raw)
    if not df_5m_clean.empty:
        df_adj = _inject_live_ltp(df_5m_clean, price if has_live_q else 0.0)
        df_ind = add_intraday_indicators(df_adj)
        if not df_ind.empty:
            levels = extract_session_levels(df_ind)
            last_px = sf(df_ind["Close"].iloc[-1], price)
            vwap = round(sf(df_ind["VWAP"].iloc[-1], 0.0), 2)
            ema9_5 = sf(df_ind["EMA9"].iloc[-1], last_px)
            ema20_5 = sf(df_ind["EMA20"].iloc[-1], last_px)
            if not has_live_q and last_px > 0:
                price = round(last_px, 2)
            if not has_live_q and levels.get("today_bars", 0) >= 1 and levels.get("today_pct", 0.0) != 0.0:
                chg = round(float(levels["today_pct"]), 2)
            if vwap > 0 and price > 0:
                if price > vwap * 1.0002:
                    vwap_pos = "ABOVE"
                elif price < vwap * 0.9998:
                    vwap_pos = "BELOW"
                else:
                    vwap_pos = "AT"
            if len(df_ind) >= 20:
                if ema9_5 > ema20_5 and price >= ema20_5:
                    structure_5m = "BULLISH"
                elif ema9_5 < ema20_5 and price <= ema20_5:
                    structure_5m = "BEARISH"
                else:
                    structure_5m = "NEUTRAL"

    df_15m_clean = _safe_df(df_15m_raw)
    if not df_15m_clean.empty and len(df_15m_clean) >= 6:
        df_15_ind = add_intraday_indicators(_inject_live_ltp(df_15m_clean, price if has_live_q else 0.0))
        if not df_15_ind.empty:
            c15 = sf(df_15_ind["Close"].iloc[-1], price)
            e9_15 = sf(df_15_ind["EMA9"].iloc[-1], c15)
            e20_15 = sf(df_15_ind["EMA20"].iloc[-1], c15)
            if len(df_15_ind) >= 20:
                if e9_15 > e20_15 and c15 >= e20_15:
                    structure_15m = "BULLISH"
                elif e9_15 < e20_15 and c15 <= e20_15:
                    structure_15m = "BEARISH"
                else:
                    structure_15m = "NEUTRAL"
            else:
                # Short live/standby 15m history fallback using EMA9 slope anchor
                if c15 > e9_15 * 1.0005:
                    structure_15m = "BULLISH"
                elif c15 < e9_15 * 0.9995:
                    structure_15m = "BEARISH"
                else:
                    structure_15m = "NEUTRAL"

    if structure_15m in {"BULLISH", "BEARISH"} and structure_5m in {"BULLISH", "BEARISH"}:
        if structure_15m == structure_5m:
            mtf_alignment = f"ALIGNED_{structure_15m[:4]}"  # ALIGNED_BULL / ALIGNED_BEAR
        else:
            mtf_alignment = "MIXED"
    elif structure_5m in {"BULLISH", "BEARISH"} and structure_15m == "UNKNOWN":
        mtf_alignment = f"ALIGNED_{structure_5m[:4]}"
    elif structure_15m in {"BULLISH", "BEARISH"} and structure_5m == "UNKNOWN":
        mtf_alignment = f"ALIGNED_{structure_15m[:4]}"
    elif structure_5m == "NEUTRAL" or structure_15m == "NEUTRAL":
        mtf_alignment = "MIXED"
    else:
        mtf_alignment = "UNKNOWN"

    return {
        "label": label,
        "price": price,
        "change": chg,
        "vwap": vwap,
        "vwap_pos": vwap_pos,
        "structure_5m": structure_5m,
        "structure_15m": structure_15m,
        "mtf_alignment": mtf_alignment,
    }


def compute_macro_and_mood(
    macro_daily: dict[str, pd.DataFrame] | None,
    news_market: dict | None,
    gold_duty_gst_factor: float = 1.0918,
    live_quotes: dict[str, dict] | None = None,
    nifty_5m_raw: pd.DataFrame | None = None,
    bnifty_5m_raw: pd.DataFrame | None = None,
    session_status: dict | None = None,
    nifty_15m_raw: pd.DataFrame | None = None,
    bnifty_15m_raw: pd.DataFrame | None = None,
) -> dict:
    """Compute macro metrics, heavy live price-action + 15m/5m alignment, background news, and overall mood."""
    macro_daily_safe = macro_daily if isinstance(macro_daily, dict) else {}
    news_market = news_market if isinstance(news_market, dict) else {}
    live_quotes_safe = live_quotes if isinstance(live_quotes, dict) else {}

    macro: dict[str, dict] = {}
    for label, tkr in MACRO_MAP.items():
        p, c = pct_change_from_daily_df(_safe_df(macro_daily_safe.get(label)))
        q_item = live_quotes_safe.get(tkr)
        if isinstance(q_item, dict) and sf(q_item.get("ltp"), 0.0) > 0:
            p = round(sf(q_item.get("ltp"), p), 2)
            c = round(sf(q_item.get("change"), c), 2)
        macro[label] = {"price": p, "change": c}

    gold_usd = macro.get("GOLD_USD", {}).get("price", 0.0)
    gold_chg = macro.get("GOLD_USD", {}).get("change", 0.0)
    usdinr = macro.get("USD/INR", {}).get("price", 84.0) or 84.0
    gold_inr_10g = round((gold_usd * usdinr / 31.1035) * 10 * gold_duty_gst_factor, 0) if gold_usd > 0 else 0.0
    macro["GOLD (भारत ₹/10g)"] = {"price": gold_inr_10g, "change": gold_chg}

    n_pa = _evaluate_index_price_action(
        "NIFTY 50",
        _safe_df(nifty_5m_raw),
        macro["NIFTY 50"],
        live_quotes_safe.get("^NSEI"),
        df_15m_raw=_safe_df(nifty_15m_raw),
    )
    bn_pa = _evaluate_index_price_action(
        "BANK NIFTY",
        _safe_df(bnifty_5m_raw),
        macro["BANK NIFTY"],
        live_quotes_safe.get("^NSEBANK"),
        df_15m_raw=_safe_df(bnifty_15m_raw),
    )
    macro["NIFTY 50"] = {"price": n_pa["price"], "change": n_pa["change"]}
    macro["BANK NIFTY"] = {"price": bn_pa["price"], "change": bn_pa["change"]}

    external_score = 0
    reasons: list[str] = []

    sp500_chg = float(macro["S&P 500"]["change"])
    nasdaq_chg = float(macro["NASDAQ"]["change"])
    dow_chg = float(macro["DOW"]["change"])
    us_score = 0

    if sp500_chg > 0.3:
        external_score += 2
        us_score += 2
        reasons.append("US market सकारात्मक")
    elif sp500_chg < -0.3:
        external_score -= 2
        us_score -= 2
        reasons.append("US market कमकुवत")

    if nasdaq_chg > 0.4:
        external_score += 1
        us_score += 1
    elif nasdaq_chg < -0.4:
        external_score -= 1
        us_score -= 1

    if dow_chg > 0.35:
        external_score += 1
        us_score += 1
    elif dow_chg < -0.35:
        external_score -= 1
        us_score -= 1

    if us_score >= 2:
        us_mood = "BULLISH"
        us_india_summary = (
            f"🇺🇸 US मार्केट सकारात्मक (S&P {sp500_chg:+.2f}%, NASDAQ {nasdaq_chg:+.2f}%, DOW {dow_chg:+.2f}%) — "
            "भारतातील Nifty व IT शेअर्सवर (TCS/Infosys) सकारात्मक परिणाम शक्य."
        )
    elif us_score <= -2:
        us_mood = "BEARISH"
        us_india_summary = (
            f"🇺🇸 US मार्केट कमकुवत (S&P {sp500_chg:+.2f}%, NASDAQ {nasdaq_chg:+.2f}%, DOW {dow_chg:+.2f}%) — "
            "भारतीय बाजारात सावधगिरी व IT/Global शेअर्सवर दबाव राहू शकतो."
        )
    else:
        us_mood = "NEUTRAL"
        us_india_summary = (
            f"🇺🇸 US मार्केट सपाट/मिश्र (S&P {sp500_chg:+.2f}%, NASDAQ {nasdaq_chg:+.2f}%, DOW {dow_chg:+.2f}%) — "
            "निर्णयासाठी घरगुती Nifty/Bank Nifty ट्रेंड व VIX मुख्य ठरतील."
        )

    global_news_summary = str(news_market.get("global_summary") or "")
    war_alerts = news_market.get("war_alerts") or []
    neg_war_hits = sum(1 for x in war_alerts if x.get("delta", 0) < 0)
    if neg_war_hits >= 2:
        external_score -= 1
        reasons.append("⚠️ जागतिक/युद्ध तणाव बातम्या")

    if global_news_summary:
        us_india_summary = f"{us_india_summary}\n\n{global_news_summary}"

    us_impact = {
        "us_score": us_score,
        "us_mood": us_mood,
        "sp500_chg": sp500_chg,
        "nasdaq_chg": nasdaq_chg,
        "dow_chg": dow_chg,
        "war_alert_count": len(war_alerts),
        "summary": us_india_summary,
    }

    # --- Live Intraday Index Price Action (Nifty + Bank Nifty % change, VWAP, and 15m/5m structure alignment) ---
    n_chg = float(n_pa["change"])
    bn_chg = float(bn_pa["change"])
    n_vwap_pos = str(n_pa["vwap_pos"])
    bn_vwap_pos = str(bn_pa["vwap_pos"])
    n_mtf = str(n_pa["mtf_alignment"])
    bn_mtf = str(bn_pa["mtf_alignment"])
    price_action_score = 0

    if n_chg >= 0.75:
        price_action_score += 3
        reasons.append(f"Nifty मजबूत ({n_chg:+.2f}%)")
    elif n_chg >= 0.35:
        price_action_score += 2
        reasons.append(f"Nifty तेजीत ({n_chg:+.2f}%)")
    elif n_chg >= 0.12:
        price_action_score += 1
    elif n_chg <= -0.75:
        price_action_score -= 3
        reasons.append(f"Nifty मोठी घसरण ({n_chg:+.2f}%)")
    elif n_chg <= -0.35:
        price_action_score -= 2
        reasons.append(f"Nifty घसरला ({n_chg:+.2f}%)")
    elif n_chg <= -0.12:
        price_action_score -= 1

    if bn_chg >= 0.75:
        price_action_score += 2
        reasons.append(f"Bank Nifty मजबूत ({bn_chg:+.2f}%)")
    elif bn_chg >= 0.35:
        price_action_score += 1
    elif bn_chg <= -0.75:
        price_action_score -= 2
        reasons.append(f"Bank Nifty मोठी घसरण ({bn_chg:+.2f}%)")
    elif bn_chg <= -0.35:
        price_action_score -= 1
        reasons.append(f"Bank Nifty घसरला ({bn_chg:+.2f}%)")

    if n_vwap_pos == "ABOVE":
        price_action_score += 1
    elif n_vwap_pos == "BELOW":
        price_action_score -= 2
        reasons.append("Nifty VWAP खाली")

    if bn_vwap_pos == "ABOVE":
        price_action_score += 1
    elif bn_vwap_pos == "BELOW":
        price_action_score -= 1
        reasons.append("Bank Nifty VWAP खाली")

    if n_mtf == "ALIGNED_BULL":
        price_action_score += 2
        reasons.append("Nifty 15m+5m तेजी Align")
    elif n_mtf == "ALIGNED_BEAR":
        price_action_score -= 2
        reasons.append("Nifty 15m+5m मंदी Align")
    elif n_mtf == "MIXED":
        reasons.append("Nifty 15m/5m मिश्र")

    if bn_mtf == "ALIGNED_BULL":
        price_action_score += 1
    elif bn_mtf == "ALIGNED_BEAR":
        price_action_score -= 1

    vix_val = macro["INDIA VIX"]["price"]
    vix_chg = macro["INDIA VIX"]["change"]
    if 0 < vix_val <= 15.0:
        external_score += 2
        vix_text = f"🟢 VIX शांत ({vix_val:.2f}) — बाजार सकारात्मक व स्थिर"
        reasons.append(f"India VIX शांत ({vix_val:.1f} ≤ 15)")
    elif 15.0 < vix_val <= 20.0:
        vix_text = f"🟡 VIX मध्यम ({vix_val:.2f}) — चढ-उतार शक्य, स्टॉपलॉस ठेवा"
    elif vix_val > 20.0:
        external_score -= 2
        vix_text = f"🔴 VIX जास्त ({vix_val:.2f}) — बाजारात भीती व मोठा धोका"
        reasons.append(f"India VIX जास्त ({vix_val:.1f} > 20)")
    else:
        vix_text = "🟡 VIX डेटा उपलब्ध नाही"

    if vix_chg > 6:
        external_score -= 1
    elif vix_chg < -6:
        external_score += 1

    if macro["CRUDE OIL"]["change"] > 1.5:
        external_score -= 1
        reasons.append("Crude वाढले")
    elif macro["CRUDE OIL"]["change"] < -1.5:
        external_score += 1

    if macro["USD/INR"]["change"] > 0.5:
        external_score -= 1

    # Keep news tone strictly as bounded (+/-1) background context so keywords alone never override price action
    raw_news_adj = int(news_market.get("adj", 0))
    bg_news_adj = 1 if raw_news_adj > 0 else (-1 if raw_news_adj < 0 else 0)
    external_score += bg_news_adj
    if bg_news_adj != 0:
        reasons.append(f"पार्श्वभूमी बातम्या: {news_market.get('mood', 'मिश्र')}")

    score = external_score + price_action_score

    # Price-action + 15m/5m structure contradiction guard:
    # News/external keywords alone must not force BULLISH or BEARISH while live indices disagree or remain flat/mixed.
    has_intraday_pa = (
        n_vwap_pos != "UNKNOWN"
        or bn_vwap_pos != "UNKNOWN"
        or n_mtf != "UNKNOWN"
        or bn_mtf != "UNKNOWN"
        or n_chg != 0.0
        or bn_chg != 0.0
    )
    is_live_session = True if session_status is None else bool(session_status.get("is_live_market", True))
    indices_falling = (
        n_chg <= -0.35
        or bn_chg <= -0.35
        or (n_vwap_pos == "BELOW" and bn_vwap_pos == "BELOW" and (n_chg < 0 or bn_chg < 0))
        or (n_mtf == "ALIGNED_BEAR" and bn_mtf == "ALIGNED_BEAR" and n_vwap_pos == "BELOW")
    )
    strong_selloff = (
        n_chg <= -0.50
        and bn_chg <= -0.50
        and (n_vwap_pos == "BELOW" or bn_vwap_pos == "BELOW" or not is_live_session)
    )
    strong_rally = (
        n_chg >= 0.50
        and bn_chg >= 0.50
        and n_vwap_pos == "ABOVE"
        and bn_vwap_pos == "ABOVE"
    )
    mtf_mixed_or_bear = n_mtf == "ALIGNED_BEAR" or bn_mtf == "ALIGNED_BEAR" or (n_mtf == "MIXED" and bn_mtf == "MIXED")
    news_vs_pa_conflict = (
        (raw_news_adj > 0 and (price_action_score <= -1 or indices_falling))
        or (raw_news_adj < 0 and (price_action_score >= 1 or strong_rally))
    )

    divergence_note = ""
    is_conflict = False
    if strong_selloff:
        score = min(score, -4)
        if external_score > 0 or raw_news_adj > 0:
            is_conflict = True
            divergence_note = "बाह्य/बातमी संकेत सकारात्मक असले तरी Nifty आणि Bank Nifty दोन्ही प्रत्यक्षात घसरत (VWAP खाली) असल्यामुळे मंदी/सावधगिरी लागू केली आहे."
    elif indices_falling and (score >= 4 or external_score >= 2 or raw_news_adj > 0):
        is_conflict = True
        if score >= 4:
            score = min(score, 1)
        divergence_note = "US/VIX/बातमी संकेत सकारात्मक असले तरी Nifty/Bank Nifty प्रत्यक्ष भावात घसरत (VWAP खाली) आहेत — Mixed / Caution लागू."
    elif news_vs_pa_conflict:
        is_conflict = True
        score = max(-2, min(2, score))
        divergence_note = "बातमी पार्श्वभूमी आणि प्रत्यक्ष Price Action परस्परविरोधी आहेत — Mixed / Caution (एकतर्फी ट्रेड टाळा)."
    elif strong_rally and (score <= -4 or external_score <= -2):
        is_conflict = True
        if score <= -4:
            score = max(score, -1)
        divergence_note = "जागतिक/बातमी संकेत कमकुवत असले तरी Nifty आणि Bank Nifty दोन्ही VWAP वर मजबूत तेजीत आहेत — Mixed / Caution."
    elif has_intraday_pa and score >= 4 and (price_action_score <= 0 or mtf_mixed_or_bear):
        is_conflict = True
        score = min(score, 2)
        divergence_note = "बाह्य/बातमी गुण असले तरी प्रत्यक्ष Index Price Action / 15m-5m Alignment कन्फर्म नाही — Mixed / Caution."
    elif has_intraday_pa and score <= -4 and price_action_score >= 0:
        is_conflict = True
        score = max(score, -2)
        divergence_note = "बाह्य/बातमी गुण नकारात्मक असले तरी प्रत्यक्ष Index Price Action मंदीत नाही — Mixed / Caution."

    if score >= 4:
        mood = "BULLISH"
        risk = "मध्यम"
        text = "🟢 बाजार तेजीकडे झुकलेला (BULLISH)"
        conflict_status = "Aligned Bullish"
    elif score <= -4:
        mood = "BEARISH"
        risk = "जास्त"
        text = "🔴 बाजार मंदीकडे झुकलेला (BEARISH)"
        conflict_status = "Aligned Bearish" if not is_conflict else "Price-Action Bearish (News Conflict)"
    else:
        mood = "NEUTRAL"
        risk = "मध्यम ते जास्त"
        if is_conflict:
            text = "⚠️ मिश्र व सावध स्थिती (Mixed / Caution)"
            conflict_status = "Mixed / Caution"
        else:
            text = "🟡 बाजार स्पष्ट दिशेत नाही (NEUTRAL / SIDEWAYS)"
            conflict_status = "Neutral / Sideways"

    def _vwap_lbl(pos: str, vwap_v: float) -> str:
        if pos == "ABOVE":
            return f"VWAP वर ({vwap_v:,.0f})"
        if pos == "BELOW":
            return f"VWAP खाली ({vwap_v:,.0f})"
        return "VWAP डेटा नाही" if pos == "UNKNOWN" else f"VWAP जवळ ({vwap_v:,.0f})"

    def _mtf_lbl(tag: str) -> str:
        if tag == "ALIGNED_BULL":
            return "15m+5m तेजी"
        if tag == "ALIGNED_BEAR":
            return "15m+5m मंदी"
        if tag == "MIXED":
            return "15m/5m मिश्र"
        return "15m/5m N/A"

    price_action_summary = (
        f"Nifty {n_chg:+.2f}% ({_vwap_lbl(n_vwap_pos, n_pa['vwap'])}, {_mtf_lbl(n_mtf)}) | "
        f"Bank Nifty {bn_chg:+.2f}% ({_vwap_lbl(bn_vwap_pos, bn_pa['vwap'])}, {_mtf_lbl(bn_mtf)}) "
        f"[Price Score: {price_action_score:+d}]"
    )
    external_summary = (
        f"S&P {sp500_chg:+.2f}% | VIX {vix_val:.1f} | पार्श्वभूमी बातम्या: {news_market.get('mood', 'Neutral / Mixed News')} "
        f"[External Score: {external_score:+d}]"
    )

    return {
        "macro": macro,
        "vix_val": vix_val,
        "vix_status_text": vix_text,
        "market_score": score,
        "external_score": external_score,
        "price_action_score": price_action_score,
        "market_mood": mood,
        "conflict_status": conflict_status,
        "is_conflict": is_conflict,
        "risk_level": risk,
        "market_text": text,
        "market_reasons": reasons,
        "us_impact": us_impact,
        "price_action": {"nifty": n_pa, "bank_nifty": bn_pa},
        "price_action_summary": price_action_summary,
        "external_summary": external_summary,
        "divergence_note": divergence_note,
        "news_context_label": str(news_market.get("mood") or "Neutral / Mixed News"),
    }


def suggest_option_strike(label: str, price: float, signal: str, vix_val: float) -> str:
    """Suggest ATM/ITM strike and IV/Theta caution for Nifty & Bank Nifty signals."""
    if price <= 0 or "WAIT" in signal:
        return "स्पष्ट दिशेची वाट पहा (No Option Trade)"

    step = 100 if "BANK" in label.upper() else 50
    atm = int(round(price / step) * step)
    iv_note = " | VIX जास्त (Premium महाग)" if vix_val > 18 else " | ATM/ITM निवडा (OTM टाळा)"

    if "CALL" in signal:
        itm = atm - step
        return f"{atm} CE (ATM) किंवा {itm} CE (ITM){iv_note}"
    itm = atm + step
    return f"{atm} PE (ATM) किंवा {itm} PE (ITM){iv_note}"


def _inject_live_ltp(df_raw: pd.DataFrame | None, live_ltp: float) -> pd.DataFrame:
    """Apply live LTP onto the latest candle before computing indicators/levels."""
    if df_raw is None or not isinstance(df_raw, pd.DataFrame) or df_raw.empty:
        return pd.DataFrame()
    if live_ltp <= 0:
        return df_raw
    out = df_raw.copy()
    last_idx = out.index[-1]
    out.loc[last_idx, "Close"] = float(live_ltp)
    if "High" in out.columns and live_ltp > sf(out.loc[last_idx, "High"]):
        out.loc[last_idx, "High"] = float(live_ltp)
    if "Low" in out.columns and live_ltp < sf(out.loc[last_idx, "Low"], float(live_ltp)):
        out.loc[last_idx, "Low"] = float(live_ltp)
    return out


def analyze_index_intraday(
    label: str,
    df_5m_raw: pd.DataFrame,
    df_15m_raw: pd.DataFrame,
    df_daily_raw: pd.DataFrame,
    vix_val: float,
    session_status: dict,
    now_ist: datetime | None = None,
    live_ltp: float = 0.0,
    live_change: float | None = None,
) -> dict:
    """Analyze Nifty 50 or Bank Nifty with closed-candle check, MTF 15m, ADX, ORB15, and PDH/PDL."""
    df_5m = add_intraday_indicators(_inject_live_ltp(df_5m_raw, live_ltp))
    df_15m = add_intraday_indicators(df_15m_raw)
    daily_price, daily_chg = pct_change_from_daily_df(_inject_live_ltp(df_daily_raw, live_ltp))
    if live_change is not None:
        daily_chg = round(float(live_change), 2)

    if df_5m.empty or len(df_5m) < 25:
        p, _ = pct_change_from_daily_df(df_daily_raw)
        return {
            "label": label, "price": p, "change": daily_chg, "signal": "WAIT",
            "entry": p, "sl": p, "t1": p, "t2": p, "rsi": 50.0, "adx": 0.0,
            "support": p, "resistance": p, "pdh": p, "pdl": p,
            "orb_high": p, "orb_low": p, "mtf_15m": "अपुरा डेटा",
            "pattern": "कोणताही नाही", "pattern_bias": "",
            "option_hint": "डेटा अपुरा आहे", "last_candle": "N/A",
            "reason": "Intraday डेटा अपुरा आहे",
        }

    live_bar, confirm_bar, last_ist, _ = select_confirmation_bar(df_5m, now_ist=now_ist, interval_mins=5)
    levels = extract_session_levels(df_5m)
    price = sf(live_bar["Close"])
    c_price = sf(confirm_bar["Close"])
    ema9 = sf(confirm_bar["EMA9"])
    ema20 = sf(confirm_bar["EMA20"])
    rsi = sf(confirm_bar["RSI"], 50.0)
    adx = sf(confirm_bar["ADX14"], 0.0)
    atr = sf(confirm_bar["ATR14"], max(price * 0.0025, 10.0))

    # MTF 15m alignment
    mtf_dir = 0
    mtf_label = "तटस्थ"
    if not df_15m.empty and len(df_15m) >= 20:
        _, bar15, _, _ = select_confirmation_bar(df_15m, now_ist=now_ist, interval_mins=15)
        if sf(bar15["EMA9"]) > sf(bar15["EMA20"]) and sf(bar15["Close"]) > sf(bar15["EMA20"]):
            mtf_dir = 1
            mtf_label = "15m तेजीत"
        elif sf(bar15["EMA9"]) < sf(bar15["EMA20"]) and sf(bar15["Close"]) < sf(bar15["EMA20"]):
            mtf_dir = -1
            mtf_label = "15m मंदीत"

    # Use today's ORB & recent intraday range instead of yesterday's bars
    today_bars = levels["today_bars"]
    if today_bars >= 4:
        res = levels["orb_high"]
        sup = levels["orb_low"]
    else:
        res = levels["pdh"]
        sup = levels["pdl"]

    score = 0
    why: list[str] = []

    if ema9 > ema20:
        score += 2
        why.append("5m EMA9 > EMA20")
    else:
        score -= 2
        why.append("5m EMA9 < EMA20")

    if mtf_dir == 1:
        score += 1
        why.append("15m वरचा कल")
    elif mtf_dir == -1:
        score -= 1
        why.append("15m खालचा कल")

    if c_price > res and price > res:
        score += 2
        why.append(f"ORB/PDH ({res:,.0f}) ब्रेकआऊट")
    elif c_price < sup and price < sup:
        score -= 2
        why.append(f"ORB/PDL ({sup:,.0f}) ब्रेकडाऊन")

    if 55 <= rsi <= 72:
        score += 1
    elif 28 <= rsi <= 45:
        score -= 1

    if adx >= 20:
        why.append(f"ADX मजबूत ({adx:.0f})")
        score += 1 if score > 0 else (-1 if score < 0 else 0)
    elif 0 < adx < 16:
        why.append(f"ADX कमजोर ({adx:.0f} - Sideways)")

    if 0 < vix_val <= 15.0:
        score += 1

    pat_name = str(confirm_bar.get("Pattern", "") or "")
    pat_bias = str(confirm_bar.get("Pattern_Bias", "") or "")
    pat_sc = int(sf(confirm_bar.get("Pattern_Score", 0), 0.0))
    if pat_sc > 0 and score >= 0:
        score += 1
        why.append(f"Pattern: {pat_name}")
    elif pat_sc < 0 and score <= 0:
        score -= 1
        why.append(f"Pattern: {pat_name}")
    elif pat_name:
        why.append(f"Pattern: {pat_name}")

    # Suppress new intraday signals when ADX is dead-sideways or market is in no-trade time window
    allow_trade = session_status.get("allow_new_intraday", True) and not (0 < adx < 16)

    if allow_trade and score >= 3:
        signal = "BUY CALL (तेजी)"
        entry = price
        sl_dist = min(max(1.2 * atr, price * 0.002), price * 0.01)
        sl = round(entry - sl_dist, 1)
        risk = max(entry - sl, 5.0)
        t1 = round(entry + 1.5 * risk, 1)
        t2 = round(entry + 2.3 * risk, 1)
    elif allow_trade and score <= -3:
        signal = "BUY PUT / SELL (मंदी)"
        entry = price
        sl_dist = min(max(1.2 * atr, price * 0.002), price * 0.01)
        sl = round(entry + sl_dist, 1)
        risk = max(sl - entry, 5.0)
        t1 = round(entry - 1.5 * risk, 1)
        t2 = round(entry - 2.3 * risk, 1)
    else:
        signal = "WAIT / SIDEWAYS"
        if not session_status.get("allow_new_intraday", True):
            why.insert(0, session_status.get("phase", "NO_TRADE_TIME"))
        entry = sl = t1 = t2 = round(price, 1)

    display_chg = levels["today_pct"] if session_status.get("is_live_market") and levels["today_pct"] != 0 else daily_chg
    display_price = daily_price if (not session_status.get("is_live_market") and daily_price > 0) else price
    if "WAIT" in signal:
        entry = sl = t1 = t2 = round(display_price, 1)
    last_candle_str = last_ist.strftime("%d-%b %H:%M IST") if last_ist else "N/A"

    return {
        "label": label,
        "price": round(display_price, 1),
        "change": round(display_chg, 2),
        "signal": signal,
        "entry": round(entry, 1),
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "support": round(sup, 1),
        "resistance": round(res, 1),
        "pdh": levels["pdh"],
        "pdl": levels["pdl"],
        "orb_high": levels["orb_high"],
        "orb_low": levels["orb_low"],
        "mtf_15m": mtf_label,
        "pattern": pat_name or "कोणताही नाही",
        "pattern_bias": pat_bias,
        "option_hint": suggest_option_strike(label, price, signal, vix_val),
        "last_candle": last_candle_str,
        "reason": " + ".join(why[:4]),
    }


def _capped_intraday_levels(
    price: float,
    atr: float,
    vwap: float,
    confirm_bar: pd.Series,
    is_buy: bool,
    max_sl_pct: float = 0.015,
    min_sl_pct: float = 0.003,
) -> tuple[float, float, float, float]:
    """Compute structure-aware, percentage-capped SL and Risk:Reward targets."""
    raw_atr_dist = max(1.2 * atr, price * min_sl_pct)
    max_dist = price * max_sl_pct
    min_dist = price * min_sl_pct

    if is_buy:
        struct_anchor = min(vwap, sf(confirm_bar["Low"], price))
        struct_dist = max(price - struct_anchor, 0.0)
        dist = min(raw_atr_dist, max_dist)
        if min_dist <= struct_dist <= max_dist:
            dist = min(dist, max(struct_dist, min_dist))
        dist = max(dist, min_dist)
        sl = price - dist
        t1 = price + 1.5 * dist
        t2 = price + 2.2 * dist
    else:
        struct_anchor = max(vwap, sf(confirm_bar["High"], price))
        struct_dist = max(struct_anchor - price, 0.0)
        dist = min(raw_atr_dist, max_dist)
        if min_dist <= struct_dist <= max_dist:
            dist = min(dist, max(struct_dist, min_dist))
        dist = max(dist, min_dist)
        sl = price + dist
        t1 = price - 1.5 * dist
        t2 = price - 2.2 * dist

    return round(price, 2), round(sl, 2), round(t1, 2), round(t2, 2)


def analyze_stock_both(
    name: str,
    ticker: str,
    sector: str,
    df_5m_raw: pd.DataFrame,
    df_15m_raw: pd.DataFrame,
    df_daily_raw: pd.DataFrame,
    nifty_daily_raw: pd.DataFrame,
    market_mood: str,
    sector_change: dict[str, float],
    news_score: int,
    news_text: str,
    news_items: list[dict],
    session_status: dict,
    now_ist: datetime | None = None,
    live_ltp: float = 0.0,
    nasdaq_chg: float = 0.0,
) -> tuple[dict, dict]:
    """Analyze Intraday (5m+15m, ADX, ORB/PDH, capped SL) and Delivery (RS, OBV, 52W, R:R)."""
    df_intra = add_intraday_indicators(_inject_live_ltp(df_5m_raw, live_ltp))
    df_15m = add_intraday_indicators(df_15m_raw)
    df_daily = add_daily_indicators(_inject_live_ltp(df_daily_raw, live_ltp))
    df_nifty_d = normalize_ohlcv(nifty_daily_raw, to_ist=False)

    # --- INTRADAY ---
    if df_intra.empty or len(df_intra) < 30:
        price, _ = pct_change_from_daily_df(df_daily)
        intra_res = {
            "name": name, "ticker": ticker, "sector": sector,
            "price": price, "signal": "WAIT", "score": 0,
            "confidence": 25, "entry": price, "sl": price, "t1": price, "t2": price,
            "rsi": 0.0, "adx": 0.0, "vol_ratio": 0.0, "mtf_15m": "N/A",
            "pattern": "कोणताही नाही", "pattern_bias": "",
            "pdh": price, "pdl": price, "orb_high": price, "orb_low": price,
            "last_candle": "N/A", "reason": "डेटा अपुरा आहे",
            "news": news_text, "news_items": news_items,
        }
    else:
        live_bar, confirm_bar, last_ist, _ = select_confirmation_bar(df_intra, now_ist=now_ist, interval_mins=5)
        levels = extract_session_levels(df_intra)

        price = sf(live_bar["Close"])
        c_price = sf(confirm_bar["Close"])
        c_open = sf(confirm_bar["Open"], c_price)
        ema9 = sf(confirm_bar["EMA9"])
        ema20 = sf(confirm_bar["EMA20"])
        vwap = sf(confirm_bar["VWAP"], price)
        rsi = sf(confirm_bar["RSI"], 50.0)
        adx = sf(confirm_bar["ADX14"], 0.0)
        atr = sf(confirm_bar["ATR14"], max(price * 0.005, 0.1))
        volume = sf(confirm_bar["Volume"])
        volavg = sf(confirm_bar["VolAvg20"])
        vol_ratio = volume / volavg if volavg > 0 else 0.0

        # 15m MTF trend
        mtf_dir = 0
        mtf_label = "तटस्थ"
        if not df_15m.empty and len(df_15m) >= 20:
            _, bar15, _, _ = select_confirmation_bar(df_15m, now_ist=now_ist, interval_mins=15)
            if sf(bar15["EMA9"]) > sf(bar15["EMA20"]) and sf(bar15["Close"]) > sf(bar15["EMA20"]):
                mtf_dir = 1
                mtf_label = "15m तेजीत"
            elif sf(bar15["EMA9"]) < sf(bar15["EMA20"]) and sf(bar15["Close"]) < sf(bar15["EMA20"]):
                mtf_dir = -1
                mtf_label = "15m मंदीत"

        score = 0
        why: list[str] = []

        if market_mood == "BULLISH":
            score += 1
            why.append("बाजार तेजीत")
        elif market_mood == "BEARISH":
            score -= 1
            why.append("बाजार मंदीत")

        sec = sector_change.get(sector, 0.0)
        if sec > 0.5:
            score += 2
            why.append("क्षेत्र मजबूत")
        elif sec < -0.5:
            score -= 2
            why.append("क्षेत्र कमकुवत")

        if sector == "IT":
            if nasdaq_chg >= 0.8:
                score += 1
                why.append(f"NASDAQ तेजी ({nasdaq_chg:+.1f}%)")
            elif nasdaq_chg <= -0.8:
                score -= 1
                why.append(f"NASDAQ दबाव ({nasdaq_chg:+.1f}%)")

        if price > vwap and c_price > vwap:
            score += 2
            why.append("VWAP च्या वर")
        elif price < vwap and c_price < vwap:
            score -= 2
            why.append("VWAP च्या खाली")

        if ema9 > ema20:
            score += 2
        elif ema9 < ema20:
            score -= 2

        if mtf_dir == 1:
            score += 1
            why.append("15m तेजी")
        elif mtf_dir == -1:
            score -= 1
            why.append("15m मंदी")

        if 55 <= rsi <= 72:
            score += 1
        elif 28 <= rsi <= 45:
            score -= 1
        elif rsi > 78:
            score -= 1
        elif rsi < 22:
            score += 1

        if vol_ratio >= 1.5:
            if c_price >= c_open:
                score += 2
                why.append(f"जास्त खरेदी व्हॉल्यूम ({vol_ratio:.1f}x)")
            else:
                score -= 2
                why.append(f"जास्त विक्री व्हॉल्यूम ({vol_ratio:.1f}x)")

        # Today-only ORB15 / PDH-PDL breakout check
        if levels["today_bars"] >= 4:
            if c_price > levels["orb_high"] and price > levels["orb_high"]:
                score += 2
                why.append("ORB15 ब्रेकआऊट")
            elif c_price < levels["orb_low"] and price < levels["orb_low"]:
                score -= 2
                why.append("ORB15 ब्रेकडाऊन")
        if price > levels["pdh"]:
            score += 1
            why.append("PDH वर")
        elif price < levels["pdl"]:
            score -= 1
            why.append("PDL खाली")

        if adx >= 20:
            score += 1 if score > 0 else (-1 if score < 0 else 0)
            why.append(f"ADX {adx:.0f}")

        # News acts strictly as background confirmation (+/-1) and never overrides opposite price action
        if news_score > 0:
            if price > vwap and c_price > vwap and ema9 >= ema20 and mtf_dir >= 0:
                score += 1
                why.append("बातम्यांत तेजी (Aligned)")
            elif price < vwap or mtf_dir < 0:
                why.append("बातम्या तेजीत पण भाव कमकुवत (Mixed / Caution)")
        elif news_score < 0:
            if price < vwap and c_price < vwap and ema9 <= ema20 and mtf_dir <= 0:
                score -= 1
                why.append("बातम्यांत मंदी (Aligned)")
            elif price > vwap or mtf_dir > 0:
                why.append("बातम्या मंदीत पण भाव मजबूत (Mixed / Caution)")

        pat_name = str(confirm_bar.get("Pattern", "") or "")
        pat_bias = str(confirm_bar.get("Pattern_Bias", "") or "")
        pat_sc = int(sf(confirm_bar.get("Pattern_Score", 0), 0.0))
        if pat_sc > 0 and score >= 0:
            score += 1
            why.append(f"Pattern: {pat_name}")
        elif pat_sc < 0 and score <= 0:
            score -= 1
            why.append(f"Pattern: {pat_name}")
        elif pat_name:
            why.append(f"Pattern: {pat_name}")

        if score >= 8:
            signal = "STRONG BUY"
        elif score >= 4:
            signal = "BUY"
        elif score <= -8:
            signal = "STRONG SELL"
        elif score <= -4:
            signal = "SELL"
        else:
            signal = "WAIT"

        # Sideways ADX filter + Neutral market filter + Market timing guard
        if 0 < adx < 17 and abs(score) < 8:
            signal = "WAIT"
            why.append(f"ADX कमजोर ({adx:.0f} - Sideways)")

        if market_mood == "NEUTRAL" and abs(score) < 6:
            signal = "WAIT"

        if not session_status.get("allow_new_intraday", True):
            signal = "WAIT"

        confidence = min(95, 50 + abs(score) * 5) if signal != "WAIT" else max(20, 45 - abs(score) * 3)

        if signal in {"BUY", "STRONG BUY"}:
            entry, sl, t1, t2 = _capped_intraday_levels(price, atr, vwap, confirm_bar, is_buy=True)
        elif signal in {"SELL", "STRONG SELL"}:
            entry, sl, t1, t2 = _capped_intraday_levels(price, atr, vwap, confirm_bar, is_buy=False)
        else:
            entry = sl = t1 = t2 = round(price, 2)

        intra_res = {
            "name": name, "ticker": ticker, "sector": sector,
            "price": round(price, 2), "signal": signal, "score": int(score),
            "confidence": int(confidence), "entry": entry,
            "sl": sl, "t1": t1, "t2": t2,
            "rsi": round(rsi, 1), "adx": round(adx, 1),
            "vol_ratio": round(vol_ratio, 2), "mtf_15m": mtf_label,
            "pattern": pat_name or "कोणताही नाही",
            "pattern_bias": pat_bias,
            "pdh": levels["pdh"], "pdl": levels["pdl"],
            "orb_high": levels["orb_high"], "orb_low": levels["orb_low"],
            "last_candle": last_ist.strftime("%d-%b %H:%M") if last_ist else "N/A",
            "reason": " + ".join(why[:4]) if why else "स्पष्ट कारण मिळाले नाही",
            "news": news_text, "news_items": news_items,
        }

    # --- DELIVERY / SWING ---
    if df_daily.empty or len(df_daily) < 60:
        deliv_res = {
            "name": name, "ticker": ticker, "sector": sector, "signal": "WAIT",
            "score": 0, "confidence": 25, "price": 0.0, "target": 0.0,
            "support": 0.0, "rr_ratio": 0.0, "rs_vs_nifty": 0.0,
            "reason": "डेटा अपुरा आहे", "news": news_text,
        }
    else:
        close = df_daily["Close"]
        d_price = sf(close.iloc[-1])
        ema20_d = sf(df_daily["EMA20"].iloc[-1])
        ema50_d = sf(df_daily["EMA50"].iloc[-1])
        ema200_d = sf(df_daily["EMA200"].iloc[-1])
        d_rsi = sf(df_daily["RSI"].iloc[-1], 50.0)
        d_atr = sf(df_daily["ATR14"].iloc[-1], d_price * 0.02)
        d_adx = sf(df_daily["ADX14"].iloc[-1], 0.0)
        obv_now = sf(df_daily["OBV"].iloc[-1])
        obv_ema = sf(df_daily["OBV_EMA20"].iloc[-1])
        high_52w = sf(df_daily["High52W"].iloc[-1], d_price)

        # 20-day Relative Strength vs Nifty
        stock_20d = ((d_price / sf(close.iloc[-21], d_price)) - 1.0) * 100.0 if len(close) >= 21 else 0.0
        nifty_20d = 0.0
        if not df_nifty_d.empty and len(df_nifty_d) >= 21:
            n_now = sf(df_nifty_d["Close"].iloc[-1])
            n_20 = sf(df_nifty_d["Close"].iloc[-21], n_now)
            nifty_20d = ((n_now / n_20) - 1.0) * 100.0 if n_20 > 0 else 0.0
        rs_vs_nifty = round(stock_20d - nifty_20d, 2)

        d_score = 0
        d_why: list[str] = []
        if d_price > ema20_d:
            d_score += 1
        else:
            d_score -= 1

        if ema20_d > ema50_d:
            d_score += 2
            d_why.append("मध्यम काळाचा कल वरचा (EMA20>50)")
        else:
            d_score -= 2

        if len(df_daily) >= 200:
            if d_price > ema200_d:
                d_score += 1
                d_why.append("200-EMA वर")
            else:
                d_score -= 1

        if 50 <= d_rsi <= 68:
            d_score += 1
        elif d_rsi > 76:
            d_score -= 1

        if obv_now > obv_ema:
            d_score += 1
            d_why.append("OBV खरेदी प्रवाह")
        else:
            d_score -= 1

        if rs_vs_nifty > 2.0:
            d_score += 1
            d_why.append(f"Nifty पेक्षा मजबूत ({rs_vs_nifty:+.1f}%)")
        elif rs_vs_nifty < -3.0:
            d_score -= 1

        if high_52w > 0 and d_price >= high_52w * 0.94:
            d_score += 1
            d_why.append("52W High जवळ")

        if d_adx >= 20:
            d_score += 1 if d_score > 0 else 0

        if news_score > 0 and d_score > 0:
            d_score += 1
        elif news_score < 0 and d_score < 0:
            d_score -= 1

        recent_low = sf(df_daily["Low"].tail(20).min(), d_price * 0.94)
        swing_support = round(max(recent_low, d_price - 2.2 * d_atr), 2)
        risk_swing = max(d_price - swing_support, d_price * 0.015)
        recent_high = sf(df_daily["High"].tail(20).max(), d_price * 1.05)
        swing_target = round(max(recent_high, d_price + 2.0 * risk_swing, d_price * 1.06), 2)
        rr_ratio = round((swing_target - d_price) / risk_swing, 2) if risk_swing > 0 else 0.0

        if d_score >= 5 and rr_ratio >= 1.5:
            d_signal = "BUY"
        elif d_score <= -4:
            d_signal = "AVOID"
        else:
            d_signal = "WAIT"

        d_conf = min(94, 50 + abs(d_score) * 5) if d_signal != "WAIT" else 40
        deliv_res = {
            "name": name, "ticker": ticker, "sector": sector, "signal": d_signal,
            "score": int(d_score), "confidence": int(d_conf),
            "price": round(d_price, 2),
            "target": swing_target if d_signal == "BUY" else round(d_price, 2),
            "support": swing_support,
            "rr_ratio": rr_ratio,
            "rs_vs_nifty": rs_vs_nifty,
            "reason": " + ".join(d_why[:3]) if d_why else "मिश्र संकेत",
            "news": news_text,
        }

    return intra_res, deliv_res


def pick_top_diversified(
    df: pd.DataFrame,
    signals: list[str],
    ascending: bool,
    max_per_sector: int = 1,
    limit: int = 3,
) -> pd.DataFrame:
    """Pick top signals while capping stocks per sector to avoid concentration risk."""
    if df.empty:
        return df
    sub = df[df["signal"].isin(signals)].sort_values(
        ["score", "confidence"], ascending=[ascending, False]
    )
    if sub.empty:
        return sub

    picked_indices: list = []
    sector_counts: dict[str, int] = {}
    for idx, row in sub.iterrows():
        sec = row.get("sector", "OTHER")
        if sector_counts.get(sec, 0) < max_per_sector:
            picked_indices.append(idx)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if len(picked_indices) >= limit:
            break

    # If diversification left < limit slots, fill remaining from top candidates
    if len(picked_indices) < limit:
        for idx in sub.index:
            if idx not in picked_indices:
                picked_indices.append(idx)
            if len(picked_indices) >= limit:
                break

    return sub.loc[picked_indices]


def calc_position_sizing(
    capital: float,
    risk_pct: float,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    side: str = "BUY",
    trade_type: str = "Intraday",
    leverage: float = 1.0,
) -> dict:
    """Calculate safe quantity, Indian equity charges (STT/Brokerage/GST/Stamp), break-even, and net P&L."""
    risk_amt = max(0.0, capital * risk_pct / 100.0)
    per_share_risk = abs(entry - sl)
    buying_power = capital * max(1.0, leverage if trade_type == "Intraday" else 1.0)

    if per_share_risk <= 0 or entry <= 0:
        return {
            "qty": 0, "risk_amt": risk_amt, "capital_used": 0.0,
            "est_charges": 0.0, "breakeven": entry,
            "net_loss_at_sl": 0.0, "net_profit_t1": 0.0, "net_profit_t2": 0.0,
        }

    qty_by_risk = int(risk_amt / per_share_risk)
    qty_by_cap = int(buying_power / entry)
    qty = max(0, min(qty_by_risk, qty_by_cap))
    if qty == 0:
        return {
            "qty": 0, "risk_amt": risk_amt, "capital_used": 0.0,
            "est_charges": 0.0, "breakeven": entry,
            "net_loss_at_sl": 0.0, "net_profit_t1": 0.0, "net_profit_t2": 0.0,
        }

    buy_val = qty * entry
    sell_val = qty * (t1 if t1 > 0 else entry)
    turnover = buy_val + sell_val

    if trade_type == "Intraday":
        brok = min(20.0, buy_val * 0.0003) + min(20.0, sell_val * 0.0003)
        stt = sell_val * 0.00025
        stamp = buy_val * 0.00003
    else:
        brok = 0.0  # Typical discount broker zero-delivery brokerage (or flat ₹0-20)
        stt = turnover * 0.001
        stamp = buy_val * 0.00015

    exch = turnover * 0.0000307
    sebi = turnover * 0.000001
    gst = 0.18 * (brok + exch + sebi)
    est_charges = round(brok + stt + stamp + exch + sebi + gst, 2)

    is_short = "SELL" in side.upper()
    gross_t1 = (entry - t1) * qty if is_short else (t1 - entry) * qty
    gross_t2 = (entry - t2) * qty if is_short else (t2 - entry) * qty
    gross_sl = per_share_risk * qty

    be_offset = est_charges / qty
    breakeven = round(entry - be_offset if is_short else entry + be_offset, 2)

    return {
        "qty": qty,
        "risk_amt": round(risk_amt, 2),
        "capital_used": round(buy_val / (leverage if trade_type == "Intraday" else 1.0), 2),
        "est_charges": est_charges,
        "breakeven": breakeven,
        "net_loss_at_sl": round(-(gross_sl + est_charges), 2),
        "net_profit_t1": round(gross_t1 - est_charges, 2),
        "net_profit_t2": round(gross_t2 - est_charges, 2),
    }


def backtest_intraday_strategy(
    df_5m_raw: pd.DataFrame,
    max_sl_pct: float = 0.015,
    adx_min: float = 18.0,
    round_trip_cost_pct: float = 0.08,
) -> tuple[dict, pd.DataFrame]:
    """
    Walk-forward bar-by-bar intraday backtest over the fetched 5m dataset (no lookahead).
    Enters 09:30-14:40 IST on EMA9/EMA20 + VWAP + RSI + ADX alignment, exits on SL/T2 or 15:15 square-off.
    Deducts round_trip_cost_pct (default 0.08% for intraday brokerage, STT, taxes, and slippage).
    """
    df = add_intraday_indicators(df_5m_raw)
    if df.empty or len(df) < 35 or not isinstance(df.index, pd.DatetimeIndex):
        return {
            "total_trades": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "profit_factor": 0.0,
            "net_pnl_pct": 0.0, "gross_pnl_pct": 0.0, "cost_pct": round_trip_cost_pct,
            "max_drawdown_pct": 0.0,
        }, pd.DataFrame()

    trades: list[dict] = []
    pos: dict | None = None

    for i in range(25, len(df)):
        bar = df.iloc[i]
        ts = df.index[i]
        t = ts.time()
        h = sf(bar["High"])
        l = sf(bar["Low"])
        c = sf(bar["Close"])

        # Manage open position
        if pos is not None:
            exit_price = None
            exit_reason = ""
            if pos["side"] == "BUY":
                if l <= pos["sl"]:
                    exit_price, exit_reason = pos["sl"], "SL Hit"
                elif h >= pos["t2"]:
                    exit_price, exit_reason = pos["t2"], "Target 2"
                elif t >= time(15, 15):
                    exit_price, exit_reason = c, "EOD Square-off"
            else:
                if h >= pos["sl"]:
                    exit_price, exit_reason = pos["sl"], "SL Hit"
                elif l <= pos["t2"]:
                    exit_price, exit_reason = pos["t2"], "Target 2"
                elif t >= time(15, 15):
                    exit_price, exit_reason = c, "EOD Square-off"

            if exit_price is not None:
                gross_pct = (
                    ((exit_price - pos["entry"]) / pos["entry"] * 100.0)
                    if pos["side"] == "BUY"
                    else ((pos["entry"] - exit_price) / pos["entry"] * 100.0)
                )
                net_pct = gross_pct - max(0.0, float(round_trip_cost_pct))
                trades.append({
                    "Entry Time": pos["entry_time"].strftime("%d-%b %H:%M"),
                    "Exit Time": ts.strftime("%d-%b %H:%M"),
                    "Side": pos["side"],
                    "Entry": round(pos["entry"], 2),
                    "Exit": round(exit_price, 2),
                    "Reason": exit_reason,
                    "Gross %": round(gross_pct, 2),
                    "PnL %": round(net_pct, 2),
                })
                pos = None
            continue

        # Entry rules only during prime window
        if not (time(9, 30) <= t <= time(14, 40)):
            continue

        ema9 = sf(bar["EMA9"])
        ema20 = sf(bar["EMA20"])
        vwap = sf(bar["VWAP"], c)
        rsi = sf(bar["RSI"], 50.0)
        adx = sf(bar["ADX14"], 0.0)
        atr = sf(bar["ATR14"], c * 0.004)
        vol = sf(bar["Volume"])
        volavg = sf(bar["VolAvg20"])
        vol_ok = volavg == 0 or (vol >= volavg)

        if adx < adx_min or not vol_ok:
            continue

        if c > vwap and ema9 > ema20 and 50 <= rsi <= 74:
            entry, sl, _, t2 = _capped_intraday_levels(c, atr, vwap, bar, is_buy=True, max_sl_pct=max_sl_pct)
            pos = {"side": "BUY", "entry": entry, "sl": sl, "t2": t2, "entry_time": ts}
        elif c < vwap and ema9 < ema20 and 26 <= rsi <= 50:
            entry, sl, _, t2 = _capped_intraday_levels(c, atr, vwap, bar, is_buy=False, max_sl_pct=max_sl_pct)
            pos = {"side": "SELL", "entry": entry, "sl": sl, "t2": t2, "entry_time": ts}

    if not trades:
        return {
            "total_trades": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "profit_factor": 0.0,
            "net_pnl_pct": 0.0, "gross_pnl_pct": 0.0, "cost_pct": round_trip_cost_pct,
            "max_drawdown_pct": 0.0,
        }, pd.DataFrame()

    tdf = pd.DataFrame(trades)
    wins = int((tdf["PnL %"] > 0).sum())
    losses = int((tdf["PnL %"] <= 0).sum())
    total = len(tdf)
    gross_profit = float(tdf.loc[tdf["PnL %"] > 0, "PnL %"].sum())
    gross_loss = float(abs(tdf.loc[tdf["PnL %"] <= 0, "PnL %"].sum()))
    pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    equity = (1.0 + tdf["PnL %"] / 100.0).cumprod()
    peak = equity.cummax()
    dd = ((equity - peak) / peak) * 100.0
    max_dd = round(float(abs(dd.min())), 2) if not dd.empty else 0.0

    summary = {
        "total_trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / total * 100.0, 1),
        "profit_factor": pf,
        "gross_pnl_pct": round(float(tdf["Gross %"].sum()), 2),
        "net_pnl_pct": round(float(tdf["PnL %"].sum()), 2),
        "cost_pct": round_trip_cost_pct,
        "max_drawdown_pct": max_dd,
    }
    return summary, tdf


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _next_weekly_expiry(now_ist: datetime) -> datetime:
    """Return nearest upcoming Thursday 15:30 IST as fallback expiry."""
    days_ahead = (3 - now_ist.weekday()) % 7
    candidate = now_ist.replace(hour=15, minute=30, second=0, microsecond=0) + timedelta(days=days_ahead)
    if candidate <= now_ist:
        candidate += timedelta(days=7)
    return candidate


def compute_option_theta_analysis(
    spot: float,
    strike: float,
    vix_val: float,
    now_ist: datetime | None = None,
    expiry_dt: datetime | None = None,
    lot_size: int = 75,
) -> dict:
    """Estimate ATM Black-Scholes Theta (time decay), Delta, and Option Buyer decay risk."""
    now = now_ist or datetime.now(IST)
    now = now.replace(tzinfo=IST) if now.tzinfo is None else now.astimezone(IST)
    exp = expiry_dt or _next_weekly_expiry(now)
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=IST)

    hours_left = max((exp - now).total_seconds() / 3600.0, 0.5)
    days_left = round(hours_left / 24.0, 2)
    T = max(hours_left / (365.0 * 24.0), 1e-5)

    S = max(spot, 1.0)
    K = max(strike, 1.0)
    sigma = max(vix_val if vix_val > 0 else 14.0, 8.0) / 100.0
    r = 0.07

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    call_price = max(S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2), 1.0)
    theta_annual = -(S * _norm_pdf(d1) * sigma) / (2.0 * sqrt_T) - r * K * math.exp(-r * T) * _norm_cdf(d2)
    theta_per_day = theta_annual / 365.0
    theta_per_hr = abs(theta_per_day) / 6.25
    pct_decay_hr = (theta_per_hr / call_price) * 100.0 if call_price > 0 else 0.0
    theta_per_lot_hr = theta_per_hr * lot_size

    if hours_left <= 6.0 or pct_decay_hr >= 5.0:
        risk = "EXTREME"
        msg = f"🔴 अत्यंत जास्त Theta Decay (-₹{theta_per_lot_hr:,.0f}/तास प्रति लॉट) — Option Buying टाळा!"
    elif hours_left <= 30.0 or pct_decay_hr >= 2.5:
        risk = "HIGH"
        msg = f"🟠 जास्त Theta Decay (-₹{theta_per_lot_hr:,.0f}/तास प्रति लॉट) — फक्त वेगवान Breakout घ्या"
    elif hours_left <= 72.0 or pct_decay_hr >= 1.2:
        risk = "MEDIUM"
        msg = f"🟡 मध्यम Theta Decay (-₹{theta_per_lot_hr:,.0f}/तास प्रति लॉट) — SL कडक ठेवा"
    else:
        risk = "LOW"
        msg = f"🟢 कमी Theta Decay (-₹{theta_per_lot_hr:,.0f}/तास प्रति लॉट) — Option Buying अनुकूल"

    return {
        "expiry_str": exp.strftime("%d-%b-%Y"),
        "days_left": days_left,
        "hours_left": round(hours_left, 1),
        "atm_est_premium": round(call_price, 1),
        "theta_per_day": round(abs(theta_per_day), 2),
        "theta_per_hr": round(theta_per_hr, 2),
        "theta_per_lot_hr": round(theta_per_lot_hr, 0),
        "pct_decay_hr": round(pct_decay_hr, 2),
        "delta": round(_norm_cdf(d1), 2),
        "decay_risk": risk,
        "theta_msg": msg,
    }


def analyze_options_buyer_verdict(
    label: str,
    idx_data: dict,
    df_vol_proxy: pd.DataFrame,
    news_market: dict,
    pcr_val: float | None,
    vix_val: float,
    session_status: dict,
    now_ist: datetime | None = None,
    expiry_dt: datetime | None = None,
    us_impact: dict | None = None,
) -> dict:
    """
    6-Pillar Option Buying Verdict combining:
    1. News Sentiment  2. Candle Pattern  3. Futures/ETF Volume
    4. Trend & ADX     5. PCR & VIX       6. Theta Time-Decay Guard
    """
    price = sf(idx_data.get("price"), 0.0)
    step = 100 if "BANK" in label.upper() else 50
    lot_size = 30 if "BANK" in label.upper() else 75
    atm_strike = int(round(price / step) * step) if price > 0 else 0

    theta_info = compute_option_theta_analysis(
        spot=price,
        strike=float(atm_strike or price or 1.0),
        vix_val=vix_val,
        now_ist=now_ist,
        expiry_dt=expiry_dt,
        lot_size=lot_size,
    )

    # Pillar 1: News (strictly +/-1 background context — cannot override price trend)
    news_adj = int(news_market.get("adj", 0))
    news_mood = news_market.get("mood", "तटस्थ")
    news_pts = 1 if news_adj > 0 else (-1 if news_adj < 0 else 0)

    # Pillar 2: Candle Pattern
    pat = str(idx_data.get("pattern", "कोणताही नाही") or "कोणताही नाही")
    pat_bias = str(idx_data.get("pattern_bias", "") or "")
    strong_pats = {"Bullish Engulfing", "Bearish Engulfing", "Morning Star", "Evening Star", "Three White Soldiers", "Three Black Crows"}
    if pat_bias == "BULL":
        pat_pts = 2 if pat in strong_pats else 1
    elif pat_bias == "BEAR":
        pat_pts = -2 if pat in strong_pats else -1
    else:
        pat_pts = 0

    # Pillar 3: Futures / ETF Volume Ratio
    vol_ratio = 0.0
    vol_dir = 0
    if df_vol_proxy is not None and len(df_vol_proxy) >= 5:
        v_ind = add_intraday_indicators(df_vol_proxy)
        if not v_ind.empty:
            _, v_bar, _, _ = select_confirmation_bar(v_ind, now_ist=now_ist, interval_mins=5)
            vol = sf(v_bar.get("Volume", 0.0))
            vavg = sf(v_bar.get("VolAvg20", 0.0))
            vol_ratio = round(vol / vavg, 2) if vavg > 0 else 0.0
            vol_dir = 1 if sf(v_bar["Close"]) >= sf(v_bar["Open"]) else -1

    vol_pts = 0
    if vol_ratio >= 1.3:
        vol_pts = 2 * vol_dir
        vol_status = f"मजबूत ({vol_ratio:.2f}x {'खरेदी' if vol_dir > 0 else 'विक्री'})"
    elif 0 < vol_ratio < 0.7:
        vol_status = f"कमी ({vol_ratio:.2f}x — Fake मूव्ह शक्य)"
    elif vol_ratio > 0:
        vol_status = f"सामान्य ({vol_ratio:.2f}x)"
    else:
        vol_status = "उपलब्ध नाही"

    # Pillar 4: Trend & ADX
    adx = sf(idx_data.get("adx"), 0.0)
    rsi = sf(idx_data.get("rsi"), 50.0)
    idx_sig = str(idx_data.get("signal", "WAIT"))
    trend_pts = 0
    if "CALL" in idx_sig:
        trend_pts = 3 if adx >= 20 else 2
    elif "PUT" in idx_sig:
        trend_pts = -3 if adx >= 20 else -2
    else:
        if rsi >= 58:
            trend_pts = 1
        elif rsi <= 42:
            trend_pts = -1

    # Pillar 5: PCR & VIX
    pcr_pts = 0
    if pcr_val is not None and pcr_val > 0:
        if pcr_val >= 1.05:
            pcr_pts += 1
        elif pcr_val <= 0.80:
            pcr_pts -= 1
        pcr_text = f"PCR {pcr_val:.2f} ({'Bullish' if pcr_val >= 1.05 else ('Bearish' if pcr_val <= 0.80 else 'Neutral')})"
    else:
        pcr_text = "PCR N/A"

    # Pillar 7: US Market / Global Cue
    us_pts = 0
    us_status = "US डेटा N/A"
    if us_impact:
        us_sc = int(us_impact.get("us_score", 0))
        sp_c = float(us_impact.get("sp500_chg", 0.0))
        nq_c = float(us_impact.get("nasdaq_chg", 0.0))
        if us_sc >= 2:
            us_pts = 1
        elif us_sc <= -2:
            us_pts = -1
        us_status = f"S&P {sp_c:+.1f}% | NQ {nq_c:+.1f}%"

    total_score = news_pts + pat_pts + vol_pts + trend_pts + pcr_pts + us_pts

    # Pillar 6: Theta / Sideways / Timing / Price-Action Conflict Gate
    blocked_reason = ""
    if not session_status.get("allow_new_intraday", True):
        blocked_reason = session_status.get("label", "No-Trade वेळ")
    elif 0 < adx < 17:
        blocked_reason = f"Sideways बाजार (ADX {adx:.1f} < 17) — Theta Decay खाऊन टाकेल!"
    elif theta_info["decay_risk"] == "EXTREME" and abs(total_score) < 6:
        blocked_reason = "Expiry जवळ EXTREME Theta Decay — अति मजबूत ब्रेकआऊटशिवाय Option घेऊ नका"
    elif (news_pts > 0 and trend_pts < 0) or (news_pts < 0 and trend_pts > 0):
        blocked_reason = "Mixed / Caution — बातमी पार्श्वभूमी आणि प्रत्यक्ष Index Trend विरुद्ध दिशेत आहेत"
    elif abs(trend_pts) < 2 and abs(total_score) >= 3:
        blocked_reason = "Mixed / Caution — फक्त बातम्या/बाह्य संकेतांवर Option घेऊ नका (स्पष्ट Index Trend प्रलंबित)"

    if blocked_reason:
        verdict = "WAIT / NO OPTION TRADE"
        verdict_color = "yellow"
        strike_rec = "सध्या Option Buying टाळा (Theta सुरक्षित ठेवा)"
        confidence = 30
    elif total_score >= 5:
        verdict = "STRONG BUY CALL"
        verdict_color = "green"
        strike_rec = f"{atm_strike} CE (ATM) किंवा {atm_strike - step} CE (ITM)"
        confidence = min(95, 58 + total_score * 5)
    elif total_score >= 3:
        verdict = "BUY CALL"
        verdict_color = "green"
        strike_rec = f"{atm_strike} CE (ATM) किंवा {atm_strike - step} CE (ITM)"
        confidence = min(90, 55 + total_score * 5)
    elif total_score <= -5:
        verdict = "STRONG BUY PUT"
        verdict_color = "red"
        strike_rec = f"{atm_strike} PE (ATM) किंवा {atm_strike + step} PE (ITM)"
        confidence = min(95, 58 + abs(total_score) * 5)
    elif total_score <= -3:
        verdict = "BUY PUT"
        verdict_color = "red"
        strike_rec = f"{atm_strike} PE (ATM) किंवा {atm_strike + step} PE (ITM)"
        confidence = min(90, 55 + abs(total_score) * 5)
    else:
        verdict = "WAIT / NO OPTION TRADE"
        verdict_color = "yellow"
        strike_rec = "सर्व घटक एका दिशेत नाहीत — स्पष्ट सिग्नलची वाट पहा"
        confidence = 40

    pillars = [
        {"name": "📰 बातम्या (News)", "status": news_mood, "pts": news_pts},
        {"name": "🕯️ Candle Pattern", "status": pat, "pts": pat_pts},
        {"name": "📊 Volume (Fut/ETF)", "status": vol_status, "pts": vol_pts},
        {"name": "📈 Trend & ADX", "status": f"ADX {adx:.1f} | RSI {rsi:.1f}", "pts": trend_pts},
        {"name": "⚖️ PCR / VIX", "status": f"{pcr_text} | VIX {vix_val:.1f}", "pts": pcr_pts},
        {"name": "⏳ Theta Time Decay", "status": f"{theta_info['decay_risk']} (-₹{theta_info['theta_per_lot_hr']:,.0f}/तास)", "pts": 0 if not blocked_reason else -2},
    ]
    if us_impact is not None:
        pillars.insert(5, {"name": "🇺🇸 US मार्केट प्रभाव", "status": us_status, "pts": us_pts})

    return {
        "label": label,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "confidence": int(confidence),
        "total_score": int(total_score),
        "strike_rec": strike_rec,
        "blocked_reason": blocked_reason,
        "theta_info": theta_info,
        "vol_ratio": vol_ratio,
        "pcr_val": pcr_val,
        "pillars": pillars,
    }

