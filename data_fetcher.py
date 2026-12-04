"""Cached batch data fetchers: Angel One SmartAPI (primary for live quotes/indices/chart) + Yahoo Finance."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf

from angel_client import (
    fetch_angel_candles,
    fetch_angel_pcr,
    fetch_angel_quotes,
    get_angel_status,
)
from news_engine import fetch_all_news_pool
from trading_engine import extract_ticker_df, normalize_ohlcv


_CANONICAL_INTERVAL = {
    "1m": "1m",
    "1min": "1m",
    "one_minute": "1m",
    "5m": "5m",
    "5min": "5m",
    "five_minute": "5m",
    "15m": "15m",
    "15min": "15m",
    "fifteen_minute": "15m",
    "1d": "1d",
    "one_day": "1d",
}


def _normalize_interval(interval: str) -> str:
    return _CANONICAL_INTERVAL.get(str(interval or "5m").strip().lower(), str(interval or "5m").strip().lower())


@st.cache_data(ttl="60s", max_entries=20)
def fetch_batch_ohlcv(
    tickers: tuple[str, ...],
    period: str,
    interval: str,
    to_ist: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download a batch of tickers via yfinance and overlay Angel One candles for NSE indices."""
    if not tickers:
        return {}
    iv = _normalize_interval(interval)
    out: dict[str, pd.DataFrame] = {t: pd.DataFrame() for t in tickers}
    yf_tickers = [t for t in tickers if not t.endswith("_FUT")]
    try:
        raw = yf.download(
            yf_tickers,
            period=period,
            interval=iv,
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=True,
        ) if yf_tickers else None
        if raw is not None and not raw.empty:
            for t in yf_tickers:
                sub = extract_ticker_df(raw, t)
                out[t] = normalize_ohlcv(sub, to_ist=to_ist)
    except Exception:
        pass

    # Overlay Angel One candles for NSE indices & Futures when Angel One is ready
    if get_angel_status().get("ready"):
        if iv in {"5m", "15m"}:
            days = 5 if iv == "5m" else 30
            for idx_tkr in ("^NSEI", "^NSEBANK", "^NSEI_FUT", "^NSEBANK_FUT"):
                if idx_tkr in out or (idx_tkr.endswith("_FUT") and idx_tkr[:-4] in out):
                    adf = fetch_angel_candles(idx_tkr, interval=iv, days=days, to_ist=to_ist)
                    if not adf.empty:
                        out[idx_tkr] = adf
        elif iv == "1d":
            for idx_tkr in ("^NSEI", "^NSEBANK", "^INDIAVIX"):
                if idx_tkr in out:
                    adf = fetch_angel_candles(idx_tkr, interval="1d", days=365, to_ist=False)
                    if not adf.empty:
                        out[idx_tkr] = adf

    return out


def _apply_live_ltp(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Update last candle close/high/low with live Angel One LTP if available."""
    if df.empty:
        return df
    quotes = fetch_angel_quotes([ticker])
    q = quotes.get(ticker)
    if q and q.get("ltp", 0) > 0:
        out = df.copy()
        ltp = float(q["ltp"])
        idx_last = out.index[-1]
        out.loc[idx_last, "Close"] = ltp
        if ltp > float(out.loc[idx_last, "High"]):
            out.loc[idx_last, "High"] = ltp
        if ltp < float(out.loc[idx_last, "Low"]):
            out.loc[idx_last, "Low"] = ltp
        return out
    return df


@st.cache_data(ttl="15s", max_entries=25)
def fetch_live_chart_ohlcv(ticker: str, interval: str = "5m") -> tuple[pd.DataFrame, str]:
    """
    Fast 15s-cached live candle fetcher for the selected chart (1m, 5m, 15m).
    Uses Angel One SmartAPI first (zero delay) and falls back to Yahoo Finance.
    Returns (df, source_label).
    """
    iv = _normalize_interval(interval)
    angel_ready = bool(get_angel_status().get("ready"))
    adf = pd.DataFrame()
    if angel_ready:
        days = 2 if iv == "1m" else (5 if iv == "5m" else 30)
        adf = fetch_angel_candles(ticker, interval=iv, days=days, to_ist=True)
        if len(adf) >= 12:
            return _apply_live_ltp(adf, ticker), "Angel One Live"

    period = "2d" if iv == "1m" else ("5d" if iv == "5m" else "1mo")
    ydf = pd.DataFrame()
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=iv,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        ydf = normalize_ohlcv(raw, to_ist=True)
    except Exception:
        ydf = pd.DataFrame()

    if not adf.empty and len(adf) >= len(ydf):
        return _apply_live_ltp(adf, ticker), "Angel One Live"
    if not ydf.empty:
        return (_apply_live_ltp(ydf, ticker) if angel_ready else ydf), "Yahoo Finance"
    return adf, ("Angel One Live" if not adf.empty else "Yahoo Finance")


@st.cache_data(ttl="15s", max_entries=10)
def get_cached_angel_quotes(tickers: tuple[str, ...]) -> dict[str, dict]:
    """Cached 15s live batch quotes (LTP, prev_close, % change) from Angel One."""
    return fetch_angel_quotes(tickers)


@st.cache_data(ttl="2m", max_entries=5)
def get_cached_angel_pcr() -> dict[str, float]:
    """Cached Nifty/Bank Nifty Put-Call Ratio from Angel One."""
    return fetch_angel_pcr()


@st.cache_data(ttl="5m", max_entries=5)
def get_cached_news_pool() -> list[dict]:
    """Cached multi-source financial news pool."""
    return fetch_all_news_pool()
