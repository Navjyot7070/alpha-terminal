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


@st.cache_data(ttl="2m", max_entries=20)
def fetch_batch_ohlcv(
    tickers: tuple[str, ...],
    period: str,
    interval: str,
    to_ist: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download a batch of tickers via yfinance and overlay Angel One candles for NSE indices."""
    if not tickers:
        return {}
    out: dict[str, pd.DataFrame] = {t: pd.DataFrame() for t in tickers}
    try:
        raw = yf.download(
            list(tickers),
            period=period,
            interval=interval,
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            for t in tickers:
                sub = extract_ticker_df(raw, t)
                out[t] = normalize_ohlcv(sub, to_ist=to_ist)
    except Exception:
        pass

    # Overlay Angel One candles for NSE indices & Futures when Angel One is ready
    if get_angel_status().get("ready"):
        if interval in {"5m", "15m"}:
            days = 5 if interval == "5m" else 15
            for idx_tkr in ("^NSEI", "^NSEBANK", "^NSEI_FUT", "^NSEBANK_FUT"):
                if idx_tkr in out or (idx_tkr.endswith("_FUT") and idx_tkr[:-4] in out):
                    adf = fetch_angel_candles(idx_tkr, interval=interval, days=days, to_ist=to_ist)
                    if not adf.empty:
                        out[idx_tkr] = adf
        elif interval == "1d":
            for idx_tkr in ("^NSEI", "^NSEBANK", "^INDIAVIX"):
                if idx_tkr in out:
                    adf = fetch_angel_candles(idx_tkr, interval="1d", days=365, to_ist=False)
                    if not adf.empty:
                        out[idx_tkr] = adf

    return out


@st.cache_data(ttl="15s", max_entries=25)
def fetch_live_chart_ohlcv(ticker: str, interval: str = "5m") -> tuple[pd.DataFrame, str]:
    """
    Fast 15s-cached live candle fetcher for the selected chart (1m, 5m, 15m).
    Uses Angel One SmartAPI first (zero delay) and falls back to Yahoo Finance.
    Returns (df, source_label).
    """
    if get_angel_status().get("ready"):
        days = 2 if interval == "1m" else (5 if interval == "5m" else 15)
        adf = fetch_angel_candles(ticker, interval=interval, days=days, to_ist=True)
        if not adf.empty:
            quotes = fetch_angel_quotes([ticker])
            q = quotes.get(ticker)
            if q and q.get("ltp", 0) > 0:
                ltp = float(q["ltp"])
                idx_last = adf.index[-1]
                adf.loc[idx_last, "Close"] = ltp
                if ltp > float(adf.loc[idx_last, "High"]):
                    adf.loc[idx_last, "High"] = ltp
                if ltp < float(adf.loc[idx_last, "Low"]):
                    adf.loc[idx_last, "Low"] = ltp
            return adf, "Angel One Live"

    period = "2d" if interval == "1m" else ("5d" if interval == "5m" else "15d")
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        return normalize_ohlcv(raw, to_ist=True), "Yahoo Finance"
    except Exception:
        return pd.DataFrame(), "Yahoo Finance"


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
