"""Sopa signal engine: EMA9/EMA21 + intraday VWAP (with zero-volume index fallback) + historical accuracy.

Can be imported by Navjyot Terminal (using live Angel One / Yahoo DataFrames) or run standalone:
    streamlit run sopa_signal.py
Expected CSV columns: time, open, high, low, close, volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

VARI, KHALI, THAMBA = "VARI", "KHALI", "THAMBA"


def _to_sopa_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either lowercase CSV columns or terminal OHLCV DatetimeIndex DataFrames."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]

    lower_map = {str(c).strip().lower(): c for c in d.columns}
    if "time" not in lower_map:
        d = d.reset_index()
        idx_col = d.columns[0]
        d = d.rename(columns={idx_col: "time"})
        lower_map = {str(c).strip().lower(): c for c in d.columns}

    rename_cols: dict = {}
    for target in ("time", "open", "high", "low", "close", "volume"):
        if target in lower_map and lower_map[target] != target:
            rename_cols[lower_map[target]] = target
    if rename_cols:
        d = d.rename(columns=rename_cols)

    if "volume" not in d.columns:
        d["volume"] = 0.0

    for col in ("open", "high", "low", "close", "volume"):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    d = d.dropna(subset=["time", "open", "high", "low", "close"]).copy()
    d["volume"] = d["volume"].fillna(0.0)
    return d


def add_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Compute intraday VWAP, EMA9/EMA21, Sopa signal (VARI/KHALI/THAMBA), and next-candle outcome."""
    d = _to_sopa_frame(df)
    if d.empty:
        d["vwap"] = pd.Series(dtype=float)
        d["ema9"] = pd.Series(dtype=float)
        d["ema21"] = pd.Series(dtype=float)
        d["signal"] = pd.Series(dtype=object)
        d["next_move"] = pd.Series(dtype=float)
        return d

    d = d.sort_values("time").reset_index(drop=True)
    day = d["time"].dt.date

    # Index data madhe volume 0 asto, tevha saman vajan (sadhi sarasari)
    vol = d["volume"].where(d["volume"].groupby(day).transform("sum") > 0, 1.0)
    typical = (d["high"] + d["low"] + d["close"]) / 3.0
    d["vwap"] = (typical * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()

    d["ema9"] = d["close"].ewm(span=9, adjust=False).mean()
    d["ema21"] = d["close"].ewm(span=21, adjust=False).mean()

    score = (
        np.sign(d["ema9"] - d["ema21"])
        + np.sign(d["close"] - d["vwap"])
        + np.sign(d["close"] - d["open"])
    )
    d["signal"] = np.select([score >= 3, score <= -3], [VARI, KHALI], THAMBA)

    # Pudhchi candle (fakta tyach divsatli) vari geli ka
    nxt = d["close"].groupby(day).shift(-1)
    d["next_move"] = np.sign(nxt - d["close"])
    return d


def history(d: pd.DataFrame, signal: str) -> tuple[float | None, int]:
    """Return historical next-candle accuracy (%) and sample count for `signal`."""
    if d.empty or "signal" not in d.columns or "next_move" not in d.columns:
        return None, 0
    past = d[(d["signal"] == signal) & d["next_move"].notna()]
    if signal == THAMBA or past.empty:
        return None, len(past)
    want = 1 if signal == VARI else -1
    return float((past["next_move"] == want).mean() * 100.0), int(len(past))


def evaluate_sopa_signal(df: pd.DataFrame) -> dict:
    """Run Sopa Signal on live or CSV candles and return a UI-ready summary dict."""
    d = add_signal(df)
    if d.empty:
        return {
            "has_data": False,
            "signal": THAMBA,
            "text": "🟡 THAMBA, डेटा उपलब्ध नाही",
            "tone": "warning",
            "time": None,
            "close": 0.0,
            "vwap": 0.0,
            "ema9": 0.0,
            "ema21": 0.0,
            "pct": None,
            "count": 0,
            "warning_text": "",
        }

    last = d.iloc[-1]
    sig = str(last["signal"])
    pct, n = history(d, sig)
    if sig == VARI:
        text = "🟢 वर जाऊ शकते (VARI)"
        tone = "success"
    elif sig == KHALI:
        text = "🔴 खाली येऊ शकते (KHALI)"
        tone = "error"
    else:
        text = "🟡 थांबा, स्पष्ट सिग्नल नाही (THAMBA)"
        tone = "warning"

    warn_txt = ""
    if pct is not None:
        if n < 100:
            warn_txt = f"उदाहरणे कमी आहेत ({n} < 100), या टक्केवारीवर आंधळा विश्वास ठेवू नका."
        elif pct < 55:
            warn_txt = f"हा सिग्नल नाणेफेकी (50-50) पेक्षा फारसा वेगळा नाही ({pct:.0f}%)."

    return {
        "has_data": True,
        "signal": sig,
        "text": text,
        "tone": tone,
        "time": last["time"],
        "close": float(last["close"]),
        "vwap": float(last["vwap"]),
        "ema9": float(last["ema9"]),
        "ema21": float(last["ema21"]),
        "pct": pct,
        "count": n,
        "warning_text": warn_txt,
    }


def render_sopa_signal_card(title: str, df: pd.DataFrame, prefix: str = "") -> None:
    """Render a compact Sopa Signal card inside Streamlit."""
    res = evaluate_sopa_signal(df)
    with st.container(border=True):
        st.markdown(f"**⚡ {title} — Sopa Signal**")
        if not res["has_data"]:
            st.warning("डेटा उपलब्ध नाही.")
            return

        if res["tone"] == "success":
            st.success(res["text"])
        elif res["tone"] == "error":
            st.error(res["text"])
        else:
            st.warning(res["text"])

        t_str = res["time"].strftime("%d-%b %H:%M") if hasattr(res["time"], "strftime") else str(res["time"])
        st.caption(
            f"Candle: {t_str} | Close: {prefix}{res['close']:,.2f} | "
            f"VWAP: {prefix}{res['vwap']:,.2f} | EMA9/21: {res['ema9']:,.1f}/{res['ema21']:,.1f}"
        )
        if res["pct"] is not None:
            st.metric("आधी हा सिग्नल बरोबर आला", f"{res['pct']:.0f}%", f"{res['count']} वेळा", delta_color="off")
            if res["warning_text"]:
                st.caption(f"⚠️ {res['warning_text']}")
        else:
            st.caption("THAMBA सिग्नलवर ऐतिहासिक टक्केवारी मोजली जात नाही.")


def main() -> None:
    st.title("Sopa Signal")
    file = st.file_uploader("Candle CSV", type="csv")
    if file is None:
        st.info("Kamit kami kahi aathavdyancha intraday data dya.")
        return

    res = evaluate_sopa_signal(pd.read_csv(file))
    if not res["has_data"]:
        st.warning("CSV madhe yogya candle rows aadhallya nahit.")
        return

    show = {VARI: st.success, KHALI: st.error, THAMBA: st.warning}[res["signal"]]
    show(f"## {res['text']}")
    st.caption(f"Candle: {res['time']}  |  Close: {res['close']:.2f}")

    if res["pct"] is not None:
        st.metric("Aadhi ha signal barobar aala", f"{res['pct']:.0f}%", f"{res['count']} vela", delta_color="off")
        if res["count"] < 100:
            st.warning("Udaharane kami aahet, ya takkyavar vishwas theu naka.")
        elif res["pct"] < 55:
            st.warning("Ha signal nanefeki (50-50) peksha farsa vegla nahi.")


if __name__ == "__main__":
    main()
