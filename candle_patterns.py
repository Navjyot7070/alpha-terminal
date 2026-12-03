"""Professional OHLC candlestick pattern recognition (pure pandas/numpy)."""

from __future__ import annotations

import pandas as pd


def _sf(v, default: float = 0.0) -> float:
    try:
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default

PATTERN_MEANINGS_MR: dict[str, str] = {
    "Bullish Engulfing": "मजबूत तेजीचे चिन्ह — खरेदीदारांनी आधीच्या लाल कँडलला पूर्ण गिळले",
    "Bearish Engulfing": "मजबूत मंदीचे चिन्ह — विक्रेत्यांनी आधीच्या हिरव्या कँडलला पूर्ण गिळले",
    "Hammer": "खालच्या भावावरून मजबूत Rejection व खरेदीचा दबाव (Bullish Reversal)",
    "Shooting Star": "वरच्या भावावरून जोरदार विक्रीचा दबाव (Bearish Reversal)",
    "Morning Star": "3-कँडल तेजीचे वळण (मजबूत Reversal संकेत)",
    "Evening Star": "3-कँडल मंदीचे वळण (मजबूत Reversal संकेत)",
    "Bullish Marubozu": "पूर्ण खरेदी वर्चस्व — वरच्या टोकाला मजबूत बंद",
    "Bearish Marubozu": "पूर्ण विक्री वर्चस्व — खालच्या टोकाला मजबूत बंद",
    "Piercing Line": "मंदीला छेद देणारी तेजीची कँडल (50%+ वर बंद)",
    "Dark Cloud Cover": "तेजीला रोखणारी मंदीची कँडल (50%+ खाली बंद)",
    "Three White Soldiers": "सलग 3 मजबूत हिरव्या कँडल्स — सातत्यपूर्ण तेजी",
    "Three Black Crows": "सलग 3 मजबूत लाल कँडल्स — सातत्यपूर्ण मंदी",
    "Inside Bar": "Consolidation / स्प्रिंग सेटअप — High/Low ब्रेकआऊटची वाट पहा",
    "Doji": "अनिर्णय (Indecision) — खरेदी-विक्री संतुलित, पुढच्या कँडलची वाट पहा",
}


def detect_candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect major single, two-candle, and three-candle patterns on an OHLC dataframe.
    Adds columns: Pattern, Pattern_Bias ('BULL'|'BEAR'|'NEUTRAL'|''), Pattern_Score, Pattern_Note.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    n = len(out)
    patterns = [""] * n
    biases = [""] * n
    scores = [0] * n
    notes = [""] * n

    opens = [_sf(v) for v in out["Open"]]
    highs = [_sf(v) for v in out["High"]]
    lows = [_sf(v) for v in out["Low"]]
    closes = [_sf(v) for v in out["Close"]]

    for i in range(n):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        rng = h - l
        if rng <= 0:
            continue

        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        is_bull = c > o
        is_bear = c < o

        # Prior 3-bar local trend context for reversal patterns
        look = max(0, i - 3)
        prior_downtrend = i >= 2 and closes[i - 1] < closes[look]
        prior_uptrend = i >= 2 and closes[i - 1] > closes[look]

        pat = ""
        bias = ""
        sc = 0

        # 1. Three-Candle Institutional Reversals & Momentum (highest priority)
        if i >= 2:
            o1, h1, l1, c1 = opens[i - 2], highs[i - 2], lows[i - 2], closes[i - 2]
            o2, h2, l2, c2 = opens[i - 1], highs[i - 1], lows[i - 1], closes[i - 1]
            r1, r2 = max(h1 - l1, 1e-9), max(h2 - l2, 1e-9)
            b1, b2 = abs(c1 - o1), abs(c2 - o2)

            # Morning Star
            if (
                c1 < o1 and b1 / r1 >= 0.45
                and b2 / r2 <= 0.35
                and is_bull and body / rng >= 0.45
                and c > (o1 + c1) / 2.0
            ):
                pat, bias, sc = "Morning Star", "BULL", 2
            # Evening Star
            elif (
                c1 > o1 and b1 / r1 >= 0.45
                and b2 / r2 <= 0.35
                and is_bear and body / rng >= 0.45
                and c < (o1 + c1) / 2.0
            ):
                pat, bias, sc = "Evening Star", "BEAR", -2
            # Three White Soldiers
            elif (
                c1 > o1 and c2 > o2 and is_bull
                and c2 > c1 and c > c2
                and b1 / r1 >= 0.55 and b2 / r2 >= 0.55 and body / rng >= 0.55
            ):
                pat, bias, sc = "Three White Soldiers", "BULL", 2
            # Three Black Crows
            elif (
                c1 < o1 and c2 < o2 and is_bear
                and c2 < c1 and c < c2
                and b1 / r1 >= 0.55 and b2 / r2 >= 0.55 and body / rng >= 0.55
            ):
                pat, bias, sc = "Three Black Crows", "BEAR", -2

        # 2. Two-Candle Patterns
        if not pat and i >= 1:
            po, ph, pl, pc = opens[i - 1], highs[i - 1], lows[i - 1], closes[i - 1]
            prng = max(ph - pl, 1e-9)
            pbody = abs(pc - po)

            # Bullish Engulfing
            if (
                pc < po and is_bull
                and o <= pc and c >= po
                and body > pbody * 1.05
                and body / rng >= 0.45
            ):
                pat, bias, sc = "Bullish Engulfing", "BULL", 2
            # Bearish Engulfing
            elif (
                pc > po and is_bear
                and o >= pc and c <= po
                and body > pbody * 1.05
                and body / rng >= 0.45
            ):
                pat, bias, sc = "Bearish Engulfing", "BEAR", -2
            # Piercing Line
            elif (
                pc < po and pbody / prng >= 0.45
                and is_bull and o <= pc and c > (po + pc) / 2.0 and c < po
            ):
                pat, bias, sc = "Piercing Line", "BULL", 1
            # Dark Cloud Cover
            elif (
                pc > po and pbody / prng >= 0.45
                and is_bear and o >= pc and c < (po + pc) / 2.0 and c > po
            ):
                pat, bias, sc = "Dark Cloud Cover", "BEAR", -1
            # Inside Bar (volatility contraction setup)
            elif h <= ph and l >= pl and prng > 0 and rng < prng * 0.85:
                pat, bias, sc = "Inside Bar", "NEUTRAL", 0

        # 3. Single-Candle Reversal / Momentum Patterns
        if not pat:
            # Hammer (long lower shadow, small body at top)
            if (
                lower_wick >= 2.0 * max(body, rng * 0.05)
                and upper_wick <= 0.35 * body + rng * 0.08
                and body / rng <= 0.38
                and (prior_downtrend or i < 2)
            ):
                pat, bias, sc = "Hammer", "BULL", 1
            # Shooting Star (long upper shadow, small body at bottom)
            elif (
                upper_wick >= 2.0 * max(body, rng * 0.05)
                and lower_wick <= 0.35 * body + rng * 0.08
                and body / rng <= 0.38
                and (prior_uptrend or i < 2)
            ):
                pat, bias, sc = "Shooting Star", "BEAR", -1
            # Bullish Marubozu
            elif is_bull and body / rng >= 0.78 and upper_wick <= rng * 0.12:
                pat, bias, sc = "Bullish Marubozu", "BULL", 1
            # Bearish Marubozu
            elif is_bear and body / rng >= 0.78 and lower_wick <= rng * 0.12:
                pat, bias, sc = "Bearish Marubozu", "BEAR", -1
            # Doji
            elif body / rng <= 0.12:
                pat, bias, sc = "Doji", "NEUTRAL", 0

        if pat:
            patterns[i] = pat
            biases[i] = bias
            scores[i] = sc
            notes[i] = PATTERN_MEANINGS_MR.get(pat, "")

    out["Pattern"] = patterns
    out["Pattern_Bias"] = biases
    out["Pattern_Score"] = scores
    out["Pattern_Note"] = notes
    return out


def summarize_recent_patterns(df_with_patterns: pd.DataFrame, limit: int = 12) -> list[dict]:
    """Return most recent detected patterns (newest first) for UI table and chart markers."""
    if df_with_patterns is None or df_with_patterns.empty or "Pattern" not in df_with_patterns.columns:
        return []
    sub = df_with_patterns[df_with_patterns["Pattern"] != ""].tail(limit)
    if sub.empty:
        return []

    rows: list[dict] = []
    for idx, r in sub.iloc[::-1].iterrows():
        ts_str = idx.strftime("%d-%b %H:%M") if hasattr(idx, "strftime") else str(idx)
        rows.append({
            "time": ts_str,
            "pattern": str(r["Pattern"]),
            "bias": str(r["Pattern_Bias"]),
            "score": int(r["Pattern_Score"]),
            "price": round(_sf(r["Close"]), 2),
            "high": round(_sf(r["High"]), 2),
            "low": round(_sf(r["Low"]), 2),
            "note": str(r["Pattern_Note"]),
        })
    return rows
