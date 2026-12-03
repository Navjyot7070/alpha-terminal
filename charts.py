"""Apache ECharts interactive candlestick, indicators, zoom/scroll, and volume chart builder."""

from __future__ import annotations

import pandas as pd

from candle_patterns import summarize_recent_patterns
from trading_engine import add_intraday_indicators, sf


def build_candlestick_echarts(
    df_raw: pd.DataFrame,
    title: str,
    entry: float = 0.0,
    sl: float = 0.0,
    t1: float = 0.0,
    t2: float = 0.0,
    pdh: float = 0.0,
    pdl: float = 0.0,
    max_bars: int = 240,
    show_pattern_pins: bool = True,
) -> tuple[dict | None, dict]:
    """
    Build a TradingView-style Apache ECharts option dict with:
    - Mouse-wheel zoom & drag-scroll (`dataZoom` inside + bottom slider)
    - Synced crosshair (`axisPointer`) across price and volume panels
    - Candlestick + EMA9 + EMA20 + VWAP + Entry/SL/T1/T2/PDH/PDL/LTP markLines
    Returns (echarts_spec_or_None, live_candle_summary).
    """
    df_ind = add_intraday_indicators(df_raw)
    if df_ind.empty:
        return None, {}

    plot_df = df_ind.tail(max_bars).copy()
    last_bar = plot_df.iloc[-1]
    prev_close = sf(plot_df["Close"].iloc[-2], sf(last_bar["Open"])) if len(plot_df) >= 2 else sf(last_bar["Open"])
    ltp = sf(last_bar["Close"])
    chg_pct = ((ltp - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    last_ts = plot_df.index[-1]
    ts_str = last_ts.strftime("%d-%b %H:%M IST") if isinstance(plot_df.index, pd.DatetimeIndex) else str(last_ts)

    recent_patterns = summarize_recent_patterns(plot_df, limit=15)
    latest_pattern = str(last_bar.get("Pattern", "") or "")
    if not latest_pattern and len(plot_df) >= 2:
        latest_pattern = str(plot_df.iloc[-2].get("Pattern", "") or "")

    live_summary = {
        "open": round(sf(last_bar["Open"]), 2),
        "high": round(sf(last_bar["High"]), 2),
        "low": round(sf(last_bar["Low"]), 2),
        "close": round(ltp, 2),
        "volume": int(sf(last_bar["Volume"])),
        "rsi": round(sf(last_bar["RSI"], 50.0), 1),
        "adx": round(sf(last_bar["ADX14"], 0.0), 1),
        "chg_pct": round(chg_pct, 2),
        "time": ts_str,
        "latest_pattern": latest_pattern or "कोणताही नाही",
        "recent_patterns": recent_patterns,
    }

    if isinstance(plot_df.index, pd.DatetimeIndex):
        times = [ts.strftime("%d-%b %H:%M") for ts in plot_df.index]
    else:
        times = [str(x) for x in plot_df.index]

    # ECharts candlestick order: [open, close, low, high]
    candles = []
    vol_data = []
    for _, r in plot_df.iterrows():
        o = round(sf(r["Open"]), 2)
        c = round(sf(r["Close"]), 2)
        l = round(sf(r["Low"]), 2)
        h = round(sf(r["High"]), 2)
        v = round(sf(r["Volume"]), 0)
        candles.append([o, c, l, h])
        vol_data.append({
            "value": v,
            "itemStyle": {"color": "rgba(74, 222, 128, 0.72)" if c >= o else "rgba(248, 113, 113, 0.72)"},
        })

    ema9 = [round(sf(v), 2) for v in plot_df["EMA9"]]
    ema20 = [round(sf(v), 2) for v in plot_df["EMA20"]]
    vwap = [round(sf(v), 2) for v in plot_df["VWAP"]]

    # Default visible window: last ~75 candles so candles are thick & clear, while user can scroll/zoom back
    total_bars = len(times)
    start_pct = max(0, round((1.0 - min(75, total_bars) / max(1, total_bars)) * 100))

    mark_lines = [
        {
            "yAxis": round(ltp, 2),
            "name": "LTP",
            "lineStyle": {"color": "#E2E8F0", "type": "dashed", "width": 1.2},
            "label": {"formatter": f"LTP {ltp:,.2f}", "position": "insideEndTop", "color": "#F8FAFC"},
        }
    ]
    has_trade_setup = entry > 0 and sl > 0 and abs(entry - sl) > 1e-6
    if has_trade_setup:
        for lbl, val, clr in [
            ("Entry", entry, "#38BDF8"),
            ("SL", sl, "#F87171"),
            ("T1", t1, "#4ADE80"),
            ("T2", t2, "#22C55E"),
        ]:
            if val > 0:
                mark_lines.append({
                    "yAxis": round(float(val), 2),
                    "name": lbl,
                    "lineStyle": {"color": clr, "type": "dotted", "width": 1.3},
                    "label": {"formatter": f"{lbl} {val:,.2f}", "position": "insideEndTop", "color": clr},
                })
    for lbl, val, clr in [("PDH", pdh, "#94A3B8"), ("PDL", pdl, "#64748B")]:
        if val > 0:
            mark_lines.append({
                "yAxis": round(float(val), 2),
                "name": lbl,
                "lineStyle": {"color": clr, "type": "dotted", "width": 1.2},
                "label": {"formatter": f"{lbl} {val:,.2f}", "position": "insideStartTop", "color": clr},
            })

    # Pattern markPoints directly on candles (clear full names with pill background)
    mark_points = []
    if show_pattern_pins:
        for i_bar, (_, r) in enumerate(plot_df.iterrows()):
            pat = str(r.get("Pattern", "") or "")
            bias = str(r.get("Pattern_Bias", "") or "")
            if not pat or pat == "Doji":
                continue
            t_lbl = times[i_bar]
            if bias == "BULL":
                mark_points.append({
                    "name": pat,
                    "coord": [t_lbl, round(sf(r["Low"]), 2)],
                    "value": pat,
                    "symbol": "triangle",
                    "symbolSize": 12,
                    "symbolOffset": [0, 11],
                    "itemStyle": {"color": "#4ADE80"},
                    "label": {
                        "show": True,
                        "position": "bottom",
                        "color": "#4ADE80",
                        "backgroundColor": "rgba(11, 15, 25, 0.88)",
                        "borderColor": "#14532D",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 5],
                        "fontSize": 10,
                    },
                })
            elif bias == "BEAR":
                mark_points.append({
                    "name": pat,
                    "coord": [t_lbl, round(sf(r["High"]), 2)],
                    "value": pat,
                    "symbol": "triangle",
                    "symbolRotate": 180,
                    "symbolSize": 12,
                    "symbolOffset": [0, -11],
                    "itemStyle": {"color": "#F87171"},
                    "label": {
                        "show": True,
                        "position": "top",
                        "color": "#F87171",
                        "backgroundColor": "rgba(11, 15, 25, 0.88)",
                        "borderColor": "#7F1D1D",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 5],
                        "fontSize": 10,
                    },
                })
            elif pat == "Inside Bar":
                mark_points.append({
                    "name": pat,
                    "coord": [t_lbl, round(sf(r["High"]), 2)],
                    "value": pat,
                    "symbol": "diamond",
                    "symbolSize": 10,
                    "symbolOffset": [0, -10],
                    "itemStyle": {"color": "#FACC15"},
                    "label": {
                        "show": True,
                        "position": "top",
                        "color": "#FACC15",
                        "backgroundColor": "rgba(11, 15, 25, 0.88)",
                        "borderColor": "#713F12",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 5],
                        "fontSize": 10,
                    },
                })

    spec = {
        "animation": False,
        "backgroundColor": "transparent",
        "title": {
            "text": title,
            "left": 8,
            "top": 2,
            "textStyle": {"color": "#F8FAFC", "fontSize": 14, "fontWeight": 600},
        },
        "legend": {
            "data": ["Candles", "EMA9", "EMA20", "VWAP"],
            "top": 28,
            "left": 8,
            "textStyle": {"color": "#CBD5E1"},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "backgroundColor": "rgba(15, 23, 42, 0.94)",
            "borderColor": "#334155",
            "textStyle": {"color": "#F8FAFC", "fontSize": 12},
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "toolbox": {
            "right": 14,
            "top": 2,
            "feature": {
                "dataZoom": {"yAxisIndex": "none"},
                "restore": {},
            },
            "iconStyle": {"borderColor": "#94A3B8"},
        },
        "grid": [
            {"left": "5%", "right": "4%", "top": 66, "height": "57%"},
            {"left": "5%", "right": "4%", "top": "74%", "height": "14%"},
        ],
        "xAxis": [
            {
                "type": "category",
                "data": times,
                "boundaryGap": True,
                "axisLine": {"lineStyle": {"color": "#334155"}},
                "axisLabel": {"show": False},
                "splitLine": {"show": False},
            },
            {
                "type": "category",
                "gridIndex": 1,
                "data": times,
                "boundaryGap": True,
                "axisLine": {"lineStyle": {"color": "#334155"}},
                "axisLabel": {"color": "#94A3B8", "fontSize": 11},
                "splitLine": {"show": False},
            },
        ],
        "yAxis": [
            {
                "scale": True,
                "position": "right",
                "splitArea": {"show": False},
                "splitLine": {"lineStyle": {"color": "rgba(51, 65, 85, 0.45)"}},
                "axisLabel": {"color": "#CBD5E1", "fontSize": 11},
            },
            {
                "scale": True,
                "gridIndex": 1,
                "position": "right",
                "splitNumber": 2,
                "axisLabel": {"show": False},
                "axisLine": {"show": False},
                "splitLine": {"show": False},
            },
        ],
        "dataZoom": [
            {
                "type": "inside",
                "xAxisIndex": [0, 1],
                "start": start_pct,
                "end": 100,
                "zoomOnMouseWheel": True,
                "moveOnMouseMove": True,
                "moveOnMouseWheel": False,
            },
            {
                "type": "slider",
                "xAxisIndex": [0, 1],
                "top": "91%",
                "height": 22,
                "start": start_pct,
                "end": 100,
                "borderColor": "#233252",
                "backgroundColor": "#0B0F19",
                "fillerColor": "rgba(56, 189, 248, 0.22)",
                "textStyle": {"color": "#94A3B8"},
            },
        ],
        "series": [
            {
                "name": "Candles",
                "type": "candlestick",
                "data": candles,
                "itemStyle": {
                    "color": "#4ADE80",
                    "color0": "#F87171",
                    "borderColor": "#4ADE80",
                    "borderColor0": "#F87171",
                },
                "markLine": {
                    "symbol": ["none", "none"],
                    "silent": True,
                    "data": mark_lines,
                },
                "markPoint": {
                    "data": mark_points,
                },
            },
            {
                "name": "EMA9",
                "type": "line",
                "data": ema9,
                "smooth": False,
                "showSymbol": False,
                "lineStyle": {"width": 1.6, "color": "#38BDF8"},
            },
            {
                "name": "EMA20",
                "type": "line",
                "data": ema20,
                "smooth": False,
                "showSymbol": False,
                "lineStyle": {"width": 1.6, "color": "#FACC15"},
            },
            {
                "name": "VWAP",
                "type": "line",
                "data": vwap,
                "smooth": False,
                "showSymbol": False,
                "lineStyle": {"width": 1.6, "color": "#A78BFA", "type": "dashed"},
            },
            {
                "name": "Volume",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": vol_data,
            },
        ],
    }

    return spec, live_summary
