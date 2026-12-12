"""Apache ECharts interactive candlestick, indicators, zoom/scroll, and volume chart builder."""

from __future__ import annotations

import pandas as pd

from candle_patterns import summarize_recent_patterns
from trading_engine import add_intraday_indicators, sf


def _fmt_chart_time(ts: object, times: list[str], fallback: str) -> str:
    """Format a timestamp to match ECharts category axis labels, with safe fallback."""
    if ts is None or not times:
        return fallback
    lbl = ts.strftime("%d-%b %H:%M") if hasattr(ts, "strftime") else str(ts)
    return lbl if lbl in times else fallback


_COMPACT_PATTERNS: dict[str, str] = {
    "Bullish Engulfing": "Engulf ↑",
    "Bearish Engulfing": "Engulf ↓",
    "Bullish Marubozu": "Marubozu ↑",
    "Bearish Marubozu": "Marubozu ↓",
    "Morning Star": "M.Star ↑",
    "Evening Star": "E.Star ↓",
    "Three White Soldiers": "3 Soldiers ↑",
    "Three Black Crows": "3 Crows ↓",
    "Piercing Line": "Piercing ↑",
    "Dark Cloud Cover": "Dark Cloud ↓",
    "Hammer": "Hammer",
    "Shooting Star": "Shooting ★",
}


def _compact_poi_label(label: str, zone_type: str, bias: str) -> str:
    """Keep on-chart POI zone tags concise so zones and candles remain uncluttered."""
    if "OB+FVG" in label:
        return "⭐ POI (OB+FVG+Liq)" if "+Liq" in label else "⭐ POI (OB+FVG)"
    arrow = "↑" if bias == "BULLISH" else "↓"
    liq = "+Liq" if "+Liq" in label else ""
    if zone_type == "OB":
        return f"OB {arrow}{liq}"
    if zone_type == "FVG":
        return f"FVG {arrow}{liq}"
    return f"POI {arrow}"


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
    smc_analysis: dict | None = None,
    compact_mobile: bool = False,
) -> tuple[dict | None, dict]:
    """
    Build a TradingView-style Apache ECharts option dict with:
    - Mouse-wheel zoom & drag-scroll (`dataZoom` inside + bottom slider)
    - Synced crosshair (`axisPointer`) across price and volume panels
    - Candlestick + EMA9 + EMA20 + VWAP + Entry/SL/T1/T2/PDH/PDL/LTP markLines
    - Optional SMC Liquidity Scalping overlays (POI OB/FVG markArea, BOS/Sweep/Entry pins, Liquidity & 1:2/1:3 BE lines)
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

    hover_bars = []
    for idx_b, t_str in enumerate(times):
        o_b, c_b, l_b, h_b = candles[idx_b]
        hover_bars.append({
            "t": t_str,
            "o": o_b,
            "h": h_b,
            "l": l_b,
            "c": c_b,
            "e9": ema9[idx_b],
            "e20": ema20[idx_b],
            "vw": vwap[idx_b],
        })
    live_summary["ema9"] = ema9[-1] if ema9 else 0.0
    live_summary["ema20"] = ema20[-1] if ema20 else 0.0
    live_summary["vwap"] = vwap[-1] if vwap else 0.0
    live_summary["hover_bars"] = hover_bars

    # Default visible window: last ~40 candles on mobile or ~75 candles on PC so candles stay crisp
    total_bars = len(times)
    vis_bars = 40 if compact_mobile else 75
    start_pct = max(0, round((1.0 - min(vis_bars, total_bars) / max(1, total_bars)) * 100))

    mark_lines = [
        {
            "yAxis": round(ltp, 2),
            "name": "LTP",
            "lineStyle": {"color": "#E2E8F0", "type": "dashed", "width": 1.2},
            "label": {"formatter": f"LTP {ltp:,.1f}", "position": "insideEndTop", "color": "#F8FAFC", "fontSize": 10},
        }
    ]
    smc_setup = (smc_analysis or {}).get("setup")
    has_trade_setup = entry > 0 and sl > 0 and abs(entry - sl) > 1e-6
    if has_trade_setup and not smc_setup:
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
                    "label": {"formatter": f"{lbl} {val:,.1f}", "position": "insideEndTop", "color": clr, "fontSize": 10},
                })
    if not compact_mobile and not smc_analysis:
        for lbl, val, clr in [("PDH", pdh, "#94A3B8"), ("PDL", pdl, "#64748B")]:
            if val > 0:
                mark_lines.append({
                    "yAxis": round(float(val), 2),
                    "name": lbl,
                    "lineStyle": {"color": clr, "type": "dotted", "width": 1.1},
                    "label": {"formatter": f"{lbl} {val:,.1f}", "position": "insideStartTop", "color": clr, "fontSize": 10},
                })

    # SMC Liquidity Scalping overlays: POI zones (markArea), Liquidity Pools, BOS, Sweep & Management lines
    mark_areas = []
    occupied_x: set[str] = set()
    if smc_analysis:
        end_x = times[-1]
        zones_to_draw = (smc_analysis.get("poi_zones") or [])[:2]
        for z_i, z in enumerate(zones_to_draw):
            start_x = _fmt_chart_time(z.get("time"), times, times[0])
            is_bull = z.get("bias") == "BULLISH"
            is_hp = bool(z.get("is_high_prob"))
            if is_hp:
                fill = "rgba(16, 185, 129, 0.20)" if is_bull else "rgba(244, 63, 94, 0.20)"
                border = "#34D399" if is_bull else "#FB7185"
                txt_clr = "#6EE7B7" if is_bull else "#FDA4AF"
            else:
                fill = "rgba(56, 189, 248, 0.13)" if is_bull else "rgba(251, 146, 60, 0.13)"
                border = "#38BDF8" if is_bull else "#FB923C"
                txt_clr = "#BAE6FD" if is_bull else "#FED7AA"

            disp_lbl = _compact_poi_label(
                str(z.get("label", "")),
                str(z.get("zone_type", "")),
                str(z.get("bias", "")),
            )
            lbl_pos = "insideTopLeft" if z_i == 0 else "insideBottomRight"

            mark_areas.append([
                {
                    "name": z["label"],
                    "xAxis": start_x,
                    "yAxis": round(float(z["low"]), 2),
                    "itemStyle": {
                        "color": fill,
                        "borderColor": border,
                        "borderWidth": 1.2 if is_hp else 0.9,
                        "borderType": "dashed" if is_hp else "dotted",
                    },
                    "label": {
                        "show": True,
                        "formatter": disp_lbl,
                        "position": lbl_pos,
                        "color": txt_clr,
                        "fontSize": 9.5,
                        "backgroundColor": "rgba(11, 15, 25, 0.78)",
                        "padding": [1, 4],
                        "borderRadius": 3,
                    },
                },
                {
                    "xAxis": end_x,
                    "yAxis": round(float(z["high"]), 2),
                },
            ])

        struct = smc_analysis.get("structure") or {}
        eqh_list = (struct.get("eqh") or [])[-1:]
        eql_list = (struct.get("eql") or [])[-1:]
        for eq in eqh_list:
            mark_lines.append({
                "yAxis": round(float(eq["price"]), 2),
                "name": "EQH",
                "lineStyle": {"color": "#F59E0B", "type": "dashed", "width": 1.1},
                "label": {"formatter": f"EQH {eq['price']:,.1f}", "position": "insideStartTop", "color": "#FCD34D", "fontSize": 10},
            })
        if not eqh_list and (struct.get("swing_highs") or []):
            bsl = struct["swing_highs"][-1]
            mark_lines.append({
                "yAxis": round(float(bsl["price"]), 2),
                "name": "BSL",
                "lineStyle": {"color": "#F59E0B", "type": "dotted", "width": 1.1},
                "label": {"formatter": f"BSL {bsl['price']:,.1f}", "position": "insideStartTop", "color": "#FCD34D", "fontSize": 10},
            })

        for eq in eql_list:
            mark_lines.append({
                "yAxis": round(float(eq["price"]), 2),
                "name": "EQL",
                "lineStyle": {"color": "#38BDF8", "type": "dashed", "width": 1.1},
                "label": {"formatter": f"EQL {eq['price']:,.1f}", "position": "insideStartBottom", "color": "#7DD3FC", "fontSize": 10},
            })
        if not eql_list and (struct.get("swing_lows") or []):
            ssl = struct["swing_lows"][-1]
            mark_lines.append({
                "yAxis": round(float(ssl["price"]), 2),
                "name": "SSL",
                "lineStyle": {"color": "#38BDF8", "type": "dotted", "width": 1.1},
                "label": {"formatter": f"SSL {ssl['price']:,.1f}", "position": "insideStartBottom", "color": "#7DD3FC", "fontSize": 10},
            })

        # Add PDH/PDL only when well separated from existing SMC lines to avoid left-edge overlap
        if not compact_mobile:
            existing_y = [float(m["yAxis"]) for m in mark_lines]
            min_sep = max(ltp * 0.0012, 1.0)
            for lbl, val, clr in [("PDH", pdh, "#94A3B8"), ("PDL", pdl, "#64748B")]:
                if val > 0 and all(abs(float(val) - y) > min_sep for y in existing_y):
                    mark_lines.append({
                        "yAxis": round(float(val), 2),
                        "name": lbl,
                        "lineStyle": {"color": clr, "type": "dotted", "width": 1.0},
                        "label": {"formatter": f"{lbl} {val:,.1f}", "position": "insideMiddleTop", "color": clr, "fontSize": 9.5},
                    })

        if smc_setup:
            setup_lines = [
                (f"SMC {smc_setup['side']}", f"{smc_setup['side']} {smc_setup['entry']:,.1f}", smc_setup["entry"], "#38BDF8", "solid"),
                ("Sweep SL", f"SL {smc_setup['sl']:,.1f}", smc_setup["sl"], "#EF4444", "dashed"),
                ("Target", f"Target {smc_setup['target']:,.1f}", smc_setup["target"], "#22C55E", "dashed"),
            ]
            if not compact_mobile:
                setup_lines.extend([
                    ("1:2 (50% + BE)", f"1:2 BE {smc_setup['rr_1_2']:,.1f}", smc_setup["rr_1_2"], "#FACC15", "dotted"),
                    ("1:3 (50% + BE)", f"1:3 BE {smc_setup['rr_1_3']:,.1f}", smc_setup["rr_1_3"], "#A3E635", "dotted"),
                ])
            for nm, disp, val, clr, ltype in setup_lines:
                if val > 0:
                    mark_lines.append({
                        "yAxis": round(float(val), 2),
                        "name": nm,
                        "lineStyle": {"color": clr, "type": ltype, "width": 1.4},
                        "label": {"formatter": disp, "position": "insideEndTop", "color": clr, "fontSize": 10},
                    })

    # Reserve SMC marker timestamps first so candle patterns never collide with BOS/Sweep/Entry pins
    mark_points = []
    if smc_analysis:
        active_bos = smc_analysis.get("active_bos")
        if active_bos and active_bos.get("time") is not None:
            bos_x = _fmt_chart_time(active_bos["time"], times, "")
            if bos_x:
                occupied_x.add(bos_x)
                is_bull_bos = active_bos.get("bias") == "BULLISH"
                mark_points.append({
                    "name": active_bos["label"],
                    "coord": [bos_x, round(float(active_bos["price"]), 2)],
                    "value": active_bos["label"],
                    "symbol": "pin",
                    "symbolSize": 20,
                    "symbolOffset": [0, -6 if is_bull_bos else 6],
                    "itemStyle": {"color": "#22D3EE" if is_bull_bos else "#F472B6"},
                    "label": {
                        "show": True,
                        "position": "top" if is_bull_bos else "bottom",
                        "color": "#CFFAFE" if is_bull_bos else "#FCE7F3",
                        "backgroundColor": "rgba(11, 15, 25, 0.92)",
                        "borderColor": "#0891B2" if is_bull_bos else "#BE185D",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 5],
                        "fontSize": 9.5,
                    },
                })

        sweep = smc_analysis.get("sweep")
        if sweep:
            sw_x = _fmt_chart_time(sweep.get("sweep_time"), times, "")
            cf_x = _fmt_chart_time(sweep.get("confirm_time"), times, "")
            is_buy_sw = (smc_setup or {}).get("side") == "BUY"
            same_bar_confirm = bool(sw_x and cf_x and sw_x == cf_x)
            if sw_x:
                occupied_x.add(sw_x)
                mark_points.append({
                    "name": "Liquidity Sweep",
                    "coord": [sw_x, round(float(sweep["sweep_price"]), 2)],
                    "value": "⚡ Sweep",
                    "symbol": "diamond",
                    "symbolSize": 12,
                    "symbolOffset": [0, 14 if is_buy_sw else -14],
                    "itemStyle": {"color": "#FACC15"},
                    "label": {
                        "show": True,
                        "position": "bottom" if is_buy_sw else "top",
                        "color": "#FEF08A",
                        "backgroundColor": "rgba(11, 15, 25, 0.92)",
                        "borderColor": "#CA8A04",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 5],
                        "fontSize": 9.5,
                    },
                })
            if cf_x and smc_setup:
                occupied_x.add(cf_x)
                mark_points.append({
                    "name": f"SMC {smc_setup['side']}",
                    "coord": [cf_x, round(float(smc_setup["entry"]), 2)],
                    "value": f"SMC {smc_setup['side']}",
                    "symbol": "arrow",
                    "symbolSize": 13,
                    "symbolRotate": 0 if is_buy_sw else 180,
                    "symbolOffset": [0, -18 if same_bar_confirm and is_buy_sw else (18 if same_bar_confirm else (16 if is_buy_sw else -16))],
                    "itemStyle": {"color": "#22C55E" if is_buy_sw else "#EF4444"},
                    "label": {
                        "show": True,
                        "position": "top" if same_bar_confirm and is_buy_sw else ("bottom" if same_bar_confirm else ("bottom" if is_buy_sw else "top")),
                        "color": "#FFFFFF",
                        "backgroundColor": "#15803D" if is_buy_sw else "#B91C1C",
                        "borderRadius": 4,
                        "padding": [2, 6],
                        "fontSize": 9.5,
                        "fontWeight": 600,
                    },
                })

    # Clean, well-spaced Pattern markPoints (skip noisy Inside Bar/Doji, keep >= 5 bars apart, cap at 3)
    if show_pattern_pins and not compact_mobile:
        pat_candidates = [
            (i_bar, r)
            for i_bar, (_, r) in enumerate(plot_df.iterrows())
            if str(r.get("Pattern", "") or "") not in ("", "Doji", "Inside Bar")
            and times[i_bar] not in occupied_x
        ]
        selected_pats: list[tuple[int, object]] = []
        for i_bar, r in reversed(pat_candidates):
            if all(abs(i_bar - sel_idx) >= 5 for sel_idx, _ in selected_pats):
                selected_pats.append((i_bar, r))
                if len(selected_pats) >= 3:
                    break

        for i_bar, r in reversed(selected_pats):
            pat = str(r.get("Pattern", "") or "")
            bias = str(r.get("Pattern_Bias", "") or "")
            short_pat = _COMPACT_PATTERNS.get(pat, pat)
            t_lbl = times[i_bar]
            if bias == "BULL":
                mark_points.append({
                    "name": pat,
                    "coord": [t_lbl, round(sf(r["Low"]), 2)],
                    "value": short_pat,
                    "symbol": "triangle",
                    "symbolSize": 10,
                    "symbolOffset": [0, 10],
                    "itemStyle": {"color": "#4ADE80"},
                    "label": {
                        "show": True,
                        "position": "bottom",
                        "color": "#4ADE80",
                        "backgroundColor": "rgba(11, 15, 25, 0.85)",
                        "borderColor": "#14532D",
                        "borderWidth": 1,
                        "borderRadius": 3,
                        "padding": [1, 4],
                        "fontSize": 9.5,
                    },
                })
            elif bias == "BEAR":
                mark_points.append({
                    "name": pat,
                    "coord": [t_lbl, round(sf(r["High"]), 2)],
                    "value": short_pat,
                    "symbol": "triangle",
                    "symbolRotate": 180,
                    "symbolSize": 10,
                    "symbolOffset": [0, -10],
                    "itemStyle": {"color": "#F87171"},
                    "label": {
                        "show": True,
                        "position": "top",
                        "color": "#F87171",
                        "backgroundColor": "rgba(11, 15, 25, 0.85)",
                        "borderColor": "#7F1D1D",
                        "borderWidth": 1,
                        "borderRadius": 3,
                        "padding": [1, 4],
                        "fontSize": 9.5,
                    },
                })

    spec = {
        "animation": False,
        "backgroundColor": "transparent",
        "legend": {
            "data": ["Candles", "EMA9", "EMA20", "VWAP"],
            "top": 4,
            "left": 6,
            "itemWidth": 12,
            "itemGap": 10,
            "textStyle": {"color": "#CBD5E1", "fontSize": 10 if compact_mobile else 11},
        },
        "tooltip": {
            "show": True,
            "trigger": "axis",
            "showContent": False,
            "alwaysShowContent": False,
            "confine": True,
            "backgroundColor": "transparent",
            "borderColor": "transparent",
            "borderWidth": 0,
            "padding": 0,
            "extraCssText": "display:none !important; visibility:hidden !important; opacity:0 !important; pointer-events:none !important;",
            "axisPointer": {
                "type": "cross",
                "lineStyle": {"color": "#64748B", "width": 1, "type": "dashed"},
                "crossStyle": {"color": "#64748B", "width": 1, "type": "dashed"},
                "label": {
                    "show": True,
                    "backgroundColor": "#0B1325",
                    "borderColor": "#38BDF8",
                    "borderWidth": 1,
                    "color": "#F8FAFC",
                    "fontSize": 10,
                },
            },
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "toolbox": {
            "show": not compact_mobile,
            "right": 12,
            "top": 0,
            "feature": {
                "dataZoom": {"yAxisIndex": "none"},
                "restore": {},
            },
            "iconStyle": {"borderColor": "#94A3B8"},
        },
        "grid": [
            {"left": 8, "right": 58, "top": 32, "height": "63%"},
            {"left": 8, "right": 58, "top": "74%", "height": "14%"},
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
                "axisLabel": {"color": "#94A3B8", "fontSize": 10, "hideOverlap": True},
                "splitLine": {"show": False},
            },
        ],
        "yAxis": [
            {
                "scale": True,
                "position": "right",
                "splitArea": {"show": False},
                "splitLine": {"lineStyle": {"color": "rgba(51, 65, 85, 0.45)"}},
                "axisLabel": {"color": "#CBD5E1", "fontSize": 10},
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
                    "tooltip": {"show": False},
                    "data": mark_points,
                },
                "markArea": {
                    "silent": True,
                    "data": mark_areas,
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
