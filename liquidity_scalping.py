"""5-Step SMC Liquidity Scalping Detector (Live Chart Analysis Only — No Orders/Paper Trades)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_engine import compute_atr, normalize_ohlcv, sf


def _detect_swings(
    df: pd.DataFrame,
    left: int = 2,
    right: int = 2,
) -> tuple[list[dict], list[dict]]:
    """
    Detect confirmed pivot swing highs and swing lows on an OHLC DataFrame.
    Each swing item: {"idx": int, "time": pd.Timestamp | str, "price": float}.
    """
    n = len(df)
    if n < left + right + 1:
        return [], []

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    idx_labels = list(df.index)

    swing_highs: list[dict] = []
    swing_lows: list[dict] = []

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        h_i = float(highs[i])
        l_i = float(lows[i])

        # Strictly higher than left neighbors and >= right neighbors avoids flat-top duplicates
        if h_i == float(np.max(win_h)) and h_i > float(np.max(highs[i - left : i])):
            swing_highs.append({"idx": i, "time": idx_labels[i], "price": round(h_i, 2)})

        if l_i == float(np.min(win_l)) and l_i < float(np.min(lows[i - left : i])):
            swing_lows.append({"idx": i, "time": idx_labels[i], "price": round(l_i, 2)})

    return swing_highs, swing_lows


def _detect_equal_levels(
    swings: list[dict],
    atr: float,
    kind: str,
) -> list[dict]:
    """
    Group nearby swing highs (EQH) or swing lows (EQL) into Liquidity Pools.
    """
    if len(swings) < 2:
        return []

    pools: list[dict] = []
    used: set[int] = set()
    recent = swings[-10:]

    for i in range(len(recent)):
        if i in used:
            continue
        base = recent[i]
        tol = max(atr * 0.25, base["price"] * 0.0008)
        cluster = [base]
        for j in range(i + 1, len(recent)):
            if j in used:
                continue
            if abs(recent[j]["price"] - base["price"]) <= tol:
                cluster.append(recent[j])
                used.add(j)
        if len(cluster) >= 2:
            used.add(i)
            avg_price = round(sum(x["price"] for x in cluster) / len(cluster), 2)
            pools.append({
                "kind": kind,
                "price": avg_price,
                "count": len(cluster),
                "last_idx": cluster[-1]["idx"],
                "last_time": cluster[-1]["time"],
                "label": f"{kind} ({avg_price:,.2f})",
            })

    return pools


_TF_ALIASES = {
    "1m": "1m",
    "1min": "1m",
    "one_minute": "1m",
    "5m": "5m",
    "5min": "5m",
    "five_minute": "5m",
    "15m": "15m",
    "15min": "15m",
    "fifteen_minute": "15m",
}


def _normalize_timeframe(timeframe: str | None) -> str:
    """Normalize timeframe keys ('15m', '15min', 'FIFTEEN_MINUTE', etc.) to canonical '1m'/'5m'/'15m'."""
    key = str(timeframe or "5m").strip().lower()
    return _TF_ALIASES.get(key, "5m")


def analyze_timeframe_structure(
    df_raw: pd.DataFrame,
    swing_left: int = 2,
    swing_right: int = 2,
) -> dict:
    """
    Analyze market structure (HH/HL vs LH/LL and BOS) for a single timeframe.
    Handles shorter/sparser datasets gracefully without silent empty skips.
    Returns trend ('BULLISH'|'BEARISH'|'NEUTRAL'), swings, equal levels, and BOS events.
    """
    df = normalize_ohlcv(df_raw, to_ist=True)
    if df.empty or len(df) < 5:
        return {
            "trend": "NEUTRAL",
            "reason": "पर्याप्त कँडल्स उपलब्ध नाहीत",
            "swing_highs": [],
            "swing_lows": [],
            "eqh": [],
            "eql": [],
            "bos_events": [],
            "atr": 0.0,
        }

    atr_period = min(14, max(2, len(df) - 1))
    atr_series = compute_atr(df, atr_period)
    mean_range = float((df["High"] - df["Low"]).mean()) if len(df) > 0 else 0.0
    atr = max(sf(atr_series.iloc[-1], 0.0), mean_range * 0.5, float(df["Close"].iloc[-1]) * 0.001)

    eff_left = 1 if len(df) < 12 else swing_left
    eff_right = 1 if len(df) < 12 else swing_right
    swing_highs, swing_lows = _detect_swings(df, left=eff_left, right=eff_right)
    if (len(swing_highs) < 2 or len(swing_lows) < 2) and (eff_left > 1 or eff_right > 1):
        fb_sh, fb_sl = _detect_swings(df, left=1, right=1)
        if len(fb_sh) > len(swing_highs):
            swing_highs = fb_sh
        if len(fb_sl) > len(swing_lows):
            swing_lows = fb_sl
        eff_right = 1

    eqh = _detect_equal_levels(swing_highs, atr, "EQH")
    eql = _detect_equal_levels(swing_lows, atr, "EQL")

    closes = df["Close"].to_numpy(dtype=float)
    idx_labels = list(df.index)
    bos_events: list[dict] = []

    # Track BOS up (close above last unbroken swing high) & BOS down (close below last unbroken swing low)
    sh_ptr = 0
    sl_ptr = 0
    active_sh: dict | None = None
    active_sl: dict | None = None
    last_bos_bias: str | None = None

    for i in range(len(df)):
        while sh_ptr < len(swing_highs) and swing_highs[sh_ptr]["idx"] < i - eff_right:
            active_sh = swing_highs[sh_ptr]
            sh_ptr += 1
        while sl_ptr < len(swing_lows) and swing_lows[sl_ptr]["idx"] < i - eff_right:
            active_sl = swing_lows[sl_ptr]
            sl_ptr += 1

        c_i = float(closes[i])
        if active_sh is not None and c_i > active_sh["price"]:
            is_choch = last_bos_bias == "BEARISH"
            bos_events.append({
                "idx": i,
                "time": idx_labels[i],
                "price": round(c_i, 2),
                "broken_level": active_sh["price"],
                "broken_swing_idx": active_sh["idx"],
                "origin_swing_idx": active_sl["idx"] if active_sl is not None else max(0, active_sh["idx"] - 3),
                "bias": "BULLISH",
                "is_choch": is_choch,
                "label": "CHoCH ↑" if is_choch else "BOS ↑",
            })
            last_bos_bias = "BULLISH"
            active_sh = None

        if active_sl is not None and c_i < active_sl["price"]:
            is_choch = last_bos_bias == "BULLISH"
            bos_events.append({
                "idx": i,
                "time": idx_labels[i],
                "price": round(c_i, 2),
                "broken_level": active_sl["price"],
                "broken_swing_idx": active_sl["idx"],
                "origin_swing_idx": active_sh["idx"] if active_sh is not None else max(0, active_sl["idx"] - 3),
                "bias": "BEARISH",
                "is_choch": is_choch,
                "label": "CHoCH ↓" if is_choch else "BOS ↓",
            })
            last_bos_bias = "BEARISH"
            active_sl = None

    trend = "NEUTRAL"
    reason = "मिश्र रचना (HH/HL किंवा LH/LL स्पष्ट नाही)"
    last_close = float(closes[-1])

    has_sh2 = len(swing_highs) >= 2
    has_sl2 = len(swing_lows) >= 2

    if has_sh2 and has_sl2:
        sh1, sh2 = swing_highs[-2], swing_highs[-1]
        sl1, sl2 = swing_lows[-2], swing_lows[-1]

        if sh2["price"] > sh1["price"] and sl2["price"] > sl1["price"]:
            trend = "BULLISH"
            reason = f"HH ({sh2['price']:,.2f} > {sh1['price']:,.2f}) व HL ({sl2['price']:,.2f} > {sl1['price']:,.2f})"
        elif sh2["price"] < sh1["price"] and sl2["price"] < sl1["price"]:
            trend = "BEARISH"
            reason = f"LH ({sh2['price']:,.2f} < {sh1['price']:,.2f}) व LL ({sl2['price']:,.2f} < {sl1['price']:,.2f})"
        elif bos_events:
            last_bos = bos_events[-1]
            if last_bos["bias"] == "BULLISH" and last_close >= sl2["price"]:
                trend = "BULLISH"
                reason = f"BOS ↑ ({last_bos['broken_level']:,.2f} वर ब्रेक, HL कायम)"
            elif last_bos["bias"] == "BEARISH" and last_close <= sh2["price"]:
                trend = "BEARISH"
                reason = f"BOS ↓ ({last_bos['broken_level']:,.2f} खाली ब्रेक, LH कायम)"
    elif bos_events:
        last_bos = bos_events[-1]
        trend = last_bos["bias"]
        reason = f"ताजा {last_bos['label']} ({last_bos['broken_level']:,.2f})"

    return {
        "trend": trend,
        "reason": reason,
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "eqh": eqh,
        "eql": eql,
        "bos_events": bos_events,
        "atr": round(atr, 4),
    }


def _leg_from_bos(
    df: pd.DataFrame,
    structure: dict,
    bias: str,
    bos: dict,
) -> tuple[int, int, dict]:
    """Compute (leg_start_idx, leg_end_idx, bos) for a specific BOS event."""
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    bos_idx = int(bos["idx"])
    origin_idx = int(bos["origin_swing_idx"])

    if bias == "BULLISH":
        seg_start = max(0, min(origin_idx, bos_idx))
        rel_low = int(np.argmin(lows[seg_start : bos_idx + 1]))
        leg_start = seg_start + rel_low
        post_sh = [s for s in structure.get("swing_highs", []) if s["idx"] >= bos_idx]
        if post_sh:
            leg_end = max(post_sh, key=lambda x: x["price"])["idx"]
        else:
            leg_end = bos_idx + int(np.argmax(highs[bos_idx:]))
        return leg_start, min(len(df) - 1, max(leg_start + 1, leg_end)), bos

    seg_start = max(0, min(origin_idx, bos_idx))
    rel_high = int(np.argmax(highs[seg_start : bos_idx + 1]))
    leg_start = seg_start + rel_high
    post_sl = [s for s in structure.get("swing_lows", []) if s["idx"] >= bos_idx]
    if post_sl:
        leg_end = min(post_sl, key=lambda x: x["price"])["idx"]
    else:
        leg_end = bos_idx + int(np.argmin(lows[bos_idx:]))
    return leg_start, min(len(df) - 1, max(leg_start + 1, leg_end)), bos


def _find_impulse_legs(
    df: pd.DataFrame,
    structure: dict,
    bias: str,
) -> list[tuple[int, int, dict | None]]:
    """
    Build ordered candidate impulse legs (latest BOS first, then prior BOS legs, then recent swing/window)
    so 15m charts still detect active unmitigated POIs even if the newest BOS leg is only 1-2 bars wide.
    """
    n = len(df)
    if n < 5:
        return [(0, max(0, n - 1), None)]

    legs: list[tuple[int, int, dict | None]] = []
    seen_ranges: set[tuple[int, int]] = set()

    bos_list = [b for b in structure.get("bos_events", []) if b["bias"] == bias]
    for bos in reversed(bos_list[-3:]):
        ls, le, b_ref = _leg_from_bos(df, structure, bias, bos)
        if (ls, le) not in seen_ranges:
            seen_ranges.add((ls, le))
            legs.append((ls, le, b_ref))

    shs = structure.get("swing_highs", [])
    sls = structure.get("swing_lows", [])
    latest_bos = bos_list[-1] if bos_list else None
    if bias == "BULLISH" and sls and shs:
        ls = sls[-1]["idx"]
        later_sh = [s for s in shs if s["idx"] > ls]
        le = later_sh[-1]["idx"] if later_sh else n - 1
        le = min(n - 1, max(ls + 1, le))
        if (ls, le) not in seen_ranges:
            seen_ranges.add((ls, le))
            legs.append((ls, le, latest_bos))
    elif bias == "BEARISH" and shs and sls:
        ls = shs[-1]["idx"]
        later_sl = [s for s in sls if s["idx"] > ls]
        le = later_sl[-1]["idx"] if later_sl else n - 1
        le = min(n - 1, max(ls + 1, le))
        if (ls, le) not in seen_ranges:
            seen_ranges.add((ls, le))
            legs.append((ls, le, latest_bos))

    fb_start, fb_end = max(0, n - 45), n - 1
    if (fb_start, fb_end) not in seen_ranges:
        legs.append((fb_start, fb_end, latest_bos))
    return legs


def _find_impulse_leg(
    df: pd.DataFrame,
    structure: dict,
    bias: str,
) -> tuple[int, int, dict | None]:
    """Return the primary impulse leg (Last Swing -> Post-BOS Swing)."""
    return _find_impulse_legs(df, structure, bias)[0]


def detect_order_blocks_and_fvg(
    df: pd.DataFrame,
    leg_start_idx: int,
    leg_end_idx: int,
    bias: str,
    atr: float,
) -> tuple[list[dict], list[dict]]:
    """
    Detect active Order Blocks (OB) and Fair Value Gaps (FVG) inside the impulse leg.
    """
    n = len(df)
    if n < 4 or leg_end_idx <= leg_start_idx:
        return [], []

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    idx_labels = list(df.index)

    scan_start = max(0, leg_start_idx - 1)
    scan_end = min(n - 1, leg_end_idx)
    min_gap = max(atr * 0.05, 1e-6)

    obs: list[dict] = []
    fvgs: list[dict] = []

    # Fair Value Gaps (3-candle imbalance, including gap-open candles)
    for i in range(max(2, scan_start + 2), scan_end + 1):
        if bias == "BULLISH":
            if (
                lows[i] > highs[i - 2]
                and (lows[i] - highs[i - 2]) >= min_gap
                and (closes[i - 1] > opens[i - 1] or closes[i] > opens[i])
            ):
                z_low = round(float(highs[i - 2]), 2)
                z_high = round(float(lows[i]), 2)
                # Keep if not decisively closed below after formation (excluding last 3 bars so sweep stays valid)
                invalidated = any(
                    closes[k] < z_low - atr * 0.25
                    for k in range(i + 1, max(i + 1, n - 3))
                )
                if not invalidated:
                    fvgs.append({
                        "kind": "FVG",
                        "bias": bias,
                        "idx": i - 2,
                        "time": idx_labels[i - 2],
                        "low": z_low,
                        "high": z_high,
                    })
        else:
            if (
                highs[i] < lows[i - 2]
                and (lows[i - 2] - highs[i]) >= min_gap
                and (closes[i - 1] < opens[i - 1] or closes[i] < opens[i])
            ):
                z_low = round(float(highs[i]), 2)
                z_high = round(float(lows[i - 2]), 2)
                invalidated = any(
                    closes[k] > z_high + atr * 0.25
                    for k in range(i + 1, max(i + 1, n - 3))
                )
                if not invalidated:
                    fvgs.append({
                        "kind": "FVG",
                        "bias": bias,
                        "idx": i - 2,
                        "time": idx_labels[i - 2],
                        "low": z_low,
                        "high": z_high,
                    })

    # Order Blocks (last opposite candle before impulsive displacement; relax threshold if none at 0.5*ATR)
    for disp_mult in (0.5, 0.3):
        if obs:
            break
        for i in range(scan_start, max(scan_start, scan_end)):
            if i + 1 > scan_end:
                break
            o_i, h_i, l_i, c_i = opens[i], highs[i], lows[i], closes[i]
            if bias == "BULLISH":
                if c_i < o_i:
                    nxt_close = max(closes[i + 1], closes[min(i + 2, scan_end)])
                    if nxt_close > h_i and (nxt_close - c_i) >= atr * disp_mult:
                        z_low = round(float(l_i), 2)
                        z_high = round(float(h_i), 2)
                        invalidated = any(
                            closes[k] < z_low - atr * 0.25
                            for k in range(i + 2, max(i + 2, n - 3))
                        )
                        if not invalidated:
                            obs.append({
                                "kind": "OB",
                                "bias": bias,
                                "idx": i,
                                "time": idx_labels[i],
                                "low": z_low,
                                "high": z_high,
                            })
            else:
                if c_i > o_i:
                    nxt_close = min(closes[i + 1], closes[min(i + 2, scan_end)])
                    if nxt_close < l_i and (c_i - nxt_close) >= atr * disp_mult:
                        z_low = round(float(l_i), 2)
                        z_high = round(float(h_i), 2)
                        invalidated = any(
                            closes[k] > z_high + atr * 0.25
                            for k in range(i + 2, max(i + 2, n - 3))
                        )
                        if not invalidated:
                            obs.append({
                                "kind": "OB",
                                "bias": bias,
                                "idx": i,
                                "time": idx_labels[i],
                                "low": z_low,
                                "high": z_high,
                            })

    # Keep the freshest/most relevant OBs (closest to origin/latest displacement)
    return obs[-3:], fvgs[-3:]


def build_poi_zones(
    obs: list[dict],
    fvgs: list[dict],
    eq_levels: list[dict],
    atr: float,
    bias: str,
) -> list[dict]:
    """
    Merge OB + FVG confluence zones into High-Probability POIs and tag liquidity overlaps.
    """
    zones: list[dict] = []
    used_obs: set[int] = set()
    used_fvgs: set[int] = set()
    tol = max(atr * 0.25, 1e-6)

    for oi, ob in enumerate(obs):
        for fi, fvg in enumerate(fvgs):
            # Overlapping or directly adjacent OB + FVG
            if max(ob["low"], fvg["low"]) <= min(ob["high"], fvg["high"]) + tol:
                used_obs.add(oi)
                used_fvgs.add(fi)
                z_low = round(min(ob["low"], fvg["low"]), 2)
                z_high = round(max(ob["high"], fvg["high"]), 2)
                has_liq = any((z_low - tol) <= eq["price"] <= (z_high + tol) for eq in eq_levels)
                lbl = "⭐ High-Prob POI (OB+FVG+Liq)" if has_liq else "⭐ High-Prob POI (OB+FVG)"
                zones.append({
                    "zone_type": "OB+FVG",
                    "bias": bias,
                    "is_high_prob": True,
                    "has_liquidity": has_liq,
                    "idx": min(ob["idx"], fvg["idx"]),
                    "time": ob["time"] if ob["idx"] <= fvg["idx"] else fvg["time"],
                    "low": z_low,
                    "high": z_high,
                    "label": lbl,
                })
                break

    for oi, ob in enumerate(obs):
        if oi not in used_obs:
            has_liq = any((ob["low"] - tol) <= eq["price"] <= (ob["high"] + tol) for eq in eq_levels)
            zones.append({
                "zone_type": "OB",
                "bias": bias,
                "is_high_prob": has_liq,
                "has_liquidity": has_liq,
                "idx": ob["idx"],
                "time": ob["time"],
                "low": ob["low"],
                "high": ob["high"],
                "label": f"{'Bullish' if bias == 'BULLISH' else 'Bearish'} OB" + (" + Liq" if has_liq else ""),
            })

    for fi, fvg in enumerate(fvgs):
        if fi not in used_fvgs:
            has_liq = any((fvg["low"] - tol) <= eq["price"] <= (fvg["high"] + tol) for eq in eq_levels)
            zones.append({
                "zone_type": "FVG",
                "bias": bias,
                "is_high_prob": has_liq,
                "has_liquidity": has_liq,
                "idx": fvg["idx"],
                "time": fvg["time"],
                "low": fvg["low"],
                "high": fvg["high"],
                "label": f"{'Bullish' if bias == 'BULLISH' else 'Bearish'} FVG" + (" + Liq" if has_liq else ""),
            })

    # Prioritize High-Probability POIs first, then recency, cap at 3 clean zones on chart
    zones.sort(key=lambda z: (z["is_high_prob"], z["has_liquidity"], z["idx"]), reverse=True)
    return zones[:3]


def _check_1m_choch(
    df_1m_raw: pd.DataFrame | None,
    since_time: object,
    bias: str,
) -> bool:
    """Optional 1m Change of Character (CHoCH) check after sweep timestamp."""
    if df_1m_raw is None or df_1m_raw.empty or len(df_1m_raw) < 10:
        return False
    df_1m = normalize_ohlcv(df_1m_raw, to_ist=True)
    if df_1m.empty:
        return False

    try:
        recent_1m = df_1m[df_1m.index >= since_time]
    except Exception:
        recent_1m = df_1m.tail(15)

    if len(recent_1m) < 4:
        return False

    shs, sls = _detect_swings(df_1m.tail(40), left=2, right=1)
    last_c = float(recent_1m["Close"].iloc[-1])
    if bias == "BULLISH" and shs:
        prior_sh = [s for s in shs if s["time"] <= since_time] or shs[:-1]
        if prior_sh and last_c > prior_sh[-1]["price"]:
            return True
    if bias == "BEARISH" and sls:
        prior_sl = [s for s in sls if s["time"] <= since_time] or sls[:-1]
        if prior_sl and last_c < prior_sl[-1]["price"]:
            return True
    return False


def _detect_liquidity_sweep_and_confirmation(
    df: pd.DataFrame,
    poi_zones: list[dict],
    structure: dict,
    bias: str,
    atr: float,
    leg_end_idx: int,
    df_1m_raw: pd.DataFrame | None = None,
    sweep_lookback: int = 8,
) -> dict | None:
    """
    Step 4: Detect wick liquidity sweep of prior swing/POI level + opposite confirmation close.
    """
    n = len(df)
    if n < 5 or not poi_zones:
        return None

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    idx_labels = list(df.index)

    # Scan recent bars after the impulse leg peak (or after POI formation when peak is at latest bar)
    if leg_end_idx < n - 1:
        base_start = max(1, leg_end_idx + 1, n - sweep_lookback)
    else:
        base_start = max(1, n - sweep_lookback)

    swings = structure["swing_lows"] if bias == "BULLISH" else structure["swing_highs"]
    eq_pools = structure["eql"] if bias == "BULLISH" else structure["eqh"]

    for poi in poi_zones:
        start_scan = max(base_start, int(poi.get("idx", 0)) + 2)
        if start_scan >= n:
            continue
        # Candidate sweep levels: POI boundary plus any nearby swing low/high or EQL/EQH
        tol = max(atr * 0.8, (poi["high"] - poi["low"]) * 0.5)
        if bias == "BULLISH":
            cand_levels = [poi["low"], poi["high"]]
            for s in swings:
                if s["idx"] < start_scan and (poi["low"] - tol) <= s["price"] <= (poi["high"] + tol):
                    cand_levels.append(s["price"])
            for eq in eq_pools:
                if (poi["low"] - tol) <= eq["price"] <= (poi["high"] + tol):
                    cand_levels.append(eq["price"])
        else:
            cand_levels = [poi["high"], poi["low"]]
            for s in swings:
                if s["idx"] < start_scan and (poi["low"] - tol) <= s["price"] <= (poi["high"] + tol):
                    cand_levels.append(s["price"])
            for eq in eq_pools:
                if (poi["low"] - tol) <= eq["price"] <= (poi["high"] + tol):
                    cand_levels.append(eq["price"])

        for s_idx in range(start_scan, n):
            o_s, h_s, l_s, c_s = opens[s_idx], highs[s_idx], lows[s_idx], closes[s_idx]

            if bias == "BULLISH":
                # Must reach POI region
                if l_s > poi["high"] + atr * 0.2:
                    continue
                swept_levels = [lv for lv in cand_levels if l_s < lv]
                if not swept_levels:
                    continue
                sweep_level = max(swept_levels)  # Nearest swept liquidity level

                # Confirmation Case A: Same candle closes strongly bullish back above sweep_level
                rng_s = max(h_s - l_s, 1e-9)
                lower_wick = min(o_s, c_s) - l_s
                if c_s > o_s and c_s > sweep_level and (lower_wick / rng_s >= 0.35 or c_s >= (l_s + 0.55 * rng_s)):
                    # Make sure SL hasn't already broken after s_idx
                    if any(closes[k] < l_s - atr * 0.15 for k in range(s_idx + 1, n)):
                        continue
                    return {
                        "poi": poi,
                        "sweep_idx": s_idx,
                        "sweep_time": idx_labels[s_idx],
                        "sweep_price": round(float(l_s), 2),
                        "sweep_level": round(float(sweep_level), 2),
                        "confirm_idx": s_idx,
                        "confirm_time": idx_labels[s_idx],
                        "confirm_price": round(float(c_s), 2),
                        "choch_1m": _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias),
                        "reason": f"{sweep_level:,.2f} खाली Liquidity Sweep (Wick {l_s:,.2f}) + Bullish Rejection Close",
                    }

                # Confirmation Case B: Next 1-2 candles close bullish back above sweep_level & sweep candle body
                for c_idx in range(s_idx + 1, min(n, s_idx + 3)):
                    if c_s >= l_s and closes[c_idx] > opens[c_idx] and closes[c_idx] > sweep_level:
                        if closes[c_idx] > max(o_s, c_s) or _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias):
                            if any(closes[k] < l_s - atr * 0.15 for k in range(c_idx + 1, n)):
                                continue
                            return {
                                "poi": poi,
                                "sweep_idx": s_idx,
                                "sweep_time": idx_labels[s_idx],
                                "sweep_price": round(float(l_s), 2),
                                "sweep_level": round(float(sweep_level), 2),
                                "confirm_idx": c_idx,
                                "confirm_time": idx_labels[c_idx],
                                "confirm_price": round(float(closes[c_idx]), 2),
                                "choch_1m": _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias),
                                "reason": f"{sweep_level:,.2f} खाली Liquidity Sweep + पुढील Bullish Confirmation Candle",
                            }

            else:
                if h_s < poi["low"] - atr * 0.2:
                    continue
                swept_levels = [lv for lv in cand_levels if h_s > lv]
                if not swept_levels:
                    continue
                sweep_level = min(swept_levels)

                rng_s = max(h_s - l_s, 1e-9)
                upper_wick = h_s - max(o_s, c_s)
                if c_s < o_s and c_s < sweep_level and (upper_wick / rng_s >= 0.35 or c_s <= (h_s - 0.55 * rng_s)):
                    if any(closes[k] > h_s + atr * 0.15 for k in range(s_idx + 1, n)):
                        continue
                    return {
                        "poi": poi,
                        "sweep_idx": s_idx,
                        "sweep_time": idx_labels[s_idx],
                        "sweep_price": round(float(h_s), 2),
                        "sweep_level": round(float(sweep_level), 2),
                        "confirm_idx": s_idx,
                        "confirm_time": idx_labels[s_idx],
                        "confirm_price": round(float(c_s), 2),
                        "choch_1m": _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias),
                        "reason": f"{sweep_level:,.2f} वर Liquidity Sweep (Wick {h_s:,.2f}) + Bearish Rejection Close",
                    }

                for c_idx in range(s_idx + 1, min(n, s_idx + 3)):
                    if c_s <= h_s and closes[c_idx] < opens[c_idx] and closes[c_idx] < sweep_level:
                        if closes[c_idx] < min(o_s, c_s) or _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias):
                            if any(closes[k] > h_s + atr * 0.15 for k in range(c_idx + 1, n)):
                                continue
                            return {
                                "poi": poi,
                                "sweep_idx": s_idx,
                                "sweep_time": idx_labels[s_idx],
                                "sweep_price": round(float(h_s), 2),
                                "sweep_level": round(float(sweep_level), 2),
                                "confirm_idx": c_idx,
                                "confirm_time": idx_labels[c_idx],
                                "confirm_price": round(float(closes[c_idx]), 2),
                                "choch_1m": _check_1m_choch(df_1m_raw, idx_labels[s_idx], bias),
                                "reason": f"{sweep_level:,.2f} वर Liquidity Sweep + पुढील Bearish Confirmation Candle",
                            }

    return None


def _compute_trade_management(
    sweep: dict,
    structure: dict,
    bias: str,
    atr: float,
) -> dict:
    """
    Step 5: Compute Sweep SL, 1:2 & 1:3 partial booking levels (50% + Break-Even),
    and Next Swing / Equal Highs-Lows liquidity pool target.
    """
    entry = float(sweep["confirm_price"])
    sweep_ext = float(sweep["sweep_price"])
    sl_buffer = max(atr * 0.15, entry * 0.0005)

    if bias == "BULLISH":
        sl = round(min(sweep_ext, entry - atr * 0.25) - sl_buffer, 2)
        risk = max(entry - sl, entry * 0.001)
        rr_1_2 = round(entry + 2.0 * risk, 2)
        rr_1_3 = round(entry + 3.0 * risk, 2)

        # Target: Equal Highs (EQH) or next Swing High >= 1.5R above entry
        min_t = entry + 1.5 * risk
        eq_cands = sorted(eq["price"] for eq in structure.get("eqh", []) if eq["price"] >= min_t)
        sh_cands = sorted(s["price"] for s in structure.get("swing_highs", []) if s["price"] >= min_t)
        if eq_cands:
            target = round(eq_cands[0], 2)
            target_label = "Equal Highs (Liquidity Pool)"
        elif sh_cands:
            target = round(sh_cands[-1], 2)
            target_label = "Next Swing High"
        else:
            target = rr_1_3
            target_label = "1:3 Liquidity Target"
        side = "BUY"
    else:
        sl = round(max(sweep_ext, entry + atr * 0.25) + sl_buffer, 2)
        risk = max(sl - entry, entry * 0.001)
        rr_1_2 = round(entry - 2.0 * risk, 2)
        rr_1_3 = round(entry - 3.0 * risk, 2)

        max_t = entry - 1.5 * risk
        eq_cands = sorted((eq["price"] for eq in structure.get("eql", []) if eq["price"] <= max_t), reverse=True)
        sl_cands = sorted((s["price"] for s in structure.get("swing_lows", []) if s["price"] <= max_t), reverse=True)
        if eq_cands:
            target = round(eq_cands[0], 2)
            target_label = "Equal Lows (Liquidity Pool)"
        elif sl_cands:
            target = round(sl_cands[-1], 2)
            target_label = "Next Swing Low"
        else:
            target = rr_1_3
            target_label = "1:3 Liquidity Target"
        side = "SELL"

    return {
        "side": side,
        "entry": round(entry, 2),
        "sl": sl,
        "risk": round(risk, 2),
        "rr_1_2": rr_1_2,
        "rr_1_3": rr_1_3,
        "break_even": round(entry, 2),
        "target": target,
        "target_label": target_label,
        "management_rule": (
            f"1:2 ({rr_1_2:,.2f}) किंवा 1:3 ({rr_1_3:,.2f}) वर 50% Quantity Book करा "
            f"आणि SL Break-Even ({entry:,.2f}) वर हलवा."
        ),
    }


def _extract_poi_zones_for_df(
    df: pd.DataFrame,
    structure: dict,
    bias: str,
) -> tuple[list[dict], int, int, dict | None]:
    """Extract active POI zones (OB + FVG + Origin fallback) and impulse leg metadata for a DataFrame."""
    if df.empty or len(df) < 5 or bias not in {"BULLISH", "BEARISH"}:
        return [], 0, max(0, len(df) - 1), None

    atr = float(structure.get("atr") or 1.0)
    eq_for_poi = structure.get("eql", []) if bias == "BULLISH" else structure.get("eqh", [])
    poi_zones: list[dict] = []
    leg_start, leg_end, active_bos = _find_impulse_leg(df, structure, bias)

    for cand_start, cand_end, cand_bos in _find_impulse_legs(df, structure, bias):
        obs, fvgs = detect_order_blocks_and_fvg(df, cand_start, cand_end, bias, atr)
        cand_pois = build_poi_zones(obs, fvgs, eq_for_poi, atr, bias)
        if cand_pois:
            poi_zones = cand_pois
            leg_start, leg_end, active_bos = cand_start, cand_end, cand_bos
            break

    if not poi_zones and len(df) >= 5 and 0 <= leg_start < len(df):
        closes_arr = df["Close"].to_numpy(dtype=float)
        z_low = round(float(df["Low"].iloc[leg_start]), 2)
        z_high = round(float(df["High"].iloc[leg_start]), 2)
        invalidated = (
            any(closes_arr[k] < z_low - atr * 0.25 for k in range(leg_start + 1, max(leg_start + 1, len(df) - 3)))
            if bias == "BULLISH"
            else any(closes_arr[k] > z_high + atr * 0.25 for k in range(leg_start + 1, max(leg_start + 1, len(df) - 3)))
        )
        if not invalidated and z_high > z_low:
            poi_zones = [{
                "zone_type": "OB",
                "bias": bias,
                "is_high_prob": False,
                "has_liquidity": False,
                "idx": leg_start,
                "time": df.index[leg_start],
                "low": z_low,
                "high": z_high,
                "label": f"{'Bullish' if bias == 'BULLISH' else 'Bearish'} Origin POI",
            }]

    if active_bos is None and structure.get("bos_events"):
        active_bos = structure["bos_events"][-1]

    return poi_zones, leg_start, leg_end, active_bos


def _has_invalid_pullback_choch(
    df: pd.DataFrame,
    structure: dict,
    atr: float,
) -> tuple[bool, str]:
    """
    Detect if the latest structure break / CHoCH occurred on an Invalid Pullback swing
    (a swing formed without breaking the opposite extreme of the main high/low candle).
    """
    bos_events = structure.get("bos_events") or []
    if not bos_events or len(df) < 5:
        return False, ""

    last_bos = bos_events[-1]
    n = len(df)
    b_idx = int(last_bos.get("idx", -1))
    if b_idx < max(0, n - 12):
        return False, ""

    # Only flag CHoCH (or counter-move) breaks formed on unvalidated internal pullbacks
    if not last_bos.get("is_choch"):
        return False, ""

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    sw_idx = int(last_bos.get("broken_swing_idx", -1))
    origin_idx = int(last_bos.get("origin_swing_idx", 0))
    if sw_idx <= 0 or sw_idx >= b_idx:
        return False, ""

    if last_bos["bias"] == "BEARISH":
        # Bearish CHoCH broke a swing low (sw_idx). Check peak high candle before sw_idx.
        win_start = max(0, min(origin_idx, sw_idx) - 5)
        seg_highs = highs[win_start : sw_idx + 1]
        if len(seg_highs) == 0:
            return False, ""
        max_h = float(np.max(seg_highs))
        tight_tol = max(atr * 0.04, max_h * 0.0002)
        eq_peaks = [win_start + j for j, h in enumerate(seg_highs) if h >= max_h - tight_tol]
        peak_idx = max(eq_peaks)
        if peak_idx >= sw_idx:
            return False, ""
        ref_low = float(lows[peak_idx])
        broke_before_break = any(lows[k] < ref_low - 1e-9 for k in range(peak_idx + 1, b_idx))
        if not broke_before_break:
            return True, (
                f"CHoCH ↓ ({last_bos['broken_level']:,.2f}) हा मुख्य High कँडलचा Low ({ref_low:,.2f}) "
                "ब्रेक न होताच (Invalid Pullback वर) झाला आहे"
            )
    else:
        # Bullish CHoCH broke a swing high (sw_idx). Check trough low candle before sw_idx.
        win_start = max(0, min(origin_idx, sw_idx) - 5)
        seg_lows = lows[win_start : sw_idx + 1]
        if len(seg_lows) == 0:
            return False, ""
        min_l = float(np.min(seg_lows))
        tight_tol = max(atr * 0.04, min_l * 0.0002)
        eq_troughs = [win_start + j for j, l in enumerate(seg_lows) if l <= min_l + tight_tol]
        trough_idx = max(eq_troughs)
        if trough_idx >= sw_idx:
            return False, ""
        ref_high = float(highs[trough_idx])
        broke_before_break = any(highs[k] > ref_high + 1e-9 for k in range(trough_idx + 1, b_idx))
        if not broke_before_break:
            return True, (
                f"CHoCH ↑ ({last_bos['broken_level']:,.2f}) हा मुख्य Low कँडलचा High ({ref_high:,.2f}) "
                "ब्रेक न होताच (Invalid Pullback वर) झाला आहे"
            )

    return False, ""


def analyze_pullback_validity(
    df_raw: pd.DataFrame,
    structure: dict | None = None,
    bias: str | None = None,
) -> dict:
    """
    Evaluate Valid vs Invalid Pullback + Fake CHoCH Trap Risk:
    - Uptrend: Valid Pullback ONLY when a subsequent candle breaks the Low of the highest-high candle
      (or the LAST candle in case of EQH). Inside bars, pin bars, or pullback candles alone do not validate it.
    - Downtrend: Valid Pullback ONLY when a subsequent candle breaks the High of the lowest-low candle
      (or the LAST candle in case of EQL).
    - If a structure break / CHoCH or internal break occurs without breaking that main candle's low/high,
      mark Invalid Pullback + trap_risk = True ("Invalid Pullback Trap Risk").
    """
    df = normalize_ohlcv(df_raw, to_ist=True)
    if df.empty or len(df) < 4:
        return {
            "trend": "NEUTRAL",
            "validity": "NONE",
            "label": "डेटा अपुरा",
            "trap_risk": False,
            "trap_label": "",
            "trap_reason": "",
            "ref_idx": None,
            "ref_time": None,
            "ref_high": None,
            "ref_low": None,
            "break_level": None,
            "is_eq_level": False,
            "detail": "Pullback तपासण्यासाठी पुरेशा कँडल्स नाहीत",
        }

    if structure is None:
        structure = analyze_timeframe_structure(df, swing_left=2, swing_right=2)

    bos_events = structure.get("bos_events") or []
    if bias in {"BULLISH", "BEARISH"}:
        eff_bias = bias
    elif structure.get("trend") in {"BULLISH", "BEARISH"}:
        eff_bias = str(structure["trend"])
    elif bos_events:
        eff_bias = str(bos_events[-1]["bias"])
    else:
        eff_bias = "BULLISH" if float(df["Close"].iloc[-1]) >= float(df["Close"].iloc[0]) else "BEARISH"

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    idx_labels = list(df.index)
    n = len(df)
    atr = float(structure.get("atr") or max(float(closes[-1]) * 0.002, 1.0))

    choch_trap, choch_trap_reason = _has_invalid_pullback_choch(df, structure, atr)

    if eff_bias == "BULLISH":
        bull_bos = [b for b in bos_events if b["bias"] == "BULLISH"]
        sls = structure.get("swing_lows") or []
        if bull_bos:
            origin = int(bull_bos[-1].get("origin_swing_idx", 0))
        elif sls:
            origin = sls[-1]["idx"] if sls[-1]["idx"] < n - 2 else (sls[-2]["idx"] if len(sls) >= 2 else 0)
        else:
            origin = 0
        search_start = max(0, min(origin, n - 1), n - 35)

        max_h = float(np.max(highs[search_start:n]))
        tight_tol = max(atr * 0.04, max_h * 0.0002)
        eq_cands = [i for i in range(search_start, n) if highs[i] >= max_h - tight_tol]
        for eq in structure.get("eqh", []):
            eq_idx = int(eq.get("last_idx", -1))
            if search_start <= eq_idx < n and abs(float(eq["price"]) - max_h) <= max(atr * 0.25, max_h * 0.0008):
                eq_cands.append(eq_idx)

        ref_idx = max(eq_cands)
        is_eq = len(set(eq_cands)) >= 2
        ref_low = round(float(lows[ref_idx]), 2)
        ref_high = round(float(highs[ref_idx]), 2)
        eq_note = " (EQH शेवटची कँडल)" if is_eq else ""

        if ref_idx >= n - 1:
            validity = "NONE"
            label = "Pullback नाही (Peak)"
            trap_risk = choch_trap
            trap_reason = choch_trap_reason
            detail = f"सध्याच्या High कँडलचा ({ref_high:,.2f}) Low {ref_low:,.2f}{eq_note} अद्याप टेस्ट झालेला नाही"
        elif any(lows[k] < ref_low - 1e-9 for k in range(ref_idx + 1, n)):
            validity = "VALID"
            label = "Valid Pullback"
            trap_risk = choch_trap
            trap_reason = choch_trap_reason
            detail = f"High कँडलचा ({ref_high:,.2f}) Low {ref_low:,.2f}{eq_note} वैधरित्या ब्रेक झाला आहे"
        else:
            validity = "INVALID"
            label = "Invalid Pullback"
            internal_break = any(
                lows[k] < lows[j] - 1e-9
                for k in range(ref_idx + 2, n)
                for j in range(ref_idx + 1, k)
            )
            post_bos = any(int(b.get("idx", -1)) > ref_idx for b in bos_events)
            post_sw_break = any(
                sw["idx"] > ref_idx and float(sw["price"]) >= ref_low - 1e-9 and any(closes[k] < float(sw["price"]) for k in range(sw["idx"] + 1, n))
                for sw in (structure.get("swing_lows") or [])
            )
            trap_risk = bool(choch_trap or internal_break or post_bos or post_sw_break)
            trap_reason = choch_trap_reason or (
                f"मुख्य High कँडलचा Low ({ref_low:,.2f}{eq_note}) ब्रेक न होताच खालचा Structure Break / CHoCH दिसत आहे"
                if trap_risk
                else ""
            )
            detail = (
                f"Inside/Pin/Pullback कँडल्सनी मुख्य High कँडलचा Low {ref_low:,.2f}{eq_note} ब्रेक केलेला नाही"
            )

        return {
            "trend": "UP",
            "validity": validity,
            "label": label,
            "trap_risk": trap_risk,
            "trap_label": "Invalid Pullback Trap Risk" if trap_risk else "",
            "trap_reason": trap_reason,
            "ref_idx": ref_idx,
            "ref_time": idx_labels[ref_idx],
            "ref_high": ref_high,
            "ref_low": ref_low,
            "break_level": ref_low,
            "is_eq_level": is_eq,
            "detail": detail,
        }

    # BEARISH (Downtrend pullback)
    bear_bos = [b for b in bos_events if b["bias"] == "BEARISH"]
    shs = structure.get("swing_highs") or []
    if bear_bos:
        origin = int(bear_bos[-1].get("origin_swing_idx", 0))
    elif shs:
        origin = shs[-1]["idx"] if shs[-1]["idx"] < n - 2 else (shs[-2]["idx"] if len(shs) >= 2 else 0)
    else:
        origin = 0
    search_start = max(0, min(origin, n - 1), n - 35)

    min_l = float(np.min(lows[search_start:n]))
    tight_tol = max(atr * 0.04, min_l * 0.0002)
    eq_cands = [i for i in range(search_start, n) if lows[i] <= min_l + tight_tol]
    for eq in structure.get("eql", []):
        eq_idx = int(eq.get("last_idx", -1))
        if search_start <= eq_idx < n and abs(float(eq["price"]) - min_l) <= max(atr * 0.25, min_l * 0.0008):
            eq_cands.append(eq_idx)

    ref_idx = max(eq_cands)
    is_eq = len(set(eq_cands)) >= 2
    ref_high = round(float(highs[ref_idx]), 2)
    ref_low = round(float(lows[ref_idx]), 2)
    eq_note = " (EQL शेवटची कँडल)" if is_eq else ""

    if ref_idx >= n - 1:
        validity = "NONE"
        label = "Pullback नाही (Bottom)"
        trap_risk = choch_trap
        trap_reason = choch_trap_reason
        detail = f"सध्याच्या Low कँडलचा ({ref_low:,.2f}) High {ref_high:,.2f}{eq_note} अद्याप टेस्ट झालेला नाही"
    elif any(highs[k] > ref_high + 1e-9 for k in range(ref_idx + 1, n)):
        validity = "VALID"
        label = "Valid Pullback"
        trap_risk = choch_trap
        trap_reason = choch_trap_reason
        detail = f"Low कँडलचा ({ref_low:,.2f}) High {ref_high:,.2f}{eq_note} वैधरित्या ब्रेक झाला आहे"
    else:
        validity = "INVALID"
        label = "Invalid Pullback"
        internal_break = any(
            highs[k] > highs[j] + 1e-9
            for k in range(ref_idx + 2, n)
            for j in range(ref_idx + 1, k)
        )
        post_bos = any(int(b.get("idx", -1)) > ref_idx for b in bos_events)
        post_sw_break = any(
            sw["idx"] > ref_idx and float(sw["price"]) <= ref_high + 1e-9 and any(closes[k] > float(sw["price"]) for k in range(sw["idx"] + 1, n))
            for sw in (structure.get("swing_highs") or [])
        )
        trap_risk = bool(choch_trap or internal_break or post_bos or post_sw_break)
        trap_reason = choch_trap_reason or (
            f"मुख्य Low कँडलचा High ({ref_high:,.2f}{eq_note}) ब्रेक न होताच वरचा Structure Break / CHoCH दिसत आहे"
            if trap_risk
            else ""
        )
        detail = (
            f"Inside/Pin/Pullback कँडल्सनी मुख्य Low कँडलचा High {ref_high:,.2f}{eq_note} ब्रेक केलेला नाही"
        )

    return {
        "trend": "DOWN",
        "validity": validity,
        "label": label,
        "trap_risk": trap_risk,
        "trap_label": "Invalid Pullback Trap Risk" if trap_risk else "",
        "trap_reason": trap_reason,
        "ref_idx": ref_idx,
        "ref_time": idx_labels[ref_idx],
        "ref_high": ref_high,
        "ref_low": ref_low,
        "break_level": ref_high,
        "is_eq_level": is_eq,
        "detail": detail,
    }


def analyze_liquidity_scalping(
    df_chart_raw: pd.DataFrame,
    df_5m_raw: pd.DataFrame,
    df_15m_raw: pd.DataFrame,
    df_1m_raw: pd.DataFrame | None = None,
    max_bars: int = 240,
    timeframe: str = "5m",
) -> dict:
    """
    Run the complete 5-Step SMC Liquidity Scalping analysis for live chart overlays.
    Supports '1m', '5m', and '15m' (including '15min'/'FIFTEEN_MINUTE' aliases) and handles shorter datasets safely.
    Returns status, MTF alignment, BOS/Swing structure, POI zones, Sweep, Trade Management levels,
    Pullback validity / Fake CHoCH Trap Risk, and dedicated 15m/5m views.
    """
    tf_norm = _normalize_timeframe(timeframe)
    df_chart = normalize_ohlcv(df_chart_raw, to_ist=True)
    if not df_chart.empty:
        df_chart = df_chart.tail(max(60, int(max_bars))).copy()

    # Step 1: Multi-Timeframe Alignment (15m + 5m)
    df_5m_norm = normalize_ohlcv(df_5m_raw, to_ist=True)
    df_15m_norm = normalize_ohlcv(df_15m_raw, to_ist=True)

    s15 = analyze_timeframe_structure(df_15m_norm, swing_left=2, swing_right=2)
    s5 = analyze_timeframe_structure(df_5m_norm, swing_left=2, swing_right=2)

    pb_15m = analyze_pullback_validity(df_15m_norm, s15)
    pb_5m = analyze_pullback_validity(df_5m_norm, s5)

    t15 = s15["trend"]
    t5 = s5["trend"]
    strict_aligned = t15 in {"BULLISH", "BEARISH"} and t5 in {"BULLISH", "BEARISH"} and t15 == t5
    aligned = strict_aligned
    bias = t15 if aligned else "CONFLICT"
    alignment_status = "15m + 5m Aligned" if strict_aligned else "15m vs 5m Mixed — WAIT"

    if aligned:
        mtf_reason = f"15m ({t15}) आणि 5m ({t5}) दोन्ही एकाच दिशेला Align आहेत"
    elif tf_norm == "15m" and len(df_5m_norm) < 5 and t15 in {"BULLISH", "BEARISH"}:
        aligned = True
        bias = t15
        mtf_reason = f"15m ({t15}) स्पष्ट ट्रेंडवर विश्लेषण (5m बॅच डेटा उपलब्ध नाही)"
    elif tf_norm == "5m" and len(df_15m_norm) < 5 and t5 in {"BULLISH", "BEARISH"}:
        aligned = True
        bias = t5
        mtf_reason = f"5m ({t5}) स्पष्ट ट्रेंडवर विश्लेषण (15m बॅच डेटा उपलब्ध नाही)"
    elif t15 == "NEUTRAL" or t5 == "NEUTRAL":
        mtf_reason = f"15m: {t15} | 5m: {t5} — दोन्ही timeframes वर स्पष्ट ट्रेंड नाही (NO TRADE / WAIT)"
    else:
        mtf_reason = f"15m ({t15}) व 5m ({t5}) विरुद्ध दिशेला आहेत — Conflict असल्यामुळे NO TRADE / WAIT"

    mtf = {
        "trend_15m": t15,
        "trend_5m": t5,
        "reason_15m": s15["reason"],
        "reason_5m": s5["reason"],
        "aligned": aligned,
        "strict_aligned": strict_aligned,
        "alignment_status": alignment_status,
        "bias": bias,
        "reason": mtf_reason,
        "timeframe": tf_norm,
    }

    # Dedicated 15m context (main liquidity EQH/EQL, POI OB+FVG, pullback context)
    bias_15m = t15 if t15 in {"BULLISH", "BEARISH"} else (s15["bos_events"][-1]["bias"] if s15.get("bos_events") else None)
    poi_15m, _, _, _ = _extract_poi_zones_for_df(df_15m_norm, s15, bias_15m) if bias_15m else ([], 0, 0, None)
    view_15m = {
        "trend": t15,
        "reason": s15["reason"],
        "eqh": s15.get("eqh", []),
        "eql": s15.get("eql", []),
        "swing_highs": s15.get("swing_highs", []),
        "swing_lows": s15.get("swing_lows", []),
        "poi_zones": poi_15m,
        "pullback": pb_15m,
        "has_data": len(df_15m_norm) >= 5,
    }

    # Dedicated 5m context (sweep + confirmation candle + pullback trap check)
    bias_5m = (
        bias if bias in {"BULLISH", "BEARISH"}
        else (t5 if t5 in {"BULLISH", "BEARISH"} else (s5["bos_events"][-1]["bias"] if s5.get("bos_events") else None))
    )
    poi_5m, _, leg_end_5m, _ = _extract_poi_zones_for_df(df_5m_norm, s5, bias_5m) if bias_5m else ([], 0, 0, None)
    sweep_5m = None
    if bias_5m in {"BULLISH", "BEARISH"} and len(df_5m_norm) >= 5:
        sweep_5m = _detect_liquidity_sweep_and_confirmation(
            df=df_5m_norm,
            poi_zones=poi_5m or poi_15m,
            structure=s5,
            bias=bias_5m,
            atr=float(s5.get("atr") or 1.0),
            leg_end_idx=leg_end_5m,
            df_1m_raw=df_1m_raw,
            sweep_lookback=8,
        )
    trap_5m = bool(pb_5m.get("trap_risk")) or (bool(sweep_5m) and pb_5m.get("validity") == "INVALID")
    if trap_5m and not pb_5m.get("trap_risk"):
        pb_5m = {
            **pb_5m,
            "trap_risk": True,
            "trap_label": "Invalid Pullback Trap Risk",
            "trap_reason": "5m वर Sweep/Confirmation हे Invalid Pullback वर दिसत आहे — Fake CHoCH Trap धोका",
        }
    view_5m = {
        "trend": t5,
        "reason": s5["reason"],
        "poi_zones": poi_5m,
        "sweep": sweep_5m,
        "pullback": pb_5m,
        "trap_risk": trap_5m,
        "has_data": len(df_5m_norm) >= 5,
    }

    if df_chart.empty:
        return {
            "status": "NO_TRADE_CONFLICT",
            "status_label": "NO TRADE / WAIT (डेटा नाही)",
            "status_color": "red",
            "mtf": mtf,
            "structure": {"swing_highs": [], "swing_lows": [], "eqh": [], "eql": [], "bos_events": [], "atr": 0.0},
            "poi_zones": [],
            "sweep": None,
            "setup": None,
            "active_bos": None,
            "pullback": pb_5m if tf_norm == "5m" else pb_15m,
            "view_15m": view_15m,
            "view_5m": view_5m,
            "steps": [],
        }

    chart_struct = analyze_timeframe_structure(df_chart, swing_left=2, swing_right=2)
    atr = float(chart_struct["atr"] or 1.0)
    ltp = sf(df_chart["Close"].iloc[-1])
    latest_bos = chart_struct["bos_events"][-1] if chart_struct.get("bos_events") else None
    chart_pb = (
        pb_15m if tf_norm == "15m" and len(df_15m_norm) >= 5
        else (pb_5m if tf_norm == "5m" and len(df_5m_norm) >= 5
        else analyze_pullback_validity(df_chart, chart_struct, bias=bias if bias in {"BULLISH", "BEARISH"} else None))
    )

    if not aligned:
        steps = [
            {"step": "1. MTF Alignment", "state": "blocked", "detail": mtf_reason},
            {"step": "2. POI (OB + FVG)", "state": "blocked", "detail": "MTF Conflict मुळे Setup वैध नाही"},
            {"step": "3. Wait / Alert", "state": "waiting", "detail": "15m आणि 5m एकाच दिशेला येण्याची वाट पहा"},
            {"step": "4. Sweep + Confirm", "state": "waiting", "detail": "थांबलेले"},
            {"step": "5. Target & Mgmt", "state": "waiting", "detail": "थांबलेले"},
        ]
        return {
            "status": "NO_TRADE_CONFLICT",
            "status_label": "NO TRADE / WAIT (15m व 5m Conflict)",
            "status_color": "red",
            "mtf": mtf,
            "structure": chart_struct,
            "poi_zones": [],
            "sweep": None,
            "setup": None,
            "active_bos": latest_bos,
            "pullback": chart_pb,
            "view_15m": view_15m,
            "view_5m": view_5m,
            "steps": steps,
        }

    # Step 2: POI Zones (Order Block + FVG) across primary & prior BOS impulse legs
    poi_zones, leg_start, leg_end, active_bos = _extract_poi_zones_for_df(df_chart, chart_struct, bias)

    if active_bos is None:
        active_bos = latest_bos

    if not poi_zones:
        steps = [
            {"step": "1. MTF Alignment", "state": "done", "detail": mtf_reason},
            {"step": "2. POI (OB + FVG)", "state": "waiting", "detail": "सध्याच्या BOS रेंजमध्ये ताजा unmitigated OB/FVG सापडला नाही"},
            {"step": "3. Wait / Alert", "state": "waiting", "detail": "नवीन Order Block / FVG तयार होण्याची वाट पहा"},
            {"step": "4. Sweep + Confirm", "state": "waiting", "detail": "प्रलंबित"},
            {"step": "5. Target & Mgmt", "state": "waiting", "detail": "प्रलंबित"},
        ]
        return {
            "status": "WAIT_NO_POI",
            "status_label": f"WAIT ({bias} Align — POI तयार होत आहे)",
            "status_color": "yellow",
            "mtf": mtf,
            "structure": chart_struct,
            "poi_zones": [],
            "sweep": None,
            "setup": None,
            "active_bos": active_bos,
            "pullback": chart_pb,
            "view_15m": view_15m,
            "view_5m": view_5m,
            "steps": steps,
        }

    high_prob_count = sum(1 for z in poi_zones if z["is_high_prob"])
    poi_summary = (
        f"{len(poi_zones)} POI Zone(s) मार्क"
        + (f" ({high_prob_count} High-Prob OB+FVG)" if high_prob_count else "")
    )

    # Step 4: Liquidity Sweep + Confirmation
    sweep = _detect_liquidity_sweep_and_confirmation(
        df=df_chart,
        poi_zones=poi_zones,
        structure=chart_struct,
        bias=bias,
        atr=atr,
        leg_end_idx=leg_end,
        df_1m_raw=df_1m_raw,
        sweep_lookback=10 if tf_norm == "15m" else 8,
    )

    # Check Trap Risk: Structure break / CHoCH / Sweep on an Invalid Pullback
    is_trap_risk = bool(chart_pb.get("trap_risk")) or (
        sweep is not None and chart_pb.get("validity") == "INVALID"
    )
    if is_trap_risk:
        trap_reason = chart_pb.get("trap_reason") or (
            "Structure break / CHoCH हा Invalid Pullback वर दिसत आहे — Fake CHoCH Trap धोका"
        )
        chart_pb = {
            **chart_pb,
            "trap_risk": True,
            "trap_label": "Invalid Pullback Trap Risk",
            "trap_reason": trap_reason,
        }
        steps = [
            {"step": "1. MTF Alignment", "state": "done", "detail": mtf_reason},
            {"step": "2. POI (OB + FVG)", "state": "done", "detail": poi_summary},
            {"step": "3. Pullback Trap Check", "state": "blocked", "detail": f"⚠️ Invalid Pullback Trap Risk — {trap_reason}"},
            {"step": "4. Sweep + Confirm", "state": "blocked", "detail": "WAIT / Caution — मुख्य High/Low कँडल ब्रेक होईपर्यंत थांबा"},
            {"step": "5. Target & Mgmt", "state": "waiting", "detail": "वैध Pullback नंतरच ट्रेड घ्या"},
        ]
        return {
            "status": "TRAP_RISK_WAIT",
            "status_label": "⚠️ Invalid Pullback Trap Risk — WAIT / Caution",
            "status_color": "orange",
            "mtf": mtf,
            "structure": chart_struct,
            "poi_zones": poi_zones,
            "sweep": sweep,
            "setup": None,
            "active_bos": active_bos,
            "pullback": chart_pb,
            "view_15m": view_15m,
            "view_5m": view_5m,
            "steps": steps,
        }

    if sweep is not None:
        # Step 5: Target & Trade Management
        setup = _compute_trade_management(sweep, chart_struct, bias, atr)
        is_buy = setup["side"] == "BUY"
        choch_txt = " + 1m CHoCH" if sweep.get("choch_1m") else ""
        steps = [
            {"step": "1. MTF Alignment", "state": "done", "detail": mtf_reason},
            {"step": "2. POI (OB + FVG)", "state": "done", "detail": f"{sweep['poi']['label']} [{sweep['poi']['low']:,.2f}–{sweep['poi']['high']:,.2f}]"},
            {"step": "3. Wait / Alert", "state": "done", "detail": f"किंमत POI झोनमध्ये आली ({chart_pb.get('label', 'Valid Pullback')})"},
            {"step": "4. Sweep + Confirm", "state": "done", "detail": f"{sweep['reason']}{choch_txt} | SL: {setup['sl']:,.2f}"},
            {"step": "5. Target & Mgmt", "state": "done", "detail": f"Target: {setup['target']:,.2f} ({setup['target_label']}) | {setup['management_rule']}"},
        ]
        return {
            "status": "SIGNAL_BUY" if is_buy else "SIGNAL_SELL",
            "status_label": f"{'🟢 BUY ENTRY (Bullish Sweep)' if is_buy else '🔴 SELL ENTRY (Bearish Sweep)'}",
            "status_color": "green" if is_buy else "red",
            "mtf": mtf,
            "structure": chart_struct,
            "poi_zones": poi_zones,
            "sweep": sweep,
            "setup": setup,
            "active_bos": active_bos,
            "pullback": chart_pb,
            "view_15m": view_15m,
            "view_5m": view_5m,
            "steps": steps,
        }

    # Step 3: Wait State — Check proximity to nearest POI zone
    in_or_near_poi = False
    nearest_dist = float("inf")
    nearest_poi = poi_zones[0]
    for z in poi_zones:
        if z["low"] <= ltp <= z["high"]:
            dist = 0.0
        elif ltp < z["low"]:
            dist = z["low"] - ltp
        else:
            dist = ltp - z["high"]
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_poi = z

    near_thresh = max(atr * 0.6, ltp * 0.002)
    if nearest_dist <= near_thresh:
        in_or_near_poi = True

    if in_or_near_poi:
        status = "NEAR_POI_ALERT"
        status_label = f"🔔 ALERT: किंमत POI जवळ/आत ({nearest_poi['low']:,.2f}–{nearest_poi['high']:,.2f}) — Sweep ची वाट पहा"
        status_color = "blue"
        wait_detail = "किंमत POI झोन जवळ आली आहे — Liquidity Sweep व Confirmation कँडलची वाट पहा"
    else:
        status = "WAITING_FOR_POI"
        status_label = f"⏳ WAIT: {bias} Aligned — किंमत POI ({nearest_poi['low']:,.2f}–{nearest_poi['high']:,.2f}) पर्यंत येण्याची वाट पहा"
        status_color = "yellow"
        wait_detail = f"POI पासून अंतर: {nearest_dist:,.2f} — झोनपर्यंत येईपर्यंत एंट्री घेऊ नका"

    steps = [
        {"step": "1. MTF Alignment", "state": "done", "detail": mtf_reason},
        {"step": "2. POI (OB + FVG)", "state": "done", "detail": poi_summary},
        {"step": "3. Wait / Alert", "state": "active" if in_or_near_poi else "waiting", "detail": wait_detail},
        {"step": "4. Sweep + Confirm", "state": "waiting", "detail": "Liquidity Sweep (Wick) + Opposite Confirmation Close प्रलंबित"},
        {"step": "5. Target & Mgmt", "state": "waiting", "detail": "एंट्रीनंतर पुढील Swing/Equal Highs Target व 1:2 / 1:3 वर 50% Book + BE"},
    ]
    return {
        "status": status,
        "status_label": status_label,
        "status_color": status_color,
        "mtf": mtf,
        "structure": chart_struct,
        "poi_zones": poi_zones,
        "sweep": None,
        "setup": None,
        "active_bos": active_bos,
        "pullback": chart_pb,
        "view_15m": view_15m,
        "view_5m": view_5m,
        "steps": steps,
    }


def _pick_nearest_above_below(
    levels: list[float],
    ref_price: float,
) -> tuple[float | None, float | None]:
    """Return nearest level strictly above and strictly below ref_price (with latest fallback)."""
    above = sorted(v for v in levels if v > ref_price)
    below = sorted((v for v in levels if v < ref_price), reverse=True)
    return (above[0] if above else None), (below[0] if below else None)


def summarize_live_chart_levels(
    smc_analysis: dict | None,
    ltp: float,
    prefix: str = "",
) -> dict:
    """
    Build a compact, purely live-chart analytical summary for the top chart HUD strip:
    1) Liquidity (EQH/EQL/Sweep/BSL/SSL),
    2) Active POI Level (OB + FVG),
    3) Action (BUY CALL / BUY PUT / WAIT) & potential Buy trigger level,
    4) Exit / Target level (next liquidity/swing or 1:2 RR) + compact SL reference.
    Zero hardcoded levels and zero paper-trade/order side effects.
    """
    if not smc_analysis:
        return {
            "liquidity_text": "—",
            "liquidity_sub": "Liquidity SMC बंद आहे",
            "poi_text": "—",
            "poi_sub": "POI विश्लेषण प्रलंबित",
            "action_label": "WAIT",
            "action_tone": "wait",
            "buy_text": "—",
            "buy_sub": "SMC टॉगल चालू करा",
            "exit_text": "—",
            "exit_sub": "Target / SL उपलब्ध नाही",
            "alignment_status": "15m vs 5m Mixed — WAIT",
            "alignment_ok": False,
            "trap_risk": False,
            "pullback_label": "",
        }

    struct = smc_analysis.get("structure") or {}
    poi_zones = smc_analysis.get("poi_zones") or []
    sweep = smc_analysis.get("sweep")
    setup = smc_analysis.get("setup")
    mtf = smc_analysis.get("mtf") or {}
    pullback = smc_analysis.get("pullback") or {}
    atr = float(struct.get("atr") or max(ltp * 0.002, 1.0))

    strict_aligned = bool(mtf.get("strict_aligned")) if "strict_aligned" in mtf else (
        mtf.get("trend_15m") in {"BULLISH", "BEARISH"}
        and mtf.get("trend_15m") == mtf.get("trend_5m")
    )
    alignment_status = str(
        mtf.get("alignment_status")
        or ("15m + 5m Aligned" if strict_aligned else "15m vs 5m Mixed — WAIT")
    )
    has_trap_risk = bool(pullback.get("trap_risk")) or smc_analysis.get("status") == "TRAP_RISK_WAIT"

    eqh_prices = [float(x["price"]) for x in (struct.get("eqh") or [])]
    eql_prices = [float(x["price"]) for x in (struct.get("eql") or [])]
    sh_prices = [float(x["price"]) for x in (struct.get("swing_highs") or [])]
    sl_prices = [float(x["price"]) for x in (struct.get("swing_lows") or [])]

    bsl_pool, _ = _pick_nearest_above_below(eqh_prices, ltp)
    _, ssl_pool = _pick_nearest_above_below(eql_prices, ltp)
    bsl_swing, _ = _pick_nearest_above_below(sh_prices, ltp)
    _, ssl_swing = _pick_nearest_above_below(sl_prices, ltp)

    bsl_val = bsl_pool if bsl_pool is not None else (bsl_swing if bsl_swing is not None else (sh_prices[-1] if sh_prices else None))
    ssl_val = ssl_pool if ssl_pool is not None else (ssl_swing if ssl_swing is not None else (sl_prices[-1] if sl_prices else None))
    bsl_tag = "EQH" if bsl_pool is not None else "BSL"
    ssl_tag = "EQL" if ssl_pool is not None else "SSL"

    # 1. Liquidity Summary
    if sweep:
        liquidity_text = f"Sweep {prefix}{sweep['sweep_level']:,.2f}"
        extra = f"{bsl_tag} {prefix}{bsl_val:,.2f}" if (bsl_val and sweep["sweep_level"] != bsl_val) else (
            f"{ssl_tag} {prefix}{ssl_val:,.2f}" if ssl_val else "Liquidity Grabbed"
        )
        liquidity_sub = f"Wick {prefix}{sweep['sweep_price']:,.2f} | {extra}"
    elif bsl_val is not None and ssl_val is not None:
        liquidity_text = f"{bsl_tag} {prefix}{bsl_val:,.2f}"
        liquidity_sub = f"{ssl_tag} {prefix}{ssl_val:,.2f}"
    elif bsl_val is not None:
        liquidity_text = f"{bsl_tag} {prefix}{bsl_val:,.2f}"
        liquidity_sub = "वरची Liquidity पातळी"
    elif ssl_val is not None:
        liquidity_text = f"{ssl_tag} {prefix}{ssl_val:,.2f}"
        liquidity_sub = "खालची Liquidity पातळी"
    else:
        liquidity_text = "स्कॅन चालू..."
        liquidity_sub = "स्पष्ट EQH/EQL तयार होत आहे"

    # 2. Active POI Level
    active_poi = (sweep or {}).get("poi")
    if active_poi is None and poi_zones:
        active_poi = min(
            poi_zones,
            key=lambda z: (
                0.0 if z["low"] <= ltp <= z["high"] else min(abs(ltp - z["low"]), abs(ltp - z["high"])),
                not z.get("is_high_prob", False),
            ),
        )

    if active_poi is not None:
        poi_text = f"{prefix}{active_poi['low']:,.2f} – {prefix}{active_poi['high']:,.2f}"
        poi_sub = str(active_poi.get("label") or active_poi.get("zone_type") or "POI Zone")
    else:
        poi_text = "स्पष्ट झोन नाही"
        poi_sub = (
            "15m/5m Conflict — प्रतीक्षा करा"
            if smc_analysis.get("status") == "NO_TRADE_CONFLICT"
            else "नवीन OB + FVG तयार होत आहे"
        )

    # 3 & 4. Action & Buy + Exit / Target (with small SL ref)
    if has_trap_risk:
        action_label = "WAIT / Caution"
        action_tone = "caution"
        buy_text = "Invalid Pullback Trap Risk"
        brk_lvl = pullback.get("break_level")
        if brk_lvl:
            buy_sub = f"सावधान: {prefix}{float(brk_lvl):,.2f} ब्रेक व कन्फर्म Close पर्यंत WAIT"
        else:
            buy_sub = str(
                pullback.get("trap_reason")
                or "Structure Break/CHoCH हा Invalid Pullback वर आहे — एंट्री टाळा"
            )[:68]
        if bsl_val is not None and ssl_val is not None:
            exit_text = f"{prefix}{bsl_val:,.2f} / {prefix}{ssl_val:,.2f}"
            exit_sub = (
                f"वैध Pullback ({prefix}{float(brk_lvl):,.2f}) + Sweep नंतर SL/Target"
                if brk_lvl
                else "वरील BSL / खालील SSL (Caution)"
            )
        else:
            exit_text = "—"
            exit_sub = "वैध Pullback प्रलंबित"
    elif setup:
        is_buy = setup["side"] == "BUY"
        action_label = "BUY CALL" if is_buy else "BUY PUT"
        action_tone = "bull" if is_buy else "bear"
        buy_text = f"{prefix}{setup['entry']:,.2f}"
        buy_sub = "Sweep + Confirm पूर्ण (Live)"
        exit_text = f"{prefix}{setup['target']:,.2f}"
        exit_sub = f"1:2: {prefix}{setup['rr_1_2']:,.2f} | SL: {prefix}{setup['sl']:,.2f}"
    elif active_poi is not None and mtf.get("bias") in {"BULLISH", "BEARISH"}:
        bias = mtf["bias"]
        action_label = "WAIT"
        action_tone = "wait"
        if bias == "BULLISH":
            proj_buy = float(active_poi["high"])
            proj_sl = round(float(active_poi["low"]) - max(atr * 0.25, proj_buy * 0.0005), 2)
            proj_risk = max(proj_buy - proj_sl, proj_buy * 0.001)
            proj_1_2 = round(proj_buy + 2.0 * proj_risk, 2)
            cand_targets = sorted(v for v in (eqh_prices + sh_prices) if v >= proj_buy + 1.5 * proj_risk)
            proj_target = round(cand_targets[0], 2) if cand_targets else proj_1_2
            sw_ref = (
                ssl_val
                if (ssl_val is not None and active_poi["low"] - atr * 0.5 <= ssl_val <= active_poi["high"] + atr * 0.5)
                else float(active_poi["low"])
            )
            buy_text = "कन्फर्मेशन प्रलंबित"
            buy_sub = f"संभाव्य CALL ~{prefix}{proj_buy:,.2f} | {prefix}{sw_ref:,.2f} खाली Sweep + Bullish Close पहा"
        else:
            proj_buy = float(active_poi["low"])
            proj_sl = round(float(active_poi["high"]) + max(atr * 0.25, proj_buy * 0.0005), 2)
            proj_risk = max(proj_sl - proj_buy, proj_buy * 0.001)
            proj_1_2 = round(proj_buy - 2.0 * proj_risk, 2)
            cand_targets = sorted((v for v in (eql_prices + sl_prices) if v <= proj_buy - 1.5 * proj_risk), reverse=True)
            proj_target = round(cand_targets[0], 2) if cand_targets else proj_1_2
            sw_ref = (
                bsl_val
                if (bsl_val is not None and active_poi["low"] - atr * 0.5 <= bsl_val <= active_poi["high"] + atr * 0.5)
                else float(active_poi["high"])
            )
            buy_text = "कन्फर्मेशन प्रलंबित"
            buy_sub = f"संभाव्य PUT ~{prefix}{proj_buy:,.2f} | {prefix}{sw_ref:,.2f} वर Sweep + Bearish Close पहा"

        exit_text = f"{prefix}{proj_target:,.2f}"
        exit_sub = f"1:2: {prefix}{proj_1_2:,.2f} | SL: {prefix}{proj_sl:,.2f} (Confirm नंतर)"
    else:
        action_label = "WAIT"
        action_tone = "wait"
        buy_text = "सेटअप प्रतिक्षेत"
        if smc_analysis.get("status") == "NO_TRADE_CONFLICT":
            if bsl_val is not None and ssl_val is not None:
                buy_sub = f"Mixed — {prefix}{bsl_val:,.2f} वर / {prefix}{ssl_val:,.2f} खाली Sweep+Close पहा"
            else:
                buy_sub = "15m + 5m एकाच दिशेला Close होईपर्यंत WAIT"
        elif mtf.get("bias") == "BULLISH" and ssl_val is not None:
            buy_sub = f"POI व {prefix}{ssl_val:,.2f} जवळ Sweep + Bullish Close पहा"
        elif mtf.get("bias") == "BEARISH" and bsl_val is not None:
            buy_sub = f"POI व {prefix}{bsl_val:,.2f} जवळ Sweep + Bearish Close पहा"
        else:
            buy_sub = "नवीन POI जवळ Sweep + Confirm Close प्रतीक्षेत"

        if bsl_val is not None and ssl_val is not None:
            exit_text = f"{prefix}{bsl_val:,.2f} / {prefix}{ssl_val:,.2f}"
            exit_sub = (
                f"संभाव्य Target: {bsl_tag} / {ssl_tag} (15m+5m Align नंतर)"
                if smc_analysis.get("status") == "NO_TRADE_CONFLICT"
                else "Confirm Close नंतर Sweep SL व Next Liquidity Target"
            )
        else:
            exit_text = "—"
            exit_sub = "Align व Sweep नंतरच SL/Target"

    return {
        "liquidity_text": liquidity_text,
        "liquidity_sub": liquidity_sub,
        "poi_text": poi_text,
        "poi_sub": poi_sub,
        "action_label": action_label,
        "action_tone": action_tone,
        "buy_text": buy_text,
        "buy_sub": buy_sub,
        "exit_text": exit_text,
        "exit_sub": exit_sub,
        "alignment_status": alignment_status,
        "alignment_ok": strict_aligned,
        "trap_risk": has_trap_risk,
        "pullback_label": str(pullback.get("label") or ""),
    }


def format_smc_telegram_message(
    instrument_name: str,
    timeframe: str,
    ltp: float,
    hud_levels: dict,
    prefix: str = "",
) -> str:
    """
    Format the live SMC chart analysis (Liquidity, POI, Alignment, Pullback, BUY CALL/PUT @ live level, Exit & SL)
    in crisp Marathi for direct Telegram alerts.
    """
    act = str(hud_levels.get("action_label") or "WAIT")
    liq_t = str(hud_levels.get("liquidity_text") or "—")
    liq_s = str(hud_levels.get("liquidity_sub") or "")
    poi_t = str(hud_levels.get("poi_text") or "—")
    buy_t = str(hud_levels.get("buy_text") or "—")
    buy_s = str(hud_levels.get("buy_sub") or "")
    exit_t = str(hud_levels.get("exit_text") or "—")
    exit_s = str(hud_levels.get("exit_sub") or "")
    align_t = str(hud_levels.get("alignment_status") or "")
    pb_lbl = str(hud_levels.get("pullback_label") or "")
    trap_risk = bool(hud_levels.get("trap_risk"))

    mtf_line = f"🧭 MTF: {align_t}\n" if align_t else ""
    pb_status = "⚠️ Invalid Pullback Trap Risk" if trap_risk else pb_lbl
    pb_line = f"🔄 Pullback: {pb_status}\n" if pb_status else ""

    header = (
        f"⚡ Navjyot Terminal • Navjyot Garad\n"
        f"📌 {instrument_name} ({timeframe}) | भाव: {prefix}{ltp:,.2f}\n"
        f"{mtf_line}"
        f"{pb_line}"
        f"💧 Liquidity: {liq_t}" + (f" ({liq_s})" if liq_s else "") + "\n"
        f"📦 POI झोन: {poi_t}"
    )

    if act in {"BUY CALL", "BUY PUT"} and not trap_risk:
        big_sym = "🟢🟢🟢" if act == "BUY CALL" else "🔴🔴🔴"
        return (
            f"{big_sym}  {act} @ {buy_t}  {big_sym}\n\n"
            f"{header}\n\n"
            f"🏁 Exit (Target): {exit_t}\n"
            f"🛑 {exit_s}\n"
            f"ℹ️ 1:2 ला 50% बुक करा व SL Break-Even वर आणा."
        )

    banner = (
        "⚠️  सावधान: Invalid Pullback Trap Risk (WAIT / Caution)  ⚠️"
        if trap_risk
        else "⏳  प्रतीक्षा करा (WAIT)  ⏳"
    )
    return (
        f"{banner}\n\n"
        f"{header}\n\n"
        f"🔎 {buy_s}\n"
        f"🏁 संभाव्य Exit: {exit_t} ({exit_s})"
    )
