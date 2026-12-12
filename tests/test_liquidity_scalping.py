"""Unit tests for the 5-step SMC Liquidity Scalping detector and ECharts overlays."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from angel_client import resolve_angel_interval  # noqa: E402
from charts import build_candlestick_echarts  # noqa: E402
from liquidity_scalping import (  # noqa: E402
    analyze_liquidity_scalping,
    analyze_pullback_validity,
    analyze_timeframe_structure,
    format_smc_telegram_message,
    summarize_live_chart_levels,
)
from trading_engine import IST  # noqa: E402


def _build_ohlc(bars: list[tuple[float, float, float, float]], freq: str = "5min") -> pd.DataFrame:
    start = pd.Timestamp("2026-12-03 09:15:00", tz=IST)
    idx = [start + pd.Timedelta(freq) * i for i in range(len(bars))]
    rows = [
        {"Open": o, "High": h, "Low": l, "Close": c, "Volume": 20000.0}
        for o, h, l, c in bars
    ]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="Datetime"))


def _bullish_trend_bars(count: int = 36, base: float = 100.0) -> list[tuple[float, float, float, float]]:
    """Construct clean Higher-High / Higher-Low zig-zag bars."""
    pattern = [0.0, 2.0, 4.0, 6.0, 4.5, 3.0, 5.0, 7.5, 10.0, 8.0, 6.5, 9.0]
    bars = []
    offset = 0.0
    for i in range(count):
        p = pattern[i % len(pattern)] + offset
        if i > 0 and i % len(pattern) == 0:
            offset += 6.0
            p = pattern[0] + offset
        o = p - 0.5
        c = p + 0.5
        bars.append((o, max(o, c) + 0.8, min(o, c) - 0.8, c))
    return bars


def _bearish_trend_bars(count: int = 36, base: float = 200.0) -> list[tuple[float, float, float, float]]:
    """Construct clean Lower-High / Lower-Low zig-zag bars."""
    pattern = [0.0, -2.0, -4.0, -6.0, -4.5, -3.0, -5.0, -7.5, -10.0, -8.0, -6.5, -9.0]
    bars = []
    offset = 0.0
    for i in range(count):
        p = base + pattern[i % len(pattern)] + offset
        if i > 0 and i % len(pattern) == 0:
            offset -= 6.0
            p = base + pattern[0] + offset
        o = p + 0.5
        c = p - 0.5
        bars.append((o, max(o, c) + 0.8, min(o, c) - 0.8, c))
    return bars


def _bullish_smc_setup_bars(with_sweep: bool = True) -> list[tuple[float, float, float, float]]:
    """
    Create a crisp bullish SMC leg:
    - Early swing high around 110, swing low around 102
    - Bearish OB candle -> strong bullish FVG displacement -> BOS above 110 -> post-BOS high 120
    - Pullback into OB+FVG zone (~104-106)
    - Optional liquidity sweep below 104 followed by strong bullish confirmation close
    """
    bars = [
        # Build prior swing high (110) and swing low (102)
        (101.0, 103.0, 100.5, 102.5),
        (102.5, 106.0, 102.0, 105.5),
        (105.5, 110.0, 105.0, 109.0),  # Swing high ~110
        (109.0, 109.5, 106.0, 106.5),
        (106.5, 107.0, 103.5, 104.0),
        (104.0, 105.0, 102.0, 103.0),  # Swing low ~102
        (103.0, 105.5, 102.8, 105.0),
        (105.0, 108.0, 104.5, 107.5),
        (107.5, 108.0, 105.0, 105.5),
        (105.5, 106.2, 103.8, 104.2),  # Higher low ~103.8
        # Impulse leg: Bearish OB candle -> strong bullish FVG + BOS above 110
        (105.2, 105.8, 103.8, 104.1),  # Bearish OB [103.8, 105.8]
        (104.2, 109.5, 104.0, 109.2),  # Strong bullish displacement
        (109.2, 114.5, 107.2, 114.0),  # FVG gap [105.8, 107.2] + BOS above 110!
        (114.0, 118.0, 113.5, 117.5),
        (117.5, 120.5, 117.0, 119.8),  # Post-BOS Swing High ~120.5
        (119.8, 120.0, 116.5, 117.0),
        (117.0, 117.5, 114.0, 114.5),
        (114.5, 115.0, 111.5, 112.0),
        (112.0, 112.5, 109.0, 109.5),
    ]
    if with_sweep:
        bars.extend([
            (109.5, 109.8, 106.0, 106.2),  # Approaching POI
            (106.2, 106.5, 103.2, 104.6),  # Liquidity Sweep wick below 103.8 OB low, closed back inside
            (104.6, 108.8, 104.4, 108.4),  # Bullish opposite confirmation candle close!
        ])
    else:
        bars.extend([
            (109.5, 110.2, 108.8, 109.6),  # Still waiting above POI
        ])
    return bars


class TestLiquidityScalping(unittest.TestCase):
    def test_mtf_conflict_blocks_trade(self):
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(_bearish_trend_bars(30), freq="5min")

        res = analyze_liquidity_scalping(df_5m, df_5m, df_15m)
        self.assertFalse(res["mtf"]["aligned"])
        self.assertEqual(res["status"], "NO_TRADE_CONFLICT")
        self.assertEqual(res["poi_zones"], [])
        self.assertIsNone(res["setup"])

    def test_wait_state_when_price_above_poi(self):
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=False), freq="5min")

        # Confirm 5m structure is bullish
        s5 = analyze_timeframe_structure(df_5m)
        self.assertEqual(s5["trend"], "BULLISH")

        res = analyze_liquidity_scalping(df_5m, df_5m, df_15m)
        self.assertTrue(res["mtf"]["aligned"])
        self.assertGreaterEqual(len(res["poi_zones"]), 1)
        self.assertTrue(any(z["is_high_prob"] for z in res["poi_zones"]))
        self.assertEqual(res["status"], "WAITING_FOR_POI")
        self.assertIsNone(res["setup"])

    def test_bullish_sweep_confirmation_and_chart_overlay(self):
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="5min")

        res = analyze_liquidity_scalping(df_5m, df_5m, df_15m)
        self.assertTrue(res["mtf"]["aligned"])
        self.assertEqual(res["status"], "SIGNAL_BUY")
        self.assertIsNotNone(res["sweep"])
        setup = res["setup"]
        self.assertIsNotNone(setup)
        self.assertEqual(setup["side"], "BUY")
        self.assertLess(setup["sl"], res["sweep"]["sweep_price"])
        self.assertGreater(setup["rr_1_2"], setup["entry"])
        self.assertGreater(setup["rr_1_3"], setup["rr_1_2"])
        self.assertEqual(setup["break_even"], setup["entry"])
        self.assertGreaterEqual(setup["target"], setup["entry"] + 1.5 * setup["risk"])

        spec, _ = build_candlestick_echarts(df_5m, "Test SMC Chart", smc_analysis=res)
        self.assertIsNotNone(spec)
        # Ensure JSON serializability for st.echarts_chart
        dumped = json.dumps(spec)
        self.assertIn("High-Prob POI", dumped)
        self.assertIn("Sweep", dumped)
        self.assertIn("1:2 (50% + BE)", dumped)

        candle_series = spec["series"][0]
        self.assertGreaterEqual(len(candle_series["markArea"]["data"]), 1)
        mark_line_names = {m["name"] for m in candle_series["markLine"]["data"]}
        self.assertIn("Sweep SL", mark_line_names)
        self.assertIn("1:2 (50% + BE)", mark_line_names)

    def test_bearish_sweep_confirmation(self):
        # Mirror bearish setup: LH/LL + bullish OB before bearish FVG + BOS down + sweep up + bearish confirmation
        bars = [
            (209.0, 210.0, 207.5, 208.0),
            (208.0, 208.5, 204.5, 205.0),
            (205.0, 205.5, 200.0, 201.0),  # Swing low ~200
            (201.0, 204.5, 200.5, 204.0),
            (204.0, 207.0, 203.5, 206.5),
            (206.5, 208.5, 205.5, 207.5),  # Swing high ~208.5
            (207.5, 207.8, 204.5, 205.0),
            (205.0, 205.2, 202.0, 202.5),
            (202.5, 205.5, 202.2, 205.0),
            (205.0, 206.8, 204.2, 206.0),  # Lower high ~206.8
            # Impulse leg down: Bullish OB -> strong bearish FVG + BOS down below 200
            (205.0, 206.5, 204.6, 206.2),  # Bullish OB [204.6, 206.5]
            (206.0, 206.2, 200.8, 201.0),  # Bearish displacement
            (201.0, 202.8, 195.5, 196.0),  # Bearish FVG [202.8, 204.6] + BOS below 200!
            (196.0, 196.5, 192.0, 192.5),
            (192.5, 193.0, 189.5, 190.2),  # Post-BOS Swing Low ~189.5
            (190.2, 194.0, 190.0, 193.5),
            (193.5, 197.0, 193.0, 196.5),
            (196.5, 200.5, 196.0, 200.0),
            (200.0, 204.5, 199.5, 204.0),
            (204.0, 207.2, 203.8, 205.4),  # Liquidity Sweep wick above 206.5 OB high, closed back inside
            (205.4, 205.6, 201.2, 201.6),  # Bearish confirmation close!
        ]
        df_15m = _build_ohlc(_bearish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(bars, freq="5min")

        res = analyze_liquidity_scalping(df_5m, df_5m, df_15m)
        self.assertTrue(res["mtf"]["aligned"])
        self.assertEqual(res["status"], "SIGNAL_SELL")
        self.assertEqual(res["setup"]["side"], "SELL")
        self.assertGreater(res["setup"]["sl"], res["sweep"]["sweep_price"])
        self.assertLess(res["setup"]["rr_1_2"], res["setup"]["entry"])

    def test_near_poi_alert_state(self):
        bars = _bullish_smc_setup_bars(with_sweep=False)
        # Move last bar inside/near the OB+FVG POI (~105.5) without sweeping below 103.8
        bars[-1] = (106.4, 106.6, 105.3, 105.6)
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(bars, freq="5min")

        res = analyze_liquidity_scalping(df_5m, df_5m, df_15m)
        self.assertEqual(res["status"], "NEAR_POI_ALERT")
        self.assertIsNone(res["setup"])

    def test_app_chart_tab_renders_smc_panel(self):
        from streamlit.testing.v1 import AppTest

        df_5m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="5min")
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        idx_d = pd.date_range("2026-01-01", periods=220, freq="B")
        df_daily = pd.DataFrame(
            {"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 102.0, "Volume": 100000.0},
            index=idx_d,
        )

        def fake_batch(tickers, period, interval, to_ist=True):
            if interval == "5m":
                return {t: df_5m.copy() for t in tickers}
            if interval == "15m":
                return {t: df_15m.copy() for t in tickers}
            return {t: df_daily.copy() for t in tickers}

        orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        try:
            with (
                patch("angel_client.get_angel_connection_info", return_value={"configured": False, "package_installed": True, "ready": False, "connected": False, "last_error": ""}),
                patch("angel_client.load_telegram_credentials", return_value={"bot_token": "", "chat_id": ""}),
                patch("data_fetcher.fetch_batch_ohlcv", side_effect=fake_batch),
                patch("data_fetcher.fetch_live_chart_ohlcv", return_value=(df_5m.copy(), "Yahoo Finance")),
                patch("data_fetcher.get_cached_angel_quotes", return_value={}),
                patch("data_fetcher.get_cached_angel_pcr", return_value={}),
                patch("data_fetcher.get_cached_news_pool", return_value=[]),
            ):
                at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=20)
                at.session_state["main_tabs"] = "📈 चार्ट व Backtest"
                at.run()
                self.assertFalse(at.exception, msg=f"AppTest raised exception: {at.exception}")
                self.assertTrue(any("Liquidity Scalping" in m.value for m in at.markdown))
                self.assertTrue(any("15m View" in m.value for m in at.markdown))
                self.assertTrue(any("5m View" in m.value for m in at.markdown))
                self.assertTrue(any("15m हा मुख्य Context" in str(c.value) for c in at.caption))
                self.assertTrue(any("15m + 5m Aligned" in str(getattr(el, "body", "") or getattr(el, "value", "")) for el in list(at.get("html")) + list(at.markdown)))
        finally:
            os.chdir(orig_cwd)

    def test_15m_interval_aliases_and_short_history_overlays(self):
        self.assertEqual(resolve_angel_interval("15m"), "FIFTEEN_MINUTE")
        self.assertEqual(resolve_angel_interval("15min"), "FIFTEEN_MINUTE")
        self.assertEqual(resolve_angel_interval("FIFTEEN_MINUTE"), "FIFTEEN_MINUTE")

        # Short 15m dataset (10 candles) should not crash or silently skip structure/swings
        short_bars = _bullish_trend_bars(10)
        df_short_15m = _build_ohlc(short_bars, freq="15min")
        s15_short = analyze_timeframe_structure(df_short_15m)
        self.assertGreaterEqual(len(s15_short["swing_highs"]), 1)
        self.assertGreaterEqual(len(s15_short["swing_lows"]), 1)
        self.assertGreater(s15_short["atr"], 0.0)

        # Full 15m SMC setup (even if 5m batch data is missing/empty) must plot POI, Sweep, and levels
        df_15m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="15min")
        res = analyze_liquidity_scalping(
            df_chart_raw=df_15m,
            df_5m_raw=pd.DataFrame(),
            df_15m_raw=df_15m,
            timeframe="FIFTEEN_MINUTE",
        )
        self.assertTrue(res["mtf"]["aligned"])
        self.assertEqual(res["mtf"]["timeframe"], "15m")
        self.assertEqual(res["status"], "SIGNAL_BUY")
        self.assertGreaterEqual(len(res["poi_zones"]), 1)
        self.assertIsNotNone(res["sweep"])
        self.assertIsNotNone(res["setup"])

        spec, _ = build_candlestick_echarts(df_15m, "15m SMC Chart", smc_analysis=res)
        self.assertIsNotNone(spec)
        candle_series = spec["series"][0]
        self.assertGreaterEqual(len(candle_series["markArea"]["data"]), 1)
        mark_line_names = {m["name"] for m in candle_series["markLine"]["data"]}
        self.assertIn("Sweep SL", mark_line_names)
        self.assertTrue({"EQH", "BSL"} & mark_line_names)
        self.assertTrue({"EQL", "SSL"} & mark_line_names)

    def test_app_chart_tab_renders_15m_smc_panel(self):
        from streamlit.testing.v1 import AppTest

        df_5m = _build_ohlc(_bullish_trend_bars(30), freq="5min")
        df_15m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="15min")
        idx_d = pd.date_range("2026-01-01", periods=220, freq="B")
        df_daily = pd.DataFrame(
            {"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 102.0, "Volume": 100000.0},
            index=idx_d,
        )

        def fake_batch(tickers, period, interval, to_ist=True):
            if interval == "5m":
                return {t: df_5m.copy() for t in tickers}
            if interval == "15m":
                return {t: df_15m.copy() for t in tickers}
            return {t: df_daily.copy() for t in tickers}

        orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        try:
            with (
                patch("angel_client.get_angel_connection_info", return_value={"configured": False, "package_installed": True, "ready": False, "connected": False, "last_error": ""}),
                patch("angel_client.load_telegram_credentials", return_value={"bot_token": "", "chat_id": ""}),
                patch("data_fetcher.fetch_batch_ohlcv", side_effect=fake_batch),
                patch("data_fetcher.fetch_live_chart_ohlcv", return_value=(df_15m.copy(), "Yahoo Finance")),
                patch("data_fetcher.get_cached_angel_quotes", return_value={}),
                patch("data_fetcher.get_cached_angel_pcr", return_value={}),
                patch("data_fetcher.get_cached_news_pool", return_value=[]),
            ):
                at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=20)
                at.session_state["main_tabs"] = "📈 चार्ट व Backtest"
                at.session_state["chart_tf"] = "15m"
                at.run()
                self.assertFalse(at.exception, msg=f"AppTest raised exception: {at.exception}")
                self.assertTrue(any("Liquidity Scalping" in m.value for m in at.markdown))
                self.assertTrue(any("15m View" in m.value for m in at.markdown))
                self.assertTrue(any("5m View" in m.value for m in at.markdown))
                self.assertTrue(any("15m हा मुख्य Context" in str(c.value) for c in at.caption))
                self.assertTrue(any("15m + 5m Aligned" in str(getattr(el, "body", "") or getattr(el, "value", "")) for el in list(at.get("html")) + list(at.markdown)))
                self.assertTrue(any("15m" in c.value for c in at.markdown))
        finally:
            os.chdir(orig_cwd)

    def test_summarize_live_chart_levels_dynamic_call_put_wait(self):
        # 1) Bullish sweep -> BUY CALL
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m_buy = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="5min")
        res_buy = analyze_liquidity_scalping(df_5m_buy, df_5m_buy, df_15m)
        hud_buy = summarize_live_chart_levels(res_buy, ltp=float(df_5m_buy["Close"].iloc[-1]), prefix="₹")
        self.assertEqual(hud_buy["action_label"], "BUY CALL")
        self.assertEqual(hud_buy["action_tone"], "bull")
        self.assertIn("Sweep", hud_buy["liquidity_text"])
        self.assertIn("₹", hud_buy["poi_text"])
        self.assertIn("SL:", hud_buy["exit_sub"])

        # 2) Wait state above POI -> WAIT with muted pending confirmation & projected trigger in subtext
        df_5m_wait = _build_ohlc(_bullish_smc_setup_bars(with_sweep=False), freq="5min")
        res_wait = analyze_liquidity_scalping(df_5m_wait, df_5m_wait, df_15m)
        hud_wait = summarize_live_chart_levels(res_wait, ltp=float(df_5m_wait["Close"].iloc[-1]))
        self.assertEqual(hud_wait["action_label"], "WAIT")
        self.assertEqual(hud_wait["action_tone"], "wait")
        self.assertEqual(hud_wait["buy_text"], "कन्फर्मेशन प्रलंबित")
        self.assertIn("संभाव्य CALL", hud_wait["buy_sub"])
        self.assertIn("SL:", hud_wait["exit_sub"])

        # Mobile compact chart builder should remain valid JSON and declutter toolbox/pins
        spec_m, _ = build_candlestick_echarts(df_5m_buy, "Mobile SMC", smc_analysis=res_buy, compact_mobile=True)
        self.assertIsNotNone(spec_m)
        self.assertFalse(spec_m["toolbox"]["show"])
        self.assertGreaterEqual(len(spec_m["series"][0]["markArea"]["data"]), 1)

        # Marathi Telegram formatting for BUY CALL, BUY PUT, and WAIT states
        tg_buy = format_smc_telegram_message("NIFTY 50", "15m", float(df_5m_buy["Close"].iloc[-1]), hud_buy)
        self.assertIn("Navjyot Terminal", tg_buy)
        self.assertIn("Navjyot Garad", tg_buy)
        self.assertIn("🟢🟢🟢", tg_buy)
        self.assertIn("BUY CALL @", tg_buy)
        self.assertIn("Liquidity:", tg_buy)
        self.assertIn("Exit (Target):", tg_buy)
        self.assertIn("POI झोन:", tg_buy)

        tg_wait = format_smc_telegram_message("NIFTY 50", "15m", float(df_5m_wait["Close"].iloc[-1]), hud_wait)
        self.assertIn("Navjyot Garad", tg_wait)
        self.assertIn("प्रतीक्षा करा (WAIT", tg_wait)
        self.assertIn("संभाव्य Exit:", tg_wait)

        # 3) Bearish sweep -> BUY PUT
        df_15m_bear = _build_ohlc(_bearish_trend_bars(30), freq="15min")
        bear_bars = [
            (209.0, 210.0, 207.5, 208.0),
            (208.0, 208.5, 204.5, 205.0),
            (205.0, 205.5, 200.0, 201.0),
            (201.0, 204.5, 200.5, 204.0),
            (204.0, 207.0, 203.5, 206.5),
            (206.5, 208.5, 205.5, 207.5),
            (207.5, 207.8, 204.5, 205.0),
            (205.0, 205.2, 202.0, 202.5),
            (202.5, 205.5, 202.2, 205.0),
            (205.0, 206.8, 204.2, 206.0),
            (205.0, 206.5, 204.6, 206.2),
            (206.0, 206.2, 200.8, 201.0),
            (201.0, 202.8, 195.5, 196.0),
            (196.0, 196.5, 192.0, 192.5),
            (192.5, 193.0, 189.5, 190.2),
            (190.2, 194.0, 190.0, 193.5),
            (193.5, 197.0, 193.0, 196.5),
            (196.5, 200.5, 196.0, 200.0),
            (200.0, 204.5, 199.5, 204.0),
            (204.0, 207.2, 203.8, 205.4),
            (205.4, 205.6, 201.2, 201.6),
        ]
        df_5m_bear = _build_ohlc(bear_bars, freq="5min")
        res_sell = analyze_liquidity_scalping(df_5m_bear, df_5m_bear, df_15m_bear)
        hud_sell = summarize_live_chart_levels(res_sell, ltp=float(df_5m_bear["Close"].iloc[-1]))
        self.assertEqual(hud_sell["action_label"], "BUY PUT")
        self.assertEqual(hud_sell["action_tone"], "bear")
        self.assertIn("SL:", hud_sell["exit_sub"])

        tg_put = format_smc_telegram_message("NIFTY 50", "15m", float(df_5m_bear["Close"].iloc[-1]), hud_sell)
        self.assertIn("🔴🔴🔴", tg_put)
        self.assertIn("BUY PUT @", tg_put)

    def test_background_scanner_sends_once_and_respects_market_hours(self):
        import tempfile
        from datetime import datetime
        import background_scanner as bs

        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="5min")
        sent_msgs: list[str] = []

        def fake_fetch(ticker, interval="5m"):
            return (df_5m.copy() if interval == "5m" else df_15m.copy()), "MockFeed"

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_p = Path(tmpdir) / "tg_cache.json"
            with (
                patch.object(bs, "_fetch_uncached", side_effect=fake_fetch),
                patch.object(bs, "load_telegram_credentials", return_value={"bot_token": "tok", "chat_id": "123"}),
                patch.object(bs, "send_telegram_alert", side_effect=lambda m: sent_msgs.append(m) or True),
            ):
                # Closed market hour -> skipped
                closed_dt = datetime(2026, 12, 7, 20, 0, tzinfo=IST)
                res_closed = bs.scan_once(
                    watchlist=(("NIFTY 50", "^NSEI", ""),),
                    timeframes=("5m",),
                    force=False,
                    now_ist=closed_dt,
                    cache_path=cache_p,
                )
                self.assertEqual(res_closed, [])
                self.assertEqual(len(sent_msgs), 0)

                # Live market hour -> sends once, deduplicates second run
                live_dt = datetime(2026, 12, 7, 10, 30, tzinfo=IST)
                res1 = bs.scan_once(
                    watchlist=(("NIFTY 50", "^NSEI", ""),),
                    timeframes=("5m",),
                    force=False,
                    now_ist=live_dt,
                    cache_path=cache_p,
                )
                self.assertEqual(len(res1), 1)
                self.assertTrue(res1[0]["sent"])
                self.assertEqual(len(sent_msgs), 1)
                self.assertIn("Navjyot Garad", sent_msgs[0])
                self.assertIn("BUY CALL @", sent_msgs[0])
                self.assertIn("15m + 5m Aligned", sent_msgs[0])
                self.assertIn("Valid Pullback", sent_msgs[0])

                res2 = bs.scan_once(
                    watchlist=(("NIFTY 50", "^NSEI", ""),),
                    timeframes=("5m",),
                    force=False,
                    now_ist=live_dt,
                    cache_path=cache_p,
                )
                self.assertFalse(res2[0]["sent"])
                self.assertEqual(len(sent_msgs), 1)

                # Trap risk must NOT trigger a background Telegram BUY alert
                trap_5m = _build_ohlc(
                    _bullish_trend_bars(24)
                    + [
                        (121.0, 130.0, 120.0, 129.0),
                        (129.0, 129.5, 123.0, 124.0),
                        (124.0, 127.0, 123.5, 126.0),
                        (126.0, 126.5, 121.5, 122.0),
                    ],
                    freq="5min",
                )
                with patch.object(
                    bs,
                    "_fetch_uncached",
                    side_effect=lambda t, interval="5m": (trap_5m.copy() if interval == "5m" else df_15m.copy(), "MockFeed"),
                ):
                    res_trap = bs.scan_once(
                        watchlist=(("NIFTY 50", "^NSEI", ""),),
                        timeframes=("5m",),
                        force=False,
                        now_ist=live_dt,
                        cache_path=cache_p,
                    )
                    self.assertEqual(len(res_trap), 1)
                    self.assertFalse(res_trap[0]["sent"])
                    self.assertTrue(res_trap[0]["trap_risk"])
                    self.assertEqual(res_trap[0]["action"], "WAIT / Caution")
                    self.assertEqual(len(sent_msgs), 1)

    def test_valid_vs_invalid_pullback_eqh_eql_and_fake_choch_trap(self):
        # 1) Uptrend: Inside bar & Pin bar do NOT validate pullback unless highest-high candle's low breaks
        up_invalid_bars = [
            (100.0, 102.0, 99.5, 101.5),
            (101.5, 105.0, 101.0, 104.5),
            (104.5, 110.0, 104.0, 109.5),  # Highest-high candle: Low = 104.0
            (109.5, 109.8, 106.0, 107.0),  # Inside bar (Low 106.0 >= 104.0)
            (107.0, 109.0, 106.2, 107.2),  # Pin bar staying above 104.0
            (107.2, 108.0, 104.8, 105.0),  # Internal break below 106.0 without breaking 104.0!
        ]
        pb_inv = analyze_pullback_validity(_build_ohlc(up_invalid_bars), bias="BULLISH")
        self.assertEqual(pb_inv["validity"], "INVALID")
        self.assertEqual(pb_inv["label"], "Invalid Pullback")
        self.assertTrue(pb_inv["trap_risk"])
        self.assertEqual(pb_inv["trap_label"], "Invalid Pullback Trap Risk")

        # Breaking 104.0 validates the uptrend pullback
        up_valid_bars = up_invalid_bars + [(105.0, 105.5, 103.5, 104.2)]
        pb_val = analyze_pullback_validity(_build_ohlc(up_valid_bars), bias="BULLISH")
        self.assertEqual(pb_val["validity"], "VALID")
        self.assertEqual(pb_val["label"], "Valid Pullback")

        # 2) Uptrend EQH: check the LAST candle's low (107.0), not the first candle's low (104.0)
        eqh_bars = [
            (100.0, 104.0, 99.5, 103.5),
            (103.5, 110.0, 104.0, 109.5),  # First peak High 110.0, Low 104.0
            (109.5, 109.8, 106.5, 108.0),
            (108.0, 110.0, 107.0, 109.2),  # Last EQH candle High 110.0, Low 107.0
            (109.2, 109.5, 106.4, 107.5),  # Breaks 107.0 (even though > 104.0!) -> Valid Pullback
        ]
        pb_eqh = analyze_pullback_validity(_build_ohlc(eqh_bars), bias="BULLISH")
        self.assertTrue(pb_eqh["is_eq_level"])
        self.assertEqual(pb_eqh["break_level"], 107.0)
        self.assertEqual(pb_eqh["validity"], "VALID")

        # 3) Downtrend + EQL: check LAST candle's high (193.0); breaking above it makes Valid Pullback
        eql_invalid_bars = [
            (200.0, 200.5, 196.0, 196.5),
            (196.5, 196.8, 190.0, 191.0),  # First trough Low 190.0, High 196.8
            (191.0, 194.0, 190.5, 193.0),
            (193.0, 193.2, 190.0, 190.8),  # Last EQL candle Low 190.0, High 193.2
            (190.8, 192.5, 190.4, 192.0),  # Inside bar staying <= 193.2 -> Invalid
        ]
        pb_eql_inv = analyze_pullback_validity(_build_ohlc(eql_invalid_bars), bias="BEARISH")
        self.assertTrue(pb_eql_inv["is_eq_level"])
        self.assertEqual(pb_eql_inv["break_level"], 193.2)
        self.assertEqual(pb_eql_inv["validity"], "INVALID")

        eql_valid_bars = eql_invalid_bars + [(192.0, 193.8, 191.8, 193.5)]
        pb_eql_val = analyze_pullback_validity(_build_ohlc(eql_valid_bars), bias="BEARISH")
        self.assertEqual(pb_eql_val["validity"], "VALID")

        # 4) Trap Risk downgrades HUD Action & Buy to WAIT / Caution
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        # Construct bullish 5m trend that ends with an Invalid Pullback + CHoCH trap
        trap_bars = _bullish_trend_bars(24) + [
            (121.0, 130.0, 120.0, 129.0),  # Peak High 130, Low 120
            (129.0, 129.5, 123.0, 124.0),  # Inside bar (Low 123 >= 120)
            (124.0, 127.0, 123.5, 126.0),  # Pin/bounce
            (126.0, 126.5, 121.5, 122.0),  # Breaks 123.0 without breaking 120.0!
        ]
        df_5m_trap = _build_ohlc(trap_bars, freq="5min")
        res_trap = analyze_liquidity_scalping(df_5m_trap, df_5m_trap, df_15m)
        self.assertTrue(res_trap["pullback"]["trap_risk"])
        self.assertEqual(res_trap["status"], "TRAP_RISK_WAIT")
        self.assertIsNone(res_trap["setup"])
        hud_trap = summarize_live_chart_levels(res_trap, ltp=122.0)
        self.assertEqual(hud_trap["action_label"], "WAIT / Caution")
        self.assertEqual(hud_trap["action_tone"], "caution")
        self.assertIn("Invalid Pullback Trap Risk", hud_trap["buy_text"])

    def test_mtf_15m_5m_views_alignment_and_tooltip_disabled(self):
        # Aligned -> "15m + 5m Aligned"
        df_15m = _build_ohlc(_bullish_trend_bars(30), freq="15min")
        df_5m = _build_ohlc(_bullish_smc_setup_bars(with_sweep=True), freq="5min")
        res_ok = analyze_liquidity_scalping(df_5m, df_5m, df_15m, timeframe="5m")
        self.assertEqual(res_ok["mtf"]["alignment_status"], "15m + 5m Aligned")
        self.assertIn("view_15m", res_ok)
        self.assertIn("view_5m", res_ok)
        self.assertTrue(res_ok["view_15m"]["has_data"])
        self.assertTrue(res_ok["view_5m"]["has_data"])
        self.assertIsNotNone(res_ok["view_5m"]["sweep"])
        hud_ok = summarize_live_chart_levels(res_ok, ltp=float(df_5m["Close"].iloc[-1]))
        self.assertEqual(hud_ok["alignment_status"], "15m + 5m Aligned")
        self.assertTrue(hud_ok["alignment_ok"])

        # Mixed -> "15m vs 5m Mixed — WAIT"
        df_5m_bear = _build_ohlc(_bearish_trend_bars(30), freq="5min")
        res_mix = analyze_liquidity_scalping(df_5m_bear, df_5m_bear, df_15m, timeframe="5m")
        self.assertEqual(res_mix["mtf"]["alignment_status"], "15m vs 5m Mixed — WAIT")
        hud_mix = summarize_live_chart_levels(res_mix, ltp=float(df_5m_bear["Close"].iloc[-1]))
        self.assertEqual(hud_mix["alignment_status"], "15m vs 5m Mixed — WAIT")
        self.assertFalse(hud_mix["alignment_ok"])

        # Chart spec disables floating hover tooltip while keeping axis crosshair + hover_bars
        spec, live_ohlc = build_candlestick_echarts(df_5m, "No Tooltip Chart", smc_analysis=res_ok)
        self.assertFalse(spec["tooltip"]["showContent"])
        self.assertIn("display:none", spec["tooltip"]["extraCssText"])
        self.assertEqual(spec["tooltip"]["axisPointer"]["type"], "cross")
        self.assertFalse(spec["series"][0]["markPoint"]["tooltip"]["show"])
        self.assertEqual(len(live_ohlc["hover_bars"]), len(df_5m))
        for hb in live_ohlc["hover_bars"]:
            self.assertTrue({"t", "o", "h", "l", "c", "e9", "e20", "vw"} <= set(hb.keys()))

        # Chart labels cleanliness: no Inside Bar clutter, <= 2 POI zones with compact label formatter
        mp_names = {mp.get("name") for mp in spec["series"][0]["markPoint"]["data"]}
        self.assertNotIn("Inside Bar", mp_names)
        self.assertLessEqual(len(spec["series"][0]["markArea"]["data"]), 2)

        # WAIT Action & Exit context includes sweep/close guidance
        df_5m_wait = _build_ohlc(_bullish_smc_setup_bars(with_sweep=False), freq="5min")
        res_wait2 = analyze_liquidity_scalping(df_5m_wait, df_5m_wait, df_15m, timeframe="5m")
        hud_wait2 = summarize_live_chart_levels(res_wait2, ltp=float(df_5m_wait["Close"].iloc[-1]))
        self.assertIn("Sweep", hud_wait2["buy_sub"])
        self.assertIn("Close", hud_wait2["buy_sub"])
        self.assertIn("Confirm", hud_wait2["exit_sub"])


if __name__ == "__main__":
    unittest.main()
