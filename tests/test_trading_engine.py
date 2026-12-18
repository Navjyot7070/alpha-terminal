"""Unit tests for trading engine, news engine, paper journal, and Streamlit AppTest."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from news_engine import match_stock_news_fast, score_headline  # noqa: E402
from paper_trades import (  # noqa: E402
    add_paper_trade,
    close_paper_trade,
    delete_paper_trade,
    load_trades,
    summarize_paper_trades,
)
from trading_engine import (  # noqa: E402
    IST,
    analyze_index_intraday,
    analyze_stock_both,
    backtest_intraday_strategy,
    calc_position_sizing,
    get_market_session_status,
    pick_top_diversified,
    select_confirmation_bar,
)


def _make_intraday_df(days: int = 3, bars_per_day: int = 75, trend: float = 0.25) -> pd.DataFrame:
    rows = []
    price = 1000.0
    base_dates = pd.date_range("2026-12-01", periods=days, freq="B", tz=IST)
    for d in base_dates:
        start = d.replace(hour=9, minute=15)
        for i in range(bars_per_day):
            ts = start + pd.Timedelta(minutes=5 * i)
            o = price
            c = price + trend + (0.4 if i % 3 == 0 else -0.05)
            h = max(o, c) + 1.2
            l = min(o, c) - 0.8
            v = 15000 if i > 10 else 10000
            rows.append({"Datetime": ts, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
            price = c
    return pd.DataFrame(rows).set_index("Datetime")


def _make_daily_df(days: int = 220, trend: float = 0.5) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=days, freq="B")
    close = 900.0 + np.arange(days) * trend
    return pd.DataFrame(
        {
            "Open": close - 2.0,
            "High": close + 5.0,
            "Low": close - 5.0,
            "Close": close,
            "Volume": np.full(days, 200000.0),
        },
        index=idx,
    )


class TestAlfaTerminal(unittest.TestCase):
    def test_news_word_boundaries_prevent_false_matches(self):
        pool = [
            {"title": "Nifty falls below 24000 as global cues stay weak", "link": "", "source": "MC", "delta": -2},
            {"title": "Analysts believe half of the result is priced in", "link": "", "source": "ET", "delta": 0},
            {"title": "BEL bags order worth Rs 1200 crore for defence radar", "link": "", "source": "Mint", "delta": 2},
        ]

        score_hal, _, items_hal = match_stock_news_fast("HAL", "HAL.NS", pool)
        self.assertEqual(score_hal, 0)
        self.assertEqual(items_hal, [])

        score_lt, _, items_lt = match_stock_news_fast("L&T", "LT.NS", pool)
        self.assertEqual(score_lt, 0)
        self.assertEqual(items_lt, [])

        score_bel, _, items_bel = match_stock_news_fast("BEL", "BEL.NS", pool)
        self.assertEqual(score_bel, 2)
        self.assertEqual(len(items_bel), 1)
        self.assertIn("BEL bags order", items_bel[0]["title"])

    def test_news_phrase_overrides(self):
        self.assertLess(score_headline("Company net profit falls 18% YoY on weak margin"), 0)
        self.assertGreater(score_headline("Airline narrows loss in Q3 as traffic grows"), 0)
        self.assertGreater(score_headline("No fall in margins expected next quarter"), 0)

    def test_market_session_timing_guard(self):
        s_open = get_market_session_status(datetime(2026, 12, 3, 9, 20, tzinfo=IST))
        self.assertEqual(s_open["phase"], "OPENING_VOLATILITY")
        self.assertFalse(s_open["allow_new_intraday"])

        s_prime = get_market_session_status(datetime(2026, 12, 3, 11, 15, tzinfo=IST))
        self.assertEqual(s_prime["phase"], "PRIME")
        self.assertTrue(s_prime["allow_new_intraday"])

        s_close = get_market_session_status(datetime(2026, 12, 3, 15, 5, tzinfo=IST))
        self.assertEqual(s_close["phase"], "CLOSING_SQUAREOFF")
        self.assertFalse(s_close["allow_new_intraday"])

        s_weekend = get_market_session_status(datetime(2026, 12, 6, 12, 0, tzinfo=IST))
        self.assertEqual(s_weekend["phase"], "CLOSED")

    def test_closed_candle_confirmation_during_live_market(self):
        df = _make_intraday_df(days=1, bars_per_day=30)
        last_ts = df.index[-1]
        live_now = last_ts + pd.Timedelta(minutes=2)
        live_bar, confirm_bar, _, used_prev = select_confirmation_bar(df, now_ist=live_now, interval_mins=5)
        self.assertTrue(used_prev)
        self.assertEqual(confirm_bar.name, df.index[-2])
        self.assertEqual(live_bar.name, df.index[-1])

        after_now = datetime(2026, 12, 3, 16, 0, tzinfo=IST)
        _, confirm_closed, _, used_prev_closed = select_confirmation_bar(df, now_ist=after_now, interval_mins=5)
        self.assertFalse(used_prev_closed)
        self.assertEqual(confirm_closed.name, df.index[-1])

    def test_intraday_and_delivery_analysis_and_sl_cap(self):
        df_5m = _make_intraday_df(days=3, bars_per_day=50, trend=0.45)
        df_15m = df_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        df_daily = _make_daily_df(days=220, trend=0.8)
        nifty_daily = _make_daily_df(days=220, trend=0.2)

        session = get_market_session_status(datetime(2026, 12, 3, 11, 30, tzinfo=IST))
        intra, deliv = analyze_stock_both(
            name="Reliance",
            ticker="RELIANCE.NS",
            sector="ENERGY",
            df_5m_raw=df_5m,
            df_15m_raw=df_15m,
            df_daily_raw=df_daily,
            nifty_daily_raw=nifty_daily,
            market_mood="BULLISH",
            sector_change={"ENERGY": 1.2},
            news_score=2,
            news_text="तेजीचे संकेत (MC)",
            news_items=[],
            session_status=session,
            now_ist=datetime(2026, 12, 3, 16, 0, tzinfo=IST),
        )

        self.assertIn(intra["signal"], {"BUY", "STRONG BUY"})
        self.assertLess(intra["sl"], intra["entry"])
        self.assertLess(intra["entry"], intra["t1"])
        self.assertLess(intra["t1"], intra["t2"])
        sl_pct = (intra["entry"] - intra["sl"]) / intra["entry"]
        self.assertGreaterEqual(sl_pct, 0.002)
        self.assertLessEqual(sl_pct, 0.0155)
        self.assertEqual(deliv["signal"], "BUY")
        self.assertGreaterEqual(deliv["rr_ratio"], 1.5)
        self.assertGreater(deliv["rs_vs_nifty"], 0)

        close_session = get_market_session_status(datetime(2026, 12, 3, 15, 0, tzinfo=IST))
        intra_blocked, _ = analyze_stock_both(
            name="Reliance", ticker="RELIANCE.NS", sector="ENERGY",
            df_5m_raw=df_5m, df_15m_raw=df_15m, df_daily_raw=df_daily,
            nifty_daily_raw=nifty_daily, market_mood="BULLISH",
            sector_change={"ENERGY": 1.2}, news_score=2, news_text="", news_items=[],
            session_status=close_session, now_ist=datetime(2026, 12, 3, 15, 0, tzinfo=IST),
        )
        self.assertEqual(intra_blocked["signal"], "WAIT")

    def test_index_analysis_and_option_strike(self):
        df_5m = _make_intraday_df(days=2, bars_per_day=50, trend=3.5)
        df_15m = df_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        df_daily = _make_daily_df(days=60, trend=5.0)
        session = get_market_session_status(datetime(2026, 12, 3, 11, 30, tzinfo=IST))
        res = analyze_index_intraday(
            "NIFTY 50", df_5m, df_15m, df_daily, vix_val=13.5, session_status=session,
            now_ist=datetime(2026, 12, 3, 16, 0, tzinfo=IST),
        )
        self.assertIn("CALL", res["signal"])
        self.assertIn("CE", res["option_hint"])

    def test_sector_diversification(self):
        df = pd.DataFrame([
            {"name": "SBI", "sector": "BANK", "signal": "STRONG BUY", "score": 9, "confidence": 90},
            {"name": "HDFC Bank", "sector": "BANK", "signal": "STRONG BUY", "score": 8, "confidence": 85},
            {"name": "Infosys", "sector": "IT", "signal": "BUY", "score": 6, "confidence": 80},
            {"name": "Reliance", "sector": "ENERGY", "signal": "BUY", "score": 5, "confidence": 75},
        ])
        picked = pick_top_diversified(df, ["BUY", "STRONG BUY"], ascending=False, max_per_sector=1, limit=3)
        self.assertEqual(list(picked["name"]), ["SBI", "Infosys", "Reliance"])

    def test_position_sizing_and_charges(self):
        res = calc_position_sizing(
            capital=50000.0, risk_pct=1.0, entry=1000.0, sl=990.0, t1=1015.0, t2=1022.0,
            side="BUY", trade_type="Intraday", leverage=1.0,
        )
        self.assertEqual(res["qty"], 50)
        self.assertGreater(res["est_charges"], 0)
        self.assertGreater(res["breakeven"], 1000.0)
        self.assertGreater(res["net_profit_t1"], 0)
        self.assertLess(res["net_loss_at_sl"], -500.0)

    def test_backtest_intraday_strategy(self):
        # Create realistic wave: pullback then rally per day so RSI stays in 50-74 during breakout
        rows = []
        price = 1000.0
        for d in pd.date_range("2026-12-01", periods=4, freq="B", tz=IST):
            start = d.replace(hour=9, minute=15)
            for i in range(75):
                ts = start + pd.Timedelta(minutes=5 * i)
                # Morning dip (0..14), mid-day rally (15..44), late consolidation (45..74)
                if i < 15:
                    step = -0.7
                elif i < 45:
                    step = 0.85 if i % 3 != 0 else -0.35
                else:
                    step = -0.3 if i % 2 == 0 else 0.25
                o = price
                c = price + step
                h = max(o, c) + 0.9
                l = min(o, c) - 0.8
                v = 22000 if 15 <= i < 45 else 10000
                rows.append({"Datetime": ts, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
                price = c
        df_5m = pd.DataFrame(rows).set_index("Datetime")
        summary, tdf = backtest_intraday_strategy(df_5m)
        self.assertGreaterEqual(summary["total_trades"], 1)
        self.assertFalse(tdf.empty)
        self.assertGreaterEqual(summary["win_rate"], 0.0)
        self.assertLessEqual(summary["win_rate"], 100.0)

    def test_candlestick_chart_builder(self):
        from charts import build_candlestick_echarts

        df_5m = _make_intraday_df(days=2, bars_per_day=40, trend=0.3)
        spec, live_ohlc = build_candlestick_echarts(
            df_5m,
            title="Test Chart",
            entry=1010.0,
            sl=1002.0,
            t1=1022.0,
            t2=1030.0,
            pdh=1015.0,
            pdl=998.0,
        )
        self.assertIsNotNone(spec)
        self.assertIn("dataZoom", spec)
        self.assertEqual(len(spec["dataZoom"]), 2)
        self.assertEqual(spec["series"][0]["type"], "candlestick")
        self.assertIn("markPoint", spec["series"][0])
        self.assertIn("close", live_ohlc)
        self.assertIn("time", live_ohlc)
        self.assertIn("recent_patterns", live_ohlc)

    def test_professional_candlestick_patterns(self):
        from candle_patterns import detect_candle_patterns

        # 1. Bullish Engulfing after a red bar
        df_be = pd.DataFrame([
            {"Open": 105.0, "High": 106.0, "Low": 99.0, "Close": 100.0, "Volume": 1000},
            {"Open": 99.5, "High": 108.0, "Low": 99.0, "Close": 107.0, "Volume": 2000},
        ])
        out_be = detect_candle_patterns(df_be)
        self.assertEqual(out_be["Pattern"].iloc[-1], "Bullish Engulfing")
        self.assertEqual(out_be["Pattern_Bias"].iloc[-1], "BULL")

        # 2. Hammer after downtrend
        df_ham = pd.DataFrame([
            {"Open": 110.0, "High": 111.0, "Low": 107.0, "Close": 108.0, "Volume": 1000},
            {"Open": 108.0, "High": 108.5, "Low": 103.0, "Close": 104.0, "Volume": 1000},
            {"Open": 103.5, "High": 104.0, "Low": 95.0, "Close": 103.8, "Volume": 1800},
        ])
        out_ham = detect_candle_patterns(df_ham)
        self.assertEqual(out_ham["Pattern"].iloc[-1], "Hammer")
        self.assertEqual(out_ham["Pattern_Bias"].iloc[-1], "BULL")

        # 3. Shooting Star after uptrend
        df_ss = pd.DataFrame([
            {"Open": 100.0, "High": 103.0, "Low": 99.5, "Close": 102.5, "Volume": 1000},
            {"Open": 102.5, "High": 106.5, "Low": 102.0, "Close": 106.0, "Volume": 1000},
            {"Open": 106.2, "High": 115.0, "Low": 105.8, "Close": 106.0, "Volume": 1800},
        ])
        out_ss = detect_candle_patterns(df_ss)
        self.assertEqual(out_ss["Pattern"].iloc[-1], "Shooting Star")
        self.assertEqual(out_ss["Pattern_Bias"].iloc[-1], "BEAR")

        # 4. Morning Star (3-candle bullish reversal)
        df_ms = pd.DataFrame([
            {"Open": 110.0, "High": 110.5, "Low": 101.5, "Close": 102.0, "Volume": 1500},
            {"Open": 101.8, "High": 102.8, "Low": 100.5, "Close": 101.4, "Volume": 900},
            {"Open": 102.0, "High": 109.5, "Low": 101.8, "Close": 109.0, "Volume": 2200},
        ])
        out_ms = detect_candle_patterns(df_ms)
        self.assertEqual(out_ms["Pattern"].iloc[-1], "Morning Star")
        self.assertEqual(out_ms["Pattern_Bias"].iloc[-1], "BULL")

        # 5. Inside Bar
        df_ib = pd.DataFrame([
            {"Open": 100.0, "High": 112.0, "Low": 98.0, "Close": 108.0, "Volume": 1500},
            {"Open": 104.0, "High": 107.0, "Low": 102.0, "Close": 105.5, "Volume": 800},
        ])
        out_ib = detect_candle_patterns(df_ib)
        self.assertEqual(out_ib["Pattern"].iloc[-1], "Inside Bar")
        self.assertEqual(out_ib["Pattern_Bias"].iloc[-1], "NEUTRAL")

    def test_paper_trades_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "paper_trades.json"
            t = add_paper_trade("SBI", "SBIN.NS", "BUY", 10, 800.0, 790.0, 815.0, 825.0, path=jpath)
            self.assertEqual(len(load_trades(jpath)), 1)

            stats_open = summarize_paper_trades(load_trades(jpath), {"SBIN.NS": 810.0})
            self.assertEqual(stats_open["open_count"], 1)
            self.assertEqual(stats_open["unrealized_pnl"], 100.0)

            self.assertTrue(close_paper_trade(t["id"], 815.0, path=jpath))
            stats_closed = summarize_paper_trades(load_trades(jpath), {})
            self.assertEqual(stats_closed["closed_count"], 1)
            self.assertEqual(stats_closed["realized_pnl"], 150.0)
            self.assertEqual(stats_closed["win_rate"], 100.0)

            self.assertTrue(delete_paper_trade(t["id"], path=jpath))
            self.assertEqual(load_trades(jpath), [])

    def test_sync_angel_env_to_secrets(self):
        from angel_client import sync_angel_env_to_secrets

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "dummy.env"
            sec_file = Path(tmp) / "secrets.toml"
            env_file.write_text(
                "ANGEL_API_KEY=demo_key\nANGEL_CLIENT_CODE=C123\nANGEL_PIN=1234\nANGEL_TOTP_KEY=JBSWY3DPEHPK3PXP\n",
                encoding="utf-8",
            )
            synced = sync_angel_env_to_secrets(env_path=env_file, secrets_path=sec_file)
            self.assertEqual(set(synced), {"ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_KEY"})
            content = sec_file.read_text(encoding="utf-8")
            self.assertIn("[angel_one]", content)
            self.assertIn('api_key = "demo_key"', content)

    def test_load_angel_credentials_flexible_keys(self):
        from angel_client import load_angel_credentials

        flat_secrets = {
            "ANGEL_API_KEY": "k1",
            "ANGEL_CLIENT_CODE": "c1",
            "ANGEL_PIN": 1234,
            "ANGEL_TOTP_KEY": "t1",
        }
        res = load_angel_credentials(secrets_obj=flat_secrets)
        self.assertEqual(res, {"api_key": "k1", "client_code": "c1", "pin": "1234", "totp_secret": "t1"})

    def test_theta_decay_and_six_pillar_option_verdict(self):
        from trading_engine import analyze_options_buyer_verdict, compute_option_theta_analysis

        now = datetime(2026, 12, 3, 11, 30, tzinfo=IST)
        # Expiry afternoon -> EXTREME theta decay
        exp_today = datetime(2026, 12, 3, 15, 30, tzinfo=IST)
        th_exp = compute_option_theta_analysis(25650.0, 25650.0, 14.0, now_ist=now, expiry_dt=exp_today)
        self.assertEqual(th_exp["decay_risk"], "EXTREME")
        self.assertGreater(th_exp["theta_per_lot_hr"], 0)

        # 5 days away -> LOW/MEDIUM theta decay
        exp_far = datetime(2026, 12, 8, 15, 30, tzinfo=IST)
        th_far = compute_option_theta_analysis(25650.0, 25650.0, 14.0, now_ist=now, expiry_dt=exp_far)
        self.assertIn(th_far["decay_risk"], {"LOW", "MEDIUM"})

        # Strong bullish 6-pillar setup
        df_vol = _make_intraday_df(days=2, bars_per_day=30, trend=0.3)
        df_vol.iloc[-1, df_vol.columns.get_loc("Volume")] = 35000.0
        idx_bull = {
            "price": 25650.0, "change": 0.65, "signal": "BUY CALL (तेजी)",
            "rsi": 62.0, "adx": 25.0, "pattern": "Bullish Engulfing", "pattern_bias": "BULL",
        }
        session = get_market_session_status(now)
        v_bull = analyze_options_buyer_verdict(
            "NIFTY 50", idx_bull, df_vol, {"adj": 2, "mood": "तेजी (BULLISH)"},
            pcr_val=1.18, vix_val=13.5, session_status=session, now_ist=now, expiry_dt=exp_far,
        )
        self.assertIn("CALL", v_bull["verdict"])
        self.assertEqual(len(v_bull["pillars"]), 6)

        # Sideways ADX < 17 -> Theta Decay block
        idx_sideways = {
            "price": 25650.0, "change": 0.1, "signal": "WAIT / SIDEWAYS",
            "rsi": 51.0, "adx": 13.5, "pattern": "Doji", "pattern_bias": "NEUTRAL",
        }
        v_side = analyze_options_buyer_verdict(
            "NIFTY 50", idx_sideways, df_vol, {"adj": 0, "mood": "तटस्थ"},
            pcr_val=0.95, vix_val=13.5, session_status=session, now_ist=now, expiry_dt=exp_far,
        )
        self.assertEqual(v_side["verdict"], "WAIT / NO OPTION TRADE")
        self.assertIn("Sideways", v_side["blocked_reason"])

    def test_streamlit_app_smoke(self):
        from streamlit.testing.v1 import AppTest

        df_5m = _make_intraday_df(days=3, bars_per_day=50, trend=0.4)
        df_15m = df_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        df_daily = _make_daily_df(days=220, trend=0.5)

        def fake_batch(tickers, period, interval, to_ist=True):
            if interval == "5m":
                return {t: df_5m.copy() for t in tickers}
            if interval == "15m":
                return {t: df_15m.copy() for t in tickers}
            return {t: df_daily.copy() for t in tickers}

        fake_news = [
            {"title": "Nifty rallies as Reliance and SBI surge", "link": "https://example.com", "source": "MC", "delta": 2}
        ]

        orig_cwd = os.getcwd()
        os.chdir(PROJECT_DIR)
        try:
            with (
                patch("angel_client.get_angel_connection_info", return_value={"configured": False, "package_installed": True, "ready": False, "connected": False, "last_error": ""}),
                patch("data_fetcher.fetch_batch_ohlcv", side_effect=fake_batch),
                patch("data_fetcher.fetch_live_chart_ohlcv", return_value=(df_5m.copy(), "Yahoo Finance")),
                patch("data_fetcher.get_cached_angel_quotes", return_value={}),
                patch("data_fetcher.get_cached_angel_pcr", return_value={}),
                patch("data_fetcher.get_cached_news_pool", return_value=fake_news),
            ):
                at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=20).run()
                self.assertFalse(at.exception, msg=f"AppTest raised exception: {at.exception}")
                self.assertGreaterEqual(len(at.dataframe), 1)
                self.assertGreaterEqual(len(at.metric), 9)
        finally:
            os.chdir(orig_cwd)

    def test_paper_level_validation_live_ltp_sync_cost_and_tg_dedup(self):
        import tempfile
        from angel_client import has_sent_telegram_key, mark_telegram_key_sent
        from tab_paper import validate_trade_levels

        # 1) Manual paper trade side validation
        self.assertTrue(validate_trade_levels("BUY", 100.0, 95.0, 110.0))
        self.assertFalse(validate_trade_levels("SELL", 100.0, 95.0, 110.0))
        self.assertTrue(validate_trade_levels("SELL", 100.0, 105.0, 90.0))
        self.assertFalse(validate_trade_levels("BUY", 100.0, 100.0, 100.0))

        # 2) Live LTP updates both ir['price'] and dr['price'] inside analyze_stock_both
        df_5m = _make_intraday_df(days=2, bars_per_day=50, trend=0.4)
        df_15m = df_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        df_daily = _make_daily_df(days=220, trend=0.5)
        live_px = 1234.55
        ir, dr = analyze_stock_both(
            name="TestStock", ticker="TEST.NS", sector="IT",
            df_5m_raw=df_5m, df_15m_raw=df_15m, df_daily_raw=df_daily,
            nifty_daily_raw=df_daily, market_mood="BULLISH",
            sector_change={"IT": 1.0}, news_score=0, news_text="Neutral",
            news_items=[], session_status={"allow_new_intraday": True},
            now_ist=datetime(2026, 12, 3, 11, 30, tzinfo=IST),
            live_ltp=live_px,
        )
        self.assertEqual(ir["price"], live_px)
        self.assertEqual(dr["price"], live_px)

        # 3) Persistent Telegram alert dedup across reloads
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_p = Path(tmpdir) / "tg_cache.json"
            k = "^NSEI|15m|BUY CALL|2026-12-03 11:30"
            self.assertFalse(has_sent_telegram_key(k, cache_path=cache_p))
            mark_telegram_key_sent(k, cache_path=cache_p)
            self.assertTrue(has_sent_telegram_key(k, cache_path=cache_p))

        # 4) Backtest deducts round-trip cost
        rows = []
        price = 1000.0
        for d in pd.date_range("2026-12-01", periods=4, freq="B", tz=IST):
            start = d.replace(hour=9, minute=15)
            for i in range(75):
                ts = start + pd.Timedelta(minutes=5 * i)
                step = -0.7 if i < 15 else (0.85 if i % 3 != 0 and i < 45 else -0.3)
                o, c = price, price + step
                rows.append({"Datetime": ts, "Open": o, "High": max(o, c) + 0.9, "Low": min(o, c) - 0.8, "Close": c, "Volume": 22000 if 15 <= i < 45 else 10000})
                price = c
        bt_summary, _ = backtest_intraday_strategy(pd.DataFrame(rows).set_index("Datetime"), round_trip_cost_pct=0.08)
        self.assertGreater(bt_summary["gross_pnl_pct"], bt_summary["net_pnl_pct"])

    def test_us_market_impact_on_india_and_it_stocks(self):
        from trading_engine import MACRO_MAP, compute_macro_and_mood

        # Bullish US indices (S&P +1%, NASDAQ +1.5%, DOW +0.8%)
        macro_daily = {}
        for lbl in MACRO_MAP:
            if lbl in {"S&P 500", "NASDAQ", "DOW"}:
                macro_daily[lbl] = pd.DataFrame({"Close": [100.0, 101.2]})
            else:
                macro_daily[lbl] = pd.DataFrame({"Close": [100.0, 100.0]})
        res_macro = compute_macro_and_mood(macro_daily, {"adj": 0, "mood": "तटस्थ"})
        us_imp = res_macro["us_impact"]
        self.assertEqual(us_imp["us_mood"], "BULLISH")
        self.assertGreaterEqual(us_imp["us_score"], 3)
        self.assertIn("US मार्केट सकारात्मक", us_imp["summary"])

        # IT stock gets +1 score boost when NASDAQ surges
        df_5m = _make_intraday_df(days=2, bars_per_day=50, trend=0.4)
        df_15m = df_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        df_daily = _make_daily_df(days=220, trend=0.5)
        now = datetime(2026, 12, 3, 11, 30, tzinfo=IST)
        ir_base, _ = analyze_stock_both(
            "Infosys", "INFY.NS", "IT", df_5m, df_15m, df_daily, df_daily,
            "NEUTRAL", {"IT": 0.0}, 0, "Neutral", [], {"allow_new_intraday": True}, now_ist=now, nasdaq_chg=0.0
        )
        ir_nq, _ = analyze_stock_both(
            "Infosys", "INFY.NS", "IT", df_5m, df_15m, df_daily, df_daily,
            "NEUTRAL", {"IT": 0.0}, 0, "Neutral", [], {"allow_new_intraday": True}, now_ist=now, nasdaq_chg=1.5
        )
        self.assertEqual(ir_nq["score"], ir_base["score"] + 1)

    def test_global_war_and_us_fed_news_scoring(self):
        from news_engine import get_market_news_teji_mandi

        self.assertLess(score_headline("Middle East war escalation pushes crude oil spikes higher"), 0)
        self.assertLess(score_headline("US trade war tariff threat hits global equities"), 0)
        self.assertGreater(score_headline("Fed rate cut and ceasefire deal spark market rally"), 0)

        pool = [
            {"title": "Geopolitical tension and war escalation rattle markets", "link": "", "source": "Global / War Risk", "region": "GLOBAL", "delta": -3},
            {"title": "US tariff sanctions deepen crude oil crisis", "link": "", "source": "US / Fed Market", "region": "GLOBAL", "delta": -3},
        ]
        nm = get_market_news_teji_mandi(pool)
        self.assertEqual(len(nm["war_alerts"]), 2)
        self.assertEqual(nm["global_score"], -6)
        self.assertIn("युद्ध", nm["global_summary"])

    def test_market_mood_weighs_live_price_action_and_vwap(self):
        from trading_engine import MACRO_MAP, compute_macro_and_mood

        # Bullish external cues: US up, VIX low (13.5), News bullish (+2)
        macro_daily = {lbl: pd.DataFrame({"Close": [100.0, 100.0]}) for lbl in MACRO_MAP}
        macro_daily["S&P 500"] = pd.DataFrame({"Close": [100.0, 101.2]})
        macro_daily["NASDAQ"] = pd.DataFrame({"Close": [100.0, 101.5]})
        macro_daily["DOW"] = pd.DataFrame({"Close": [100.0, 100.8]})
        macro_daily["INDIA VIX"] = pd.DataFrame({"Close": [14.0, 13.5]})
        bull_news = {"adj": 2, "mood": "तेजी (BULLISH)"}

        # Falling 5m Nifty & Bank Nifty below VWAP despite bullish external cues
        df_fall = _make_intraday_df(days=2, bars_per_day=30, trend=-0.8)
        live_q_fall = {
            "^NSEI": {"ltp": float(df_fall["Close"].iloc[-1]), "change": -0.45},
            "^NSEBANK": {"ltp": float(df_fall["Close"].iloc[-1]), "change": -0.40},
        }
        res_div = compute_macro_and_mood(
            macro_daily, bull_news,
            live_quotes=live_q_fall,
            nifty_5m_raw=df_fall,
            bnifty_5m_raw=df_fall,
            session_status={"is_live_market": True},
        )
        self.assertNotEqual(res_div["market_mood"], "BULLISH")
        self.assertLess(res_div["price_action_score"], 0)
        self.assertEqual(res_div["price_action"]["nifty"]["vwap_pos"], "BELOW")
        self.assertTrue(res_div["divergence_note"])

        # Sharp double-index selloff below VWAP -> BEARISH even if external cues were positive
        live_q_crash = {
            "^NSEI": {"ltp": float(df_fall["Close"].iloc[-1]), "change": -0.85},
            "^NSEBANK": {"ltp": float(df_fall["Close"].iloc[-1]), "change": -0.90},
        }
        res_bear = compute_macro_and_mood(
            macro_daily, bull_news,
            live_quotes=live_q_crash,
            nifty_5m_raw=df_fall,
            bnifty_5m_raw=df_fall,
            session_status={"is_live_market": True},
        )
        self.assertEqual(res_bear["market_mood"], "BEARISH")
        self.assertLessEqual(res_bear["market_score"], -4)

        # Rallying Nifty & Bank Nifty above VWAP + bullish cues -> BULLISH
        df_rise = _make_intraday_df(days=2, bars_per_day=30, trend=0.8)
        live_q_rise = {
            "^NSEI": {"ltp": float(df_rise["Close"].iloc[-1]), "change": 0.65},
            "^NSEBANK": {"ltp": float(df_rise["Close"].iloc[-1]), "change": 0.70},
        }
        res_bull = compute_macro_and_mood(
            macro_daily, bull_news,
            live_quotes=live_q_rise,
            nifty_5m_raw=df_rise,
            bnifty_5m_raw=df_rise,
            session_status={"is_live_market": True},
        )
        self.assertEqual(res_bull["market_mood"], "BULLISH")
        self.assertEqual(res_bull["price_action"]["nifty"]["vwap_pos"], "ABOVE")

    def test_news_negation_reduce_non_intraday_and_mixed_caution(self):
        from news_engine import classify_headline_meta, get_market_news_teji_mandi
        from trading_engine import MACRO_MAP, analyze_options_buyer_verdict, compute_macro_and_mood

        # Negation, Reduce / downgrade, and no-rate-cut handling
        self.assertLess(score_headline("Brokerage downgrades stock to Reduce, cuts target price"), 0)
        self.assertLess(score_headline("Stock is not a buy at current valuations, avoid fresh longs"), 0)
        self.assertLess(score_headline("Fed signals no rate cut anytime soon"), 0)

        # Long-term target prices labeled non-intraday & do not inflate intraday score
        lt_title = "Brokerage sees upside on Reliance with 12-month target price Rs 3400"
        meta_lt = classify_headline_meta(lt_title)
        self.assertTrue(meta_lt["is_long_term"])
        self.assertIn("Non-Intraday", meta_lt["context_tag"])

        lt_pool = [{"title": lt_title, "link": "", "source": "MC", "region": "INDIA", "delta": 1, "is_long_term": True}]
        sc_rel, lbl_rel, _ = match_stock_news_fast("Reliance", "RELIANCE.NS", lt_pool)
        self.assertEqual(sc_rel, 0)
        self.assertIn("Non-Intraday", lbl_rel)

        # Background news framing
        nm = get_market_news_teji_mandi([
            {"title": "Nifty surges to record high on strong rally", "link": "", "source": "MC", "region": "INDIA", "delta": 4, "is_long_term": False}
        ])
        self.assertTrue(nm["is_background_only"])
        self.assertEqual(nm["news_tone"], "BULLISH_NEWS")

        # Conflict between bullish news and bearish 15m/5m price action -> Mixed / Caution
        macro_daily = {lbl: pd.DataFrame({"Close": [100.0, 100.0]}) for lbl in MACRO_MAP}
        macro_daily["S&P 500"] = pd.DataFrame({"Close": [100.0, 100.5]})
        macro_daily["INDIA VIX"] = pd.DataFrame({"Close": [14.0, 13.5]})
        df_fall_5m = _make_intraday_df(days=2, bars_per_day=30, trend=-0.45)
        df_fall_15m = df_fall_5m.resample("15min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        live_q_mild_neg = {
            "^NSEI": {"ltp": float(df_fall_5m["Close"].iloc[-1]), "change": -0.25},
            "^NSEBANK": {"ltp": float(df_fall_5m["Close"].iloc[-1]), "change": -0.20},
        }
        res_mix = compute_macro_and_mood(
            macro_daily, nm,
            live_quotes=live_q_mild_neg,
            nifty_5m_raw=df_fall_5m,
            bnifty_5m_raw=df_fall_5m,
            nifty_15m_raw=df_fall_15m,
            bnifty_15m_raw=df_fall_15m,
            session_status={"is_live_market": True},
        )
        self.assertTrue(res_mix["is_conflict"])
        self.assertEqual(res_mix["conflict_status"], "Mixed / Caution")
        self.assertIn("Mixed / Caution", res_mix["market_text"])
        self.assertEqual(res_mix["price_action"]["nifty"]["mtf_alignment"], "ALIGNED_BEAR")

        # Option verdict: bullish news/US cannot override bearish or unconfirmed index trend
        now = datetime(2026, 12, 3, 11, 30, tzinfo=IST)
        exp_far = datetime(2026, 12, 8, 15, 30, tzinfo=IST)
        session = get_market_session_status(now)
        df_vol = _make_intraday_df(days=2, bars_per_day=30, trend=0.2)
        idx_bear = {
            "price": 25400.0, "change": -0.45, "signal": "BUY PUT / SELL (मंदी)",
            "rsi": 39.0, "adx": 22.0, "pattern": "कोणताही नाही", "pattern_bias": "",
        }
        v_conflict = analyze_options_buyer_verdict(
            "NIFTY 50", idx_bear, df_vol, nm, pcr_val=1.0, vix_val=13.5,
            session_status=session, now_ist=now, expiry_dt=exp_far,
        )
        self.assertEqual(v_conflict["verdict"], "WAIT / NO OPTION TRADE")
        self.assertIn("Mixed / Caution", v_conflict["blocked_reason"])

    def test_sopa_signal_live_and_zero_volume_csv(self):
        from sopa_signal import KHALI, THAMBA, VARI, add_signal, evaluate_sopa_signal, history

        # 1. Zero-volume index CSV format uptrend -> VARI + valid history
        times = pd.date_range("2026-12-10 09:15", periods=40, freq="5min")
        close_up = np.linspace(25000.0, 25200.0, 40)
        csv_df = pd.DataFrame({
            "time": times.strftime("%Y-%m-%d %H:%M"),
            "open": close_up - 4.0,
            "high": close_up + 3.0,
            "low": close_up - 5.0,
            "close": close_up,
            "volume": np.zeros(40),
        })
        out_up = add_signal(csv_df)
        self.assertFalse(out_up["vwap"].isna().any())
        self.assertEqual(out_up.iloc[-1]["signal"], VARI)
        pct_up, n_up = history(out_up, VARI)
        self.assertIsNotNone(pct_up)
        self.assertGreater(pct_up, 80.0)
        self.assertGreater(n_up, 10)

        # 2. Downtrend DatetimeIndex OHLCV -> KHALI + warning when sample < 100
        df_down = _make_intraday_df(days=2, bars_per_day=30, trend=-0.6)
        res_down = evaluate_sopa_signal(df_down)
        self.assertTrue(res_down["has_data"])
        self.assertEqual(res_down["signal"], KHALI)
        self.assertTrue(res_down["warning_text"])

        # 3. THAMBA history returns None
        pct_th, _ = history(out_up, THAMBA)
        self.assertIsNone(pct_th)

    def test_compute_macro_and_mood_defensive_none_and_uses_nifty_15m(self):
        from trading_engine import compute_macro_and_mood

        # 1. All None / empty DataFrames never crash (Angel One standby gaps)
        res_empty = compute_macro_and_mood(
            macro_daily=None,
            news_market=None,
            live_quotes={"^NSEI": None},
            nifty_5m_raw=None,
            bnifty_5m_raw=pd.DataFrame(),
            nifty_15m_raw=None,
            bnifty_15m_raw=pd.DataFrame(),
            session_status=None,
        )
        self.assertIn(res_empty["market_mood"], {"NEUTRAL", "BULLISH", "BEARISH"})
        self.assertEqual(res_empty["price_action"]["nifty"]["structure_15m"], "UNKNOWN")

        # 2. Providing nifty_15m_raw directly updates structure_15m and price_action_score
        df_15m_bull = _make_intraday_df(days=2, bars_per_day=15, trend=1.2)
        res_15m = compute_macro_and_mood(
            macro_daily={},
            news_market={"adj": 0, "mood": "Neutral"},
            nifty_5m_raw=None,
            nifty_15m_raw=df_15m_bull,
        )
        self.assertEqual(res_15m["price_action"]["nifty"]["structure_15m"], "BULLISH")
        self.assertGreater(res_15m["price_action_score"], 0)

        # 3. Short standby 15m sample (8 bars < 20) handled safely without crash
        res_short = compute_macro_and_mood(
            macro_daily={},
            news_market={},
            nifty_15m_raw=df_15m_bull.tail(8),
        )
        self.assertIn(res_short["price_action"]["nifty"]["structure_15m"], {"BULLISH", "BEARISH", "NEUTRAL"})


if __name__ == "__main__":
    unittest.main()
