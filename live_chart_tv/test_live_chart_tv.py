"""Tests for the isolated FastAPI + TradingView Lightweight Charts prototype."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_chart_tv.angel_pipeline import AngelChartService  # noqa: E402
from live_chart_tv.app import api_chart_history, api_chart_updates, api_health, api_symbols, serve_index  # noqa: E402
from trading_engine import IST  # noqa: E402


def _make_sample_ohlcv(bars: int = 80, start_price: float = 25000.0, step_min: int = 5) -> pd.DataFrame:
    idx = pd.date_range(
        start=datetime(2026, 12, 17, 9, 15, tzinfo=IST),
        periods=bars,
        freq=f"{step_min}min",
    )
    rng = np.random.default_rng(42)
    closes = start_price + np.cumsum(rng.normal(1.2, 8.5, size=bars))
    opens = np.concatenate([[start_price], closes[:-1]])
    highs = np.maximum(opens, closes) + np.abs(rng.normal(4.0, 2.5, size=bars))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(4.0, 2.5, size=bars))
    vols = rng.integers(50_000, 250_000, size=bars)
    return pd.DataFrame(
        {
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": vols,
        },
        index=idx,
    )


class TestLiveChartTV(unittest.TestCase):
    def test_single_flight_deduplicates_concurrent_requests(self):
        svc = AngelChartService(candle_timeout_sec=3.0, history_ttl_sec=0.0)
        df_5m = _make_sample_ohlcv(bars=90, step_min=5)
        df_15m = _make_sample_ohlcv(bars=60, step_min=15)

        calls = {"5m": 0, "15m": 0}
        call_lock = threading.Lock()

        def fake_fetch_candles(ticker, interval="5m", days=5, to_ist=True):
            time.sleep(0.15)
            with call_lock:
                calls[interval] = calls.get(interval, 0) + 1
            return df_15m.copy() if interval == "15m" else df_5m.copy()

        with (
            patch("live_chart_tv.angel_pipeline.angel_client.get_angel_status", return_value={"configured": True, "package_installed": True, "ready": True}),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_candles", side_effect=fake_fetch_candles),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_quotes", return_value={"^NSEI": {"ltp": 25123.45, "prev_close": 25000.0, "change": 0.49}}),
        ):
            results: list[dict] = []
            barrier = threading.Barrier(4)

            def worker():
                barrier.wait()
                res = svc.get_chart_history(symbol="^NSEI", timeframe="5m", bars=90, force_refresh=True)
                results.append(res)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

        self.assertEqual(len(results), 4)
        # All 4 callers shared 1 single-flight 5m candle fetch
        self.assertEqual(calls["5m"], 1)
        for r in results:
            self.assertEqual(r["quote"]["ltp"], 25123.45)
            self.assertGreaterEqual(len(r["candles"]), 60)
            self.assertIn("smc", r)
            self.assertTrue(r["smc"]["enabled"])

    def test_timeout_falls_back_to_last_known_good(self):
        svc = AngelChartService(candle_timeout_sec=0.15, quote_timeout_sec=0.15, history_ttl_sec=0.0)
        df_5m = _make_sample_ohlcv(bars=70, step_min=5)
        df_15m = _make_sample_ohlcv(bars=40, step_min=15)

        def fast_fetch(ticker, interval="5m", days=5, to_ist=True):
            return df_15m.copy() if interval == "15m" else df_5m.copy()

        with (
            patch("live_chart_tv.angel_pipeline.angel_client.get_angel_status", return_value={"configured": True, "package_installed": True, "ready": True}),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_candles", side_effect=fast_fetch),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_quotes", return_value={"^NSEI": {"ltp": 25080.0, "prev_close": 25000.0, "change": 0.32}}),
        ):
            warm = svc.get_chart_history(symbol="^NSEI", timeframe="5m", bars=70, force_refresh=True)
            self.assertFalse(warm["stale"])
            self.assertEqual(len(warm["candles"]), 70)

        def slow_fetch(*args, **kwargs):
            time.sleep(0.6)
            return df_5m.copy()

        with (
            patch("live_chart_tv.angel_pipeline.angel_client.get_angel_status", return_value={"configured": True, "package_installed": True, "ready": True}),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_candles", side_effect=slow_fetch),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_quotes", side_effect=slow_fetch),
        ):
            t0 = time.perf_counter()
            fallback = svc.get_chart_history(symbol="^NSEI", timeframe="5m", bars=70, force_refresh=True)
            elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.55)
        self.assertTrue(fallback["stale"])
        self.assertIn("timed out", fallback["warning"].lower())
        self.assertEqual(len(fallback["candles"]), 70)

    def test_incremental_updates_and_15m_timeframe(self):
        svc = AngelChartService(candle_timeout_sec=3.0, history_ttl_sec=10.0, tail_ttl_sec=0.0, quote_ttl_sec=0.0)
        df_5m = _make_sample_ohlcv(bars=80, step_min=5)
        df_15m = _make_sample_ohlcv(bars=80, step_min=15)

        def multi_tf_fetch(ticker, interval="5m", days=5, to_ist=True):
            return df_15m.copy() if interval == "15m" else df_5m.copy()

        with (
            patch("live_chart_tv.angel_pipeline.angel_client.get_angel_status", return_value={"configured": True, "package_installed": True, "ready": True}),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_candles", side_effect=multi_tf_fetch),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_quotes", return_value={"^NSEI": {"ltp": 25250.25, "prev_close": 25000.0, "change": 1.0}}),
        ):
            hist = svc.get_chart_history(symbol="^NSEI", timeframe="15m", bars=80)
            self.assertEqual(hist["timeframe"], "15m")
            self.assertEqual(len(hist["candles"]), 80)
            last_epoch = hist["candles"][-1]["time"]

            upd = svc.get_chart_updates(symbol="^NSEI", timeframe="15m", since=last_epoch, bars=80)
            self.assertGreaterEqual(len(upd["candles"]), 1)
            self.assertEqual(upd["candles"][-1]["close"], 25250.25)
            self.assertEqual(upd["quote"]["ltp"], 25250.25)
            self.assertIn("summary", upd["smc"])
            self.assertIn("price_lines", upd["smc"])

    def test_fastapi_endpoints_return_valid_responses(self):
        mock_svc = AngelChartService(candle_timeout_sec=3.0)
        df_5m = _make_sample_ohlcv(bars=75, step_min=5)

        with (
            patch("live_chart_tv.app.get_chart_service", return_value=mock_svc),
            patch("live_chart_tv.angel_pipeline.angel_client.get_angel_status", return_value={"configured": True, "package_installed": True, "ready": False}),
            patch("live_chart_tv.angel_pipeline.angel_client.fetch_angel_candles", return_value=df_5m),
            patch("live_chart_tv.angel_pipeline.angel_client.get_nse_token_map", return_value={"^NSEI": {"exchange": "NSE", "symbol": "Nifty 50", "token": "99926000"}}),
        ):
            # Serve index HTML
            idx_resp = asyncio.run(serve_index())
            self.assertTrue(Path(idx_resp.path).exists())

            # Health endpoint contains read-only flag + disclaimer
            h_resp = asyncio.run(api_health())
            h_json = json.loads(h_resp.body)
            self.assertTrue(h_json["read_only"])
            self.assertIn("Not financial", h_json["disclaimer"])

            # Symbols endpoint
            s_resp = asyncio.run(api_symbols())
            s_json = json.loads(s_resp.body)
            self.assertGreater(s_json["count"], 5)

            # History + Updates endpoint shape with injected LKG data
            mock_svc._lkg_history[("^NSEI", "5m")] = {"ts": time.monotonic(), "df": df_5m.copy(), "source": "Mock Feed"}
            mock_svc._lkg_history[("^NSEI", "15m")] = {"ts": time.monotonic(), "df": df_5m.copy(), "source": "Mock Feed"}

            hist_resp = asyncio.run(api_chart_history(symbol="^NSEI", timeframe="5m", bars=75, include_smc=True, refresh=False))
            hist_json = json.loads(hist_resp.body)
            self.assertEqual(len(hist_json["candles"]), 75)
            self.assertIn("Not financial", hist_json["disclaimer"])

            last_t = hist_json["candles"][-1]["time"]
            upd_resp = asyncio.run(api_chart_updates(symbol="^NSEI", timeframe="5m", since=last_t, bars=75, include_smc=True))
            upd_json = json.loads(upd_resp.body)
            self.assertGreaterEqual(len(upd_json["candles"]), 1)


if __name__ == "__main__":
    unittest.main()
