"""Read-only Angel One live/standby data pipeline with single-flight, timeout, and LKG caching."""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import angel_client  # noqa: E402
from liquidity_scalping import (  # noqa: E402
    analyze_liquidity_scalping,
    summarize_live_chart_levels,
)
from trading_engine import (  # noqa: E402
    IST,
    STOCKS,
    add_intraday_indicators,
    extract_session_levels,
    normalize_ohlcv,
    sf,
)

logger = logging.getLogger("live_chart_tv.pipeline")

READ_ONLY_DISCLAIMER = (
    "Read-Only Analytical Prototype — Displays market telemetry, indicators, and Smart Money Concepts "
    "reference zones for visualization only. Not financial, investment, or trading advice. No automated or manual order execution."
)

SUPPORTED_TIMEFRAMES: dict[str, dict[str, Any]] = {
    "1m": {"label": "1m", "angel_interval": "ONE_MINUTE", "history_days": 2, "tail_days": 1, "step_sec": 60},
    "5m": {"label": "5m", "angel_interval": "FIVE_MINUTE", "history_days": 5, "tail_days": 1, "step_sec": 300},
    "15m": {"label": "15m", "angel_interval": "FIFTEEN_MINUTE", "history_days": 30, "tail_days": 3, "step_sec": 900},
}

DEFAULT_SYMBOLS: list[dict[str, str]] = [
    {"symbol": "^NSEI", "label": "NIFTY 50", "category": "INDEX", "exchange": "NSE"},
    {"symbol": "^NSEBANK", "label": "BANK NIFTY", "category": "INDEX", "exchange": "NSE"},
    {"symbol": "^NSEI_FUT", "label": "NIFTY FUT", "category": "FUTURES", "exchange": "NFO"},
    {"symbol": "^NSEBANK_FUT", "label": "BANKNIFTY FUT", "category": "FUTURES", "exchange": "NFO"},
    {"symbol": "^INDIAVIX", "label": "INDIA VIX", "category": "INDEX", "exchange": "NSE"},
]

FEATURED_STOCK_LABELS = (
    "Reliance",
    "HDFC Bank",
    "ICICI Bank",
    "SBI",
    "Infosys",
    "TCS",
    "Axis Bank",
    "Bajaj Finance",
    "Tata Motors",
    "L&T",
    "Bharti Airtel",
    "Sun Pharma",
)


def build_symbol_catalog(token_map: dict[str, dict[str, str]] | None = None) -> list[dict[str, Any]]:
    """Return curated indices, futures, featured stocks, and remaining NSE stocks without mutating existing config."""
    tmap = token_map if isinstance(token_map, dict) else dict(angel_client.INDEX_TOKENS)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    for entry in DEFAULT_SYMBOLS:
        sym = entry["symbol"]
        info = tmap.get(sym) or angel_client.INDEX_TOKENS.get(sym) or {}
        items.append({
            **entry,
            "token": str(info.get("token") or ""),
            "angel_symbol": str(info.get("symbol") or entry["label"]),
            "featured": True,
        })
        seen.add(sym)

    for label in FEATURED_STOCK_LABELS:
        if label not in STOCKS:
            continue
        sym, sector = STOCKS[label]
        if sym in seen:
            continue
        info = tmap.get(sym) or {}
        items.append({
            "symbol": sym,
            "label": label,
            "category": sector,
            "exchange": str(info.get("exchange") or "NSE"),
            "token": str(info.get("token") or ""),
            "angel_symbol": str(info.get("symbol") or sym),
            "featured": True,
        })
        seen.add(sym)

    for label, (sym, sector) in STOCKS.items():
        if sym in seen:
            continue
        info = tmap.get(sym) or {}
        items.append({
            "symbol": sym,
            "label": label,
            "category": sector,
            "exchange": str(info.get("exchange") or "NSE"),
            "token": str(info.get("token") or ""),
            "angel_symbol": str(info.get("symbol") or sym),
            "featured": False,
        })
        seen.add(sym)

    return items


def normalize_timeframe(tf: str | None) -> str:
    """Normalize timeframe input to one of 1m, 5m, 15m."""
    raw = str(tf or "5m").strip().lower()
    aliases = {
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
    return aliases.get(raw, "5m")


def _clean_float(val: Any, default: float = 0.0) -> float:
    f = sf(val, default)
    if math.isnan(f) or math.isinf(f):
        return default
    return round(float(f), 2)


def _ts_to_epoch_sec(ts: Any) -> int:
    """Convert DataFrame timestamp (IST/UTC aware or naive IST) to integer Unix epoch seconds."""
    if hasattr(ts, "to_pydatetime"):
        dt = ts.to_pydatetime()
    else:
        dt = pd.to_datetime(ts).to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return int(dt.timestamp())


def _safe_epoch_for_df(ts: Any, fallback_epoch: int) -> int:
    if ts is None:
        return fallback_epoch
    try:
        return _ts_to_epoch_sec(ts)
    except Exception:
        return fallback_epoch


def _json_safe(val: Any) -> Any:
    """Recursively convert pandas/numpy/datetime values into pure JSON-serializable types."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(val, (pd.Timestamp,)) or hasattr(val, "isoformat"):
        try:
            return val.isoformat()
        except Exception:
            return str(val)
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_json_safe(v) for v in val]
    if hasattr(val, "item"):
        try:
            return _json_safe(val.item())
        except Exception:
            return str(val)
    return str(val)


class AngelChartService:
    """
    Thread-safe Angel One read-only data service for TradingView Lightweight Charts:
    - Single-flight deduplication per cache key prevents overlapping Angel One API calls.
    - Bounded timeouts protect FastAPI endpoints from slow upstream calls.
    - Fresh TTL caches + Last-Known-Good (LKG) fallback keep charts responsive at all times.
    """

    def __init__(
        self,
        candle_timeout_sec: float = 8.0,
        quote_timeout_sec: float = 3.5,
        token_timeout_sec: float = 5.0,
        history_ttl_sec: float = 12.0,
        tail_ttl_sec: float = 4.0,
        quote_ttl_sec: float = 2.0,
        max_workers: int = 6,
    ) -> None:
        self.candle_timeout_sec = float(candle_timeout_sec)
        self.quote_timeout_sec = float(quote_timeout_sec)
        self.token_timeout_sec = float(token_timeout_sec)
        self.history_ttl_sec = float(history_ttl_sec)
        self.tail_ttl_sec = float(tail_ttl_sec)
        self.quote_ttl_sec = float(quote_ttl_sec)

        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="angel-chart")
        self._state_lock = threading.Lock()
        self._inflight: dict[str, Future] = {}

        # Caches: key -> {"ts": monotonic_ts, "data": ..., "source": str}
        self._history_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._lkg_history: dict[tuple[str, str], dict[str, Any]] = {}
        self._tail_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._quote_cache: dict[str, dict[str, Any]] = {}
        self._token_cache: dict[str, Any] = {"ts": 0.0, "data": dict(angel_client.INDEX_TOKENS)}

    def _run_single_flight(
        self,
        flight_key: str,
        fn: Callable[[], Any],
        timeout_sec: float,
    ) -> Any:
        """
        Execute `fn` on bounded worker pool with per-key single-flight coalescing.
        Concurrent callers for the same `flight_key` await the active Future instead of spawning duplicates.
        """
        owner = False
        with self._state_lock:
            fut = self._inflight.get(flight_key)
            if fut is None or fut.done():
                fut = self._executor.submit(fn)
                self._inflight[flight_key] = fut
                owner = True

        try:
            return fut.result(timeout=timeout_sec)
        finally:
            if owner:
                with self._state_lock:
                    if self._inflight.get(flight_key) is fut and fut.done():
                        self._inflight.pop(flight_key, None)

    def _get_token_map_safe(self) -> dict[str, dict[str, str]]:
        now = time.monotonic()
        with self._state_lock:
            if now - float(self._token_cache["ts"]) < 3600.0 and len(self._token_cache["data"]) > len(angel_client.INDEX_TOKENS):
                return self._token_cache["data"]

        try:
            tmap = self._run_single_flight(
                "token_map",
                angel_client.get_nse_token_map,
                self.token_timeout_sec,
            )
            if isinstance(tmap, dict) and tmap:
                with self._state_lock:
                    self._token_cache = {"ts": time.monotonic(), "data": tmap}
                return tmap
        except Exception as exc:
            logger.debug("Token map fetch skipped/fallback: %s", exc)

        with self._state_lock:
            return dict(self._token_cache["data"])

    def get_health(self) -> dict[str, Any]:
        """Return non-sensitive Angel One session & service status."""
        status = angel_client.get_angel_status()
        connected = False
        last_error = ""
        if status.get("ready"):
            try:
                info = self._run_single_flight(
                    "angel_conn_info",
                    angel_client.get_angel_connection_info,
                    self.quote_timeout_sec,
                )
                connected = bool(info.get("connected"))
                last_error = str(info.get("last_error") or "")
            except FuturesTimeoutError:
                last_error = "Angel One session check timed out (standby cache active)"
            except Exception as exc:
                last_error = str(exc)[:120]
        else:
            last_error = "Angel One credentials or SmartAPI package missing"

        return {
            "status": "ok",
            "read_only": True,
            "angel_configured": bool(status.get("configured")),
            "angel_package_installed": bool(status.get("package_installed")),
            "angel_ready": bool(status.get("ready")),
            "angel_connected": connected,
            "feed_mode": "ANGEL_LIVE" if connected else "STANDBY_CACHE",
            "last_error": last_error,
            "disclaimer": READ_ONLY_DISCLAIMER,
        }

    def list_symbols(self) -> list[dict[str, Any]]:
        tmap = self._get_token_map_safe()
        return build_symbol_catalog(tmap)

    def _fetch_candles_with_fallback(
        self,
        symbol: str,
        tf: str,
        days: int,
        flight_prefix: str,
    ) -> tuple[pd.DataFrame, str, bool, str]:
        """
        Fetch OHLCV candles from Angel One with timeout + single-flight + YF standby fallback if empty.
        Returns (df, source_label, stale, warning).
        """
        warning = ""
        df = pd.DataFrame()
        source = "Angel One Live"

        if angel_client.get_angel_status().get("ready"):
            try:
                raw_df = self._run_single_flight(
                    f"{flight_prefix}:{symbol}:{tf}:{days}",
                    lambda: angel_client.fetch_angel_candles(symbol, interval=tf, days=days, to_ist=True),
                    self.candle_timeout_sec,
                )
                if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
                    df = normalize_ohlcv(raw_df, to_ist=True)
            except FuturesTimeoutError:
                warning = f"Angel One candle request timed out after {self.candle_timeout_sec:.1f}s"
            except Exception as exc:
                warning = f"Angel One candle error: {str(exc)[:100]}"
        else:
            warning = "Angel One session not configured"

        if not df.empty:
            return df, source, False, warning

        # Check Last-Known-Good cache before hitting secondary feed
        with self._state_lock:
            lkg = self._lkg_history.get((symbol, tf))
        if lkg and isinstance(lkg.get("df"), pd.DataFrame) and not lkg["df"].empty:
            return (
                lkg["df"].copy(),
                f"{lkg.get('source', 'Angel One')} (LKG Cache)",
                True,
                warning or "Using last-known-good cached candles",
            )

        # Secondary standby fallback via Yahoo Finance (except _FUT custom synthetic keys)
        if not symbol.endswith("_FUT"):
            try:
                import yfinance as yf

                period = "2d" if tf == "1m" else ("5d" if tf == "5m" else "1mo")

                def _dl_yf() -> pd.DataFrame:
                    raw = yf.download(
                        symbol,
                        period=period,
                        interval=tf,
                        progress=False,
                        auto_adjust=False,
                        threads=False,
                    )
                    return normalize_ohlcv(raw, to_ist=True)

                ydf = self._run_single_flight(
                    f"yf:{symbol}:{tf}",
                    _dl_yf,
                    self.candle_timeout_sec,
                )
                if isinstance(ydf, pd.DataFrame) and not ydf.empty:
                    return ydf, "Yahoo Standby", True, warning or "Angel One unavailable; showing standby feed"
            except Exception as exc:
                if not warning:
                    warning = f"Standby fallback failed: {str(exc)[:80]}"

        return pd.DataFrame(), "Unavailable", True, warning or "No candle data available"

    def _fetch_quote_safe(self, symbol: str) -> tuple[dict[str, Any] | None, str]:
        """Fetch live Angel One LTP quote with 2s cache, single-flight, and timeout protection."""
        now = time.monotonic()
        with self._state_lock:
            cached = self._quote_cache.get(symbol)
            if cached and (now - float(cached["ts"])) < self.quote_ttl_sec:
                return dict(cached["data"]), ""

        if symbol.endswith("_FUT") or not angel_client.get_angel_status().get("ready"):
            return (dict(cached["data"]) if cached else None), ""

        try:
            quotes = self._run_single_flight(
                f"quote:{symbol}",
                lambda: angel_client.fetch_angel_quotes([symbol]),
                self.quote_timeout_sec,
            )
            q = (quotes or {}).get(symbol)
            if isinstance(q, dict) and sf(q.get("ltp")) > 0:
                with self._state_lock:
                    self._quote_cache[symbol] = {"ts": time.monotonic(), "data": dict(q)}
                return dict(q), ""
        except FuturesTimeoutError:
            return (dict(cached["data"]) if cached else None), "Quote request timed out"
        except Exception as exc:
            return (dict(cached["data"]) if cached else None), str(exc)[:80]

        return (dict(cached["data"]) if cached else None), ""

    @staticmethod
    def _apply_quote_to_df(df: pd.DataFrame, quote: dict[str, Any] | None) -> pd.DataFrame:
        if df.empty or not quote:
            return df
        ltp = sf(quote.get("ltp"))
        if ltp <= 0:
            return df
        out = df.copy()
        idx_last = out.index[-1]
        out.loc[idx_last, "Close"] = ltp
        if ltp > sf(out.loc[idx_last, "High"]):
            out.loc[idx_last, "High"] = ltp
        if ltp < sf(out.loc[idx_last, "Low"]):
            out.loc[idx_last, "Low"] = ltp
        return out

    @staticmethod
    def _prepare_unique_df(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = normalize_ohlcv(df, to_ist=True)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def _serialize_series(self, df_ind: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        candles: list[dict[str, Any]] = []
        ema9: list[dict[str, Any]] = []
        ema20: list[dict[str, Any]] = []
        vwap: list[dict[str, Any]] = []

        seen_times: set[int] = set()
        for ts, row in df_ind.iterrows():
            epoch = _ts_to_epoch_sec(ts)
            if epoch in seen_times:
                continue
            seen_times.add(epoch)
            o = _clean_float(row["Open"])
            h = _clean_float(row["High"])
            l = _clean_float(row["Low"])
            c = _clean_float(row["Close"])
            v = int(max(0, _clean_float(row.get("Volume", 0.0))))
            candles.append({"time": epoch, "open": o, "high": h, "low": l, "close": c, "volume": v})
            ema9.append({"time": epoch, "value": _clean_float(row.get("EMA9"), c)})
            ema20.append({"time": epoch, "value": _clean_float(row.get("EMA20"), c)})
            vwap.append({"time": epoch, "value": _clean_float(row.get("VWAP"), c)})

        return {"candles": candles, "ema9": ema9, "ema20": ema20, "vwap": vwap}

    def _get_companion_df(self, symbol: str, tf: str) -> pd.DataFrame:
        """Fetch or reuse cached companion timeframe (15m or 5m) for MTF SMC analysis cleanly."""
        with self._state_lock:
            lkg = self._lkg_history.get((symbol, tf))
            if lkg and isinstance(lkg.get("df"), pd.DataFrame) and not lkg["df"].empty:
                return lkg["df"].copy()

        days = SUPPORTED_TIMEFRAMES[tf]["history_days"]
        df, src, stale, _ = self._fetch_candles_with_fallback(symbol, tf, days=days, flight_prefix="mtf")
        if not df.empty and not stale:
            clean = self._prepare_unique_df(df)
            with self._state_lock:
                self._lkg_history[(symbol, tf)] = {"ts": time.monotonic(), "df": clean.copy(), "source": src}
            return clean
        return df

    def _build_smc_payload(
        self,
        symbol: str,
        tf: str,
        df_chart: pd.DataFrame,
        bars: int,
        ltp: float,
        include_smc: bool,
    ) -> dict[str, Any]:
        if not include_smc or df_chart.empty:
            return {
                "enabled": False,
                "status": "DISABLED",
                "status_label": "SMC overlay disabled",
                "summary": summarize_live_chart_levels(None, ltp=ltp),
                "poi_zones": [],
                "price_lines": [],
                "markers": [],
                "mtf": {},
            }

        df_5m = df_chart if tf == "5m" else self._get_companion_df(symbol, "5m")
        df_15m = df_chart if tf == "15m" else self._get_companion_df(symbol, "15m")

        smc = analyze_liquidity_scalping(
            df_chart_raw=df_chart,
            df_5m_raw=df_5m,
            df_15m_raw=df_15m,
            max_bars=bars,
            timeframe=tf,
        )
        summary = summarize_live_chart_levels(smc, ltp=ltp)

        first_epoch = _ts_to_epoch_sec(df_chart.index[0])
        last_epoch = _ts_to_epoch_sec(df_chart.index[-1])
        valid_epochs = {_ts_to_epoch_sec(ts) for ts in df_chart.index}

        def _snap_epoch(raw_ts: Any, default_epoch: int) -> int:
            ep = _safe_epoch_for_df(raw_ts, default_epoch)
            if ep in valid_epochs:
                return ep
            if ep < first_epoch:
                return first_epoch
            if ep > last_epoch:
                return last_epoch
            nearest = min(valid_epochs, key=lambda x: abs(x - ep))
            return nearest

        poi_zones: list[dict[str, Any]] = []
        for idx, z in enumerate((smc.get("poi_zones") or [])[:3]):
            is_bull = z.get("bias") == "BULLISH"
            is_hp = bool(z.get("is_high_prob"))
            fill = (
                ("rgba(16, 185, 129, 0.20)" if is_bull else "rgba(244, 63, 94, 0.20)")
                if is_hp
                else ("rgba(56, 189, 248, 0.14)" if is_bull else "rgba(251, 146, 60, 0.14)")
            )
            border = (
                ("#34D399" if is_bull else "#FB7185")
                if is_hp
                else ("#38BDF8" if is_bull else "#FB923C")
            )
            poi_zones.append({
                "id": f"poi-{idx}",
                "label": str(z.get("label") or z.get("zone_type") or "POI"),
                "low": _clean_float(z.get("low")),
                "high": _clean_float(z.get("high")),
                "start_time": _snap_epoch(z.get("time"), first_epoch),
                "end_time": last_epoch,
                "bias": str(z.get("bias") or ""),
                "zone_type": str(z.get("zone_type") or "POI"),
                "is_high_prob": is_hp,
                "swept": bool(z.get("swept")),
                "fill_color": fill,
                "border_color": border,
            })

        price_lines: list[dict[str, Any]] = []
        struct = smc.get("structure") or {}
        eqh_list = (struct.get("eqh") or [])[-1:]
        eql_list = (struct.get("eql") or [])[-1:]
        for eq in eqh_list:
            price_lines.append({
                "id": "eqh",
                "label": f"EQH { _clean_float(eq.get('price')):,.2f}",
                "price": _clean_float(eq.get("price")),
                "color": "#F59E0B",
                "style": "dashed",
                "width": 1,
                "category": "liquidity",
            })
        if not eqh_list and (struct.get("swing_highs") or []):
            bsl = struct["swing_highs"][-1]
            price_lines.append({
                "id": "bsl",
                "label": f"BSL { _clean_float(bsl.get('price')):,.2f}",
                "price": _clean_float(bsl.get("price")),
                "color": "#F59E0B",
                "style": "dotted",
                "width": 1,
                "category": "liquidity",
            })

        for eq in eql_list:
            price_lines.append({
                "id": "eql",
                "label": f"EQL { _clean_float(eq.get('price')):,.2f}",
                "price": _clean_float(eq.get("price")),
                "color": "#38BDF8",
                "style": "dashed",
                "width": 1,
                "category": "liquidity",
            })
        if not eql_list and (struct.get("swing_lows") or []):
            ssl = struct["swing_lows"][-1]
            price_lines.append({
                "id": "ssl",
                "label": f"SSL { _clean_float(ssl.get('price')):,.2f}",
                "price": _clean_float(ssl.get("price")),
                "color": "#38BDF8",
                "style": "dotted",
                "width": 1,
                "category": "liquidity",
            })

        levels = extract_session_levels(df_chart)
        pdh = _clean_float(levels.get("pdh"))
        pdl = _clean_float(levels.get("pdl"))
        if pdh > 0:
            price_lines.append({
                "id": "pdh",
                "label": f"PDH {pdh:,.2f}",
                "price": pdh,
                "color": "#94A3B8",
                "style": "dotted",
                "width": 1,
                "category": "session",
            })
        if pdl > 0:
            price_lines.append({
                "id": "pdl",
                "label": f"PDL {pdl:,.2f}",
                "price": pdl,
                "color": "#64748B",
                "style": "dotted",
                "width": 1,
                "category": "session",
            })

        setup = smc.get("setup")
        if isinstance(setup, dict):
            for lid, title, key, color, style in [
                ("ref_entry", f"Ref {setup.get('side', '')} { _clean_float(setup.get('entry')):,.2f}", "entry", "#38BDF8", "solid"),
                ("ref_sl", f"Ref SL { _clean_float(setup.get('sl')):,.2f}", "sl", "#EF4444", "dashed"),
                ("ref_target", f"Ref Target { _clean_float(setup.get('target')):,.2f}", "target", "#22C55E", "dashed"),
            ]:
                val = _clean_float(setup.get(key))
                if val > 0:
                    price_lines.append({
                        "id": lid,
                        "label": title,
                        "price": val,
                        "color": color,
                        "style": style,
                        "width": 1,
                        "category": "reference",
                    })

        markers: list[dict[str, Any]] = []
        active_bos = smc.get("active_bos")
        if isinstance(active_bos, dict) and active_bos.get("time") is not None:
            is_bull_bos = active_bos.get("bias") == "BULLISH"
            bos_ep = _snap_epoch(active_bos.get("time"), last_epoch)
            markers.append({
                "time": bos_ep,
                "position": "aboveBar" if is_bull_bos else "belowBar",
                "color": "#22D3EE" if is_bull_bos else "#F472B6",
                "shape": "arrowDown" if is_bull_bos else "arrowUp",
                "text": str(active_bos.get("label") or "BOS"),
                "category": "bos",
            })

        sweep = smc.get("sweep")
        if isinstance(sweep, dict):
            sw_ep = _snap_epoch(sweep.get("sweep_time"), last_epoch)
            is_bull_sw = bool(isinstance(setup, dict) and setup.get("side") == "BUY")
            markers.append({
                "time": sw_ep,
                "position": "belowBar" if is_bull_sw else "aboveBar",
                "color": "#FACC15",
                "shape": "circle",
                "text": "Sweep",
                "category": "sweep",
            })
            if sweep.get("confirm_time") is not None and isinstance(setup, dict):
                cf_ep = _snap_epoch(sweep.get("confirm_time"), last_epoch)
                markers.append({
                    "time": cf_ep,
                    "position": "belowBar" if is_bull_sw else "aboveBar",
                    "color": "#22C55E" if is_bull_sw else "#EF4444",
                    "shape": "arrowUp" if is_bull_sw else "arrowDown",
                    "text": f"Ref {setup.get('side', '')}",
                    "category": "confirm",
                })

        markers.sort(key=lambda m: m["time"])
        return {
            "enabled": True,
            "status": str(smc.get("status") or "UNKNOWN"),
            "status_label": str(smc.get("status_label") or ""),
            "mtf": _json_safe(smc.get("mtf") or {}),
            "pullback": _json_safe(smc.get("pullback") or {}),
            "summary": _json_safe(summary),
            "poi_zones": poi_zones,
            "price_lines": price_lines,
            "markers": markers,
        }

    def get_chart_history(
        self,
        symbol: str = "^NSEI",
        timeframe: str = "5m",
        bars: int = 240,
        include_smc: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Return full OHLCV history, EMA/VWAP overlays, live quote, and SMC reference overlays."""
        t0 = time.perf_counter()
        tf = normalize_timeframe(timeframe)
        bars_clamped = max(60, min(int(bars), 500))
        cache_key = (symbol, tf, bars_clamped)
        now = time.monotonic()

        df_hist = pd.DataFrame()
        source = ""
        stale = False
        warning = ""

        if not force_refresh:
            with self._state_lock:
                cached = self._history_cache.get(cache_key)
                if cached and (now - float(cached["ts"])) < self.history_ttl_sec:
                    df_hist = cached["df"].copy()
                    source = str(cached["source"])
                    stale = bool(cached.get("stale", False))
                    warning = str(cached.get("warning", ""))

        if df_hist.empty:
            days = SUPPORTED_TIMEFRAMES[tf]["history_days"]
            fetched_df, source, stale, warning = self._fetch_candles_with_fallback(
                symbol, tf, days=days, flight_prefix="hist"
            )
            df_hist = self._prepare_unique_df(fetched_df)
            if not df_hist.empty:
                with self._state_lock:
                    self._history_cache[cache_key] = {
                        "ts": time.monotonic(),
                        "df": df_hist.copy(),
                        "source": source,
                        "stale": stale,
                        "warning": warning,
                    }
                    if not stale:
                        self._lkg_history[(symbol, tf)] = {
                            "ts": time.monotonic(),
                            "df": df_hist.copy(),
                            "source": source,
                        }

        quote, q_warn = self._fetch_quote_safe(symbol)
        if q_warn and not warning:
            warning = q_warn

        if df_hist.empty:
            return {
                "symbol": symbol,
                "timeframe": tf,
                "source": source or "Unavailable",
                "stale": True,
                "warning": warning or "No market data available",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "quote": quote or {},
                "candles": [],
                "ema9": [],
                "ema20": [],
                "vwap": [],
                "smc": self._build_smc_payload(symbol, tf, df_hist, bars_clamped, 0.0, False),
                "disclaimer": READ_ONLY_DISCLAIMER,
            }

        df_live = self._apply_quote_to_df(df_hist, quote)
        df_ind = add_intraday_indicators(df_live).tail(bars_clamped)
        series = self._serialize_series(df_ind)

        last_candle = series["candles"][-1] if series["candles"] else {}
        prev_candle = series["candles"][-2] if len(series["candles"]) >= 2 else last_candle
        ltp = sf((quote or {}).get("ltp"), sf(last_candle.get("close")))
        prev_close = sf((quote or {}).get("prev_close"), sf(prev_candle.get("close")))
        chg_pct = sf((quote or {}).get("change"))
        if chg_pct == 0.0 and prev_close > 0 and ltp > 0:
            chg_pct = round((ltp - prev_close) / prev_close * 100.0, 2)

        smc_payload = self._build_smc_payload(symbol, tf, df_live, bars_clamped, ltp, include_smc)
        catalog = {item["symbol"]: item for item in self.list_symbols()}
        sym_meta = catalog.get(symbol, {"symbol": symbol, "label": symbol, "category": "CUSTOM", "exchange": "NSE"})

        return {
            "symbol": symbol,
            "label": sym_meta.get("label", symbol),
            "meta": sym_meta,
            "timeframe": tf,
            "source": source,
            "stale": stale,
            "warning": warning,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "quote": {
                "ltp": _clean_float(ltp),
                "prev_close": _clean_float(prev_close),
                "change_pct": round(float(chg_pct), 2),
                "feed_time": str((quote or {}).get("feed_time") or ""),
            },
            **series,
            "smc": smc_payload,
            "disclaimer": READ_ONLY_DISCLAIMER,
        }

    def get_chart_updates(
        self,
        symbol: str = "^NSEI",
        timeframe: str = "5m",
        since: int | None = None,
        bars: int = 240,
        include_smc: bool = True,
    ) -> dict[str, Any]:
        """
        Fast incremental update endpoint:
        - Refreshes live LTP every call (2s cache) and tail candles every `tail_ttl_sec`.
        - Merges onto cached history and returns only changed/new bars (`time >= since` or last 3 bars)
          plus updated indicator tail and SMC overlay levels so frontend preserves zoom/pan seamlessly.
        """
        t0 = time.perf_counter()
        tf = normalize_timeframe(timeframe)
        bars_clamped = max(60, min(int(bars), 500))
        now = time.monotonic()

        with self._state_lock:
            lkg = self._lkg_history.get((symbol, tf))
            hist_cached = self._history_cache.get((symbol, tf, bars_clamped))
            tail_cached = self._tail_cache.get((symbol, tf))

        base_df = pd.DataFrame()
        source = "Angel One Live"
        stale = False
        warning = ""

        if lkg and isinstance(lkg.get("df"), pd.DataFrame) and not lkg["df"].empty:
            base_df = lkg["df"].copy()
            source = str(lkg.get("source") or source)
        elif hist_cached and isinstance(hist_cached.get("df"), pd.DataFrame) and not hist_cached["df"].empty:
            base_df = hist_cached["df"].copy()
            source = str(hist_cached.get("source") or source)

        # Fetch tail candles only when tail cache expires (keeps rapid LTP ticks lightweight)
        need_tail = base_df.empty or not tail_cached or (now - float(tail_cached["ts"])) >= self.tail_ttl_sec
        if need_tail:
            tail_days = SUPPORTED_TIMEFRAMES[tf]["tail_days"] if not base_df.empty else SUPPORTED_TIMEFRAMES[tf]["history_days"]
            t_df, t_src, t_stale, t_warn = self._fetch_candles_with_fallback(
                symbol, tf, days=tail_days, flight_prefix="tail"
            )
            t_clean = self._prepare_unique_df(t_df)
            if not t_clean.empty:
                with self._state_lock:
                    self._tail_cache[(symbol, tf)] = {"ts": time.monotonic(), "df": t_clean.copy()}
                if base_df.empty:
                    base_df = t_clean
                else:
                    combined = pd.concat([base_df, t_clean])
                    base_df = self._prepare_unique_df(combined).tail(max(bars_clamped + 60, 320))
                source = t_src
                stale = t_stale
                if not t_stale:
                    with self._state_lock:
                        self._lkg_history[(symbol, tf)] = {
                            "ts": time.monotonic(),
                            "df": base_df.copy(),
                            "source": t_src,
                        }
            if t_warn:
                warning = t_warn
        else:
            t_cached_df = tail_cached.get("df")
            if isinstance(t_cached_df, pd.DataFrame) and not t_cached_df.empty and not base_df.empty:
                base_df = self._prepare_unique_df(pd.concat([base_df, t_cached_df])).tail(max(bars_clamped + 60, 320))

        quote, q_warn = self._fetch_quote_safe(symbol)
        if q_warn and not warning:
            warning = q_warn

        if base_df.empty:
            return {
                "symbol": symbol,
                "timeframe": tf,
                "source": source,
                "stale": True,
                "warning": warning or "No data available for incremental update",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "quote": quote or {},
                "candles": [],
                "ema9": [],
                "ema20": [],
                "vwap": [],
                "smc": self._build_smc_payload(symbol, tf, base_df, bars_clamped, 0.0, False),
            }

        df_live = self._apply_quote_to_df(base_df, quote)
        df_ind = add_intraday_indicators(df_live).tail(bars_clamped)
        series = self._serialize_series(df_ind)

        all_candles = series["candles"]
        if since is not None and all_candles:
            # Always emit bars from `since` onwards (so forming candle updates in place) + ensure >=1 tail bar
            idx_start = max(0, len(all_candles) - 3)
            for idx, c in enumerate(all_candles):
                if c["time"] >= int(since):
                    idx_start = min(idx_start, idx)
                    break
            delta_slice = slice(idx_start, None)
        else:
            delta_slice = slice(max(0, len(all_candles) - 3), None)

        last_c = all_candles[-1] if all_candles else {}
        prev_c = all_candles[-2] if len(all_candles) >= 2 else last_c
        ltp = sf((quote or {}).get("ltp"), sf(last_c.get("close")))
        prev_close = sf((quote or {}).get("prev_close"), sf(prev_c.get("close")))
        chg_pct = sf((quote or {}).get("change"))
        if chg_pct == 0.0 and prev_close > 0 and ltp > 0:
            chg_pct = round((ltp - prev_close) / prev_close * 100.0, 2)

        smc_payload = self._build_smc_payload(symbol, tf, df_live, bars_clamped, ltp, include_smc)

        return {
            "symbol": symbol,
            "timeframe": tf,
            "source": source,
            "stale": stale,
            "warning": warning,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "quote": {
                "ltp": _clean_float(ltp),
                "prev_close": _clean_float(prev_close),
                "change_pct": round(float(chg_pct), 2),
                "feed_time": str((quote or {}).get("feed_time") or ""),
            },
            "candles": series["candles"][delta_slice],
            "ema9": series["ema9"][delta_slice],
            "ema20": series["ema20"][delta_slice],
            "vwap": series["vwap"][delta_slice],
            "smc": smc_payload,
        }


_DEFAULT_SERVICE: AngelChartService | None = None
_SERVICE_LOCK = threading.Lock()


def get_chart_service() -> AngelChartService:
    global _DEFAULT_SERVICE
    with _SERVICE_LOCK:
        if _DEFAULT_SERVICE is None:
            _DEFAULT_SERVICE = AngelChartService()
        return _DEFAULT_SERVICE
