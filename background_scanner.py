"""Standalone Background SMC Telegram Scanner (runs without an open browser tab)."""

from __future__ import annotations

import argparse
import logging
import time as pytime
from datetime import datetime
from pathlib import Path

import pandas as pd

from angel_client import (
    DEFAULT_TG_CACHE_PATH,
    get_last_telegram_error,
    has_sent_telegram_key,
    load_telegram_credentials,
    mark_telegram_key_sent,
    send_telegram_alert,
)
from data_fetcher import fetch_live_chart_ohlcv
from liquidity_scalping import (
    analyze_liquidity_scalping,
    format_smc_telegram_message,
    summarize_live_chart_levels,
)
from trading_engine import IST, get_market_session_status

PROJECT_DIR = Path(__file__).resolve().parent
SCANNER_LOG_PATH = PROJECT_DIR / "logs" / "scanner.log"

DEFAULT_WATCHLIST: tuple[tuple[str, str, str], ...] = (
    ("NIFTY 50", "^NSEI", ""),
    ("BANK NIFTY", "^NSEBANK", ""),
)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("navjyot_smc_scanner")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    stream_h = logging.StreamHandler()
    stream_h.setFormatter(fmt)
    logger.addHandler(stream_h)
    try:
        SCANNER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_h = logging.FileHandler(SCANNER_LOG_PATH, encoding="utf-8")
        file_h.setFormatter(fmt)
        logger.addHandler(file_h)
    except Exception:
        pass
    return logger


def _fetch_uncached(ticker: str, interval: str) -> tuple[pd.DataFrame, str]:
    """Call underlying live candle fetcher bypassing Streamlit's UI cache."""
    fn = getattr(fetch_live_chart_ohlcv, "__wrapped__", fetch_live_chart_ohlcv)
    return fn(ticker, interval=interval)


def _is_stale_confirmation(confirm_time: object, now: datetime, max_age_mins: int) -> bool:
    """Return True if max_age_mins > 0 and confirm_time is older than max_age_mins."""
    if max_age_mins <= 0 or confirm_time is None:
        return False
    try:
        ct = pd.Timestamp(confirm_time)
        ct_dt = ct.tz_localize(IST) if ct.tzinfo is None else ct.tz_convert(IST)
        age_mins = (now - ct_dt.to_pydatetime()).total_seconds() / 60.0
        return age_mins > max_age_mins
    except Exception:
        return False


def scan_once(
    watchlist: tuple[tuple[str, str, str], ...] = DEFAULT_WATCHLIST,
    timeframes: tuple[str, ...] = ("5m", "15m"),
    force: bool = False,
    now_ist: datetime | None = None,
    cache_path: Path = DEFAULT_TG_CACHE_PATH,
    max_age_mins: int = 0,
) -> list[dict]:
    """
    Scan configured instruments/timeframes once and send Marathi Telegram alerts
    for newly confirmed BUY CALL / BUY PUT SMC signals (deduplicated).
    """
    logger = _configure_logger()
    now = now_ist or datetime.now(IST)
    session = get_market_session_status(now)

    if not force and not session.get("is_live_market", False):
        logger.info("Market closed (%s) — skipping background scan.", session.get("phase"))
        return []

    creds = load_telegram_credentials()
    if not all(creds.values()):
        logger.warning("Telegram credentials missing; skipping background scan.")
        return []

    results: list[dict] = []
    for name, ticker, prefix in watchlist:
        df_5m, src_5m = _fetch_uncached(ticker, "5m")
        df_15m, src_15m = _fetch_uncached(ticker, "15m")

        for tf in timeframes:
            df_chart = df_5m if tf == "5m" else (df_15m if tf == "15m" else _fetch_uncached(ticker, tf)[0])
            if df_chart is None or df_chart.empty:
                logger.info("%s (%s): no candles available.", name, tf)
                continue

            ltp = float(df_chart["Close"].iloc[-1])
            smc = analyze_liquidity_scalping(
                df_chart_raw=df_chart,
                df_5m_raw=df_5m,
                df_15m_raw=df_15m,
                timeframe=tf,
            )
            hud = summarize_live_chart_levels(smc, ltp=ltp, prefix=prefix)
            action = hud["action_label"]
            sent = False

            if action in {"BUY CALL", "BUY PUT"} and not hud.get("trap_risk"):
                confirm_raw = (smc.get("sweep") or {}).get("confirm_time")
                confirm_ts = str(confirm_raw or "")
                sig_key = f"{ticker}|{tf}|{action}|{confirm_ts}"
                if _is_stale_confirmation(confirm_raw, now, max_age_mins):
                    logger.info("Skipping older %s (%s) confirmation %s (> %dm).", name, tf, confirm_ts, max_age_mins)
                elif not has_sent_telegram_key(sig_key, cache_path=cache_path):
                    msg = format_smc_telegram_message(
                        instrument_name=name,
                        timeframe=tf,
                        ltp=ltp,
                        hud_levels=hud,
                        prefix=prefix,
                    )
                    if send_telegram_alert(msg):
                        mark_telegram_key_sent(sig_key, cache_path=cache_path)
                        sent = True
                        logger.info("SENT Telegram [%s %s]: %s @ %s (%s)", name, tf, action, hud["buy_text"], hud.get("alignment_status", ""))
                    else:
                        logger.error("FAILED Telegram [%s %s]: %s", name, tf, get_last_telegram_error())
                else:
                    logger.info("Already sent %s (%s) %s — deduplicated.", name, tf, confirm_ts)
            else:
                pb_info = "TRAP RISK" if hud.get("trap_risk") else (hud.get("pullback_label") or "-")
                logger.info(
                    "%s (%s) [%s/%s]: %s | %s | Pullback: %s (LTP %.2f)",
                    name, tf, src_5m, src_15m, action, hud.get("alignment_status", ""), pb_info, ltp,
                )

            results.append({
                "name": name,
                "ticker": ticker,
                "tf": tf,
                "action": action,
                "alignment": hud.get("alignment_status", ""),
                "trap_risk": bool(hud.get("trap_risk")),
                "sent": sent,
            })

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Navjyot Terminal Background SMC Telegram Scanner")
    parser.add_argument("--once", action="store_true", help="Run a single scan cycle and exit")
    parser.add_argument("--force", action="store_true", help="Scan even outside 09:15-15:30 IST market hours")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between scans in loop mode (default: 60)")
    parser.add_argument("--timeframes", default="5m,15m", help="Comma-separated timeframes (default: 5m,15m)")
    parser.add_argument("--max-age-mins", type=int, default=0, help="Ignore confirmations older than N minutes (useful for cloud cron)")
    args = parser.parse_args()

    tfs = tuple(x.strip() for x in args.timeframes.split(",") if x.strip()) or ("5m", "15m")
    logger = _configure_logger()

    if args.once:
        scan_once(timeframes=tfs, force=args.force, max_age_mins=args.max_age_mins)
        return 0

    logger.info("Navjyot Terminal Background Scanner started (interval=%ss, timeframes=%s)", args.interval, tfs)
    while True:
        try:
            scan_once(timeframes=tfs, force=args.force, max_age_mins=args.max_age_mins)
        except Exception as exc:
            logger.exception("Scanner cycle failed: %s", exc)
        pytime.sleep(max(15, int(args.interval)))


if __name__ == "__main__":
    raise SystemExit(main())
