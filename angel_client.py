"""Angel One SmartAPI live market data client + safe .env -> secrets.toml sync."""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import time as pytime
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from trading_engine import IST, normalize_ohlcv

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = PROJECT_DIR / "angelone.env"
DEFAULT_SECRETS_PATH = PROJECT_DIR / ".streamlit" / "secrets.toml"
SCRIP_CACHE_PATH = PROJECT_DIR / "angel_scrip_cache.json"
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

INDEX_TOKENS: dict[str, dict[str, str]] = {
    "^NSEI": {"exchange": "NSE", "symbol": "Nifty 50", "token": "99926000"},
    "^NSEBANK": {"exchange": "NSE", "symbol": "Nifty Bank", "token": "99926009"},
    "^INDIAVIX": {"exchange": "NSE", "symbol": "India VIX", "token": "99926017"},
    "^CNXIT": {"exchange": "NSE", "symbol": "Nifty IT", "token": "99926008"},
    "^CNXPHARMA": {"exchange": "NSE", "symbol": "Nifty Pharma", "token": "99926023"},
    "^CNXAUTO": {"exchange": "NSE", "symbol": "Nifty Auto", "token": "99926021"},
    "^CNXFMCG": {"exchange": "NSE", "symbol": "Nifty FMCG", "token": "99926022"},
    "^CNXMETAL": {"exchange": "NSE", "symbol": "Nifty Metal", "token": "99926030"},
    "^CNXENERGY": {"exchange": "NSE", "symbol": "Nifty Energy", "token": "99926018"},
}

ANGEL_INTERVAL_MAP = {
    "1m": "ONE_MINUTE",
    "1min": "ONE_MINUTE",
    "one_minute": "ONE_MINUTE",
    "5m": "FIVE_MINUTE",
    "5min": "FIVE_MINUTE",
    "five_minute": "FIVE_MINUTE",
    "15m": "FIFTEEN_MINUTE",
    "15min": "FIFTEEN_MINUTE",
    "fifteen_minute": "FIFTEEN_MINUTE",
    "1d": "ONE_DAY",
    "one_day": "ONE_DAY",
}


def resolve_angel_interval(interval: str) -> str | None:
    """Resolve UI/pandas/Angel interval aliases (e.g. '15m', '15min', 'FIFTEEN_MINUTE') to SmartAPI key."""
    key = str(interval or "").strip().lower()
    return ANGEL_INTERVAL_MAP.get(key)

_SESSION_LOCK = threading.Lock()
_SESSION_STATE: dict = {
    "client": None,
    "login_date": None,
    "login_ts": 0.0,
    "last_error": "",
}


def _parse_env_file(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    if not env_path.exists():
        return {}
    kv: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def sync_angel_env_to_secrets(
    env_path: Path = DEFAULT_ENV_PATH,
    secrets_path: Path = DEFAULT_SECRETS_PATH,
) -> list[str]:
    """Copy credentials from angelone.env into .streamlit/secrets.toml without printing secret values."""
    kv = _parse_env_file(env_path)
    if not kv:
        return []

    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[angel_one]",
        f'api_key = {json.dumps(kv.get("ANGEL_API_KEY", ""))}',
        f'client_code = {json.dumps(kv.get("ANGEL_CLIENT_CODE", ""))}',
        f'pin = {json.dumps(kv.get("ANGEL_PIN", ""))}',
        f'totp_secret = {json.dumps(kv.get("ANGEL_TOTP_KEY", ""))}',
    ]
    if kv.get("TELEGRAM_BOT_TOKEN") or kv.get("TELEGRAM_CHAT_ID"):
        lines.extend([
            "",
            "[telegram]",
            f'bot_token = {json.dumps(kv.get("TELEGRAM_BOT_TOKEN", ""))}',
            f'chat_id = {json.dumps(kv.get("TELEGRAM_CHAT_ID", ""))}',
        ])

    secrets_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [k for k, v in kv.items() if v]


def _extract_from_mapping(mapping: dict, aliases: tuple[str, ...]) -> str:
    lower_map = {str(k).strip().lower(): str(v).strip() for k, v in mapping.items() if v is not None}
    for key in aliases:
        val = lower_map.get(key.lower(), "")
        if val:
            return val
    return ""


def _load_secrets_dict(secrets_obj=None) -> dict:
    """Read secrets from st.secrets, with direct TOML fallback when running outside Streamlit."""
    if secrets_obj is not None:
        return dict(secrets_obj)
    try:
        d = dict(st.secrets)
        if d:
            return d
    except Exception:
        pass
    if DEFAULT_SECRETS_PATH.exists():
        try:
            return tomllib.loads(DEFAULT_SECRETS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def load_angel_credentials(secrets_obj=None) -> dict[str, str]:
    """Load Angel One credentials from st.secrets / secrets.toml, os.environ, or angelone.env."""
    try:
        sec_dict = _load_secrets_dict(secrets_obj)
        merged: dict = {}
        for section in ("angel_one", "angelone", "ANGEL_ONE"):
            if section in sec_dict and hasattr(sec_dict[section], "items"):
                merged.update(dict(sec_dict[section]))
        for k, v in sec_dict.items():
            if not hasattr(v, "items"):
                merged[k] = v

        creds = {
            "api_key": _extract_from_mapping(merged, ("api_key", "angel_api_key")),
            "client_code": _extract_from_mapping(merged, ("client_code", "angel_client_code", "client_id")),
            "pin": _extract_from_mapping(merged, ("pin", "angel_pin", "mpin")),
            "totp_secret": _extract_from_mapping(merged, ("totp_secret", "totp_key", "angel_totp_key", "angel_totp_secret", "totp")),
        }
        if all(creds.values()):
            return creds
    except Exception:
        pass

    kv = {**_parse_env_file(), **os.environ}
    return {
        "api_key": _extract_from_mapping(kv, ("ANGEL_API_KEY", "api_key")),
        "client_code": _extract_from_mapping(kv, ("ANGEL_CLIENT_CODE", "client_code")),
        "pin": _extract_from_mapping(kv, ("ANGEL_PIN", "pin")),
        "totp_secret": _extract_from_mapping(kv, ("ANGEL_TOTP_KEY", "ANGEL_TOTP_SECRET", "totp_secret")),
    }


def load_telegram_credentials(secrets_obj=None) -> dict[str, str]:
    """Load Telegram bot credentials from st.secrets / secrets.toml, os.environ, or angelone.env."""
    try:
        sec_dict = _load_secrets_dict(secrets_obj)
        merged: dict = {}
        if "telegram" in sec_dict and hasattr(sec_dict["telegram"], "items"):
            merged.update(dict(sec_dict["telegram"]))
        for k, v in sec_dict.items():
            if not hasattr(v, "items"):
                merged[k] = v

        creds = {
            "bot_token": _extract_from_mapping(merged, ("bot_token", "telegram_bot_token")),
            "chat_id": _extract_from_mapping(merged, ("chat_id", "telegram_chat_id")),
        }
        if all(creds.values()):
            return creds
    except Exception:
        pass
    kv = {**_parse_env_file(), **os.environ}
    return {
        "bot_token": _extract_from_mapping(kv, ("TELEGRAM_BOT_TOKEN", "bot_token")),
        "chat_id": _extract_from_mapping(kv, ("TELEGRAM_CHAT_ID", "chat_id")),
    }


def get_angel_status() -> dict:
    """Return Angel One package + credential availability."""
    has_pkg = (
        importlib.util.find_spec("SmartApi") is not None
        and importlib.util.find_spec("pyotp") is not None
    )
    creds = load_angel_credentials()
    has_secrets = all(bool(v) for v in creds.values())
    return {
        "configured": has_secrets,
        "package_installed": has_pkg,
        "ready": has_secrets and has_pkg,
    }


def reset_angel_session() -> None:
    """Clear the cached SmartConnect session so next call re-authenticates."""
    with _SESSION_LOCK:
        _SESSION_STATE["client"] = None
        _SESSION_STATE["login_date"] = None
        _SESSION_STATE["login_ts"] = 0.0
        _SESSION_STATE["last_error"] = ""


def get_smart_connect(force_refresh: bool = False):
    """
    Create and reuse an authenticated SmartConnect session.
    Never caches failed (None) logins and automatically re-logins on a new IST day or after 4h.
    """
    status = get_angel_status()
    if not status["ready"]:
        return None

    now_ist = datetime.now(IST)
    today = now_ist.date()
    now_ts = pytime.time()

    with _SESSION_LOCK:
        client = _SESSION_STATE["client"]
        same_day = _SESSION_STATE["login_date"] == today
        fresh = (now_ts - float(_SESSION_STATE["login_ts"])) < 4 * 3600
        if not force_refresh and client is not None and same_day and fresh:
            return client

        creds = load_angel_credentials()
        last_err = ""
        for attempt in range(2):
            try:
                import pyotp
                from SmartApi import SmartConnect

                smart = SmartConnect(api_key=creds["api_key"])
                totp = pyotp.TOTP(creds["totp_secret"]).now()
                resp = smart.generateSession(creds["client_code"], creds["pin"], totp)
                if isinstance(resp, dict) and resp.get("status"):
                    _SESSION_STATE["client"] = smart
                    _SESSION_STATE["login_date"] = today
                    _SESSION_STATE["login_ts"] = pytime.time()
                    _SESSION_STATE["last_error"] = ""
                    return smart
                last_err = str((resp or {}).get("message") or "Login rejected")
            except Exception as exc:
                last_err = str(exc)[:120]
            if attempt == 0:
                pytime.sleep(0.4)

        _SESSION_STATE["client"] = None
        _SESSION_STATE["last_error"] = last_err
        return None


def get_angel_connection_info() -> dict:
    """Return live Angel One session state (attempts login if credentials are ready)."""
    st_info = get_angel_status()
    if not st_info["ready"]:
        return {**st_info, "connected": False, "last_error": "Credentials/package missing"}
    client = get_smart_connect()
    return {
        **st_info,
        "connected": client is not None,
        "last_error": _SESSION_STATE.get("last_error", ""),
    }


@st.cache_data(ttl="12h", max_entries=2)
def get_nse_token_map() -> dict[str, dict[str, str]]:
    """Load NSE stock/index token map from local disk cache or Angel One ScripMaster."""
    token_map: dict[str, dict[str, str]] = dict(INDEX_TOKENS)

    if SCRIP_CACHE_PATH.exists():
        age = datetime.now().timestamp() - SCRIP_CACHE_PATH.stat().st_mtime
        if age < 86400:
            try:
                cached = json.loads(SCRIP_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and len(cached) > 50 and "^NSEI_FUT" in cached:
                    token_map.update(cached)
                    return token_map
            except Exception:
                pass

    try:
        resp = requests.get(SCRIP_MASTER_URL, timeout=15)
        if resp.status_code == 200:
            items = resp.json()
            eq_map: dict[str, dict[str, str]] = {}
            today_d = datetime.now(IST).date()
            fut_candidates: dict[str, list[tuple]] = {"NIFTY": [], "BANKNIFTY": []}
            opt_expiries: dict[str, list] = {"NIFTY": [], "BANKNIFTY": []}

            for row in items:
                exch = row.get("exch_seg")
                if exch == "NSE":
                    sym = str(row.get("symbol", ""))
                    tok = str(row.get("token", ""))
                    if sym.endswith("-EQ") and tok:
                        yf_ticker = f"{sym[:-3]}.NS"
                        eq_map[yf_ticker] = {"exchange": "NSE", "symbol": sym, "token": tok}
                elif exch == "NFO":
                    nm = str(row.get("name", ""))
                    itype = str(row.get("instrumenttype", ""))
                    exp_s = str(row.get("expiry", ""))
                    tok = str(row.get("token", ""))
                    sym = str(row.get("symbol", ""))
                    if nm in fut_candidates and exp_s and tok:
                        try:
                            exp_d = datetime.strptime(exp_s, "%d%b%Y").date()
                            if exp_d >= today_d:
                                if itype == "FUTIDX":
                                    fut_candidates[nm].append((exp_d, sym, tok, exp_s))
                                elif itype == "OPTIDX":
                                    opt_expiries[nm].append((exp_d, exp_s))
                        except Exception:
                            pass

            if fut_candidates["NIFTY"]:
                fut_candidates["NIFTY"].sort(key=lambda x: x[0])
                _, sym, tok, exp_s = fut_candidates["NIFTY"][0]
                eq_map["^NSEI_FUT"] = {"exchange": "NFO", "symbol": sym, "token": tok, "expiry": exp_s}
            if fut_candidates["BANKNIFTY"]:
                fut_candidates["BANKNIFTY"].sort(key=lambda x: x[0])
                _, sym, tok, exp_s = fut_candidates["BANKNIFTY"][0]
                eq_map["^NSEBANK_FUT"] = {"exchange": "NFO", "symbol": sym, "token": tok, "expiry": exp_s}
            for nm, key in [("NIFTY", "^NSEI_EXP"), ("BANKNIFTY", "^NSEBANK_EXP")]:
                if opt_expiries[nm]:
                    opt_expiries[nm].sort(key=lambda x: x[0])
                    eq_map[key] = {"exchange": "NFO", "symbol": nm, "token": "", "expiry": opt_expiries[nm][0][1]}

            if eq_map:
                SCRIP_CACHE_PATH.write_text(json.dumps(eq_map), encoding="utf-8")
                token_map.update(eq_map)
    except Exception:
        pass

    return token_map


def _is_token_expired_resp(resp: object) -> bool:
    if not isinstance(resp, dict):
        return False
    code = str(resp.get("errorcode", "")).upper()
    msg = str(resp.get("message", "")).lower()
    return code in {"AG8001", "AG8002", "AB1010"} or "invalid token" in msg or "token" in msg and not resp.get("status")


def fetch_angel_candles(
    ticker: str,
    interval: str = "5m",
    days: int = 5,
    to_ist: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV historical/intraday candles from Angel One SmartAPI with auto-retry on expired token."""
    angel_iv = resolve_angel_interval(interval)
    if not angel_iv:
        return pd.DataFrame()

    tmap = get_nse_token_map()
    info = tmap.get(ticker)
    if not info or not info.get("token"):
        return pd.DataFrame()

    now_ist = datetime.now(IST)
    from_dt = now_ist - timedelta(days=days)
    params = {
        "exchange": info["exchange"],
        "symboltoken": info["token"],
        "interval": angel_iv,
        "fromdate": from_dt.strftime("%Y-%m-%d 09:00"),
        "todate": now_ist.strftime("%Y-%m-%d %H:%M"),
    }

    for attempt in range(2):
        smart = get_smart_connect(force_refresh=(attempt == 1))
        if smart is None:
            return pd.DataFrame()
        try:
            resp = smart.getCandleData(params)
            if isinstance(resp, dict) and resp.get("status"):
                rows = resp.get("data") or []
                if not rows:
                    return pd.DataFrame()
                df = pd.DataFrame(rows, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
                df["Datetime"] = pd.to_datetime(df["Datetime"])
                df = df.set_index("Datetime")
                return normalize_ohlcv(df, to_ist=to_ist)
            if attempt == 0 and _is_token_expired_resp(resp):
                continue
        except Exception:
            if attempt == 0:
                pytime.sleep(0.35)
                continue
        break
    return pd.DataFrame()


def fetch_angel_quotes(tickers: tuple[str, ...] | list[str]) -> dict[str, dict]:
    """Batch-fetch exact live NSE LTP, Prev Close, and % Change in 1-2 API calls via getMarketData."""
    smart = get_smart_connect()
    if smart is None:
        return {}

    tmap = get_nse_token_map()
    tok_to_ticker: dict[str, str] = {}
    nse_tokens: list[str] = []
    for tkr in tickers:
        info = tmap.get(tkr)
        if info and info.get("exchange") == "NSE" and info.get("token"):
            tok = str(info["token"])
            tok_to_ticker[tok] = tkr
            nse_tokens.append(tok)

    if not nse_tokens:
        return {}

    out: dict[str, dict] = {}
    for i in range(0, len(nse_tokens), 50):
        chunk = nse_tokens[i:i + 50]
        try:
            resp = smart.getMarketData("FULL", {"NSE": chunk})
            if not isinstance(resp, dict) or not resp.get("status"):
                if _is_token_expired_resp(resp):
                    smart = get_smart_connect(force_refresh=True)
                    if smart is not None:
                        resp = smart.getMarketData("FULL", {"NSE": chunk})
            if isinstance(resp, dict) and resp.get("status"):
                fetched = (resp.get("data") or {}).get("fetched") or []
                for row in fetched:
                    tok = str(row.get("symbolToken", ""))
                    tkr = tok_to_ticker.get(tok)
                    if not tkr:
                        continue
                    ltp = float(row.get("ltp") or 0.0)
                    prev_close = float(row.get("close") or 0.0)
                    pct = float(row.get("percentChange") or 0.0)
                    if pct == 0.0 and prev_close > 0 and ltp > 0:
                        pct = round((ltp - prev_close) / prev_close * 100.0, 2)
                    out[tkr] = {
                        "ltp": round(ltp, 2),
                        "prev_close": round(prev_close, 2),
                        "change": round(pct, 2),
                        "open": round(float(row.get("open") or 0.0), 2),
                        "high": round(float(row.get("high") or 0.0), 2),
                        "low": round(float(row.get("low") or 0.0), 2),
                        "volume": int(row.get("tradeVolume") or 0),
                        "feed_time": str(row.get("exchFeedTime") or ""),
                    }
        except Exception:
            pass
    return out


def fetch_angel_pcr() -> dict[str, float]:
    """Fetch live Put-Call Ratio (PCR) from Angel One for Nifty & Bank Nifty."""
    smart = get_smart_connect()
    if smart is None:
        return {}
    try:
        resp = smart.putCallRatio()
        if not isinstance(resp, dict) or not resp.get("status"):
            return {}
        out: dict[str, float] = {}
        for row in resp.get("data") or []:
            sym = str(row.get("tradingSymbol", "")).upper()
            pcr = row.get("pcr")
            if pcr is not None and ("NIFTY" in sym):
                out[sym] = float(pcr)
        return out
    except Exception:
        return {}


DEFAULT_TG_CACHE_PATH = PROJECT_DIR / "telegram_sent_cache.json"


def _load_tg_sent_keys(cache_path: Path = DEFAULT_TG_CACHE_PATH) -> list[str]:
    if not cache_path.exists():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def has_sent_telegram_key(key: str, cache_path: Path = DEFAULT_TG_CACHE_PATH) -> bool:
    """Return True if this Telegram alert key was already persisted as sent."""
    return key in _load_tg_sent_keys(cache_path)


def mark_telegram_key_sent(key: str, cache_path: Path = DEFAULT_TG_CACHE_PATH, max_items: int = 200) -> None:
    """Persist a sent Telegram alert key so page reloads do not re-send duplicate alerts."""
    keys = _load_tg_sent_keys(cache_path)
    if key in keys:
        return
    keys.append(key)
    keys = keys[-max_items:]
    try:
        cache_path.write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


_LAST_TG_ERROR = ""


def get_last_telegram_error() -> str:
    """Return the last Telegram send error message (if any)."""
    return _LAST_TG_ERROR


def send_telegram_alert(message: str) -> bool:
    """Send a short trade summary message to the configured Telegram chat."""
    global _LAST_TG_ERROR
    creds = load_telegram_credentials()
    if not all(creds.values()):
        _LAST_TG_ERROR = "TELEGRAM_BOT_TOKEN किंवा TELEGRAM_CHAT_ID रिकामे आहे."
        return False
    try:
        url = f"https://api.telegram.org/bot{creds['bot_token']}/sendMessage"
        resp = requests.post(url, json={"chat_id": creds["chat_id"], "text": message}, timeout=6)
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and bool(data.get("ok")):
            _LAST_TG_ERROR = ""
            return True
        _LAST_TG_ERROR = str(data.get("description") or f"HTTP {resp.status_code}")
        return False
    except Exception as exc:
        _LAST_TG_ERROR = str(exc)
        return False
