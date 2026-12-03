"""Angel One SmartAPI live market data client + safe .env -> secrets.toml sync."""

from __future__ import annotations

import importlib.util
import json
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
    "5m": "FIVE_MINUTE",
    "15m": "FIFTEEN_MINUTE",
    "1d": "ONE_DAY",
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


def load_angel_credentials() -> dict[str, str]:
    """Load Angel One credentials from st.secrets, with fallback to angelone.env."""
    try:
        cfg = st.secrets.get("angel_one", {})
        creds = {
            "api_key": str(cfg.get("api_key", "")),
            "client_code": str(cfg.get("client_code", "")),
            "pin": str(cfg.get("pin", "")),
            "totp_secret": str(cfg.get("totp_secret", "")),
        }
        if all(creds.values()):
            return creds
    except Exception:
        pass

    kv = _parse_env_file()
    return {
        "api_key": kv.get("ANGEL_API_KEY", ""),
        "client_code": kv.get("ANGEL_CLIENT_CODE", ""),
        "pin": kv.get("ANGEL_PIN", ""),
        "totp_secret": kv.get("ANGEL_TOTP_KEY", ""),
    }


def load_telegram_credentials() -> dict[str, str]:
    """Load Telegram bot credentials from st.secrets or angelone.env."""
    try:
        cfg = st.secrets.get("telegram", {})
        creds = {
            "bot_token": str(cfg.get("bot_token", "")),
            "chat_id": str(cfg.get("chat_id", "")),
        }
        if all(creds.values()):
            return creds
    except Exception:
        pass
    kv = _parse_env_file()
    return {
        "bot_token": kv.get("TELEGRAM_BOT_TOKEN", ""),
        "chat_id": kv.get("TELEGRAM_CHAT_ID", ""),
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


@st.cache_resource(ttl="4h")
def get_smart_connect():
    """Create and cache an authenticated SmartConnect session."""
    status = get_angel_status()
    if not status["ready"]:
        return None
    creds = load_angel_credentials()
    try:
        import pyotp
        from SmartApi import SmartConnect

        smart = SmartConnect(api_key=creds["api_key"])
        totp = pyotp.TOTP(creds["totp_secret"]).now()
        resp = smart.generateSession(creds["client_code"], creds["pin"], totp)
        if isinstance(resp, dict) and resp.get("status"):
            return smart
    except Exception:
        pass
    return None


@st.cache_data(ttl="12h", max_entries=2)
def get_nse_token_map() -> dict[str, dict[str, str]]:
    """Load NSE stock/index token map from local disk cache or Angel One ScripMaster."""
    token_map: dict[str, dict[str, str]] = dict(INDEX_TOKENS)

    # Check disk cache (< 24h old) first to avoid downloading ~25MB JSON repeatedly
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
                exp_d, sym, tok, exp_s = fut_candidates["NIFTY"][0]
                eq_map["^NSEI_FUT"] = {"exchange": "NFO", "symbol": sym, "token": tok, "expiry": exp_s}
            if fut_candidates["BANKNIFTY"]:
                fut_candidates["BANKNIFTY"].sort(key=lambda x: x[0])
                exp_d, sym, tok, exp_s = fut_candidates["BANKNIFTY"][0]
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


def fetch_angel_candles(
    ticker: str,
    interval: str = "5m",
    days: int = 5,
    to_ist: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV historical/intraday candles from Angel One SmartAPI."""
    angel_iv = ANGEL_INTERVAL_MAP.get(interval)
    if not angel_iv:
        return pd.DataFrame()

    smart = get_smart_connect()
    if smart is None:
        return pd.DataFrame()

    tmap = get_nse_token_map()
    info = tmap.get(ticker)
    if not info:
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

    try:
        resp = smart.getCandleData(params)
        if not isinstance(resp, dict) or not resp.get("status"):
            return pd.DataFrame()
        rows = resp.get("data") or []
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df = df.set_index("Datetime")
        return normalize_ohlcv(df, to_ist=to_ist)
    except Exception:
        return pd.DataFrame()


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


def send_telegram_alert(message: str) -> bool:
    """Send a short trade summary message to the configured Telegram chat."""
    creds = load_telegram_credentials()
    if not all(creds.values()):
        return False
    try:
        url = f"https://api.telegram.org/bot{creds['bot_token']}/sendMessage"
        resp = requests.post(url, json={"chat_id": creds["chat_id"], "text": message}, timeout=6)
        return resp.status_code == 200 and bool(resp.json().get("ok"))
    except Exception:
        return False
