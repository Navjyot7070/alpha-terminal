"""JSON-backed Paper Trade Journal for tracking simulated trades and P&L."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from trading_engine import IST

DEFAULT_TRADES_PATH = Path(__file__).resolve().parent / "paper_trades.json"


def load_trades(path: Path = DEFAULT_TRADES_PATH) -> list[dict]:
    """Load saved paper trades from disk."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_trades(trades: list[dict], path: Path = DEFAULT_TRADES_PATH) -> None:
    """Persist paper trades to disk."""
    path.write_text(json.dumps(trades, ensure_ascii=False, indent=2), encoding="utf-8")


def add_paper_trade(
    name: str,
    ticker: str,
    side: str,
    qty: int,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    trade_type: str = "Intraday",
    note: str = "",
    path: Path = DEFAULT_TRADES_PATH,
) -> dict:
    """Append a new open paper trade and persist it."""
    trades = load_trades(path)
    trade = {
        "id": uuid.uuid4().hex[:8],
        "created_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "name": name,
        "ticker": ticker,
        "side": "SELL" if "SELL" in side.upper() or "PUT" in side.upper() else "BUY",
        "trade_type": trade_type,
        "qty": max(1, int(qty)),
        "entry": round(float(entry), 2),
        "sl": round(float(sl), 2),
        "t1": round(float(t1), 2),
        "t2": round(float(t2), 2),
        "status": "OPEN",
        "exit_price": None,
        "closed_at": None,
        "pnl": 0.0,
        "note": note,
    }
    trades.insert(0, trade)
    save_trades(trades, path)
    return trade


def close_paper_trade(trade_id: str, exit_price: float, path: Path = DEFAULT_TRADES_PATH) -> bool:
    """Close an open paper trade at exit_price and compute realized P&L."""
    trades = load_trades(path)
    updated = False
    for t in trades:
        if t.get("id") == trade_id and t.get("status") == "OPEN":
            ep = round(float(exit_price), 2)
            qty = int(t.get("qty", 1))
            entry = float(t.get("entry", ep))
            pnl = (entry - ep) * qty if t.get("side") == "SELL" else (ep - entry) * qty
            t["status"] = "CLOSED"
            t["exit_price"] = ep
            t["closed_at"] = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
            t["pnl"] = round(pnl, 2)
            updated = True
            break
    if updated:
        save_trades(trades, path)
    return updated


def delete_paper_trade(trade_id: str, path: Path = DEFAULT_TRADES_PATH) -> bool:
    """Delete a trade from the journal."""
    trades = load_trades(path)
    new_trades = [t for t in trades if t.get("id") != trade_id]
    if len(new_trades) == len(trades):
        return False
    save_trades(new_trades, path)
    return True


def summarize_paper_trades(trades: list[dict], ltp_map: dict[str, float]) -> dict:
    """Compute open/closed counts, unrealized P&L, realized P&L, and win rate."""
    open_trades = [t for t in trades if t.get("status") == "OPEN"]
    closed_trades = [t for t in trades if t.get("status") == "CLOSED"]

    unrealized = 0.0
    for t in open_trades:
        ltp = float(ltp_map.get(t.get("ticker", ""), t.get("entry", 0.0)))
        qty = int(t.get("qty", 1))
        entry = float(t.get("entry", ltp))
        pnl = (entry - ltp) * qty if t.get("side") == "SELL" else (ltp - entry) * qty
        unrealized += pnl

    realized = sum(float(t.get("pnl", 0.0)) for t in closed_trades)
    wins = sum(1 for t in closed_trades if float(t.get("pnl", 0.0)) > 0)
    win_rate = round((wins / len(closed_trades) * 100.0), 1) if closed_trades else 0.0

    return {
        "open_count": len(open_trades),
        "closed_count": len(closed_trades),
        "unrealized_pnl": round(unrealized, 2),
        "realized_pnl": round(realized, 2),
        "win_rate": win_rate,
    }
