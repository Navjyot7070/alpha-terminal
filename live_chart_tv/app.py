"""FastAPI backend serving read-only Angel One OHLCV + SMC overlays to TradingView Lightweight Charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .angel_pipeline import READ_ONLY_DISCLAIMER, get_chart_service

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Navjyot Terminal — Live Chart Prototype (Read-Only)",
    description=READ_ONLY_DISCLAIMER,
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _no_store_json(payload: dict[str, Any]) -> JSONResponse:
    return JSONResponse(
        content=payload,
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
async def api_health() -> JSONResponse:
    svc = get_chart_service()
    data = await run_in_threadpool(svc.get_health)
    return _no_store_json(data)


@app.get("/api/symbols")
async def api_symbols() -> JSONResponse:
    svc = get_chart_service()
    symbols = await run_in_threadpool(svc.list_symbols)
    return _no_store_json({"symbols": symbols, "count": len(symbols)})


@app.get("/api/chart/history")
async def api_chart_history(
    symbol: str = Query(default="^NSEI", min_length=1, max_length=32),
    timeframe: str = Query(default="5m", min_length=1, max_length=20),
    bars: int = Query(default=240, ge=60, le=500),
    include_smc: bool = Query(default=True),
    refresh: bool = Query(default=False),
) -> JSONResponse:
    svc = get_chart_service()
    data = await run_in_threadpool(
        svc.get_chart_history,
        symbol=symbol.strip(),
        timeframe=timeframe.strip(),
        bars=bars,
        include_smc=include_smc,
        force_refresh=refresh,
    )
    return _no_store_json(data)


@app.get("/api/chart/updates")
async def api_chart_updates(
    symbol: str = Query(default="^NSEI", min_length=1, max_length=32),
    timeframe: str = Query(default="5m", min_length=1, max_length=20),
    since: int | None = Query(default=None),
    bars: int = Query(default=240, ge=60, le=500),
    include_smc: bool = Query(default=True),
) -> JSONResponse:
    svc = get_chart_service()
    data = await run_in_threadpool(
        svc.get_chart_updates,
        symbol=symbol.strip(),
        timeframe=timeframe.strip(),
        since=since,
        bars=bars,
        include_smc=include_smc,
    )
    return _no_store_json(data)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("live_chart_tv.app:app", host="0.0.0.0", port=8505, reload=False)
