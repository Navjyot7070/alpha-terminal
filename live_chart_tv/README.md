# Navjyot Terminal — Live Chart Prototype (FastAPI + TradingView Lightweight Charts)

Read-only analytical live-chart prototype built in an isolated folder (`live_chart_tv/`) without altering the existing Streamlit application.

## Features
- **Smooth Canvas Charting:** Powered by TradingView Lightweight Charts v4.2.1 (candlesticks, volume histogram, EMA 9/20, VWAP, custom POI zone boxes, horizontal EQH/EQL/PDH/PDL reference lines, and BOS/Sweep markers).
- **Zoom & Pan Preservation:** Live ticks use `/api/chart/updates` and incremental `series.update(...)` so zooming, panning, and crosshair inspection stay fluid without page reloads.
- **Angel One Pipeline (Read-Only):** Reuses `angel_client.py` session/secrets/tokens with single-flight coalescing, bounded request timeouts, TTL caches, and last-known-good (LKG) fallback.
- **Analytical Disclaimer:** For visualization and analytical study only — not trading advice, no order placement.

## Run Locally
From `d:\Navjyot\alfa terminal`:

```powershell
python -m uvicorn live_chart_tv.app:app --host 0.0.0.0 --port 8505
```

Then open `http://localhost:8505`.
