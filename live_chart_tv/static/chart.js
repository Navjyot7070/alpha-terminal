(() => {
  "use strict";

  const IST_TIME_FMT = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });

  const IST_AXIS_FMT = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });

  const IST_DATE_AXIS_FMT = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
  });

  function fmtPrice(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "--";
    return n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtEpochIST(epochSec) {
    if (!epochSec) return "--";
    return IST_TIME_FMT.format(new Date(Number(epochSec) * 1000)) + " IST";
  }

  /**
   * Custom TradingView Lightweight Charts v4.2 series primitive to paint
   * Order Block / FVG POI rectangles behind candles while staying pinned during zoom & pan.
   */
  class POIZonePrimitive {
    constructor() {
      this._zones = [];
      this._series = null;
      this._chart = null;
      this._requestUpdate = null;
    }

    attached({ chart, series, requestUpdate }) {
      this._chart = chart;
      this._series = series;
      this._requestUpdate = requestUpdate;
    }

    detached() {
      this._chart = null;
      this._series = null;
      this._requestUpdate = null;
    }

    setZones(zones) {
      this._zones = Array.isArray(zones) ? zones : [];
      if (this._requestUpdate) {
        this._requestUpdate();
      }
    }

    updateAllViews() {}

    paneViews() {
      const self = this;
      return [
        {
          zOrder() {
            return "bottom";
          },
          renderer() {
            return {
              draw(target) {
                if (!self._chart || !self._series || !self._zones.length) return;
                target.useMediaCoordinateSpace((scope) => {
                  const ctx = scope.context;
                  const width = scope.mediaSize.width;
                  const height = scope.mediaSize.height;
                  const timeScale = self._chart.timeScale();

                  for (const z of self._zones) {
                    try {
                      const yHigh = self._series.priceToCoordinate(Number(z.high));
                      const yLow = self._series.priceToCoordinate(Number(z.low));
                      if (yHigh === null || yLow === null) continue;

                      const top = Math.min(yHigh, yLow);
                      const bottom = Math.max(yHigh, yLow);
                      const boxH = Math.max(bottom - top, 2);
                      if (bottom < 0 || top > height) continue;

                      let xStart = timeScale.timeToCoordinate(Number(z.start_time));
                      let xEnd = timeScale.timeToCoordinate(Number(z.end_time));
                      if (xStart === null) xStart = 0;
                      if (xEnd === null) xEnd = width;

                      const left = Math.max(0, Math.min(xStart, width));
                      const right = Math.min(width, Math.max(xEnd + 28, left + 40));
                      const boxW = right - left;
                      if (boxW <= 1) continue;

                      ctx.save();
                      ctx.fillStyle = z.fill_color || "rgba(56, 189, 248, 0.14)";
                      ctx.fillRect(left, top, boxW, boxH);

                      ctx.strokeStyle = z.border_color || "#38bdf8";
                      ctx.lineWidth = z.is_high_prob ? 1.25 : 0.9;
                      if (ctx.setLineDash) {
                        ctx.setLineDash(z.is_high_prob ? [5, 3] : [3, 3]);
                      }
                      ctx.strokeRect(left, top, boxW, boxH);

                      if (ctx.setLineDash) ctx.setLineDash([]);
                      const tag = (z.label || "POI").slice(0, 26);
                      ctx.font = "600 10px JetBrains Mono, Consolas, monospace";
                      const textW = ctx.measureText(tag).width;
                      const labelX = Math.max(6, Math.min(left + 6, width - textW - 14));
                      const labelY = top + 12 <= height - 4 ? top + 12 : top - 4;
                      ctx.fillStyle = "rgba(5, 10, 20, 0.78)";
                      ctx.fillRect(labelX - 3, labelY - 9, textW + 6, 12);
                      ctx.fillStyle = z.border_color || "#bae6fd";
                      ctx.fillText(tag, labelX, labelY);
                      ctx.restore();
                    } catch (_) {
                      // Skip individual malformed zone without breaking frame
                    }
                  }
                });
              },
            };
          },
        },
      ];
    }
  }

  // Application State
  const state = {
    symbol: "^NSEI",
    symbolLabel: "NIFTY 50",
    timeframe: "5m",
    bars: 240,
    lastEpoch: null,
    barByTime: new Map(),
    ema9ByTime: new Map(),
    ema20ByTime: new Map(),
    vwapByTime: new Map(),
    loadSeq: 0,
    histAbort: null,
    updAbort: null,
    updInFlight: false,
    pollTimer: null,
    priceLineRefs: [],
    lastSmc: null,
  };

  // DOM References
  const el = {
    container: document.getElementById("chartContainer"),
    loading: document.getElementById("loadingOverlay"),
    quickSymbols: document.getElementById("quickSymbols"),
    symbolSelect: document.getElementById("symbolSelect"),
    tfGroup: document.getElementById("tfGroup"),
    togEma: document.getElementById("togEma"),
    togVwap: document.getElementById("togVwap"),
    togSmc: document.getElementById("togSmc"),
    togAuto: document.getElementById("togAuto"),
    btnFit: document.getElementById("btnFit"),
    btnRefresh: document.getElementById("btnRefresh"),
    liveDot: document.getElementById("liveDot"),
    feedBadge: document.getElementById("feedBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    lblSymbol: document.getElementById("lblSymbol"),
    lblTf: document.getElementById("lblTf"),
    lblLtp: document.getElementById("lblLtp"),
    lblChg: document.getElementById("lblChg"),
    roTime: document.getElementById("roTime"),
    roO: document.getElementById("roO"),
    roH: document.getElementById("roH"),
    roL: document.getElementById("roL"),
    roC: document.getElementById("roC"),
    roEma9: document.getElementById("roEma9"),
    roEma20: document.getElementById("roEma20"),
    roVwap: document.getElementById("roVwap"),
    warnBanner: document.getElementById("warnBanner"),
    smcStrip: document.getElementById("smcStrip"),
    smcLiqMain: document.getElementById("smcLiqMain"),
    smcLiqSub: document.getElementById("smcLiqSub"),
    smcPoiMain: document.getElementById("smcPoiMain"),
    smcPoiSub: document.getElementById("smcPoiSub"),
    smcActionMain: document.getElementById("smcActionMain"),
    smcActionSub: document.getElementById("smcActionSub"),
    smcExitMain: document.getElementById("smcExitMain"),
    smcExitSub: document.getElementById("smcExitSub"),
    footerSync: document.getElementById("footerSync"),
  };

  // Initialize TradingView Lightweight Chart
  const chart = window.LightweightCharts.createChart(el.container, {
    autoSize: true,
    layout: {
      background: { type: "solid", color: "#060b16" },
      textColor: "#94a3b8",
      fontFamily: "JetBrains Mono, Consolas, monospace",
      fontSize: 11,
    },
    grid: {
      vertLines: { color: "rgba(30, 41, 59, 0.55)" },
      horzLines: { color: "rgba(30, 41, 59, 0.55)" },
    },
    crosshair: {
      mode: window.LightweightCharts.CrosshairMode.Normal,
      vertLine: { color: "rgba(56, 189, 248, 0.45)", width: 1, labelBackgroundColor: "#0f172a" },
      horzLine: { color: "rgba(56, 189, 248, 0.45)", width: 1, labelBackgroundColor: "#0f172a" },
    },
    rightPriceScale: {
      borderColor: "rgba(56, 189, 248, 0.22)",
      scaleMargins: { top: 0.08, bottom: 0.20 },
    },
    timeScale: {
      borderColor: "rgba(56, 189, 248, 0.22)",
      timeVisible: true,
      secondsVisible: false,
      rightOffset: 8,
      barSpacing: 9,
      minBarSpacing: 2,
      tickMarkFormatter: (time, tickMarkType) => {
        const dt = new Date(Number(time) * 1000);
        // 0 = Year, 1 = Month, 2 = DayOfMonth
        if (tickMarkType <= 2) {
          return IST_DATE_AXIS_FMT.format(dt);
        }
        return IST_AXIS_FMT.format(dt);
      },
    },
    localization: {
      timeFormatter: (time) => fmtEpochIST(time),
      priceFormatter: (price) => fmtPrice(price),
    },
    handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
  });

  const candleSeries = chart.addCandlestickSeries({
    upColor: "#22c55e",
    downColor: "#ef4444",
    borderUpColor: "#22c55e",
    borderDownColor: "#ef4444",
    wickUpColor: "#4ade80",
    wickDownColor: "#f87171",
    priceLineVisible: true,
    lastValueVisible: true,
  });

  const volumeSeries = chart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
  });
  volumeSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.83, bottom: 0 },
  });

  const ema9Series = chart.addLineSeries({
    color: "#38bdf8",
    lineWidth: 1.5,
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });

  const ema20Series = chart.addLineSeries({
    color: "#facc15",
    lineWidth: 1.5,
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });

  const vwapSeries = chart.addLineSeries({
    color: "#a78bfa",
    lineWidth: 1.5,
    lineStyle: window.LightweightCharts.LineStyle.Dashed,
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });

  const poiPrimitive = new POIZonePrimitive();
  if (typeof candleSeries.attachPrimitive === "function") {
    candleSeries.attachPrimitive(poiPrimitive);
  }

  function renderReadoutBar(bar) {
    if (!bar) return;
    const t = Number(bar.time);
    const e9 = state.ema9ByTime.get(t);
    const e20 = state.ema20ByTime.get(t);
    const vw = state.vwapByTime.get(t);
    const isUp = Number(bar.close) >= Number(bar.open);
    const color = isUp ? "#4ade80" : "#f87171";

    el.roTime.textContent = fmtEpochIST(t);
    el.roO.textContent = fmtPrice(bar.open);
    el.roH.textContent = fmtPrice(bar.high);
    el.roL.textContent = fmtPrice(bar.low);
    el.roC.textContent = fmtPrice(bar.close);
    el.roO.style.color = color;
    el.roH.style.color = color;
    el.roL.style.color = color;
    el.roC.style.color = color;
    el.roEma9.textContent = e9 !== undefined ? fmtPrice(e9) : "--";
    el.roEma20.textContent = e20 !== undefined ? fmtPrice(e20) : "--";
    el.roVwap.textContent = vw !== undefined ? fmtPrice(vw) : "--";
  }

  chart.subscribeCrosshairMove((param) => {
    if (!param || !param.time) {
      if (state.lastEpoch !== null) {
        renderReadoutBar(state.barByTime.get(state.lastEpoch));
      }
      return;
    }
    const bar = state.barByTime.get(Number(param.time));
    if (bar) renderReadoutBar(bar);
  });

  function mapLineStyle(styleStr) {
    const LS = window.LightweightCharts.LineStyle;
    if (styleStr === "solid") return LS.Solid;
    if (styleStr === "dotted") return LS.Dotted;
    return LS.Dashed;
  }

  function clearPriceLines() {
    for (const ref of state.priceLineRefs) {
      try {
        candleSeries.removePriceLine(ref);
      } catch (_) {}
    }
    state.priceLineRefs = [];
  }

  function applySmcOverlays(smc) {
    if (smc && smc.enabled) {
      state.lastSmc = smc;
    }
    const showSmc = el.togSmc.checked;
    el.smcStrip.classList.toggle("hidden", !showSmc);
    clearPriceLines();

    const effectiveSmc = showSmc ? (smc && smc.enabled ? smc : state.lastSmc) : null;
    if (!showSmc || !effectiveSmc || !effectiveSmc.enabled) {
      poiPrimitive.setZones([]);
      candleSeries.setMarkers([]);
      return;
    }

    const s = effectiveSmc.summary || {};
    el.smcLiqMain.textContent = s.liquidity_text || "--";
    el.smcLiqSub.textContent = s.liquidity_sub || "--";
    el.smcPoiMain.textContent = s.poi_text || "--";
    el.smcPoiSub.textContent = s.poi_sub || "--";
    el.smcActionMain.textContent = s.action_label || "WAIT";
    el.smcActionMain.className = "smc-main " + (
      s.action_tone === "bull" ? "green" :
      s.action_tone === "bear" ? "red" :
      s.action_tone === "caution" ? "amber" : ""
    );
    el.smcActionSub.textContent = (s.alignment_status || "") + (s.buy_text ? ` | ${s.buy_text}` : "");
    el.smcExitMain.textContent = s.exit_text || "--";
    el.smcExitSub.textContent = s.exit_sub || "--";

    poiPrimitive.setZones(effectiveSmc.poi_zones || []);

    const lines = Array.isArray(effectiveSmc.price_lines) ? effectiveSmc.price_lines : [];
    for (const pl of lines) {
      const val = Number(pl.price);
      if (!Number.isFinite(val) || val <= 0) continue;
      const ref = candleSeries.createPriceLine({
        price: val,
        color: pl.color || "#94a3b8",
        lineWidth: Number(pl.width || 1),
        lineStyle: mapLineStyle(pl.style),
        axisLabelVisible: true,
        title: pl.label || "",
      });
      state.priceLineRefs.push(ref);
    }

    const rawMarkers = Array.isArray(effectiveSmc.markers) ? effectiveSmc.markers : [];
    const safeMarkers = rawMarkers
      .filter((m) => Number.isFinite(Number(m.time)))
      .sort((a, b) => Number(a.time) - Number(b.time));
    candleSeries.setMarkers(safeMarkers);
  }

  function updateHeaderStatus(payload) {
    el.lblSymbol.textContent = payload.label || state.symbolLabel || state.symbol;
    el.lblTf.textContent = (payload.timeframe || state.timeframe).toUpperCase();

    const q = payload.quote || {};
    const ltp = Number(q.ltp || 0);
    const chg = Number(q.change_pct || 0);
    el.lblLtp.textContent = ltp > 0 ? fmtPrice(ltp) : "--";
    const sign = chg > 0 ? "+" : "";
    el.lblChg.textContent = Number.isFinite(chg) ? `${sign}${chg.toFixed(2)}%` : "--";
    el.lblChg.className = "chg-val " + (chg >= 0 ? "up" : "down");

    const stale = Boolean(payload.stale);
    el.feedBadge.textContent = payload.source || "Angel One";
    el.feedBadge.className = "feed-pill" + (stale ? " stale" : "");
    el.liveDot.className = "pulse-dot" + (stale ? " stale" : "");

    if (payload.latency_ms !== undefined) {
      el.latencyBadge.textContent = `${payload.latency_ms} ms`;
    }

    if (payload.warning) {
      el.warnBanner.textContent = payload.warning;
      el.warnBanner.classList.remove("hidden");
    } else {
      el.warnBanner.classList.add("hidden");
    }

    el.footerSync.textContent = "Synced: " + new Date().toLocaleTimeString("en-IN", { hour12: false });
  }

  function applyVisibilityToggles() {
    const showEma = el.togEma.checked;
    const showVwap = el.togVwap.checked;
    ema9Series.applyOptions({ visible: showEma });
    ema20Series.applyOptions({ visible: showEma });
    vwapSeries.applyOptions({ visible: showVwap });
  }

  function setDefaultLogicalWindow(candleCount) {
    if (!candleCount) return;
    const visibleBars = window.innerWidth < 720 ? 45 : 90;
    const from = Math.max(0, candleCount - visibleBars);
    const to = candleCount + 5;
    chart.timeScale().setVisibleLogicalRange({ from, to });
  }

  function ingestFullPayload(payload) {
    const candles = payload.candles || [];
    state.barByTime.clear();
    state.ema9ByTime.clear();
    state.ema20ByTime.clear();
    state.vwapByTime.clear();
    state.lastSmc = null;

    const volBars = [];
    for (const c of candles) {
      state.barByTime.set(Number(c.time), c);
      volBars.push({
        time: c.time,
        value: Number(c.volume || 0),
        color: Number(c.close) >= Number(c.open) ? "rgba(34, 197, 94, 0.36)" : "rgba(239, 68, 68, 0.36)",
      });
    }
    for (const pt of payload.ema9 || []) state.ema9ByTime.set(Number(pt.time), pt.value);
    for (const pt of payload.ema20 || []) state.ema20ByTime.set(Number(pt.time), pt.value);
    for (const pt of payload.vwap || []) state.vwapByTime.set(Number(pt.time), pt.value);

    candleSeries.setData(candles);
    volumeSeries.setData(volBars);
    ema9Series.setData(payload.ema9 || []);
    ema20Series.setData(payload.ema20 || []);
    vwapSeries.setData(payload.vwap || []);

    if (candles.length) {
      const last = candles[candles.length - 1];
      state.lastEpoch = Number(last.time);
      renderReadoutBar(last);
      setDefaultLogicalWindow(candles.length);
    } else {
      state.lastEpoch = null;
    }

    applySmcOverlays(payload.smc);
    updateHeaderStatus(payload);
    applyVisibilityToggles();
  }

  function ingestIncrementalPayload(payload) {
    const candles = payload.candles || [];
    for (const c of candles) {
      const t = Number(c.time);
      state.barByTime.set(t, c);
      candleSeries.update(c);
      volumeSeries.update({
        time: t,
        value: Number(c.volume || 0),
        color: Number(c.close) >= Number(c.open) ? "rgba(34, 197, 94, 0.36)" : "rgba(239, 68, 68, 0.36)",
      });
      if (state.lastEpoch === null || t >= state.lastEpoch) {
        state.lastEpoch = t;
      }
    }
    for (const pt of payload.ema9 || []) {
      state.ema9ByTime.set(Number(pt.time), pt.value);
      ema9Series.update(pt);
    }
    for (const pt of payload.ema20 || []) {
      state.ema20ByTime.set(Number(pt.time), pt.value);
      ema20Series.update(pt);
    }
    for (const pt of payload.vwap || []) {
      state.vwapByTime.set(Number(pt.time), pt.value);
      vwapSeries.update(pt);
    }

    if (state.lastEpoch !== null) {
      renderReadoutBar(state.barByTime.get(state.lastEpoch));
    }
    applySmcOverlays(payload.smc);
    updateHeaderStatus(payload);
  }

  async function loadHistory({ forceRefresh = false } = {}) {
    const seq = ++state.loadSeq;
    if (state.histAbort) state.histAbort.abort();
    if (state.updAbort) state.updAbort.abort();
    state.histAbort = new AbortController();

    el.loading.classList.remove("hidden");
    const params = new URLSearchParams({
      symbol: state.symbol,
      timeframe: state.timeframe,
      bars: String(state.bars),
      include_smc: el.togSmc.checked ? "true" : "false",
      refresh: forceRefresh ? "true" : "false",
    });

    try {
      const resp = await fetch(`/api/chart/history?${params.toString()}`, {
        signal: state.histAbort.signal,
        cache: "no-store",
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (seq !== state.loadSeq) return;
      ingestFullPayload(data);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      el.feedBadge.textContent = "Fetch Error";
      el.feedBadge.className = "feed-pill error";
      el.liveDot.className = "pulse-dot offline";
      el.warnBanner.textContent = `History load failed: ${err.message || err}`;
      el.warnBanner.classList.remove("hidden");
    } finally {
      if (seq === state.loadSeq) {
        el.loading.classList.add("hidden");
      }
    }
  }

  async function pollUpdates() {
    if (!el.togAuto.checked || document.hidden || state.updInFlight) return;
    if (state.lastEpoch === null) return;

    const seq = state.loadSeq;
    state.updInFlight = true;
    state.updAbort = new AbortController();

    const params = new URLSearchParams({
      symbol: state.symbol,
      timeframe: state.timeframe,
      since: String(state.lastEpoch),
      bars: String(state.bars),
      include_smc: el.togSmc.checked ? "true" : "false",
    });

    try {
      const resp = await fetch(`/api/chart/updates?${params.toString()}`, {
        signal: state.updAbort.signal,
        cache: "no-store",
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (seq !== state.loadSeq) return;
      ingestIncrementalPayload(data);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      el.feedBadge.textContent = "Reconnect...";
      el.feedBadge.className = "feed-pill stale";
      el.liveDot.className = "pulse-dot stale";
    } finally {
      state.updInFlight = false;
    }
  }

  async function loadSymbols() {
    try {
      const resp = await fetch("/api/symbols", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      const list = data.symbols || [];
      el.symbolSelect.innerHTML = "";

      const groups = {
        FEATURED: document.createElement("optgroup"),
        ALL: document.createElement("optgroup"),
      };
      groups.FEATURED.label = "Indices & Featured";
      groups.ALL.label = "NSE Stocks";

      for (const item of list) {
        const opt = document.createElement("option");
        opt.value = item.symbol;
        opt.textContent = `${item.label} (${item.symbol})`;
        opt.dataset.label = item.label;
        if (item.featured) groups.FEATURED.appendChild(opt);
        else groups.ALL.appendChild(opt);
      }
      el.symbolSelect.appendChild(groups.FEATURED);
      if (groups.ALL.children.length) el.symbolSelect.appendChild(groups.ALL);
      el.symbolSelect.value = state.symbol;
    } catch (_) {
      // Fallback single option if symbols endpoint unreachable
      el.symbolSelect.innerHTML = '<option value="^NSEI">NIFTY 50 (^NSEI)</option>';
    }
  }

  function selectSymbol(sym, label) {
    if (!sym || sym === state.symbol) return;
    state.symbol = sym;
    state.symbolLabel = label || sym;
    el.symbolSelect.value = sym;
    for (const btn of el.quickSymbols.querySelectorAll(".chip")) {
      btn.classList.toggle("active", btn.dataset.symbol === sym);
    }
    loadHistory({ forceRefresh: false });
  }

  function selectTimeframe(tf) {
    if (!tf || tf === state.timeframe) return;
    state.timeframe = tf;
    for (const btn of el.tfGroup.querySelectorAll(".tf-btn")) {
      btn.classList.toggle("active", btn.dataset.tf === tf);
    }
    loadHistory({ forceRefresh: false });
  }

  // Event Wiring
  el.quickSymbols.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip");
    if (!btn) return;
    selectSymbol(btn.dataset.symbol, btn.textContent.trim());
  });

  el.symbolSelect.addEventListener("change", () => {
    const opt = el.symbolSelect.selectedOptions[0];
    selectSymbol(el.symbolSelect.value, opt ? (opt.dataset.label || opt.textContent) : el.symbolSelect.value);
  });

  el.tfGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".tf-btn");
    if (!btn) return;
    selectTimeframe(btn.dataset.tf);
  });

  el.togEma.addEventListener("change", applyVisibilityToggles);
  el.togVwap.addEventListener("change", applyVisibilityToggles);
  el.togSmc.addEventListener("change", () => {
    applySmcOverlays(state.lastSmc);
    if (el.togSmc.checked) pollUpdates();
  });
  el.togAuto.addEventListener("change", () => {
    if (el.togAuto.checked) pollUpdates();
  });
  el.btnFit.addEventListener("click", () => setDefaultLogicalWindow(state.barByTime.size));
  el.btnRefresh.addEventListener("click", () => loadHistory({ forceRefresh: true }));

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && el.togAuto.checked) {
      pollUpdates();
    }
  });

  // Boot
  (async () => {
    await loadSymbols();
    await loadHistory({ forceRefresh: false });
    state.pollTimer = window.setInterval(pollUpdates, 3000);
  })();
})();
