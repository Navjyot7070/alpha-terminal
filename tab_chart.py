"""Tab 2: Interactive Candlestick Chart, Live SMC HUD, Telegram Alerts & 5-Day Backtest."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v2 as st_v2

from angel_client import (
    get_last_telegram_error,
    has_sent_telegram_key,
    load_telegram_credentials,
    mark_telegram_key_sent,
    send_telegram_alert,
)
from charts import build_candlestick_echarts
from data_fetcher import fetch_live_chart_ohlcv
from hud_theme import render_live_chart_hud_strip
from liquidity_scalping import (
    analyze_liquidity_scalping,
    format_smc_telegram_message,
    summarize_live_chart_levels,
)
from sopa_signal import render_sopa_signal_card
from trading_engine import backtest_intraday_strategy, sf


_NAVJYOT_OHLC_LEGEND = st_v2.component(
    "navjyot_ohlc_legend",
    html=(
        '<div class="nj-ohlc-bar">'
        '<span class="nj-title" data-role="title"></span>'
        '<span class="nj-time" data-role="time"></span>'
        '<span class="nj-kv">O <b data-role="o"></b></span>'
        '<span class="nj-kv">H <b data-role="h"></b></span>'
        '<span class="nj-kv">L <b data-role="l"></b></span>'
        '<span class="nj-kv">C <b data-role="c"></b></span>'
        '<span class="nj-sep">|</span>'
        '<span class="nj-ema9">EMA9 <b data-role="e9"></b></span>'
        '<span class="nj-ema20">EMA20 <b data-role="e20"></b></span>'
        '<span class="nj-vwap">VWAP <b data-role="vw"></b></span>'
        '</div>'
    ),
    css="""
    .nj-ohlc-bar {
        display: flex; flex-wrap: nowrap; align-items: center; justify-content: flex-start; gap: 7px;
        width: 100%; max-width: 100%; box-sizing: border-box;
        white-space: nowrap; overflow-x: auto; overflow-y: hidden;
        scrollbar-width: none; -ms-overflow-style: none;
        padding: 3px 9px; margin: 0 0 2px 0; border-radius: 6px;
        background: rgba(6, 13, 28, 0.92);
        border: 1px solid rgba(56, 189, 248, 0.24);
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        font-size: 11px; line-height: 1.25; color: #CBD5E1;
    }
    .nj-ohlc-bar::-webkit-scrollbar { display: none; }
    .nj-ohlc-bar span { flex-shrink: 0; }
    .nj-title { font-weight: 700; color: #F8FAFC; margin-right: 2px; }
    .nj-time { color: #7DD3FC; font-size: 10.5px; margin-right: 3px; }
    .nj-kv b { font-weight: 700; }
    .nj-sep { color: #334155; }
    .nj-ema9 b { color: #38BDF8; }
    .nj-ema20 b { color: #FACC15; }
    .nj-vwap b { color: #A78BFA; }
    """,
    js="""
    export default function(component) {
        const { data, parentElement } = component;
        const bars = (data && data.bars) || [];
        if (!bars.length) return;
        const setTxt = (role, val, clr) => {
            const el = parentElement.querySelector('[data-role="' + role + '"]');
            if (!el) return;
            el.textContent = val;
            if (clr) el.style.color = clr;
        };
        const fmt = (n) => Number(n).toLocaleString('en-IN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
        const renderBar = (b) => {
            if (!b) return;
            const clr = b.c >= b.o ? '#4ADE80' : '#F87171';
            const chg = b.c - b.o;
            const pct = b.o ? (chg / b.o) * 100 : 0;
            const sign = chg >= 0 ? '+' : '';
            setTxt('title', (data && data.title) || '');
            setTxt('time', b.t || '');
            setTxt('o', fmt(b.o), clr);
            setTxt('h', fmt(b.h), clr);
            setTxt('l', fmt(b.l), clr);
            setTxt('c', fmt(b.c) + ' (' + sign + pct.toFixed(2) + '%)', clr);
            setTxt('e9', fmt(b.e9));
            setTxt('e20', fmt(b.e20));
            setTxt('vw', fmt(b.vw));
        };
        renderBar(bars[bars.length - 1]);

        const findChart = (el) => {
            const fk = Object.keys(el).find((k) => k.startsWith('__reactFiber$'));
            let cur = fk ? el[fk] : null;
            for (let step = 0; cur && step < 40; step++, cur = cur.return) {
                let ms = cur.memoizedState;
                while (ms) {
                    const v = ms.memoizedState;
                    if (v && typeof v === 'object' && typeof v.on === 'function' && typeof v.getOption === 'function') {
                        return v;
                    }
                    ms = ms.next;
                }
            }
            return null;
        };

        const locateChartEl = () => {
            let blk = parentElement.closest('[data-testid="stVerticalBlock"]');
            for (let up = 0; blk && up < 4; up++) {
                const hit = blk.querySelector('[data-testid="stEChartsChart"]');
                if (hit) return hit;
                blk = blk.parentElement ? blk.parentElement.closest('[data-testid="stVerticalBlock"]') : null;
            }
            return null;
        };

        let tries = 0;
        const bind = () => {
            const ec = locateChartEl();
            if (ec) {
                ec.__njBars = bars;
                ec.__njRender = renderBar;
            }
            const inst = ec ? findChart(ec) : null;
            if (!inst) {
                if (++tries < 40) setTimeout(bind, 120);
                return;
            }
            if (ec.__njInst === inst) return;
            ec.__njInst = inst;
            inst.on('updateAxisPointer', (ev) => {
                const info = ev && ev.axesInfo && ev.axesInfo[0];
                const curBars = ec.__njBars || [];
                const fn = ec.__njRender;
                if (!fn || !curBars.length) return;
                let bar = null;
                if (info && typeof info.value === 'number' && curBars[info.value]) {
                    bar = curBars[info.value];
                } else if (info && typeof info.value === 'string') {
                    bar = curBars.find((x) => x.t === info.value) || null;
                } else if (ev && typeof ev.dataIndex === 'number' && curBars[ev.dataIndex]) {
                    bar = curBars[ev.dataIndex];
                }
                if (bar) fn(bar);
            });
            inst.on('globalout', () => {
                const curBars = ec.__njBars || [];
                const fn = ec.__njRender;
                if (fn && curBars.length) fn(curBars[curBars.length - 1]);
            });
        };
        bind();
    }
    """,
    isolate_styles=False,
)


def render_chart_tab(
    *,
    idf: pd.DataFrame,
    nifty_data: dict,
    bnifty_data: dict,
    intra_5m_map: dict[str, pd.DataFrame],
    intra_15m_map: dict[str, pd.DataFrame],
) -> None:
    """Render Tab 2: Live Candlestick Chart, SMC HUD, Marathi Telegram Alerts, and Backtest."""
    st.subheader("Interactive Candlestick चार्ट (Zoom, Scroll व Live Candle)", anchor=False)
    st.caption("माऊस व्हीलने Zoom करा, ड्रॅग करून Scroll करा किंवा तळाचा स्लायडर वापरा.")

    instrument_options = ["NIFTY 50", "BANK NIFTY"] + idf["name"].tolist()
    c_sel1, c_sel2, c_sel3, c_sel4, c_sel5, c_sel6 = st.columns(
        [1.8, 0.9, 1.1, 0.75, 0.85, 0.85], vertical_alignment="bottom"
    )
    with c_sel1:
        chosen_name = st.selectbox("चार्ट व Backtest साठी निवडा", instrument_options, key="chart_pick")
    with c_sel2:
        tf = st.segmented_control("Timeframe", ["1m", "5m", "15m"], default="5m", key="chart_tf") or "5m"
    with c_sel3:
        chart_refresh = st.segmented_control(
            "Live चार्ट रिफ्रेश",
            ["OFF", "15s", "30s", "60s"],
            default="OFF",
            key="chart_refresh",
        )
    with c_sel4:
        show_pins = st.toggle("Pattern पिन", value=True, key="chart_pins")
    with c_sel5:
        show_smc = st.toggle("Liquidity SMC", value=True, key="chart_smc")
    with c_sel6:
        mobile_chart = st.toggle("Mobile चार्ट", value=False, key="chart_mobile")

    if chosen_name == "NIFTY 50":
        chosen_ticker = "^NSEI"
        chosen_info = nifty_data
    elif chosen_name == "BANK NIFTY":
        chosen_ticker = "^NSEBANK"
        chosen_info = bnifty_data
    else:
        row_sel = idf[idf["name"] == chosen_name].iloc[0]
        chosen_ticker = str(row_sel["ticker"])
        chosen_info = row_sel.to_dict()

    chart_secs = (
        15 if chart_refresh == "15s"
        else (30 if chart_refresh == "30s" else (60 if chart_refresh == "60s" else None))
    )

    @st.fragment(run_every=chart_secs)
    def render_live_chart_panel() -> None:
        df_live, data_src = fetch_live_chart_ohlcv(chosen_ticker, interval=tf)
        batch_df = (intra_15m_map if tf == "15m" else intra_5m_map).get(chosen_ticker, pd.DataFrame())
        if df_live.empty or (tf == "15m" and len(df_live) < len(batch_df)):
            if not batch_df.empty:
                df_live = batch_df
                data_src = "Batch Cache"

        smc_analysis = None
        if show_smc and not df_live.empty:
            df_5m_src = df_live if tf == "5m" else intra_5m_map.get(chosen_ticker, pd.DataFrame())
            df_15m_src = df_live if tf == "15m" else intra_15m_map.get(chosen_ticker, pd.DataFrame())
            if tf != "5m" and (df_5m_src is None or df_5m_src.empty):
                df_5m_src, _ = fetch_live_chart_ohlcv(chosen_ticker, interval="5m")
            if tf != "15m" and (df_15m_src is None or df_15m_src.empty):
                df_15m_src, _ = fetch_live_chart_ohlcv(chosen_ticker, interval="15m")
            df_1m_src = df_live if tf == "1m" else None
            smc_analysis = analyze_liquidity_scalping(
                df_chart_raw=df_live,
                df_5m_raw=df_5m_src,
                df_15m_raw=df_15m_src,
                df_1m_raw=df_1m_src,
                timeframe=tf,
            )

        chart_title = (
            f"{chosen_name} ({tf})"
            if mobile_chart
            else f"{chosen_name} ({tf}) [{data_src}] — EMA9 | EMA20 | VWAP"
            + (" | SMC" if show_smc else "")
        )
        spec, live_ohlc = build_candlestick_echarts(
            df_live,
            title=chart_title,
            entry=sf(chosen_info.get("entry")),
            sl=sf(chosen_info.get("sl")),
            t1=sf(chosen_info.get("t1")),
            t2=sf(chosen_info.get("t2")),
            pdh=sf(chosen_info.get("pdh")),
            pdl=sf(chosen_info.get("pdl")),
            show_pattern_pins=show_pins,
            smc_analysis=smc_analysis,
            compact_mobile=mobile_chart,
        )

        if spec is not None and live_ohlc:
            pfx = "" if chosen_ticker.startswith("^") else "₹"
            hud_levels = summarize_live_chart_levels(
                smc_analysis=smc_analysis,
                ltp=live_ohlc["close"],
                prefix=pfx,
            )
            render_live_chart_hud_strip(
                hud_levels=hud_levels,
                instrument_name=chosen_name,
                tf=tf,
                ltp_str=f"{pfx}{live_ohlc['close']:,.2f}",
                data_src=data_src,
            )

            with st.container():
                _NAVJYOT_OHLC_LEGEND(
                    data={"title": f"{chosen_name} ({tf})", "bars": live_ohlc.get("hover_bars", [])},
                    key=f"nj_ohlc_{chosen_ticker}_{tf}_{'m' if mobile_chart else 'd'}",
                )
                st.echarts_chart(
                    spec,
                    height=390 if mobile_chart else 560,
                    key=f"echarts_{chosen_ticker}_{tf}_{'m' if mobile_chart else 'd'}",
                    alt=f"{chosen_name} {tf} interactive candlestick chart with zoom, scroll, EMA9, EMA20, VWAP, patterns and volume",
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "चालू भाव (LTP)",
                f"{pfx}{live_ohlc['close']:,.2f}",
                delta=f"{live_ohlc['chg_pct']:+.2f}%",
                border=True,
                height="stretch",
            )
            m2.metric(
                "Open / High / Low",
                f"{pfx}{live_ohlc['open']:,.2f}",
                delta=f"H: {live_ohlc['high']:,.1f} | L: {live_ohlc['low']:,.1f}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            m3.metric(
                "RSI / ADX",
                f"{live_ohlc['rsi']} / {live_ohlc['adx']}",
                delta=f"Pattern: {live_ohlc.get('latest_pattern', 'नाही')}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            m4.metric(
                "शेवटची कँडल",
                live_ohlc["time"].replace(" IST", ""),
                delta=f"Vol: {live_ohlc['volume']:,}",
                delta_color="off",
                border=True,
                height="stretch",
            )

            if smc_analysis:
                with st.container(border=True):
                    tg_ready = all(load_telegram_credentials().values())
                    tg_msg = format_smc_telegram_message(
                        instrument_name=chosen_name,
                        timeframe=tf,
                        ltp=live_ohlc["close"],
                        hud_levels=hud_levels,
                        prefix=pfx,
                    )
                    smc_hdr1, smc_hdr2, smc_hdr3 = st.columns([2.2, 1.1, 1.1], vertical_alignment="center")
                    smc_hdr1.markdown("#### 🎯 Liquidity Scalping Strategy (5-Step Live Chart Analysis)")
                    auto_tg = smc_hdr2.toggle(
                        "Auto Telegram (CALL/PUT)",
                        value=False,
                        key="smc_auto_tg",
                        disabled=not tg_ready,
                    )
                    if smc_hdr3.button(
                        "Telegram वर पाठवा",
                        icon=":material/send:",
                        width="stretch",
                        key="smc_send_tg_btn",
                        disabled=not tg_ready,
                    ):
                        ok_smc_tg = send_telegram_alert(tg_msg)
                        err_smc_tg = get_last_telegram_error()
                        st.toast(
                            "मराठी SMC अलर्ट Telegram वर पाठवला!" if ok_smc_tg else f"Telegram त्रुटी: {err_smc_tg or 'पाठवता आला नाही'}",
                            icon=":material/send:",
                        )

                    if tg_ready and auto_tg and hud_levels["action_label"] in {"BUY CALL", "BUY PUT"}:
                        sent_keys = st.session_state.setdefault("sent_smc_tg_keys", set())
                        confirm_ts = str(((smc_analysis.get("sweep") or {}).get("confirm_time")) or "")
                        sig_key = f"{chosen_ticker}|{tf}|{hud_levels['action_label']}|{confirm_ts}"
                        if sig_key not in sent_keys and not has_sent_telegram_key(sig_key):
                            if send_telegram_alert(tg_msg):
                                sent_keys.add(sig_key)
                                mark_telegram_key_sent(sig_key)
                                st.toast(
                                    f"📩 {chosen_name}: {hud_levels['action_label']} @ {hud_levels['buy_text']} Telegram वर पाठवला!",
                                    icon=":material/send:",
                                )
                    elif not tg_ready:
                        st.caption(
                            "📩 थेट मराठी Telegram अलर्टसाठी `.streamlit/secrets.toml` किंवा `angelone.env` मध्ये `TELEGRAM_BOT_TOKEN` व `TELEGRAM_CHAT_ID` ठेवा."
                        )

                    mtf = smc_analysis["mtf"]
                    pb_cur = smc_analysis.get("pullback") or {}
                    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
                    with s_col1:
                        st.badge(
                            f"15m ट्रेंड: {mtf['trend_15m']}",
                            color="green" if mtf["trend_15m"] == "BULLISH" else ("red" if mtf["trend_15m"] == "BEARISH" else "yellow"),
                        )
                    with s_col2:
                        st.badge(
                            f"5m ट्रेंड: {mtf['trend_5m']}",
                            color="green" if mtf["trend_5m"] == "BULLISH" else ("red" if mtf["trend_5m"] == "BEARISH" else "yellow"),
                        )
                    with s_col3:
                        st.badge(
                            mtf.get("alignment_status", "15m vs 5m Mixed — WAIT"),
                            color="green" if mtf.get("strict_aligned") else "orange",
                        )
                    with s_col4:
                        if pb_cur.get("trap_risk"):
                            st.badge("⚠️ Invalid Pullback Trap Risk", color="red")
                        else:
                            st.badge(
                                smc_analysis["status_label"],
                                color=smc_analysis["status_color"],
                            )

                    setup = smc_analysis.get("setup")
                    if setup:
                        sm1, sm2, sm3, sm4, sm5 = st.columns(5)
                        sm1.metric(f"Entry ({setup['side']})", f"{pfx}{setup['entry']:,.2f}", border=True, height="stretch")
                        sm2.metric("Sweep Stop-Loss", f"{pfx}{setup['sl']:,.2f}", delta=f"Risk: {setup['risk']:,.2f}", delta_color="off", border=True, height="stretch")
                        sm3.metric("1:2 (50% Book + BE)", f"{pfx}{setup['rr_1_2']:,.2f}", delta=f"BE: {pfx}{setup['break_even']:,.2f}", delta_color="off", border=True, height="stretch")
                        sm4.metric("1:3 (50% Book + BE)", f"{pfx}{setup['rr_1_3']:,.2f}", border=True, height="stretch")
                        sm5.metric(setup["target_label"], f"{pfx}{setup['target']:,.2f}", border=True, height="stretch")
                        st.success(setup["management_rule"], title="Trade Management नियम")
                    elif smc_analysis["status"] == "TRAP_RISK_WAIT":
                        st.warning(
                            pb_cur.get("trap_reason")
                            or "Structure break / CHoCH हा Invalid Pullback वर दिसत आहे — Fake CHoCH Trap टाळण्यासाठी WAIT / Caution पाळा.",
                            title="⚠️ Invalid Pullback Trap Risk — WAIT / Caution",
                        )
                    elif smc_analysis["status"] == "NO_TRADE_CONFLICT":
                        st.error(mtf["reason"], title="NO TRADE / WAIT — MTF Alignment Conflict")
                    elif smc_analysis["status"] == "NEAR_POI_ALERT":
                        st.info(smc_analysis["status_label"], title="POI Alert — Sweep व Confirmation ची वाट पहा")
                    else:
                        st.warning(smc_analysis["status_label"], title="Waiting State")

                    # Dedicated 15m Context View & 5m Execution View
                    st.caption(
                        "🧭 **नियम:** **15m हा मुख्य Context** (Liquidity EQH/EQL, POI व Swing Pullback दिशा) आहे, "
                        "तर **5m हा Lower-TF Execution Check** (Sweep + Confirmation Candle + Fake CHoCH Trap तपासणी) आहे."
                    )
                    v15 = smc_analysis.get("view_15m") or {}
                    v5 = smc_analysis.get("view_5m") or {}
                    col_15m, col_5m = st.columns(2)
                    with col_15m:
                        with st.container(border=True):
                            st.markdown("##### 🔭 15m View — मुख्य HTF Context (Liquidity, POI & Pullback)")
                            pb15 = v15.get("pullback") or {}
                            pb15_lbl = f"15m {pb15.get('label') or 'प्रलंबित'}"
                            pb15_clr = "green" if pb15.get("validity") == "VALID" else ("orange" if pb15.get("validity") == "INVALID" else "gray")
                            b15_1, b15_2 = st.columns(2)
                            b15_1.badge(f"15m: {v15.get('trend', 'NEUTRAL')}", color="green" if v15.get("trend") == "BULLISH" else ("red" if v15.get("trend") == "BEARISH" else "yellow"))
                            b15_2.badge(pb15_lbl, color=pb15_clr)

                            eqh15 = v15.get("eqh") or []
                            eql15 = v15.get("eql") or []
                            sh15 = v15.get("swing_highs") or []
                            sl15 = v15.get("swing_lows") or []
                            liq_parts = []
                            if eqh15:
                                liq_parts.append(f"EQH: `{pfx}{eqh15[-1]['price']:,.2f}`")
                            elif sh15:
                                liq_parts.append(f"BSL: `{pfx}{sh15[-1]['price']:,.2f}`")
                            if eql15:
                                liq_parts.append(f"EQL: `{pfx}{eql15[-1]['price']:,.2f}`")
                            elif sl15:
                                liq_parts.append(f"SSL: `{pfx}{sl15[-1]['price']:,.2f}`")
                            st.markdown("**💧 मुख्य Liquidity:** " + (" | ".join(liq_parts) if liq_parts else "स्पष्ट EQH/EQL तयार होत आहे"))

                            pois15 = v15.get("poi_zones") or []
                            if pois15:
                                poi_lines = [
                                    f"`{pfx}{z['low']:,.2f}–{pfx}{z['high']:,.2f}` ({z.get('label', z.get('zone_type', 'POI'))})"
                                    for z in pois15[:2]
                                ]
                                st.markdown("**📦 15m POI (OB+FVG):** " + " • ".join(poi_lines))
                            else:
                                st.markdown("**📦 15m POI (OB+FVG):** ताजा OB/FVG प्रतीक्षेत")

                            st.caption(f"🔄 **15m Context Pullback:** {pb15.get('detail') or v15.get('reason', '')}")

                    with col_5m:
                        with st.container(border=True):
                            st.markdown("##### ⚡ 5m View — Lower-TF Sweep, Confirm & Trap Check")
                            pb5 = v5.get("pullback") or {}
                            pb5_lbl = f"5m {pb5.get('label') or 'प्रलंबित'}"
                            pb5_clr = "green" if pb5.get("validity") == "VALID" else ("red" if pb5.get("trap_risk") else ("orange" if pb5.get("validity") == "INVALID" else "gray"))
                            b5_1, b5_2, b5_3 = st.columns(3)
                            b5_1.badge(f"5m: {v5.get('trend', 'NEUTRAL')}", color="green" if v5.get("trend") == "BULLISH" else ("red" if v5.get("trend") == "BEARISH" else "yellow"))
                            b5_2.badge(pb5_lbl, color=pb5_clr)
                            if v5.get("trap_risk") or pb5.get("trap_risk"):
                                b5_3.badge("⚠️ Trap Risk", color="red")
                            else:
                                b5_3.badge("✅ Trap नाही", color="green")

                            sw5 = v5.get("sweep")
                            if sw5:
                                choch_tag = " + 1m CHoCH" if sw5.get("choch_1m") else ""
                                st.markdown(
                                    f"**⚡ Sweep & Confirm:** `{pfx}{sw5['sweep_level']:,.2f}` (Wick `{pfx}{sw5['sweep_price']:,.2f}`) "
                                    f"→ Confirm `{pfx}{sw5['confirm_price']:,.2f}`{choch_tag}"
                                )
                            else:
                                st.markdown("**⚡ Sweep & Confirm:** Liquidity Sweep + Confirmation कँडल प्रलंबित")

                            if v5.get("trap_risk") or pb5.get("trap_risk"):
                                st.markdown(
                                    f"**🚨 5m Trap Check:** ⚠️ **Invalid Pullback Trap Risk** — "
                                    f"{pb5.get('trap_reason') or 'WAIT / Caution पाळा'}"
                                )
                            else:
                                st.caption(f"🛡️ **5m Pullback & Trap Check:** {pb5.get('detail') or v5.get('reason', '')}")

                    step_rows = [
                        {
                            "पायरी": st_item["step"],
                            "स्थिती": (
                                "✅ पूर्ण" if st_item["state"] == "done"
                                else ("🔔 Alert" if st_item["state"] == "active"
                                else ("🚫 बंद" if st_item["state"] == "blocked" else "⏳ प्रतीक्षा"))
                            ),
                            "तपशील": st_item["detail"],
                        }
                        for st_item in smc_analysis.get("steps", [])
                    ]
                    if step_rows:
                        st.dataframe(
                            pd.DataFrame(step_rows),
                            hide_index=True,
                            alt=f"{chosen_name} 5-step liquidity scalping checklist",
                        )

            render_sopa_signal_card(f"{chosen_name} ({tf})", df_live, prefix=pfx)

            pats = live_ohlc.get("recent_patterns", [])
            st.markdown("#### 🕯️ अलीकडील Pro Candlestick Patterns")
            if pats:
                pat_df = pd.DataFrame(pats)[["time", "pattern", "bias", "price", "note"]]
                pat_df.columns = ["वेळ", "Pattern", "दिशा", "भाव (₹)", "व्यावसायिक अर्थ"]
                st.dataframe(
                    pat_df,
                    hide_index=True,
                    alt=f"{chosen_name} recent professional candlestick patterns",
                )
            else:
                st.caption("अलीकडच्या कँडल्समध्ये स्पष्ट Reversal/Momentum पॅटर्न दिसला नाही.")
        else:
            st.warning("या शेअरचा चार्ट डेटा उपलब्ध नाही.")

    render_live_chart_panel()

    st.divider()
    st.subheader(f"5-दिवसांचा Intraday Strategy Backtest ({chosen_name} - 5m)", anchor=False)
    st.caption(
        "नियम: 09:30–14:40 दरम्यान EMA9/20 + VWAP + RSI + ADX(≥18) कन्फर्मेशनवर Entry, SL/T2 किंवा 15:15 EOD ला Exit "
        "(अंदाजे 0.08% Brokerage + STT + Slippage वजावट धरून). ⚠️ 5 दिवसांचा डेटा मर्यादित नमुना असल्याने फक्त या Win Rate वरून मोठा ट्रेड घेऊ नका."
    )
    bt_summary, bt_trades = backtest_intraday_strategy(intra_5m_map.get(chosen_ticker, pd.DataFrame()))

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("एकूण ट्रेड", bt_summary["total_trades"], border=True, height="stretch")
    b2.metric("Win Rate", f"{bt_summary['win_rate']}%", delta=f"{bt_summary['wins']}W / {bt_summary['losses']}L", delta_color="off", border=True, height="stretch")
    b3.metric("Profit Factor", bt_summary["profit_factor"], border=True, height="stretch")
    b4.metric("Net PnL % (After Cost)", f"{bt_summary['net_pnl_pct']:+.2f}%", border=True, height="stretch")
    b5.metric("Max Drawdown", f"-{bt_summary['max_drawdown_pct']:.2f}%", border=True, height="stretch")

    if not bt_trades.empty:
        st.dataframe(bt_trades, hide_index=True, alt=f"{chosen_name} 5-day intraday backtest trade history")
    else:
        st.info("मागील 5 दिवसांत या निकषांवर कोणताही पूर्ण Intraday ट्रेड तयार झाला नाही.")

    with st.expander("📂 स्वतःचा Candle CSV तपासा — Sopa Signal Historical Accuracy", expanded=False):
        st.caption("CSV फॉरमॅट: time, open, high, low, close, volume (किमान काही आठवड्यांचा intraday डेटा द्या).")
        sopa_csv = st.file_uploader("Candle CSV अपलोड करा", type="csv", key="sopa_csv_upload")
        if sopa_csv is not None:
            try:
                render_sopa_signal_card("Uploaded CSV", pd.read_csv(sopa_csv))
            except Exception as exc:
                st.error(f"CSV वाचताना त्रुटी आली: {exc}")
