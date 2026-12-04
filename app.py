"""Alpha Terminal Pro V5 — Marathi & Indian Market Trading Dashboard."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from angel_client import (
    get_angel_connection_info,
    get_angel_status,
    get_nse_token_map,
    get_smart_connect,
    load_telegram_credentials,
    reset_angel_session,
    send_telegram_alert,
)
from charts import build_candlestick_echarts
from data_fetcher import (
    fetch_batch_ohlcv,
    fetch_live_chart_ohlcv,
    get_cached_angel_pcr,
    get_cached_angel_quotes,
    get_cached_news_pool,
)
from hud_theme import (
    inject_jarvis_hud_css,
    render_jarvis_scanner_header,
    render_live_chart_hud_strip,
)
from liquidity_scalping import (
    analyze_liquidity_scalping,
    format_smc_telegram_message,
    summarize_live_chart_levels,
)
from news_engine import get_market_news_teji_mandi, match_stock_news_fast
from paper_trades import (
    add_paper_trade,
    close_paper_trade,
    delete_paper_trade,
    load_trades,
    summarize_paper_trades,
)
from trading_engine import (
    IST,
    MACRO_MAP,
    SECTOR_MAP,
    STOCKS,
    analyze_index_intraday,
    analyze_options_buyer_verdict,
    analyze_stock_both,
    backtest_intraday_strategy,
    calc_position_sizing,
    compute_macro_and_mood,
    extract_session_levels,
    get_market_session_status,
    pct_change_from_daily_df,
    pick_top_diversified,
    sf,
)

st.set_page_config(
    page_title="Alpha Terminal Pro V5",
    page_icon=":material/bolt:",
    layout="wide",
)
inject_jarvis_hud_css()


def _signal_color(sig: str) -> str:
    s = sig.upper()
    if "BUY" in s or "CALL" in s:
        return "green"
    if "SELL" in s or "PUT" in s or "AVOID" in s:
        return "red"
    return "yellow"


# =========================================================
# HEADER & SIDEBAR CONTROLS
# =========================================================
now_ist = datetime.now(IST)
session_status = get_market_session_status(now_ist)

with st.sidebar:
    st.subheader("सेटिंग्ज व स्कॅन कंट्रोल", anchor=False)
    scan_limit = st.slider(
        "किती शेअर्स तपासायचे?",
        min_value=10,
        max_value=len(STOCKS),
        value=20,
        step=5,
        key="scan_limit",
    )
    refresh_choice = st.segmented_control(
        "ऑटो रिफ्रेश (Live)",
        options=["OFF", "60s", "120s"],
        default="OFF",
        key="auto_refresh",
    )
    gold_factor = st.number_input(
        "सोन्याचा Duty + GST घटक",
        min_value=1.00,
        max_value=1.25,
        value=1.0918,
        step=0.005,
        format="%.4f",
        help="6% Custom Duty + 3% GST ≈ 1.0918",
        key="gold_factor",
    )
    if st.button("डेटा त्वरित रिफ्रेश करा", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    angel_conn = get_angel_connection_info()
    if angel_conn.get("connected"):
        st.badge("Angel One: CONNECTED (Live)", icon=":material/verified:", color="green")
    elif angel_conn.get("ready"):
        st.badge("Angel One: Login Failed", icon=":material/warning:", color="orange")
        if angel_conn.get("last_error"):
            st.caption(f"कारण: {angel_conn['last_error']}")
    elif angel_conn.get("configured"):
        st.badge("Angel One: Secrets OK (Install smartapi)", icon=":material/info:", color="yellow")
    else:
        st.badge("Data: Yahoo Finance (Free)", icon=":material/cloud:", color="blue")
        st.caption("Zero-delay चार्टसाठी `.streamlit/secrets.toml.example` पाहून Angel One keys ठेवू शकता.")

    if angel_conn.get("ready"):
        if st.button("Angel One Reconnect", icon=":material/power:", width="stretch"):
            reset_angel_session()
            get_smart_connect(force_refresh=True)
            st.cache_data.clear()
            st.rerun()

render_jarvis_scanner_header(
    is_live=session_status["is_live_market"],
    time_str=now_ist.strftime("%d-%m-%Y %H:%M:%S IST"),
    session_label=session_status["label"],
)

run_every = 60 if refresh_choice == "60s" else (120 if refresh_choice == "120s" else None)


def render_terminal_workspace() -> None:
    """Load batch market data once per refresh and render active tab lazily."""
    selected_items = list(STOCKS.items())[:scan_limit]
    stock_tickers = tuple(t for _, (t, _) in selected_items)
    macro_tickers = tuple(MACRO_MAP.values())
    sector_tickers = tuple(SECTOR_MAP.values())

    all_daily_tickers = tuple(dict.fromkeys(macro_tickers + sector_tickers + stock_tickers))
    all_5m_tickers = tuple(dict.fromkeys(("^NSEI", "^NSEBANK", "NIFTYBEES.NS", "BANKBEES.NS") + stock_tickers))
    all_15m_tickers = tuple(dict.fromkeys(("^NSEI", "^NSEBANK") + stock_tickers))

    with st.spinner("वेगाने Nifty + शेअर्स + सेक्टर + बातम्या तपासत आहे..."):
        daily_map = fetch_batch_ohlcv(all_daily_tickers, period="1y", interval="1d", to_ist=False)
        intra_5m_map = fetch_batch_ohlcv(all_5m_tickers, period="5d", interval="5m", to_ist=True)
        intra_15m_map = fetch_batch_ohlcv(all_15m_tickers, period="1mo", interval="15m", to_ist=True)
        angel_quotes = get_cached_angel_quotes(
            tuple(dict.fromkeys(("^NSEI", "^NSEBANK", "^INDIAVIX") + sector_tickers + stock_tickers))
        )
        news_pool = get_cached_news_pool()

    news_market = get_market_news_teji_mandi(news_pool)

    macro_daily = {lbl: daily_map.get(tkr, pd.DataFrame()) for lbl, tkr in MACRO_MAP.items()}
    macro_summary = compute_macro_and_mood(
        macro_daily, news_market, gold_duty_gst_factor=gold_factor, live_quotes=angel_quotes
    )
    macro = macro_summary["macro"]
    vix_val = macro_summary["vix_val"]
    market_mood = macro_summary["market_mood"]
    market_score = macro_summary["market_score"]

    # Sector strength using Angel One live % change first, then today's intraday %, else daily %
    sector_change: dict[str, float] = {}
    for sec_name, sec_tkr in SECTOR_MAP.items():
        if sec_tkr in angel_quotes and angel_quotes[sec_tkr].get("ltp", 0) > 0:
            sector_change[sec_name] = float(angel_quotes[sec_tkr]["change"])
            continue
        if sec_tkr in intra_5m_map and not intra_5m_map[sec_tkr].empty:
            lvl = extract_session_levels(intra_5m_map[sec_tkr])
            if lvl["today_pct"] != 0.0:
                sector_change[sec_name] = lvl["today_pct"]
                continue
        _, daily_pct = pct_change_from_daily_df(daily_map.get(sec_tkr, pd.DataFrame()))
        sector_change[sec_name] = daily_pct

    nifty_daily_df = daily_map.get("^NSEI", pd.DataFrame())

    # Analyze all selected stocks
    intraday_rows: list[dict] = []
    delivery_rows: list[dict] = []
    for name, (ticker, sector) in selected_items:
        n_score, n_text, n_items = match_stock_news_fast(name, ticker, news_pool)
        ir, dr = analyze_stock_both(
            name=name,
            ticker=ticker,
            sector=sector,
            df_5m_raw=intra_5m_map.get(ticker, pd.DataFrame()),
            df_15m_raw=intra_15m_map.get(ticker, pd.DataFrame()),
            df_daily_raw=daily_map.get(ticker, pd.DataFrame()),
            nifty_daily_raw=nifty_daily_df,
            market_mood=market_mood,
            sector_change=sector_change,
            news_score=n_score,
            news_text=n_text,
            news_items=n_items,
            session_status=session_status,
            now_ist=now_ist,
        )
        if ticker in angel_quotes and angel_quotes[ticker].get("ltp", 0) > 0:
            ir["price"] = float(angel_quotes[ticker]["ltp"])
        intraday_rows.append(ir)
        delivery_rows.append(dr)

    idf = pd.DataFrame(intraday_rows)
    ddf = pd.DataFrame(delivery_rows)

    nifty_data = analyze_index_intraday(
        "NIFTY 50",
        intra_5m_map.get("^NSEI", pd.DataFrame()),
        intra_15m_map.get("^NSEI", pd.DataFrame()),
        daily_map.get("^NSEI", pd.DataFrame()),
        vix_val=vix_val,
        session_status=session_status,
        now_ist=now_ist,
    )
    if "^NSEI" in angel_quotes and angel_quotes["^NSEI"].get("ltp", 0) > 0:
        nifty_data["price"] = float(angel_quotes["^NSEI"]["ltp"])
        nifty_data["change"] = float(angel_quotes["^NSEI"]["change"])

    bnifty_data = analyze_index_intraday(
        "BANK NIFTY",
        intra_5m_map.get("^NSEBANK", pd.DataFrame()),
        intra_15m_map.get("^NSEBANK", pd.DataFrame()),
        daily_map.get("^NSEBANK", pd.DataFrame()),
        vix_val=vix_val,
        session_status=session_status,
        now_ist=now_ist,
    )
    if "^NSEBANK" in angel_quotes and angel_quotes["^NSEBANK"].get("ltp", 0) > 0:
        bnifty_data["price"] = float(angel_quotes["^NSEBANK"]["ltp"])
        bnifty_data["change"] = float(angel_quotes["^NSEBANK"]["change"])

    tab_dash, tab_chart, tab_paper, tab_news = st.tabs(
        [
            "📊 Live Dashboard (Nifty + शेअर्स)",
            "📈 चार्ट व Backtest",
            "📝 Paper Trades (सराव)",
            "📰 बातम्या व तेजी-मंदी",
        ],
        on_change="rerun",
        key="main_tabs",
    )

    # =========================================================
    # TAB 1: LIVE TRADING DASHBOARD
    # =========================================================
    if tab_dash.open:
        with tab_dash:
            st.subheader("आजचा आपला प्लॅन", anchor=False)

            if market_mood == "BULLISH":
                st.success(
                    f"{macro_summary['market_text']} | धोका: {macro_summary['risk_level']} | Market Score: {market_score:+d}",
                    title="मार्केट कल (Market Mood)",
                )
            elif market_mood == "BEARISH":
                st.error(
                    f"{macro_summary['market_text']} | धोका: {macro_summary['risk_level']} | Market Score: {market_score:+d}",
                    title="मार्केट कल (Market Mood)",
                )
            else:
                st.warning(
                    f"{macro_summary['market_text']} | धोका: {macro_summary['risk_level']} | Market Score: {market_score:+d}",
                    title="मार्केट कल (Market Mood)",
                )

            if session_status["warning"]:
                st.warning(session_status["warning"], title="मार्केट वेळ सूचना")

            st.info(
                f"{macro_summary['vix_status_text']} (नियम: VIX ≤ 15 म्हणजे बाजार शांत व सकारात्मक)",
                title="India VIX स्थिती",
            )
            if macro_summary["market_reasons"]:
                st.caption("मुख्य कारणे: " + " + ".join(macro_summary["market_reasons"][:5]))

            # 2) NIFTY 50 & BANK NIFTY OPTION BUYING VERDICT (6-PILLAR + THETA GUARD)
            st.subheader("🎯 Nifty 50 आणि Bank Nifty — CALL / PUT फायनल निर्णय (News + Pattern + Volume + Theta)", anchor=False)
            pcr_map = get_cached_angel_pcr() if get_angel_status().get("ready") else {}
            nifty_pcr = next((v for k, v in pcr_map.items() if "NIFTY" in k and "BANK" not in k and "FIN" not in k and "MID" not in k and "NXT" not in k), None)
            bnifty_pcr = next((v for k, v in pcr_map.items() if "BANKNIFTY" in k), None)

            nifty_exp_dt = None
            bnifty_exp_dt = None
            if get_angel_status().get("ready"):
                tmap = get_nse_token_map()
                for key_exp, target_attr in [("^NSEI_EXP", "nifty"), ("^NSEBANK_EXP", "bnifty")]:
                    exp_s = (tmap.get(key_exp) or {}).get("expiry", "")
                    if exp_s:
                        try:
                            parsed_exp = datetime.strptime(exp_s, "%d%b%Y").replace(hour=15, minute=30, tzinfo=IST)
                            if target_attr == "nifty":
                                nifty_exp_dt = parsed_exp
                            else:
                                bnifty_exp_dt = parsed_exp
                        except Exception:
                            pass

            nifty_vol_df = intra_5m_map.get("^NSEI_FUT", intra_5m_map.get("NIFTYBEES.NS", pd.DataFrame()))
            bnifty_vol_df = intra_5m_map.get("^NSEBANK_FUT", intra_5m_map.get("BANKBEES.NS", pd.DataFrame()))

            nifty_verdict = analyze_options_buyer_verdict(
                "NIFTY 50", nifty_data, nifty_vol_df, news_market, nifty_pcr, vix_val, session_status, now_ist=now_ist, expiry_dt=nifty_exp_dt
            )
            bnifty_verdict = analyze_options_buyer_verdict(
                "BANK NIFTY", bnifty_data, bnifty_vol_df, news_market, bnifty_pcr, vix_val, session_status, now_ist=now_ist, expiry_dt=bnifty_exp_dt
            )

            vc1, vc2 = st.columns(2)
            for col, idx_d, vrd in zip([vc1, vc2], [nifty_data, bnifty_data], [nifty_verdict, bnifty_verdict]):
                th = vrd["theta_info"]
                with col:
                    with st.container(border=True):
                        top1, top2 = st.columns([2, 1], vertical_alignment="center")
                        top1.markdown(f"**{idx_d['label']}** (`{idx_d['price']:,.1f}` | `{idx_d['change']:+.2f}%`)")
                        top2.badge(f"{vrd['verdict']} ({vrd['confidence']}%)", color=vrd["verdict_color"])

                        if vrd["blocked_reason"]:
                            st.warning(f"⛔ **Option Buying थांबवा:** {vrd['blocked_reason']}")
                        else:
                            st.caption(f"🎟️ **सुचवलेला Strike:** `{vrd['strike_rec']}` | **Score:** `{vrd['total_score']:+d}`")

                        has_setup = abs(sf(idx_d["entry"]) - sf(idx_d["sl"])) > 1e-6
                        level_line = (
                            f"- 🎯 **Spot Entry:** `{idx_d['entry']:,.1f}` | 🛑 **SL:** `{idx_d['sl']:,.1f}` | 💰 **T1:** `{idx_d['t1']:,.1f}` | 🚀 **T2:** `{idx_d['t2']:,.1f}`\n"
                            if has_setup
                            else f"- 📊 **ORB 15m:** `{idx_d['orb_low']:,.1f}` – `{idx_d['orb_high']:,.1f}` | **PDH / PDL:** `{idx_d['pdh']:,.1f}` / `{idx_d['pdl']:,.1f}`\n"
                        )
                        st.markdown(
                            level_line
                            + f"- ⏳ **Theta Decay ({th['expiry_str']}):** {th['theta_msg']} *(ATM ~₹{th['atm_est_premium']}, Delta {th['delta']})*"
                        )
                        p_df = pd.DataFrame(vrd["pillars"])
                        p_df.columns = ["घटक (Pillar)", "स्थिती", "गुण"]
                        st.dataframe(
                            p_df,
                            column_config={
                                "घटक (Pillar)": st.column_config.TextColumn("घटक"),
                                "स्थिती": st.column_config.TextColumn("सध्याची स्थिती"),
                                "गुण": st.column_config.NumberColumn("Score", format="%+d"),
                            },
                            hide_index=True,
                            alt=f"{idx_d['label']} 6-pillar option buying analysis",
                        )

            # 3) MACRO METRICS
            st.subheader("बाजारावर परिणाम करणाऱ्या मुख्य गोष्टी (भारतीय सोन्याच्या दरासह)", anchor=False)
            display_macro_keys = [
                "NIFTY 50", "BANK NIFTY", "INDIA VIX",
                "GOLD (भारत ₹/10g)", "CRUDE OIL", "USD/INR",
                "S&P 500", "NASDAQ", "DOW",
            ]
            macro_cols = st.columns(3)
            for i, label in enumerate(display_macro_keys):
                m = macro.get(label, {"price": 0.0, "change": 0.0})
                price_str = f"₹{m['price']:,.0f}" if "GOLD" in label else f"{m['price']:,.2f}"
                with macro_cols[i % 3]:
                    st.metric(
                        label,
                        price_str,
                        delta=f"{m['change']:+.2f}%",
                        delta_color="inverse" if label == "INDIA VIX" else "normal",
                        border=True,
                        height="stretch",
                    )

            st.divider()

            # 4) TOP DIVERSIFIED INTRADAY PICKS
            p_hdr1, p_hdr2 = st.columns([3, 1], vertical_alignment="center")
            p_hdr1.subheader("आजचे निवडक Intraday शेअर्स (Sector Diversified)", anchor=False)
            buy_df = pick_top_diversified(idf, ["BUY", "STRONG BUY"], ascending=False, max_per_sector=1, limit=3)
            sell_df = pick_top_diversified(idf, ["SELL", "STRONG SELL"], ascending=True, max_per_sector=1, limit=3)
            if all(load_telegram_credentials().values()):
                if p_hdr2.button("Telegram वर अलर्ट पाठवा", icon=":material/send:", width="stretch"):
                    lines_msg = [f"⚡ Alpha Terminal ({now_ist.strftime('%d-%b %H:%M IST')})", f"Mood: {market_mood} (Score {market_score:+d})"]
                    for _, rr_b in buy_df.iterrows():
                        lines_msg.append(f"🟢 BUY {rr_b['name']} @ ₹{rr_b['entry']} | SL ₹{rr_b['sl']} | T1 ₹{rr_b['t1']}")
                    for _, rr_s in sell_df.iterrows():
                        lines_msg.append(f"🔴 SELL {rr_s['name']} @ ₹{rr_s['entry']} | SL ₹{rr_s['sl']} | T1 ₹{rr_s['t1']}")
                    ok_tg = send_telegram_alert("\n".join(lines_msg))
                    st.toast("Telegram अलर्ट पाठवला!" if ok_tg else "Telegram अलर्ट पाठवता आला नाही.", icon=":material/send:")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### 🟢 आज खरेदीसाठी")
                if buy_df.empty:
                    st.info("आज मजबूत खरेदीची संधी दिसत नाही (किंवा ADX/वेळ फिल्टर सक्रिय आहे). घाई करू नका.")
                else:
                    for _, r in buy_df.iterrows():
                        with st.container(border=True):
                            h_l, h_r = st.columns([2, 1], vertical_alignment="center")
                            h_l.markdown(f"**{r['name']}** (`{r['sector']}`)")
                            h_r.badge(f"{r['signal']} ({r['confidence']}/100)", color="green")
                            st.markdown(
                                f"**या भावाजवळ घ्या:** `₹{r['entry']}`\n"
                                f"- 💰 **नफा 1:** `₹{r['t1']}` *(येथे 50% नफा घ्या व SL Entry वर आणा)*\n"
                                f"- 🎯 **नफा 2:** `₹{r['t2']}` | 🛑 **SL:** `₹{r['sl']}`\n"
                                f"- 📐 **RSI:** `{r['rsi']}` | **ADX:** `{r['adx']}` | **Vol:** `{r['vol_ratio']}x` | **15m:** {r['mtf_15m']} | **Pattern:** `{r.get('pattern', 'कोणताही नाही')}`\n"
                                f"- 💡 {r['reason']} *(कँडल: {r['last_candle']})*\n"
                                f"- 📰 {r['news']}"
                            )
                            if st.button(
                                f"Paper Trade घ्या ({r['name']})",
                                key=f"pt_buy_{r['ticker']}",
                                icon=":material/add_chart:",
                            ):
                                add_paper_trade(
                                    r["name"], r["ticker"], "BUY", 10,
                                    r["entry"], r["sl"], r["t1"], r["t2"],
                                    trade_type="Intraday", note=r["reason"],
                                )
                                st.toast(f"{r['name']} चा Paper BUY ट्रेड सेव्ह झाला!", icon=":material/check_circle:")

            with c2:
                st.markdown("#### 🔴 आज SHORT SELL साठी")
                if sell_df.empty:
                    st.info("आज मजबूत SHORT SELL संधी दिसत नाही.")
                else:
                    for _, r in sell_df.iterrows():
                        with st.container(border=True):
                            h_l, h_r = st.columns([2, 1], vertical_alignment="center")
                            h_l.markdown(f"**{r['name']}** (`{r['sector']}`)")
                            h_r.badge(f"{r['signal']} ({r['confidence']}/100)", color="red")
                            st.markdown(
                                f"**या भावाजवळ SELL करा:** `₹{r['entry']}`\n"
                                f"- 💰 **नफा 1:** `₹{r['t1']}` *(येथे 50% नफा घ्या व SL Entry वर आणा)*\n"
                                f"- 🎯 **नफा 2:** `₹{r['t2']}` | 🛑 **SL:** `₹{r['sl']}`\n"
                                f"- 📐 **RSI:** `{r['rsi']}` | **ADX:** `{r['adx']}` | **Vol:** `{r['vol_ratio']}x` | **15m:** {r['mtf_15m']} | **Pattern:** `{r.get('pattern', 'कोणताही नाही')}`\n"
                                f"- 💡 {r['reason']} *(कँडल: {r['last_candle']})*\n"
                                f"- 📰 {r['news']}"
                            )
                            if st.button(
                                f"Paper Short घ्या ({r['name']})",
                                key=f"pt_sell_{r['ticker']}",
                                icon=":material/add_chart:",
                            ):
                                add_paper_trade(
                                    r["name"], r["ticker"], "SELL", 10,
                                    r["entry"], r["sl"], r["t1"], r["t2"],
                                    trade_type="Intraday", note=r["reason"],
                                )
                                st.toast(f"{r['name']} चा Paper SELL ट्रेड सेव्ह झाला!", icon=":material/check_circle:")

            # 5) DELIVERY / SWING PICKS
            st.divider()
            st.subheader("काही दिवसांसाठी (Swing / Delivery) घेण्यास योग्य शेअर्स", anchor=False)
            delivery_buy = pick_top_diversified(ddf, ["BUY"], ascending=False, max_per_sector=1, limit=3)

            if delivery_buy.empty:
                st.info("सध्या Delivery साठी पुरेशी मजबूत संधी (Score ≥ 5 व Risk:Reward ≥ 1.5) मिळाली नाही.")
            else:
                dcols = st.columns(min(3, len(delivery_buy)))
                for i, (_, r) in enumerate(delivery_buy.iterrows()):
                    with dcols[i]:
                        with st.container(border=True):
                            st.badge(f"BUY • R:R 1:{r['rr_ratio']}", color="green")
                            st.metric(r["name"], f"₹{r['price']:,.2f}", delta=f"RS vs Nifty: {r['rs_vs_nifty']:+.1f}%")
                            st.markdown(
                                f"- 🎯 **अंदाजे लक्ष्य:** `₹{r['target']}`\n"
                                f"- 🛑 **Swing Support / SL:** `₹{r['support']}`\n"
                                f"- ⭐ **संकेत:** `{r['confidence']}/100`\n"
                                f"- 💡 {r['reason']}\n"
                                f"- 📰 {r['news']}"
                            )

            # 6) FULL TABLE WITH COLUMN CONFIG
            st.divider()
            st.subheader("सर्व तपासलेले शेअर्स", anchor=False)
            show_cols = [
                "name", "sector", "price", "signal", "confidence", "score",
                "pattern", "rsi", "adx", "vol_ratio", "mtf_15m", "entry", "sl", "t1", "t2", "last_candle", "news",
            ]
            st.dataframe(
                idf[show_cols],
                column_config={
                    "name": st.column_config.TextColumn("शेअर", pinned=True),
                    "sector": st.column_config.TextColumn("Sector"),
                    "price": st.column_config.NumberColumn("भाव (₹)", format="₹%.2f"),
                    "signal": st.column_config.TextColumn("निर्णय"),
                    "confidence": st.column_config.ProgressColumn("संकेत /100", min_value=0, max_value=100, format="%d"),
                    "score": st.column_config.NumberColumn("Score", format="%+d"),
                    "pattern": st.column_config.TextColumn("Candle Pattern"),
                    "rsi": st.column_config.NumberColumn("RSI", format="%.1f"),
                    "adx": st.column_config.NumberColumn("ADX", format="%.1f"),
                    "vol_ratio": st.column_config.NumberColumn("Vol x", format="%.2fx"),
                    "mtf_15m": st.column_config.TextColumn("15m कल"),
                    "entry": st.column_config.NumberColumn("Entry", format="₹%.2f"),
                    "sl": st.column_config.NumberColumn("SL", format="₹%.2f"),
                    "t1": st.column_config.NumberColumn("Target 1", format="₹%.2f"),
                    "t2": st.column_config.NumberColumn("Target 2", format="₹%.2f"),
                    "last_candle": st.column_config.TextColumn("कँडल वेळ"),
                    "news": st.column_config.TextColumn("बातम्या व कल"),
                },
                hide_index=True,
                alt="सर्व तपासलेल्या NSE शेअर्सचे इंट्राडे सिग्नल, भाव, SL व टार्गेट टेबल",
            )

            # 7) POSITION SIZING + BROKERAGE CALCULATOR
            st.divider()
            st.subheader("किती शेअर्स घ्यायचे? (Risk + Brokerage Calculator)", anchor=False)
            if not idf.empty:
                r1, r2, r3, r4, r5 = st.columns(5)
                with r1:
                    capital = st.number_input("रक्कम ₹", min_value=1000.0, value=50000.0, step=1000.0, key="calc_cap")
                with r2:
                    risk_pct = st.number_input("धोका %", min_value=0.1, max_value=5.0, value=1.0, step=0.1, key="calc_risk")
                with r3:
                    trade_type = st.segmented_control("प्रकार", ["Intraday", "Delivery"], default="Intraday", key="calc_type")
                with r4:
                    leverage = st.selectbox("Margin (Intraday)", [1.0, 2.0, 3.0, 5.0], index=0, key="calc_lev")
                with r5:
                    sel = st.selectbox("शेअर", idf["name"].tolist(), key="calc_stock")

                rr = idf[idf["name"] == sel].iloc[0]
                sizing = calc_position_sizing(
                    capital=capital,
                    risk_pct=risk_pct,
                    entry=sf(rr["entry"]),
                    sl=sf(rr["sl"]),
                    t1=sf(rr["t1"]),
                    t2=sf(rr["t2"]),
                    side=str(rr["signal"]),
                    trade_type=trade_type or "Intraday",
                    leverage=leverage,
                )

                q1, q2, q3, q4, q5 = st.columns(5)
                q1.metric("सुचवलेली संख्या", f"{sizing['qty']} शेअर्स", border=True, height="stretch")
                q2.metric("Entry / SL", f"₹{rr['entry']}", delta=f"SL: ₹{rr['sl']}", delta_color="off", border=True, height="stretch")
                q3.metric("अंदाजे Charges + STT", f"₹{sizing['est_charges']:,.2f}", delta=f"BE: ₹{sizing['breakeven']}", delta_color="off", border=True, height="stretch")
                q4.metric("T1 ला निव्वळ नफा", f"₹{sizing['net_profit_t1']:+,.0f}", border=True, height="stretch")
                q5.metric("SL ला कमाल नुकसान", f"₹{sizing['net_loss_at_sl']:,.0f}", border=True, height="stretch")

    # =========================================================
    # TAB 2: INTERACTIVE CHART (ZOOM + SCROLL + LIVE) & BACKTEST
    # =========================================================
    if tab_chart.open:
        with tab_chart:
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
                                value=True,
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
                                st.toast(
                                    "मराठी SMC अलर्ट Telegram वर पाठवला!" if ok_smc_tg else "Telegram अलर्ट पाठवता आला नाही.",
                                    icon=":material/send:",
                                )

                            if tg_ready and auto_tg and hud_levels["action_label"] in {"BUY CALL", "BUY PUT"}:
                                sent_keys = st.session_state.setdefault("sent_smc_tg_keys", set())
                                confirm_ts = str(((smc_analysis.get("sweep") or {}).get("confirm_time")) or "")
                                sig_key = f"{chosen_ticker}|{tf}|{hud_levels['action_label']}|{hud_levels['buy_text']}|{confirm_ts}"
                                if sig_key not in sent_keys:
                                    if send_telegram_alert(tg_msg):
                                        sent_keys.add(sig_key)
                                        st.toast(
                                            f"📩 {chosen_name}: {hud_levels['action_label']} @ {hud_levels['buy_text']} Telegram वर पाठवला!",
                                            icon=":material/send:",
                                        )
                            elif not tg_ready:
                                st.caption(
                                    "📩 थेट मराठी Telegram अलर्टसाठी `.streamlit/secrets.toml` किंवा `angelone.env` मध्ये `TELEGRAM_BOT_TOKEN` व `TELEGRAM_CHAT_ID` ठेवा."
                                )

                            mtf = smc_analysis["mtf"]
                            s_col1, s_col2, s_col3 = st.columns(3)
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
                            elif smc_analysis["status"] == "NO_TRADE_CONFLICT":
                                st.error(mtf["reason"], title="NO TRADE / WAIT — MTF Alignment Conflict")
                            elif smc_analysis["status"] == "NEAR_POI_ALERT":
                                st.info(smc_analysis["status_label"], title="POI Alert — Sweep व Confirmation ची वाट पहा")
                            else:
                                st.warning(smc_analysis["status_label"], title="Waiting State")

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
            st.caption("नियम: 09:30–14:40 दरम्यान EMA9/20 + VWAP + RSI + ADX(≥18) कन्फर्मेशनवर Entry, SL/T2 किंवा 15:15 EOD ला Exit.")
            bt_summary, bt_trades = backtest_intraday_strategy(intra_5m_map.get(chosen_ticker, pd.DataFrame()))

            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("एकूण ट्रेड", bt_summary["total_trades"], border=True, height="stretch")
            b2.metric("Win Rate", f"{bt_summary['win_rate']}%", delta=f"{bt_summary['wins']}W / {bt_summary['losses']}L", delta_color="off", border=True, height="stretch")
            b3.metric("Profit Factor", bt_summary["profit_factor"], border=True, height="stretch")
            b4.metric("Net PnL %", f"{bt_summary['net_pnl_pct']:+.2f}%", border=True, height="stretch")
            b5.metric("Max Drawdown", f"-{bt_summary['max_drawdown_pct']:.2f}%", border=True, height="stretch")

            if not bt_trades.empty:
                st.dataframe(bt_trades, hide_index=True, alt=f"{chosen_name} 5-day intraday backtest trade history")
            else:
                st.info("मागील 5 दिवसांत या निकषांवर कोणताही पूर्ण Intraday ट्रेड तयार झाला नाही.")

    # =========================================================
    # TAB 3: PAPER TRADE JOURNAL
    # =========================================================
    if tab_paper.open:
        with tab_paper:
            st.subheader("Paper Trade Journal (खऱ्या पैशाशिवाय सराव)", anchor=False)

            ltp_map: dict[str, float] = {
                "^NSEI": nifty_data["price"],
                "^NSEBANK": bnifty_data["price"],
            }
            for _, r in idf.iterrows():
                ltp_map[str(r["ticker"])] = float(r["price"])

            trades = load_trades()
            stats = summarize_paper_trades(trades, ltp_map)

            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("चालू ट्रेड (Open)", stats["open_count"], border=True, height="stretch")
            p2.metric("पूर्ण ट्रेड (Closed)", stats["closed_count"], border=True, height="stretch")
            p3.metric("चालू नफा/तोटा", f"₹{stats['unrealized_pnl']:+,.2f}", border=True, height="stretch")
            p4.metric("निव्वळ Realized P&L", f"₹{stats['realized_pnl']:+,.2f}", border=True, height="stretch")
            p5.metric("Win Rate", f"{stats['win_rate']}%", border=True, height="stretch")

            exp_pt = st.expander("नवीन Paper Trade मॅन्युअली जोडा", on_change="rerun")
            if exp_pt.open:
                with exp_pt:
                    with st.form("manual_paper_trade"):
                        fc1, fc2, fc3, fc4 = st.columns(4)
                        m_stock = fc1.selectbox("शेअर", idf["name"].tolist(), key="pt_manual_stock")
                        m_side = fc2.segmented_control("बाजू", ["BUY", "SELL"], default="BUY", key="pt_manual_side")
                        m_qty = fc3.number_input("Qty", min_value=1, value=10, step=1, key="pt_manual_qty")
                        m_type = fc4.segmented_control("प्रकार", ["Intraday", "Delivery"], default="Intraday", key="pt_manual_type")
                        m_note = st.text_input("टीप (ऐच्छिक)", placeholder="उदा. VWAP + ORB Breakout", key="pt_manual_note")
                        if st.form_submit_button("Paper Trade सेव्ह करा", type="primary"):
                            row_m = idf[idf["name"] == m_stock].iloc[0]
                            add_paper_trade(
                                m_stock, str(row_m["ticker"]), m_side or "BUY", int(m_qty),
                                sf(row_m["price"]), sf(row_m["sl"]), sf(row_m["t1"]), sf(row_m["t2"]),
                                trade_type=m_type or "Intraday", note=m_note,
                            )
                            st.success(f"{m_stock} चा Paper Trade सेव्ह झाला!")
                            st.rerun()

            open_list = [t for t in trades if t.get("status") == "OPEN"]
            if open_list:
                st.markdown("#### चालू (Open) Paper Trades")
                for t in open_list:
                    ltp = float(ltp_map.get(t["ticker"], t["entry"]))
                    unr = (t["entry"] - ltp) * t["qty"] if t["side"] == "SELL" else (ltp - t["entry"]) * t["qty"]
                    with st.container(border=True):
                        oc1, oc2, oc3, oc4 = st.columns([2, 2, 1, 1], vertical_alignment="center")
                        oc1.markdown(f"**{t['name']}** (`{t['side']}` • {t['qty']} qty • {t['trade_type']})\n\nEntry: `₹{t['entry']}` | SL: `₹{t['sl']}` | T1: `₹{t['t1']}`")
                        oc2.metric("सध्याचा भाव / P&L", f"₹{ltp:,.2f}", delta=f"₹{unr:+,.2f}")
                        if oc3.button("Close @ LTP", key=f"close_{t['id']}", icon=":material/check:"):
                            close_paper_trade(t["id"], ltp)
                            st.rerun()
                        if oc4.button("Delete", key=f"del_{t['id']}", icon=":material/delete:"):
                            delete_paper_trade(t["id"])
                            st.rerun()
            else:
                st.info("सध्या कोणतेही Open Paper Trades नाहीत. Dashboard वरून एका क्लिकवर जोडू शकता.")

            closed_list = [t for t in trades if t.get("status") == "CLOSED"]
            if closed_list:
                st.markdown("#### पूर्ण झालेले (Closed) Paper Trades")
                cdf = pd.DataFrame(closed_list)[
                    ["created_at", "name", "side", "qty", "entry", "exit_price", "pnl", "closed_at", "note"]
                ]
                cdf.columns = ["वेळ", "शेअर", "बाजू", "Qty", "Entry", "Exit", "P&L (₹)", "बंद वेळ", "टीप"]
                st.dataframe(cdf, hide_index=True, alt="पूर्ण झालेल्या पेपर ट्रेड्सचा इतिहास")

    # =========================================================
    # TAB 4: NEWS & SENTIMENT
    # =========================================================
    if tab_news.open:
        with tab_news:
            st.subheader("शेअर बाजार बातम्या व तेजी-मंदी (Word-Boundary Engine)", anchor=False)
            st.info(
                f"आजचा एकत्रित बातमी कल: **{news_market['mood']}** "
                f"(News Score: {news_market['raw_score']:+d}) | Sources: Moneycontrol, Economic Times, Mint, Google News",
                title="मार्केट बातमी कल",
            )

            ncol1, ncol2 = st.columns([3, 2])
            with ncol1:
                st.markdown("#### 🌐 आजच्या मुख्य मार्केट बातम्या")
                for item in news_market["items"][:20]:
                    tag = "🟢 तेजी" if item["delta"] > 0 else ("🔴 मंदी" if item["delta"] < 0 else "🟡 तटस्थ")
                    if item.get("link"):
                        st.markdown(f"- {tag} **[{item['source']}]** [{item['title']}]({item['link']})")
                    else:
                        st.markdown(f"- {tag} **[{item['source']}]** {item['title']}")

            with ncol2:
                st.markdown("#### 🔍 निवडक शेअरच्या बातम्या")
                news_stock = st.selectbox("शेअर निवडा", idf["name"].tolist(), key="news_stock_tab")
                nr = idf[idf["name"] == news_stock].iloc[0]
                st.success(nr["news"])
                if nr["news_items"]:
                    for n_item in nr["news_items"]:
                        tag = "🟢 तेजी" if n_item["delta"] > 0 else ("🔴 मंदी" if n_item["delta"] < 0 else "🟡 तटस्थ")
                        if n_item.get("link"):
                            st.markdown(f"- {tag} **[{n_item['source']}]** [{n_item['title']}]({n_item['link']})")
                        else:
                            st.markdown(f"- {tag} **[{n_item['source']}]** {n_item['title']}")
                else:
                    st.caption("सध्याच्या ताज्या हेडलाईन्समध्ये या शेअरचा थेट उल्लेख आढळला नाही.")


render_terminal_workspace()

st.divider()
st.warning(
    "हा dashboard निर्णय घेण्यासाठी मदत करणारे tool आहे; नफा हमी देत नाही. "
    "Intraday मध्ये broker चा live भाव, liquidity आणि order execute होण्यापूर्वी Stop Loss जरूर तपासा.",
    title="महत्त्वाची सूचना",
)
