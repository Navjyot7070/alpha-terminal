"""Navjyot Terminal Pro V5 — Marathi & Indian Market Trading Dashboard."""

from __future__ import annotations

from datetime import datetime
import importlib
import inspect

import pandas as pd
import streamlit as st

from angel_client import (
    get_angel_connection_info,
    get_smart_connect,
    load_telegram_credentials,
    reset_angel_session,
)
from data_fetcher import (
    fetch_batch_ohlcv,
    get_cached_angel_quotes,
    get_cached_news_pool,
)
from hud_theme import (
    inject_jarvis_hud_css,
    render_jarvis_scanner_header,
)
from news_engine import get_market_news_teji_mandi, match_stock_news_fast
from tab_chart import render_chart_tab
from tab_dashboard import render_dashboard_tab
from tab_news import render_news_tab
from tab_paper import render_paper_tab
from trading_engine import (
    IST,
    MACRO_MAP,
    SECTOR_MAP,
    STOCKS,
    analyze_index_intraday,
    analyze_stock_both,
    compute_macro_and_mood,
    extract_session_levels,
    get_market_session_status,
    pct_change_from_daily_df,
)

st.set_page_config(
    page_title="Navjyot Terminal Pro V5",
    page_icon=":material/bolt:",
    layout="wide",
)
inject_jarvis_hud_css()

# =========================================================
# HEADER & SIDEBAR CONTROLS
# =========================================================
with st.sidebar:
    st.badge("👤 Navjyot Garad", icon=":material/verified:", color="blue")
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

    tg_creds = load_telegram_credentials()
    if all(tg_creds.values()):
        st.badge("Telegram: READY", icon=":material/send:", color="green")
    else:
        st.badge("Telegram: Keys Not Set", icon=":material/notifications_off:", color="yellow")
        st.caption("Cloud/Local Secrets मध्ये `[telegram]` `bot_token` व `chat_id` ठेवा.")

@st.fragment(run_every=30)
def _render_live_hud_header() -> None:
    """Keep the top HUD clock and LIVE/STANDBY market status fresh independently of chart/batch fragments."""
    hdr_now_ist = datetime.now(IST)
    hdr_session_status = get_market_session_status(hdr_now_ist)
    render_jarvis_scanner_header(
        is_live=hdr_session_status["is_live_market"],
        time_str=hdr_now_ist.strftime("%d-%m-%Y %H:%M:%S IST"),
        session_label=hdr_session_status["label"],
    )


_render_live_hud_header()

run_every = 60 if refresh_choice == "60s" else (120 if refresh_choice == "120s" else None)


def render_terminal_workspace() -> None:
    """Load batch market data once per refresh and render active tab lazily."""
    now_ist = datetime.now(IST)
    session_status = get_market_session_status(now_ist)

    selected_items = list(STOCKS.items())[:scan_limit]
    stock_tickers = tuple(t for _, (t, _) in selected_items)
    macro_tickers = tuple(MACRO_MAP.values())
    sector_tickers = tuple(SECTOR_MAP.values())

    all_daily_tickers = tuple(dict.fromkeys(macro_tickers + sector_tickers + stock_tickers))
    all_5m_tickers = tuple(
        dict.fromkeys(("^NSEI", "^NSEBANK", "^NSEI_FUT", "^NSEBANK_FUT", "NIFTYBEES.NS", "BANKBEES.NS") + stock_tickers)
    )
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
    mood_fn = compute_macro_and_mood
    mood_kwargs = {
        "gold_duty_gst_factor": gold_factor,
        "live_quotes": angel_quotes,
        "nifty_5m_raw": intra_5m_map.get("^NSEI"),
        "bnifty_5m_raw": intra_5m_map.get("^NSEBANK"),
        "session_status": session_status,
        "nifty_15m_raw": intra_15m_map.get("^NSEI"),
        "bnifty_15m_raw": intra_15m_map.get("^NSEBANK"),
    }
    try:
        sig_params = inspect.signature(mood_fn).parameters
        if "nifty_15m_raw" not in sig_params:
            import trading_engine as _te_mod
            importlib.reload(_te_mod)
            mood_fn = _te_mod.compute_macro_and_mood
            sig_params = inspect.signature(mood_fn).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
            mood_kwargs = {k: v for k, v in mood_kwargs.items() if k in sig_params}
    except Exception:
        pass
    macro_summary = mood_fn(macro_daily, news_market, **mood_kwargs)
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

    nasdaq_chg = float((macro_summary.get("us_impact") or {}).get("nasdaq_chg", 0.0))

    # Analyze all selected stocks with live LTP injected BEFORE computing signals/levels
    intraday_rows: list[dict] = []
    delivery_rows: list[dict] = []
    for name, (ticker, sector) in selected_items:
        n_score, n_text, n_items = match_stock_news_fast(name, ticker, news_pool)
        live_ltp = float((angel_quotes.get(ticker) or {}).get("ltp") or 0.0)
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
            live_ltp=live_ltp,
            nasdaq_chg=nasdaq_chg,
        )
        intraday_rows.append(ir)
        delivery_rows.append(dr)

    idf = pd.DataFrame(intraday_rows)
    ddf = pd.DataFrame(delivery_rows)

    n_q = angel_quotes.get("^NSEI") or {}
    nifty_data = analyze_index_intraday(
        "NIFTY 50",
        intra_5m_map.get("^NSEI", pd.DataFrame()),
        intra_15m_map.get("^NSEI", pd.DataFrame()),
        daily_map.get("^NSEI", pd.DataFrame()),
        vix_val=vix_val,
        session_status=session_status,
        now_ist=now_ist,
        live_ltp=float(n_q.get("ltp") or 0.0),
        live_change=float(n_q["change"]) if n_q.get("ltp", 0) > 0 else None,
    )

    bn_q = angel_quotes.get("^NSEBANK") or {}
    bnifty_data = analyze_index_intraday(
        "BANK NIFTY",
        intra_5m_map.get("^NSEBANK", pd.DataFrame()),
        intra_15m_map.get("^NSEBANK", pd.DataFrame()),
        daily_map.get("^NSEBANK", pd.DataFrame()),
        vix_val=vix_val,
        session_status=session_status,
        now_ist=now_ist,
        live_ltp=float(bn_q.get("ltp") or 0.0),
        live_change=float(bn_q["change"]) if bn_q.get("ltp", 0) > 0 else None,
    )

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

    if tab_dash.open:
        with tab_dash:
            render_dashboard_tab(
                now_ist=now_ist,
                session_status=session_status,
                macro_summary=macro_summary,
                macro=macro,
                vix_val=vix_val,
                market_mood=market_mood,
                market_score=market_score,
                nifty_data=nifty_data,
                bnifty_data=bnifty_data,
                intra_5m_map=intra_5m_map,
                news_market=news_market,
                idf=idf,
                ddf=ddf,
            )

    if tab_chart.open:
        with tab_chart:
            render_chart_tab(
                idf=idf,
                nifty_data=nifty_data,
                bnifty_data=bnifty_data,
                intra_5m_map=intra_5m_map,
                intra_15m_map=intra_15m_map,
            )

    if tab_paper.open:
        with tab_paper:
            render_paper_tab(
                idf=idf,
                nifty_data=nifty_data,
                bnifty_data=bnifty_data,
            )

    if tab_news.open:
        with tab_news:
            render_news_tab(
                idf=idf,
                news_market=news_market,
            )


st.fragment(run_every=run_every)(render_terminal_workspace)()

st.divider()
st.warning(
    "हा dashboard निर्णय घेण्यासाठी मदत करणारे tool आहे; नफा हमी देत नाही. "
    "Intraday मध्ये broker चा live भाव, liquidity आणि order execute होण्यापूर्वी Stop Loss जरूर तपासा.",
    title="महत्त्वाची सूचना",
)
