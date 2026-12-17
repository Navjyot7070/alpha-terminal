"""Tab 1: Live Trading Dashboard (Market Mood, 6-Pillar Index Verdict, Picks, Table, Risk Calc)."""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd
import streamlit as st

from angel_client import (
    get_angel_status,
    get_last_telegram_error,
    get_nse_token_map,
    load_telegram_credentials,
    send_telegram_alert,
)
from data_fetcher import get_cached_angel_pcr
from paper_trades import add_paper_trade
from sopa_signal import render_sopa_signal_card
from trading_engine import (
    IST,
    analyze_options_buyer_verdict,
    calc_position_sizing,
    pick_top_diversified,
    sf,
)

_LOGGER = logging.getLogger(__name__)


def _parse_expiry_dt(exp_s: str, key_exp: str) -> datetime | None:
    if not exp_s:
        return None
    try:
        return datetime.strptime(exp_s, "%d%b%Y").replace(hour=15, minute=30, tzinfo=IST)
    except Exception as exc:
        _LOGGER.warning("Expiry date parse failed for %s (%r): %s", key_exp, exp_s, exc)
        return None


def _render_index_verdict_card(col, idx_d: dict, vrd: dict) -> None:
    """Render a 6-Pillar + Theta Guard card for Nifty 50 or Bank Nifty."""
    th = vrd["theta_info"]
    with col:
        with st.container(border=True):
            top1, top2 = st.columns([2, 1], vertical_alignment="center")
            top1.markdown(f"**{idx_d['label']}** (`{idx_d['price']:,.1f}` | `{idx_d['change']:+.2f}%`)")
            v_str = str(vrd["verdict"])
            v_icon = "🟢 " if "CALL" in v_str else ("🔴 " if "PUT" in v_str else "⏳ ")
            top2.badge(f"{v_icon}{v_str} ({vrd['confidence']}%)", color=vrd["verdict_color"])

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


def _render_intraday_pick_cards(
    col,
    picks_df: pd.DataFrame,
    side: str,
    heading: str,
    empty_msg: str,
    capital: float,
    risk_pct: float,
    leverage: float,
) -> None:
    """Shared renderer for BUY and SHORT SELL diversified intraday pick cards."""
    is_buy = side == "BUY"
    badge_clr = "green" if is_buy else "red"
    action_label = "या भावाजवळ घ्या:" if is_buy else "या भावाजवळ SELL करा:"
    btn_prefix = "Paper Trade घ्या" if is_buy else "Paper Short घ्या"
    key_prefix = "pt_buy_" if is_buy else "pt_sell_"

    with col:
        st.markdown(heading)
        if picks_df.empty:
            st.info(empty_msg)
            return

        for _, r in picks_df.iterrows():
            sizing = calc_position_sizing(
                capital=capital,
                risk_pct=risk_pct,
                entry=sf(r["entry"]),
                sl=sf(r["sl"]),
                t1=sf(r["t1"]),
                t2=sf(r["t2"]),
                side=side,
                trade_type="Intraday",
                leverage=leverage,
            )
            qty = max(1, int(sizing["qty"])) if sizing["qty"] > 0 else 10
            with st.container(border=True):
                h_l, h_r = st.columns([2, 1], vertical_alignment="center")
                h_l.markdown(f"**{r['name']}** (`{r['sector']}`)")
                h_r.badge(f"{r['signal']} ({r['confidence']}/100)", color=badge_clr)
                st.markdown(
                    f"**{action_label}** `₹{r['entry']}` *(सुचवलेली Qty: `{qty}`)*\n"
                    f"- 💰 **नफा 1:** `₹{r['t1']}` *(येथे 50% नफा घ्या व SL Entry वर आणा)*\n"
                    f"- 🎯 **नफा 2:** `₹{r['t2']}` | 🛑 **SL:** `₹{r['sl']}`\n"
                    f"- 📐 **RSI:** `{r['rsi']}` | **ADX:** `{r['adx']}` | **Vol:** `{r['vol_ratio']}x` | **15m:** {r['mtf_15m']} | **Pattern:** `{r.get('pattern', 'कोणताही नाही')}`\n"
                    f"- 💡 {r['reason']} *(कँडल: {r['last_candle']})*\n"
                    f"- 📰 {r['news']}"
                )
                if st.button(
                    f"{btn_prefix} ({r['name']})",
                    key=f"{key_prefix}{r['ticker']}",
                    icon=":material/add_chart:",
                ):
                    add_paper_trade(
                        r["name"], r["ticker"], side, qty,
                        r["entry"], r["sl"], r["t1"], r["t2"],
                        trade_type="Intraday", note=r["reason"],
                    )
                    st.toast(f"{r['name']} चा Paper {side} ट्रेड ({qty} qty) सेव्ह झाला!", icon=":material/check_circle:")


def _pick_nonempty_df(primary: pd.DataFrame | None, fallback: pd.DataFrame | None) -> pd.DataFrame:
    if primary is not None and not primary.empty:
        return primary
    if fallback is not None and not fallback.empty:
        return fallback
    return pd.DataFrame()


def render_dashboard_tab(
    *,
    now_ist: datetime,
    session_status: dict,
    macro_summary: dict,
    macro: dict,
    vix_val: float,
    market_mood: str,
    market_score: int,
    nifty_data: dict,
    bnifty_data: dict,
    intra_5m_map: dict[str, pd.DataFrame],
    news_market: dict,
    idf: pd.DataFrame,
    ddf: pd.DataFrame,
) -> None:
    """Render Tab 1: Live Trading Dashboard."""
    st.subheader("आजचा आपला प्लॅन", anchor=False)

    pa_sum = macro_summary.get("price_action_summary", "")
    ext_sum = macro_summary.get("external_summary", "")
    div_note = macro_summary.get("divergence_note", "")
    c_status = macro_summary.get("conflict_status", "")
    status_tag = f" | स्थिती: **{c_status}**" if c_status else ""
    mood_body = f"{macro_summary['market_text']}{status_tag} | धोका: {macro_summary['risk_level']} | Market Score: {market_score:+d}"
    if pa_sum:
        mood_body += f"\n\n📈 **प्रत्यक्ष भाव (Price Action):** {pa_sum}"
    if ext_sum:
        mood_body += f"\n\n🌐 **बाह्य संकेत (External):** {ext_sum}"
    if div_note:
        mood_body += f"\n\n⚠️ **सावध सूचना:** {div_note}"

    if market_mood == "BULLISH":
        st.success(mood_body, title="मार्केट कल (Market Mood)")
    elif market_mood == "BEARISH":
        st.error(mood_body, title="मार्केट कल (Market Mood)")
    else:
        st.warning(mood_body, title="मार्केट कल (Market Mood)")

    if session_status["warning"]:
        st.warning(session_status["warning"], title="मार्केट वेळ सूचना")

    st.info(
        f"{macro_summary['vix_status_text']} (नियम: VIX ≤ 15 म्हणजे बाजार शांत व सकारात्मक)",
        title="India VIX स्थिती",
    )
    us_impact = macro_summary.get("us_impact")
    if us_impact:
        st.info(us_impact["summary"], title="🇺🇸 US मार्केटचा भारतावर परिणाम")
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
        nifty_exp_dt = _parse_expiry_dt((tmap.get("^NSEI_EXP") or {}).get("expiry", ""), "^NSEI_EXP")
        bnifty_exp_dt = _parse_expiry_dt((tmap.get("^NSEBANK_EXP") or {}).get("expiry", ""), "^NSEBANK_EXP")

    nifty_vol_df = _pick_nonempty_df(intra_5m_map.get("^NSEI_FUT"), intra_5m_map.get("NIFTYBEES.NS"))
    bnifty_vol_df = _pick_nonempty_df(intra_5m_map.get("^NSEBANK_FUT"), intra_5m_map.get("BANKBEES.NS"))

    nifty_verdict = analyze_options_buyer_verdict(
        "NIFTY 50", nifty_data, nifty_vol_df, news_market, nifty_pcr, vix_val, session_status,
        now_ist=now_ist, expiry_dt=nifty_exp_dt, us_impact=us_impact,
    )
    bnifty_verdict = analyze_options_buyer_verdict(
        "BANK NIFTY", bnifty_data, bnifty_vol_df, news_market, bnifty_pcr, vix_val, session_status,
        now_ist=now_ist, expiry_dt=bnifty_exp_dt, us_impact=us_impact,
    )

    vc1, vc2 = st.columns(2)
    for col, idx_d, vrd in zip([vc1, vc2], [nifty_data, bnifty_data], [nifty_verdict, bnifty_verdict]):
        _render_index_verdict_card(col, idx_d, vrd)

    st.subheader("⚡ सोपा सिग्नल (Sopa Signal — EMA9/21 + VWAP + ऐतिहासिक अचूकता)", anchor=False)
    sc1, sc2 = st.columns(2)
    with sc1:
        render_sopa_signal_card("NIFTY 50 (5m)", intra_5m_map.get("^NSEI", pd.DataFrame()))
    with sc2:
        render_sopa_signal_card("BANK NIFTY (5m)", intra_5m_map.get("^NSEBANK", pd.DataFrame()))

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
            lines_msg = [
                f"⚡ Navjyot Terminal • Navjyot Garad",
                f"🕒 {now_ist.strftime('%d-%b %H:%M IST')} | कल: {market_mood} ({market_score:+d})",
                "",
            ]
            for _, rr_b in buy_df.iterrows():
                lines_msg.append(f"🟢🟢🟢 BUY {rr_b['name']} @ ₹{rr_b['entry']} | SL ₹{rr_b['sl']} | Exit ₹{rr_b['t1']}")
            for _, rr_s in sell_df.iterrows():
                lines_msg.append(f"🔴🔴🔴 SELL {rr_s['name']} @ ₹{rr_s['entry']} | SL ₹{rr_s['sl']} | Exit ₹{rr_s['t1']}")
            ok_tg = send_telegram_alert("\n".join(lines_msg))
            err_tg = get_last_telegram_error()
            st.toast(
                "Telegram अलर्ट पाठवला!" if ok_tg else f"Telegram अलर्ट पाठवता आला नाही: {err_tg or 'त्रुटी'}",
                icon=":material/send:",
            )

    calc_cap = float(st.session_state.get("calc_cap", 50000.0))
    calc_risk = float(st.session_state.get("calc_risk", 1.0))
    calc_lev = float(st.session_state.get("calc_lev", 1.0))

    c1, c2 = st.columns(2)
    _render_intraday_pick_cards(
        c1, buy_df, "BUY", "#### 🟢 आज खरेदीसाठी",
        "आज मजबूत खरेदीची संधी दिसत नाही (किंवा ADX/वेळ फिल्टर सक्रिय आहे). घाई करू नका.",
        calc_cap, calc_risk, calc_lev,
    )
    _render_intraday_pick_cards(
        c2, sell_df, "SELL", "#### 🔴 आज SHORT SELL साठी",
        "आज मजबूत SHORT SELL संधी दिसत नाही.",
        calc_cap, calc_risk, calc_lev,
    )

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
