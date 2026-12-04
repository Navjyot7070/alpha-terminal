"""Tab 3: Paper Trade Journal (with SL/Target side validation, Risk Calc qty, and Delete confirmation)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from paper_trades import (
    add_paper_trade,
    close_paper_trade,
    delete_paper_trade,
    load_trades,
    summarize_paper_trades,
)
from trading_engine import calc_position_sizing, sf


def validate_trade_levels(side: str, entry: float, sl: float, t1: float) -> bool:
    """Ensure SL and Target sit on the valid side of Entry for BUY vs SELL."""
    if entry <= 0 or sl <= 0 or t1 <= 0:
        return False
    if side.upper() == "BUY":
        return sl < entry < t1
    return t1 < entry < sl


def render_paper_tab(
    *,
    idf: pd.DataFrame,
    nifty_data: dict,
    bnifty_data: dict,
) -> None:
    """Render Tab 3: Paper Trade Journal."""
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
            calc_cap = float(st.session_state.get("calc_cap", 50000.0))
            calc_risk = float(st.session_state.get("calc_risk", 1.0))
            calc_lev = float(st.session_state.get("calc_lev", 1.0))
            stock_names = idf["name"].tolist()
            sel_preview = st.session_state.get("pt_manual_stock", stock_names[0] if stock_names else "")
            default_qty = 10
            if stock_names and sel_preview in stock_names:
                row_prev = idf[idf["name"] == sel_preview].iloc[0]
                sz_prev = calc_position_sizing(
                    capital=calc_cap,
                    risk_pct=calc_risk,
                    entry=sf(row_prev["price"]),
                    sl=sf(row_prev["sl"]),
                    t1=sf(row_prev["t1"]),
                    t2=sf(row_prev["t2"]),
                    side=str(row_prev["signal"]),
                    trade_type="Intraday",
                    leverage=calc_lev,
                )
                if sz_prev["qty"] > 0:
                    default_qty = int(sz_prev["qty"])

            with st.form("manual_paper_trade"):
                fc1, fc2, fc3, fc4 = st.columns(4)
                m_stock = fc1.selectbox("शेअर", stock_names, key="pt_manual_stock")
                m_side = fc2.segmented_control("बाजू", ["BUY", "SELL"], default="BUY", key="pt_manual_side")
                m_qty = fc3.number_input("Qty", min_value=1, value=default_qty, step=1, key="pt_manual_qty")
                m_type = fc4.segmented_control("प्रकार", ["Intraday", "Delivery"], default="Intraday", key="pt_manual_type")
                m_note = st.text_input("टीप (ऐच्छिक)", placeholder="उदा. VWAP + ORB Breakout", key="pt_manual_note")
                if st.form_submit_button("Paper Trade सेव्ह करा", type="primary"):
                    row_m = idf[idf["name"] == m_stock].iloc[0]
                    side = m_side or "BUY"
                    entry_val = sf(row_m["price"])
                    sl_val = sf(row_m["sl"])
                    t1_val = sf(row_m["t1"])
                    t2_val = sf(row_m["t2"])
                    if not validate_trade_levels(side, entry_val, sl_val, t1_val):
                        st.error(
                            f"**{m_stock}** साठी `{side}` बाजूचे SL (`₹{sl_val}`) व Target (`₹{t1_val}`) "
                            f"चालू भावाशी (`₹{entry_val}`) जुळत नाहीत (सध्याची स्थिती: `{row_m['signal']}`)."
                        )
                    else:
                        add_paper_trade(
                            m_stock, str(row_m["ticker"]), side, int(m_qty),
                            entry_val, sl_val, t1_val, t2_val,
                            trade_type=m_type or "Intraday", note=m_note,
                        )
                        st.success(f"{m_stock} चा Paper {side} ट्रेड ({int(m_qty)} qty) सेव्ह झाला!")
                        st.rerun()

    open_list = [t for t in trades if t.get("status") == "OPEN"]
    if open_list:
        st.markdown("#### चालू (Open) Paper Trades")
        for t in open_list:
            tid = str(t["id"])
            ltp = float(ltp_map.get(t["ticker"], t["entry"]))
            unr = (t["entry"] - ltp) * t["qty"] if t["side"] == "SELL" else (ltp - t["entry"]) * t["qty"]
            confirm_key = f"confirm_del_{tid}"
            with st.container(border=True):
                oc1, oc2, oc3, oc4 = st.columns([2, 2, 1, 1], vertical_alignment="center")
                oc1.markdown(f"**{t['name']}** (`{t['side']}` • {t['qty']} qty • {t['trade_type']})\n\nEntry: `₹{t['entry']}` | SL: `₹{t['sl']}` | T1: `₹{t['t1']}`")
                oc2.metric("सध्याचा भाव / P&L", f"₹{ltp:,.2f}", delta=f"₹{unr:+,.2f}")
                if oc3.button("Close @ LTP", key=f"close_{tid}", icon=":material/check:"):
                    close_paper_trade(tid, ltp)
                    st.session_state.pop(confirm_key, None)
                    st.rerun()
                with oc4:
                    if st.session_state.get(confirm_key):
                        if st.button("Confirm Delete", key=f"del_yes_{tid}", type="primary"):
                            delete_paper_trade(tid)
                            st.session_state.pop(confirm_key, None)
                            st.rerun()
                        if st.button("Cancel", key=f"del_no_{tid}"):
                            st.session_state.pop(confirm_key, None)
                            st.rerun()
                    else:
                        if st.button("Delete", key=f"del_{tid}", icon=":material/delete:"):
                            st.session_state[confirm_key] = True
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
