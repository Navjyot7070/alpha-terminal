"""Tab 4: Market & Stock News Sentiment."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_news_tab(*, idf: pd.DataFrame, news_market: dict) -> None:
    """Render Tab 4: Market News & Stock-Specific Sentiment."""
    st.subheader("शेअर बाजार बातम्या व तेजी-मंदी (Word-Boundary Engine)", anchor=False)
    global_sum = news_market.get("global_summary", "")
    ctx_lbl = news_market.get("context_label", "Background News Context Only — ट्रेड निर्णय Price Action / VWAP / SMC वर आधारित ठेवा")
    st.info(
        f"आजचा एकत्रित बातमी कल (Background Context): **{news_market['mood']}** "
        f"(News Score: {news_market['raw_score']:+d}) | Sources: Moneycontrol, Economic Times, Mint, Google News (India + US/Global)\n\n"
        f"ℹ️ **{ctx_lbl}**"
        + (f"\n\n{global_sum}" if global_sum else ""),
        title="मार्केट व जागतिक बातमी कल (पार्श्वभूमी संदर्भ)",
    )

    war_alerts = news_market.get("war_alerts") or []
    if war_alerts:
        with st.expander(f"🌍 US / जागतिक व युद्ध-तणाव (Geopolitical) बातम्या ({len(war_alerts)})", expanded=False):
            for w_item in war_alerts[:12]:
                tag = "🟢 तेजी" if w_item["delta"] > 0 else ("🔴 धोका/मंदी" if w_item["delta"] < 0 else "🟡 तटस्थ")
                if w_item.get("link"):
                    st.markdown(f"- {tag} **[{w_item['source']}]** [{w_item['title']}]({w_item['link']})")
                else:
                    st.markdown(f"- {tag} **[{w_item['source']}]** {w_item['title']}")

    ncol1, ncol2 = st.columns([3, 2])
    with ncol1:
        st.markdown("#### 🌐 आजच्या मुख्य मार्केट बातम्या")
        for item in news_market["items"][:20]:
            tag = "🟢 तेजी" if item["delta"] > 0 else ("🔴 मंदी" if item["delta"] < 0 else "🟡 तटस्थ")
            lt_badge = " `Non-Intraday Target`" if item.get("is_long_term") else ""
            if item.get("link"):
                st.markdown(f"- {tag}{lt_badge} **[{item['source']}]** [{item['title']}]({item['link']})")
            else:
                st.markdown(f"- {tag}{lt_badge} **[{item['source']}]** {item['title']}")

    with ncol2:
        st.markdown("#### 🔍 निवडक शेअरच्या बातम्या")
        news_stock = st.selectbox("शेअर निवडा", idf["name"].tolist(), key="news_stock_tab")
        nr = idf[idf["name"] == news_stock].iloc[0]
        st.success(nr["news"])
        if nr["news_items"]:
            for n_item in nr["news_items"]:
                tag = "🟢 तेजी" if n_item["delta"] > 0 else ("🔴 मंदी" if n_item["delta"] < 0 else "🟡 तटस्थ")
                lt_badge = " `Non-Intraday Target`" if n_item.get("is_long_term") else ""
                if n_item.get("link"):
                    st.markdown(f"- {tag}{lt_badge} **[{n_item['source']}]** [{n_item['title']}]({n_item['link']})")
                else:
                    st.markdown(f"- {tag}{lt_badge} **[{n_item['source']}]** {n_item['title']}")
        else:
            st.caption("सध्याच्या ताज्या हेडलाईन्समध्ये या शेअरचा थेट उल्लेख आढळला नाही.")
