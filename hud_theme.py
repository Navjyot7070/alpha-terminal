"""J.A.R.V.I.S. / Iron Man Scientific HUD CSS, animated SVG scanner logo, and live chart HUD strip."""

from __future__ import annotations

import html

import streamlit as st


def inject_jarvis_hud_css() -> None:
    """Apply HD Iron Man / Hacker Tactical HUD styling across the Streamlit dashboard."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Orbitron:wght@600;700;800&display=swap');

:root {
    --hud-bg: #040812;
    --hud-panel: rgba(9, 17, 34, 0.86);
    --hud-cyan: #00F0FF;
    --hud-blue: #38BDF8;
    --hud-green: #22C55E;
    --hud-red: #F43F5E;
    --hud-amber: #FACC15;
    --hud-border: rgba(56, 189, 248, 0.28);
}

.stApp {
    background-color: var(--hud-bg);
    background-image:
        radial-gradient(circle at 18% 12%, rgba(0, 240, 255, 0.10), transparent 38%),
        radial-gradient(circle at 86% 8%, rgba(56, 189, 248, 0.09), transparent 34%),
        linear-gradient(rgba(56, 189, 248, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.035) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 30px 30px, 30px 30px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(6, 12, 24, 0.97) 0%, rgba(10, 19, 38, 0.96) 100%);
    border-right: 1px solid rgba(0, 240, 255, 0.22);
    box-shadow: 4px 0 24px rgba(0, 240, 255, 0.06);
}

[data-testid="stMetric"] {
    background: linear-gradient(155deg, rgba(13, 24, 46, 0.92), rgba(7, 13, 27, 0.95));
    border: 1px solid rgba(56, 189, 248, 0.26) !important;
    border-radius: 10px !important;
    box-shadow: inset 0 1px 0 rgba(0, 240, 255, 0.14), 0 6px 18px rgba(0, 0, 0, 0.35);
    position: relative;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
    font-family: 'JetBrains Mono', 'Consolas', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: clamp(1.02rem, 1.45vw, 1.42rem) !important;
    line-height: 1.25 !important;
    letter-spacing: -0.03em !important;
    color: #F8FAFC !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}

[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] > div {
    font-family: 'JetBrains Mono', 'Consolas', monospace !important;
    font-size: 0.76rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}

[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #93C5FD !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div[data-testid="stVerticalBlock"] {
    border-color: rgba(56, 189, 248, 0.22);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(8, 15, 31, 0.8);
    padding: 6px;
    border-radius: 10px;
    border: 1px solid rgba(56, 189, 248, 0.22);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 7px;
    font-family: 'JetBrains Mono', sans-serif;
    font-size: 0.85rem;
    letter-spacing: 0.02em;
}

.stTabs [aria-selected="true"] {
    background: rgba(0, 240, 255, 0.14) !important;
    border: 1px solid rgba(0, 240, 255, 0.45) !important;
    color: #E0F2FE !important;
}

.stDataFrame {
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 10px;
    overflow: hidden;
}

@keyframes hudSpin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes hudSpinRev {
    from { transform: rotate(360deg); }
    to { transform: rotate(0deg); }
}

@keyframes hudPulse {
    0%, 100% { opacity: 0.95; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(1.12); }
}

@keyframes hudScanLine {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

header[data-testid="stHeader"] {
    background: rgba(4, 8, 18, 0.72) !important;
    backdrop-filter: blur(8px);
}

.main .block-container,
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] .block-container {
    padding-top: 3.75rem !important;
}

@media (max-width: 768px) {
    .main .block-container,
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"] .block-container {
        padding: 3.45rem 0.65rem 1.8rem 0.65rem !important;
    }
    [data-testid="stMetric"] {
        padding: 7px 9px !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.02rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.70rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        padding: 4px;
        overflow-x: auto;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.76rem;
        padding: 6px 8px;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_jarvis_scanner_header(is_live: bool, time_str: str, session_label: str) -> None:
    """Render the Iron Man J.A.R.V.I.S. animated scanner logo and telemetry header."""
    status_txt = "LIVE RADAR SCAN" if is_live else "STANDBY TELEMETRY"
    status_clr = "#22C55E" if is_live else "#FACC15"
    status_bg = "rgba(34, 197, 94, 0.14)" if is_live else "rgba(250, 204, 21, 0.14)"
    status_bd = "rgba(34, 197, 94, 0.45)" if is_live else "rgba(250, 204, 21, 0.45)"

    safe_time = html.escape(time_str)
    safe_sess = html.escape(session_label)

    st.html(
        f"""
<style>
.jarvis-hdr {{
    box-sizing:border-box; width:100%; max-width:100%;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;
    padding:12px 16px; margin-bottom:8px; border-radius:12px;
    background: linear-gradient(135deg, rgba(8, 17, 36, 0.96) 0%, rgba(13, 27, 52, 0.90) 60%, rgba(6, 13, 26, 0.96) 100%);
    border: 1px solid rgba(0, 240, 255, 0.34);
    box-shadow: 0 0 28px rgba(0, 240, 255, 0.08), inset 0 1px 0 rgba(0, 240, 255, 0.22);
    position:relative; overflow:hidden;
}}
.jarvis-left {{ display:flex; align-items:center; gap:12px; min-width:0; flex:1 1 240px; }}
.jarvis-txt {{ min-width:0; flex:1; }}
.jarvis-logo-box {{ width:62px; height:62px; flex-shrink:0; position:relative; }}
.jarvis-title {{
    font-family:'Orbitron','JetBrains Mono',sans-serif; font-size:1.30rem; font-weight:800; line-height:1.22;
    letter-spacing:0.05em; color:#F8FAFC; text-shadow:0 0 14px rgba(0, 240, 255, 0.35);
    overflow-wrap:anywhere; word-break:break-word;
}}
.jarvis-sub {{ font-size:0.82rem; color:#94A3B8; margin-top:2px; overflow-wrap:anywhere; }}
.jarvis-tele {{
    box-sizing:border-box; max-width:100%;
    display:flex; flex-direction:column; align-items:flex-end; gap:3px;
    padding:7px 11px; border-radius:8px; background:rgba(4, 9, 20, 0.72);
    border:1px solid rgba(56, 189, 248, 0.25);
}}
@media (max-width: 680px) {{
    .jarvis-hdr {{ padding:9px 11px; gap:8px; }}
    .jarvis-left {{ gap:9px; flex:1 1 100%; }}
    .jarvis-logo-box {{ width:40px; height:40px; }}
    .jarvis-title {{ font-size:0.95rem; letter-spacing:0.02em; }}
    .jarvis-sub {{ display:none; }}
    .jarvis-tele {{
        width:100%; flex-direction:row; flex-wrap:wrap; align-items:center; justify-content:space-between;
        padding:5px 8px;
    }}
    .jarvis-sess {{ display:none; }}
}}
</style>
<div class="jarvis-hdr">
  <div style="position:absolute; top:0; left:0; right:0; height:2px;
      background: linear-gradient(90deg, transparent, #00F0FF, #38BDF8, transparent);
      background-size:200% 100%; animation: hudScanLine 4s linear infinite;"></div>

  <div class="jarvis-left">
    <div class="jarvis-logo-box">
      <svg viewBox="0 0 100 100" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#E0F2FE" stop-opacity="1"/>
            <stop offset="45%" stop-color="#00F0FF" stop-opacity="0.85"/>
            <stop offset="100%" stop-color="#0284C7" stop-opacity="0"/>
          </radialGradient>
          <linearGradient id="sweepGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#00F0FF" stop-opacity="0.65"/>
            <stop offset="100%" stop-color="#00F0FF" stop-opacity="0"/>
          </linearGradient>
        </defs>
        <path d="M8,22 L8,8 L22,8 M78,8 L92,8 L92,22 M8,78 L8,92 L22,92 M78,92 L92,92 L92,78"
              fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-opacity="0.75"/>
        <g style="transform-origin:50px 50px; animation:hudSpin 12s linear infinite;">
          <circle cx="50" cy="50" r="40" fill="none" stroke="#00F0FF" stroke-width="2.2"
                  stroke-dasharray="18 7 6 7" stroke-opacity="0.88"/>
        </g>
        <g style="transform-origin:50px 50px; animation:hudSpinRev 8s linear infinite;">
          <circle cx="50" cy="50" r="29" fill="none" stroke="#38BDF8" stroke-width="1.6"
                  stroke-dasharray="4 5" stroke-opacity="0.85"/>
          <line x1="50" y1="16" x2="50" y2="24" stroke="#00F0FF" stroke-width="2"/>
          <line x1="50" y1="76" x2="50" y2="84" stroke="#00F0FF" stroke-width="2"/>
          <line x1="16" y1="50" x2="24" y2="50" stroke="#00F0FF" stroke-width="2"/>
          <line x1="76" y1="50" x2="84" y2="50" stroke="#00F0FF" stroke-width="2"/>
        </g>
        <g style="transform-origin:50px 50px; animation:hudSpin 2.6s linear infinite;">
          <path d="M50,50 L50,14 A36,36 0 0,1 81,32 Z" fill="url(#sweepGrad)"/>
          <line x1="50" y1="50" x2="50" y2="14" stroke="#00F0FF" stroke-width="1.6"/>
        </g>
        <circle cx="50" cy="50" r="15" fill="url(#coreGlow)" style="transform-origin:50px 50px; animation:hudPulse 2.2s ease-in-out infinite;"/>
        <circle cx="50" cy="50" r="6" fill="#E0F2FE" stroke="#00F0FF" stroke-width="1.5"/>
      </svg>
    </div>

    <div class="jarvis-txt">
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        <span class="jarvis-title">NAVJYOT TERMINAL <span style="color:#00F0FF;">// V5</span></span>
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; font-weight:700;
                     padding:2px 7px; border-radius:4px; color:#00F0FF;
                     background:rgba(0,240,255,0.10); border:1px solid rgba(0,240,255,0.38);">
          NAVJYOT GARAD • HUD
        </span>
      </div>
      <div class="jarvis-sub">
        रिअल-टाइम मार्केट रडार — Nifty, Bank Nifty, SMC Liquidity Scanner, चार्ट, Backtest आणि बातम्या
      </div>
    </div>
  </div>

  <div class="jarvis-tele">
    <div style="display:flex; align-items:center; gap:6px; padding:2px 8px; border-radius:999px;
                background:{status_bg}; border:1px solid {status_bd};">
      <span style="width:7px; height:7px; border-radius:50%; background:{status_clr};
                   box-shadow:0 0 8px {status_clr}; animation:hudPulse 1.6s infinite;"></span>
      <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; font-weight:700; color:{status_clr};">
        {status_txt}
      </span>
    </div>
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; color:#E2E8F0;">{safe_time}</div>
    <div class="jarvis-sess" style="font-size:0.70rem; color:#7DD3FC;">{safe_sess}</div>
  </div>
</div>
        """
    )


def render_live_chart_hud_strip(
    hud_levels: dict,
    instrument_name: str,
    tf: str,
    ltp_str: str,
    data_src: str,
) -> None:
    """
    Render the compact 1-row 4-column Tactical HUD Card right at the top of the Live Chart:
    1) Liquidity | 2) POI Level | 3) Action & Buy | 4) Exit & SL.
    """
    tone = hud_levels.get("action_tone", "wait")
    if tone == "bull":
        act_clr = "#4ADE80"
        act_bg = "rgba(34, 197, 94, 0.18)"
        act_bd = "rgba(34, 197, 94, 0.65)"
        act_prefix = "🟢 "
        buy_style = "color:#4ADE80; font-weight:700; font-size:0.96rem;"
        buy_sub_clr = "#A7F3D0"
    elif tone == "bear":
        act_clr = "#FB7185"
        act_bg = "rgba(244, 63, 94, 0.18)"
        act_bd = "rgba(244, 63, 94, 0.65)"
        act_prefix = "🔴 "
        buy_style = "color:#FB7185; font-weight:700; font-size:0.96rem;"
        buy_sub_clr = "#FECDD3"
    elif tone == "caution":
        act_clr = "#FBBF24"
        act_bg = "rgba(245, 158, 11, 0.18)"
        act_bd = "rgba(245, 158, 11, 0.65)"
        act_prefix = "⚠️ "
        buy_style = "color:#FDE68A; font-weight:700; font-size:0.86rem;"
        buy_sub_clr = "#FCD34D"
    else:
        act_clr = "#94A3B8"
        act_bg = "rgba(148, 163, 184, 0.12)"
        act_bd = "rgba(148, 163, 184, 0.30)"
        act_prefix = "⏳ "
        buy_style = "color:#64748B; font-weight:500; font-size:0.80rem;"
        buy_sub_clr = "#64748B"

    align_ok = bool(hud_levels.get("alignment_ok"))
    align_txt = html.escape(str(hud_levels.get("alignment_status") or ("15m + 5m Aligned" if align_ok else "15m vs 5m Mixed — WAIT")))
    align_clr = "#4ADE80" if align_ok else "#FBBF24"
    align_bg = "rgba(34, 197, 94, 0.14)" if align_ok else "rgba(245, 158, 11, 0.16)"
    align_bd = "rgba(34, 197, 94, 0.45)" if align_ok else "rgba(245, 158, 11, 0.50)"
    align_badge = (
        f'<span style="font-family:\'JetBrains Mono\',monospace; font-size:0.69rem; font-weight:700; '
        f'padding:2px 8px; border-radius:999px; color:{align_clr}; background:{align_bg}; '
        f'border:1px solid {align_bd}; white-space:nowrap;">{align_txt}</span>'
    )
    trap_badge = (
        '<span style="font-family:\'JetBrains Mono\',monospace; font-size:0.68rem; font-weight:700; '
        'padding:2px 8px; border-radius:999px; color:#FCA5A5; background:rgba(239,68,68,0.16); '
        'border:1px solid rgba(239,68,68,0.52); white-space:nowrap;">⚠️ Invalid Pullback Trap Risk</span>'
        if hud_levels.get("trap_risk")
        else ""
    )

    inst = html.escape(str(instrument_name))
    tf_esc = html.escape(str(tf).upper())
    ltp_esc = html.escape(str(ltp_str))
    src_esc = html.escape(str(data_src))

    liq_t = html.escape(str(hud_levels.get("liquidity_text", "—")))
    liq_s = html.escape(str(hud_levels.get("liquidity_sub", "")))
    poi_t = html.escape(str(hud_levels.get("poi_text", "—")))
    poi_s = html.escape(str(hud_levels.get("poi_sub", "")))
    act_l = act_prefix + html.escape(str(hud_levels.get("action_label", "WAIT")))
    buy_t = html.escape(str(hud_levels.get("buy_text", "—")))
    buy_s = html.escape(str(hud_levels.get("buy_sub", "")))
    exit_t = html.escape(str(hud_levels.get("exit_text", "—")))
    exit_s = html.escape(str(hud_levels.get("exit_sub", "")))

    st.html(
        f"""
<style>
.hud-strip-wrap {{
    background: linear-gradient(145deg, rgba(7, 15, 32, 0.96), rgba(11, 23, 46, 0.92));
    border: 1px solid rgba(0, 240, 255, 0.36);
    border-radius: 12px;
    padding: 10px 12px 12px 12px;
    margin-bottom: 10px;
    box-shadow: 0 0 22px rgba(0, 240, 255, 0.08), inset 0 1px 0 rgba(0, 240, 255, 0.22);
}}
.hud-strip-head {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding-bottom: 8px; margin-bottom: 9px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.18);
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #7DD3FC;
}}
.hud-strip-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 9px;
}}
@media (max-width: 900px) {{
    .hud-strip-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
}}
@media (max-width: 640px) {{
    .hud-strip-wrap {{ padding: 8px 9px 9px 9px; margin-bottom: 6px; }}
    .hud-strip-head {{ font-size: 0.66rem; padding-bottom: 5px; margin-bottom: 6px; }}
    .hud-strip-feed {{ display: none; }}
    .hud-strip-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
    .hud-cell {{ padding: 6px 8px; }}
    .hud-cell-lbl {{ font-size: 0.62rem; margin-bottom: 2px; }}
    .hud-cell-val {{ font-size: 0.80rem; }}
    .hud-cell-sub {{ font-size: 0.65rem; margin-top: 2px; }}
}}
.hud-cell {{
    background: rgba(4, 9, 20, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 9px;
    padding: 9px 11px;
    position: relative;
}}
.hud-cell-lbl {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; color: #38BDF8; margin-bottom: 4px;
}}
.hud-cell-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.98rem; font-weight: 700; color: #F8FAFC;
    line-height: 1.25; word-break: break-word;
}}
.hud-cell-sub {{
    font-size: 0.73rem; color: #94A3B8; margin-top: 3px; line-height: 1.3;
}}
</style>
<div class="hud-strip-wrap">
  <div class="hud-strip-head">
    <span>◉ TARGET: <strong style="color:#F8FAFC;">{inst}</strong> [{tf_esc}] &nbsp;|&nbsp; LTP: <strong style="color:#00F0FF;">{ltp_esc}</strong></span>
    <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
      {align_badge}
      {trap_badge}
      <span class="hud-strip-feed">FEED: {src_esc} &nbsp;•&nbsp; LIVE SMC TELEMETRY</span>
    </div>
  </div>
  <div class="hud-strip-grid">
    <div class="hud-cell">
      <div class="hud-cell-lbl">1. Liquidity</div>
      <div class="hud-cell-val" style="color:#FCD34D;">{liq_t}</div>
      <div class="hud-cell-sub">{liq_s}</div>
    </div>
    <div class="hud-cell">
      <div class="hud-cell-lbl">2. POI Level</div>
      <div class="hud-cell-val" style="color:#38BDF8;">{poi_t}</div>
      <div class="hud-cell-sub">{poi_s}</div>
    </div>
    <div class="hud-cell" style="border-color:{act_bd};">
      <div class="hud-cell-lbl">3. Action &amp; Buy</div>
      <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:700;
                     padding:2px 7px; border-radius:5px; color:{act_clr};
                     background:{act_bg}; border:1px solid {act_bd};">{act_l}</span>
        <span class="hud-cell-val" style="{buy_style}">{buy_t}</span>
      </div>
      <div class="hud-cell-sub" style="color:{buy_sub_clr};">{buy_s}</div>
    </div>
    <div class="hud-cell">
      <div class="hud-cell-lbl">4. Exit &amp; SL</div>
      <div class="hud-cell-val" style="color:#4ADE80;">{exit_t}</div>
      <div class="hud-cell-sub">{exit_s}</div>
    </div>
  </div>
</div>
        """
    )
