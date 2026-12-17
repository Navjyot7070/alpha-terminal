"""Multi-source RSS & Google News sentiment engine with word-boundary matching."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import requests

POSITIVE_WORDS = [
    "surge", "surges", "surged", "gain", "gains", "gained", "rise", "rises", "rising",
    "rally", "rallies", "rallied", "beat", "beats", "growth", "profit", "profits",
    "strong", "upgrade", "upgraded", "upgrades", "record", "high", "buy", "bullish",
    "outperform", "wins", "win", "won", "order", "orders", "expansion", "approval",
    "approved", "positive", "soar", "soars", "soared", "jump", "jumps", "jumped",
    "boost", "dividend", "ceasefire", "truce", "stimulus", "rebound", "rebounds",
]

NEGATIVE_WORDS = [
    "fall", "falls", "falling", "fell", "drop", "drops", "dropped", "loss", "losses",
    "weak", "weakness", "downgrade", "downgraded", "downgrades", "sell", "selling",
    "bearish", "underperform", "underweight", "reduce", "reduces", "reduced",
    "avoid", "caution", "cautious", "headwind", "headwinds", "sluggish", "muted",
    "concern", "concerns", "pressure", "pressured", "fraud", "probe", "decline",
    "declines", "declined", "miss", "misses", "missed", "cut", "cuts", "trim",
    "trims", "trimmed", "negative", "lawsuit", "debt", "warning", "crash", "tumble",
    "tumbles", "slump", "slumps", "plunge", "plunges", "penalty", "fine",
    "war", "conflict", "missile", "airstrike", "sanctions", "tariff", "tariffs",
    "recession", "escalation", "tensions", "crisis", "invasion", "blockade",
]

# Phrases evaluated before single-word scoring to prevent cancellation or inversion.
PHRASE_OVERRIDES: list[tuple[re.Pattern[str], int]] = [
    # Negation & failed-move phrases first so embedded positive words ("buy", "rate cut", "rally") do not flip polarity
    (re.compile(r"\bnot\s+(?:a\s+|an\s+|good\s+|strong\s+)?(?:buy|bullish|outperform)\b", re.I), -1),
    (re.compile(r"\bavoid(?:\s+(?:buying|fresh\s+longs?|stock|stocks|entry))?\b", re.I), -1),
    (re.compile(r"\b(?:no|not|neither|without|unlikely)\s+(?:a\s+)?(?:rate\s+cut|rally|rebound|recovery|upside|relief|stimulus|ceasefire|deal)\b", re.I), -1),
    (re.compile(r"\bnot\s+bearish\b", re.I), 1),
    (re.compile(r"\bfails?\s+to\s+(?:hold|sustain|rally|gain|break|deliver)\b", re.I), -1),
    (re.compile(r"\bprofit\s+(?:falls|fell|drops|dropped|declines|slumps|dips)\b", re.I), -2),
    (re.compile(r"\bnet\s+loss\b", re.I), -2),
    (re.compile(r"\b(?:narrows|cuts|trims|reduces)\s+(?:net\s+)?(?:loss(?:es)?|debt)\b", re.I), 1),
    (re.compile(r"\b(?:cuts|trims|lowers|slashes|reduces)\s+(?:target(?:\s+price)?|rating|outlook|guidance)\b", re.I), -2),
    (re.compile(r"\b(?:maintains?|gives?|assigns?|downgrades?\s+to)\s+reduce\b", re.I), -2),
    (re.compile(r"\bbeats?\s+(?:estimates|expectations|forecasts)\b", re.I), 2),
    (re.compile(r"\bmiss(?:es|ed)?\s+(?:estimates|expectations|forecasts)\b", re.I), -2),
    (re.compile(r"\b(?:bag|bags|bagged|wins|won|secures|secured)\s+order\b", re.I), 2),
    (re.compile(r"\bno\s+(?:fall|drop|decline|loss|selloff|crash)\b", re.I), 1),
    (re.compile(r"\bprice\s+cut\b", re.I), -1),
    (re.compile(r"\b(?:rate\s+cut|dovish\s+fed|peace\s+(?:deal|talks)|ceasefire\s+deal)\b", re.I), 2),
    (re.compile(r"\b(?:rate\s+hike|hawkish\s+fed|trade\s+war|military\s+strike)\b", re.I), -2),
    (re.compile(r"\bgeopolitical\s+(?:tension|tensions|risk|crisis)\b", re.I), -2),
    (re.compile(r"\b(?:crude\s+)?oil\s+(?:spikes|surges|jumps|soars)\b", re.I), -2),
]

_LONG_TERM_TARGET_RE = re.compile(
    r"\b(?:target\s+price|price\s+target|12[- ]month\s+target|long[- ]term\s+target|"
    r"brokerage\s+(?:sees|sets|maintains|initiates|reiterates)|fy2[6-9]|202[6-9]\s+target|"
    r"upside\s+(?:potential|of\s+\d+%)|tp\s+(?:of|at|raised|cut))\b",
    re.I,
)

_WAR_RISK_RE = re.compile(
    r"\b(?:war|conflict|missile|airstrike|sanctions|tariff|tariffs|invasion|blockade|geopolitical|ceasefire|trade\s+war)\b",
    re.I,
)

_POS_PATTERNS = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in POSITIVE_WORDS]
_NEG_PATTERNS = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in NEGATIVE_WORDS]

RSS_FEEDS = {
    "Moneycontrol": "https://www.moneycontrol.com/rss/latestnews.xml",
    "Economic Times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Mint Markets": "https://www.livemint.com/rss/markets",
    "ET Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
}

# Explicit unambiguous aliases so short symbols like BEL, HAL, LT, IOC don't false-match.
STOCK_NEWS_ALIASES: dict[str, list[str]] = {
    "SBIN": ["sbi", "state bank of india", "state bank"],
    "HDFCBANK": ["hdfc bank", "hdfcbank"],
    "ICICIBANK": ["icici bank", "icicibank"],
    "AXISBANK": ["axis bank", "axisbank"],
    "KOTAKBANK": ["kotak bank", "kotak mahindra"],
    "INDUSINDBK": ["indusind", "indusind bank"],
    "BANKBARODA": ["bank of baroda", "bob"],
    "PNB": ["pnb", "punjab national bank"],
    "BAJFINANCE": ["bajaj finance"],
    "BAJAJFINSV": ["bajaj finserv"],
    "INFY": ["infosys", "infy"],
    "TCS": ["tcs", "tata consultancy"],
    "WIPRO": ["wipro"],
    "HCLTECH": ["hcl tech", "hcltech", "hcl technologies"],
    "TECHM": ["tech mahindra", "techm"],
    "LTIM": ["ltimindtree", "ltim"],
    "RELIANCE": ["reliance", "ril"],
    "ONGC": ["ongc"],
    "COALINDIA": ["coal india"],
    "POWERGRID": ["power grid", "powergrid"],
    "NTPC": ["ntpc"],
    "IOC": ["indian oil", "ioc"],
    "BPCL": ["bpcl", "bharat petroleum"],
    "TATAPOWER": ["tata power"],
    "TATASTEEL": ["tata steel"],
    "JSWSTEEL": ["jsw steel"],
    "HINDALCO": ["hindalco"],
    "VEDL": ["vedanta", "vedl"],
    "NMDC": ["nmdc"],
    "MARUTI": ["maruti", "maruti suzuki"],
    "TATAMOTORS": ["tata motors"],
    "M&M": ["mahindra & mahindra", "m&m", "mahindra"],
    "BAJAJ-AUTO": ["bajaj auto"],
    "EICHERMOT": ["eicher motors", "royal enfield"],
    "HEROMOTOCO": ["hero motocorp"],
    "SUNPHARMA": ["sun pharma"],
    "DRREDDY": ["dr reddy", "dr. reddy"],
    "CIPLA": ["cipla"],
    "LUPIN": ["lupin"],
    "DIVISLAB": ["divi's lab", "divis lab", "divislab"],
    "ITC": ["itc"],
    "HINDUNILVR": ["hindustan unilever", "hul"],
    "NESTLEIND": ["nestle india", "nestle"],
    "BRITANNIA": ["britannia"],
    "TRENT": ["trent"],
    "BEL": ["bharat electronics", "bel"],
    "HAL": ["hindustan aeronautics", "hal"],
    "LT": ["larsen & toubro", "larsen", "l&t"],
    "BHARTIARTL": ["bharti airtel", "airtel"],
    "ADANIPORTS": ["adani ports"],
    "ADANIENT": ["adani enterprises"],
    "TITAN": ["titan company", "titan"],
}


def classify_headline_meta(text: str) -> dict:
    """Return sentiment delta plus flags for long-term brokerage targets and geopolitical risk."""
    if not text:
        return {
            "delta": 0,
            "is_long_term": False,
            "is_geopolitical": False,
            "context_tag": "",
        }
    cleaned = text
    phrase_score = 0
    for pattern, weight in PHRASE_OVERRIDES:
        if pattern.search(cleaned):
            phrase_score += weight
            cleaned = pattern.sub(" ", cleaned)

    pos = sum(1 for p in _POS_PATTERNS if p.search(cleaned))
    neg = sum(1 for p in _NEG_PATTERNS if p.search(cleaned))
    delta = phrase_score + pos - neg
    is_long_term = bool(_LONG_TERM_TARGET_RE.search(text))
    is_geopolitical = bool(_WAR_RISK_RE.search(text))
    context_tag = "Non-Intraday / Long-Term Target" if is_long_term else ""
    return {
        "delta": delta,
        "is_long_term": is_long_term,
        "is_geopolitical": is_geopolitical,
        "context_tag": context_tag,
    }


def score_headline(text: str) -> int:
    """Score a news headline using context phrases + word-boundary sentiment words."""
    return int(classify_headline_meta(text)["delta"])


def fetch_rss_items(url: str, source_name: str, limit: int = 15, region: str = "INDIA") -> list[dict]:
    """Fetch and parse RSS items safely."""
    headers = {"User-Agent": "Mozilla/5.0"}
    out: list[dict] = []
    try:
        resp = requests.get(url, headers=headers, timeout=4)
        if resp.status_code != 200 or not resp.content:
            return out
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if title:
                meta = classify_headline_meta(title)
                out.append({
                    "title": title,
                    "link": link,
                    "source": source_name,
                    "region": region,
                    "delta": meta["delta"],
                    "is_long_term": meta["is_long_term"],
                    "context_tag": meta["context_tag"],
                })
    except Exception:
        pass
    return out


def fetch_all_news_pool() -> list[dict]:
    """Fetch deduplicated headlines across Indian financial RSS and US/Global/War Google News feeds."""
    all_items: list[dict] = []
    gnews_india = (
        "https://news.google.com/rss/search?q="
        + quote("Nifty Sensex NSE stock market India when:1d")
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    gnews_us = (
        "https://news.google.com/rss/search?q="
        + quote("Wall Street S&P 500 Nasdaq Fed interest rate stock market when:1d")
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    gnews_war_global = (
        "https://news.google.com/rss/search?q="
        + quote("geopolitical war conflict tariff crude oil global markets when:1d")
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    tasks = [
        ("Google News", gnews_india, 18, "INDIA"),
        ("US / Fed Market", gnews_us, 12, "GLOBAL"),
        ("Global / War Risk", gnews_war_global, 12, "GLOBAL"),
    ] + [
        (src, url, 18, "INDIA") for src, url in RSS_FEEDS.items()
    ]

    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(fetch_rss_items, url, src, lim, reg) for src, url, lim, reg in tasks]
        for fut in as_completed(futs):
            all_items.extend(fut.result())

    seen: set[str] = set()
    unique: list[dict] = []
    for it in all_items:
        k = it["title"].lower()
        if k not in seen:
            seen.add(k)
            unique.append(it)
    return unique


def get_market_news_teji_mandi(pool: list[dict]) -> dict:
    """Aggregate overall Indian + US/Global + War-risk news tone strictly as background context."""
    # Exclude non-intraday long-term brokerage target calls from intraday market-wide news score
    intraday_relevant = [x for x in pool if not x.get("is_long_term")]
    raw_score = sum(x.get("delta", 0) for x in intraday_relevant)
    global_items = [x for x in pool if x.get("region") == "GLOBAL"]
    global_score = sum(x.get("delta", 0) for x in global_items)
    war_alerts = [x for x in pool if _WAR_RISK_RE.search(x.get("title", ""))]
    neg_war_count = sum(1 for x in war_alerts if x.get("delta", 0) < 0)

    if raw_score >= 4:
        news_tone = "BULLISH_NEWS"
        mood = "Bullish News (तेजीच्या बातम्या)"
        adj = 2
    elif raw_score <= -4:
        news_tone = "BEARISH_NEWS"
        mood = "Bearish News (मंदीच्या बातम्या)"
        adj = -2
    else:
        news_tone = "NEUTRAL_MIXED"
        mood = "Neutral / Mixed News (मिश्र बातम्या)"
        adj = 0

    if neg_war_count >= 2 or global_score <= -4:
        global_summary = f"⚠️ जागतिक व युद्ध/तणाव धोका जास्त (Global Score {global_score:+d}, {len(war_alerts)} जागतिक अलर्ट्स)"
    elif global_score >= 3:
        global_summary = f"🟢 US व जागतिक बातम्या सकारात्मक (Global Score {global_score:+d})"
    elif global_score <= -2:
        global_summary = f"🟠 US व जागतिक बातम्या कमकुवत (Global Score {global_score:+d})"
    else:
        global_summary = f"🟡 US व जागतिक बातम्या मिश्र/स्थिर (Global Score {global_score:+d})"

    return {
        "mood": mood,
        "news_tone": news_tone,
        "is_background_only": True,
        "context_label": "Background News Context Only — ट्रेड निर्णय Price Action / VWAP / SMC वर आधारित ठेवा",
        "adj": adj,
        "raw_score": raw_score,
        "global_score": global_score,
        "global_items": global_items,
        "war_alerts": war_alerts,
        "neg_war_count": neg_war_count,
        "global_summary": global_summary,
        "items": pool,
    }


def _build_stock_patterns(name: str, ticker: str) -> list[re.Pattern[str]]:
    sym = ticker.replace(".NS", "").upper()
    aliases = list(STOCK_NEWS_ALIASES.get(sym, []))
    if not aliases:
        aliases.append(name.lower())
        if len(sym) >= 3:
            aliases.append(sym.lower())

    patterns: list[re.Pattern[str]] = []
    for kw in aliases:
        kw_clean = kw.strip().lower()
        if not kw_clean:
            continue
        # For uppercase-only short abbreviations like BEL, HAL, IOC, ITC, L&T, require word boundaries
        # and avoid matching common lowercase English words when ticker is <= 3 chars unless case/word boundary matches.
        if kw_clean in {"bel", "hal", "ioc", "bob", "ril", "pnb"}:
            # Match whole word; for 'bel' / 'hal' prefer uppercase ticker OR full company name (already in aliases)
            if kw_clean in {"bel", "hal"}:
                patterns.append(re.compile(rf"\b{re.escape(kw_clean.upper())}\b"))
            else:
                patterns.append(re.compile(rf"\b{re.escape(kw_clean)}\b", re.I))
        else:
            patterns.append(re.compile(rf"(?<!\w){re.escape(kw_clean)}(?!\w)", re.I))
    return patterns


def match_stock_news_fast(name: str, ticker: str, pool: list[dict]) -> tuple[int, str, list[dict]]:
    """Match headlines relevant to a specific stock as background context (labeling non-intraday targets)."""
    patterns = _build_stock_patterns(name, ticker)
    matched: list[dict] = []
    for it in pool:
        title = it.get("title", "")
        if any(p.search(title) for p in patterns):
            item_copy = dict(it)
            if "is_long_term" not in item_copy:
                meta = classify_headline_meta(title)
                item_copy["is_long_term"] = meta["is_long_term"]
                item_copy["context_tag"] = meta["context_tag"]
            matched.append(item_copy)

    # Long-term target notes stay visible as background info but do not drive intraday bullish weighting
    intraday_delta = sum(
        0 if (x.get("is_long_term") and x.get("delta", 0) > 0) else int(x.get("delta", 0))
        for x in matched
    )
    has_long_term_only = bool(matched) and all(x.get("is_long_term") for x in matched)
    sources_used = sorted({x["source"] for x in matched})
    src_str = ", ".join(sources_used[:3])

    if has_long_term_only and intraday_delta >= 0:
        news_score = 0
        status = f"दीर्घकालीन Target बातमी (Non-Intraday: {src_str})"
    elif intraday_delta >= 2:
        news_score = 2
        status = f"Bullish News पार्श्वभूमी ({src_str})"
    elif intraday_delta <= -2:
        news_score = -2
        status = f"Bearish News पार्श्वभूमी ({src_str})"
    else:
        news_score = 0
        status = (
            f"बातम्या मिश्र/तटस्थ ({src_str})"
            if sources_used else "ताज्या बातम्या नाहीत"
        )
    return news_score, status, matched[:8]
