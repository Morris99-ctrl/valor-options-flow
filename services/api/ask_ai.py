"""Grounded natural-language Q&A engine for Dealer GEX & Options Flow."""

import re
from typing import Any, Dict, List, Optional

from packages.db.store import SQLiteFlowStore

KNOWN_TICKERS = {"SPY", "QQQ", "IWM", "SPX", "NVDA", "TSLA", "AAPL", "AMD", "META", "MSFT", "AMZN", "COIN", "PLTR", "GLD", "IAU", "GDX", "SLV"}


def _fmt_prem(val: float) -> str:
    v = abs(val)
    if v >= 1_000_000:
        return f"${v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"${v / 1_000:.0f}K"
    return f"${v:.0f}"


def _extract_ticker(question: str, default_ticker: str) -> str:
    tokens = re.findall(r"\b[A-Z]{2,5}\b", question.upper())
    for tk in tokens:
        if tk in KNOWN_TICKERS:
            return tk
    return (default_ticker or "NVDA").upper()


def _extract_target_price(question: str) -> Optional[float]:
    m = re.search(r"\$\s*(\d+(?:\.\d+)?)", question)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\b(?:test|tests|hit|hits|break|breaks|at|above|below|to)\s+(\d{2,4}(?:\.\d+)?)\b", question.lower())
    if m2:
        return float(m2.group(1))
    return None



def scan_watchlist_gex(store: SQLiteFlowStore, dte_scope: str = "ALL") -> List[Dict[str, Any]]:
    tickers = store.get_user_watchlist_tickers() or ["NVDA", "SPY", "QQQ", "GLD", "TSLA", "AAPL"]
    results: List[Dict[str, Any]] = []
    for tk in tickers[:10]:
        prof = store.get_gex_profile(tk, dte_scope=dte_scope, strike_limit=15)
        flows = store.query_flow(ticker=tk, limit=25)
        sweeps = sum(1 for f in flows if f.get("trade_type") == "SWEEP")
        bull = sum(1 for f in flows if f.get("sentiment") == "BULL")
        bear = sum(1 for f in flows if f.get("sentiment") == "BEAR")
        spot = float(prof["spot"])
        flip = float(prof["gamma_flip"])
        buffer_pct = ((spot - flip) / max(spot, 1.0)) * 100.0
        results.append({
            "ticker": tk,
            "spot": spot,
            "regime": prof["regime"],
            "net_gex": prof["net_gex"],
            "gamma_flip": flip,
            "call_wall": prof["call_wall"],
            "put_wall": prof["put_wall"],
            "buffer_pct": round(buffer_pct, 2),
            "sweeps": sweeps,
            "bull_ratio": round(bull / max(1, bull + bear) * 100.0, 1),
        })
    results.sort(key=lambda x: (1 if x["regime"] == "LONG GAMMA" else 0, x["net_gex"], x["sweeps"]), reverse=True)
    return results


def answer_gex_question(
    store: SQLiteFlowStore,
    question: str,
    ticker: str = "NVDA",
    dte_scope: str = "ALL",
) -> Dict[str, Any]:
    q_text = (question or "").strip()
    tk = _extract_ticker(q_text, ticker)
    target_px = _extract_target_price(q_text)

    prof = store.get_gex_profile(tk, dte_scope=dte_scope, strike_limit=25)
    flows = store.query_flow(ticker=tk, limit=30)
    dps = store.query_dark_pool_prints(ticker=tk, limit=10)

    spot = prof["spot"]
    flip = prof["gamma_flip"]
    c_wall = prof["call_wall"]
    p_wall = prof["put_wall"]
    max_pain = prof["max_pain"]
    regime = prof["regime"]
    net_gex = prof["net_gex"]

    ql = q_text.lower()
    parts: List[str] = []

    # 0. Cross-Watchlist / Multi-Ticker Scan
    if any(k in ql for k in ("watchlist", "scan", "best setup", "cleanest", "compare", "across tickers", "which ticker")):
        scanned = scan_watchlist_gex(store, dte_scope=dte_scope)
        top = scanned[:3]
        lines = [
            f"{x['ticker']} (${x['spot']:.2f}, {x['regime']}, Net GEX ${x['net_gex']:+.1f}M, Flip ${x['gamma_flip']:.2f} [{x['buffer_pct']:+.1f}%], {x['sweeps']} sweeps, {x['bull_ratio']:.0f}% bull)"
            for x in top
        ]
        parts.append(
            f"Watchlist GEX & Flow Scan ({len(scanned)} tickers ranked by regime & net gamma): " + "; ".join(lines) + "."
        )
        return {
            "ticker": top[0]["ticker"] if top else tk,
            "question": q_text,
            "answer": " ".join(parts),
            "watchlist_scan": scanned,
            "metrics": {
                "spot": spot, "regime": regime, "net_gex": net_gex,
                "gamma_flip": flip, "call_wall": c_wall, "put_wall": p_wall, "max_pain": max_pain,
            },
        }

    # 1. Price target scenario ("What happens if QQQ tests $715?")
    if target_px is not None:
        dist_pct = ((target_px - spot) / max(spot, 1.0)) * 100.0
        dir_word = "above" if target_px >= spot else "below"
        parts.append(
            f"{tk} is currently at ${spot:.2f}; a move to ${target_px:.2f} ({dist_pct:+.1f}% {dir_word} spot) "
        )
        if target_px >= c_wall:
            parts[-1] += (
                f"tests or exceeds the Call Wall at ${c_wall:.2f} (above Gamma Flip at ${flip:.2f}). In {regime} territory (Net GEX ${net_gex:+.1f}M), "
                f"dealer call-hedging typically supplies into strength near ${c_wall:.2f}, creating pinning/resistance unless call-buying sweeps force a gamma squeeze above it."
            )
        elif target_px <= p_wall:
            parts[-1] += (
                f"breaks toward/below the Put Wall at ${p_wall:.2f} and Gamma Flip (${flip:.2f}). "
                f"Below Gamma Flip, dealer positioning shifts to Short Gamma—meaning dealer delta-hedging sells into weakness and can accelerate volatility."
            )
        elif target_px >= flip:
            parts[-1] += (
                f"keeps {tk} above the Gamma Flip (${flip:.2f}) inside the {regime} zone between spot and Call Wall (${c_wall:.2f}), "
                f"where dealers typically dampen intraday swings and pull price toward Max Pain (${max_pain:.2f})."
            )
        else:
            parts[-1] += (
                f"drops {tk} below the Gamma Flip (${flip:.2f}) toward Put Support at ${p_wall:.2f}, "
                f"increasing realized volatility as dealers hedge short gamma."
            )

    # 2. Walls / Pin / Flip / Max Pain queries
    elif any(k in ql for k in ("wall", "flip", "pain", "pin", "support", "resistance", "level")) and not any(k in ql for k in ("sweep", "whale", "print", "flow")):
        parts.append(
            f"{tk} (${spot:.2f}) is in a {regime} regime (Net GEX: ${net_gex:+.1f}M). "
            f"Primary Call Wall resistance sits at ${c_wall:.2f}, Put Wall floor at ${p_wall:.2f}, "
            f"Gamma Flip at ${flip:.2f}, and Max Pain at ${max_pain:.2f} (Est. Pin: ${max_pain:.2f}–${c_wall:.2f})."
        )

    # 3. Second-order Greeks (VEX / CHEX / DEX)
    elif any(k in ql for k in ("vex", "vanna", "chex", "charm", "dex", "delta", "vol")):
        ladder = prof.get("ladder", [])
        vex_tot = round(sum(x.get("vex", 0.0) for x in ladder), 2)
        chex_tot = round(sum(x.get("chex", 0.0) for x in ladder), 2)
        dex_tot = round(sum(x.get("net_dex", 0.0) for x in ladder), 2)
        parts.append(
            f"{tk} second-order dealer exposure: VEX (Vanna) nets to ${vex_tot:+.1f}M (vol-crush sensitivity), "
            f"CHEX (Charm) nets to ${chex_tot:+.1f}M/day (time-decay delta drift), and DEX nets to ${dex_tot:+.1f}M "
            f"({'buy-on-dips' if dex_tot >= 0 else 'sell-on-rallies'} dealer hedge bias)."
        )

    # 4. Flow / Sweeps / Dark Pool / Default Summary
    else:
        sweeps = [f for f in flows if f.get("trade_type") == "SWEEP"]
        bull_cnt = sum(1 for f in flows if f.get("sentiment") == "BULL")
        bear_cnt = sum(1 for f in flows if f.get("sentiment") == "BEAR")
        top_flow = max(flows, key=lambda x: x["premium"], default=None)
        parts.append(
            f"{tk} (${spot:.2f}) shows {prof['bias']} with {_fmt_prem(prof['call_prem'])} in call premium vs. "
            f"{_fmt_prem(prof['put_prem'])} in puts across recent flow ({bull_cnt} bullish / {bear_cnt} bearish prints, {len(sweeps)} sweeps). "
            f"Dealers are {regime} above Gamma Flip (${flip:.2f}), with Call Wall at ${c_wall:.2f} and Put Wall at ${p_wall:.2f}."
        )
        if top_flow:
            parts.append(
                f"Largest recent print: {int(top_flow['strike'])}{top_flow['cp'][0]} {top_flow['expiry']} "
                f"({top_flow['side']} {top_flow['trade_type']}, {_fmt_prem(top_flow['premium'])})."
            )

    if dps and any(k in ql for k in ("dark", "block", "flow", "whale", "sweep", "summary", "brief")):
        top_dp = max(dps, key=lambda x: x["notional"])
        parts.append(
            f"Dark pool activity includes {len(dps)} recent block(s), led by {int(top_dp['size']):,} shares @ ${top_dp['price']:.2f} "
            f"({_fmt_prem(top_dp['notional'])} on {top_dp['venue']})."
        )

    return {
        "ticker": tk,
        "question": q_text,
        "answer": " ".join(parts),
        "metrics": {
            "spot": spot,
            "regime": regime,
            "net_gex": net_gex,
            "gamma_flip": flip,
            "call_wall": c_wall,
            "put_wall": p_wall,
            "max_pain": max_pain,
        },
    }
