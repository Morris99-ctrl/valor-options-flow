"""Shared flow filter predicate used by both WebSocket gateway and Alert Evaluator."""

from typing import Any, Dict


def matches_flow_filter(flow: Dict[str, Any], flt: Dict[str, Any]) -> bool:
    search = (flt.get("search") or "").strip().upper()
    if search and search not in flow["ticker"]:
        return False
    tickers = flt.get("tickers") or []
    if tickers and flow["ticker"] not in [t.upper() for t in tickers]:
        return False
    if flt.get("watchlistOnly"):
        wl = [t.upper() for t in (flt.get("watchlistTickers") or [])]
        if flow["ticker"] not in wl:
            return False
    cp = flt.get("cp", "ALL")
    if cp != "ALL" and flow["cp"] != cp:
        return False
    side = flt.get("side", "ALL")
    if side != "ALL" and flow["side"] != side:
        return False
    trade_type = flt.get("tradeType", flt.get("type", "ALL"))
    if trade_type != "ALL" and flow["trade_type"] != trade_type:
        return False
    sector = flt.get("sector", "ALL")
    if sector != "ALL" and flow.get("sector") != sector:
        return False
    min_prem = float(flt.get("minPrem", 0) or 0)
    if flow["premium"] < min_prem:
        return False
    min_voi = float(flt.get("minVolOi", flt.get("volOi", 0)) or 0)
    if flow["vol_oi_ratio"] < min_voi:
        return False

    dte_range = flt.get("dte", "ALL")
    dte = int(flow["dte"])
    if dte_range == "0-7" and dte > 7:
        return False
    elif dte_range == "8-30" and (dte < 8 or dte > 30):
        return False
    elif dte_range == "31-90" and (dte < 31 or dte > 90):
        return False
    elif dte_range == "90+" and dte <= 90:
        return False

    moneyness = flt.get("moneyness", "ALL")
    if moneyness != "ALL":
        spot = float(flow["spot"])
        strike = float(flow["strike"])
        dist_pct = abs(strike - spot) / max(spot, 1.0)
        if dist_pct <= 0.02:
            m = "ATM"
        elif flow["cp"] == "CALL":
            m = "ITM" if strike < spot else "OTM"
        else:
            m = "ITM" if strike > spot else "OTM"
        if m != moneyness:
            return False

    return True
