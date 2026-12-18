"""Alert-rule evaluator and webhook dispatcher with per-contract cooldown deduplication."""

import asyncio
import json
import time
import urllib.error
import urllib.request
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from packages.db.store import DEFAULT_USER_ID, SQLiteFlowStore
from services.processor.filters import matches_flow_filter


def format_discord_payload(rule_name: str, flow: Dict[str, Any]) -> Dict[str, Any]:
    prem = float(flow["premium"])
    prem_str = f"${prem / 1e6:.2f}M" if prem >= 1_000_000 else f"${prem / 1e3:.0f}K"
    color = 0x22C55E if flow["sentiment"] == "BULL" else 0xEF4444 if flow["sentiment"] == "BEAR" else 0x64748B
    title = f"{flow['ticker']} ${flow['strike']}{flow['cp'][0]} {flow['expiry']} ({flow['dte']}d)"
    return {
        "username": "FlowTerm Alerts",
        "embeds": [
            {
                "title": f"[{rule_name}] {title}",
                "color": color,
                "fields": [
                    {"name": "Premium", "value": prem_str, "inline": True},
                    {"name": "Size @ Price", "value": f"{flow['size']} @ ${flow['price']:.2f}", "inline": True},
                    {"name": "Side / Type", "value": f"{flow['side']} / {flow['trade_type']}", "inline": True},
                    {"name": "Vol / OI", "value": f"{flow['vol_oi_ratio']}x", "inline": True},
                    {"name": "Sentiment", "value": flow["sentiment"], "inline": True},
                    {"name": "Score", "value": str(flow["unusual_score"]), "inline": True},
                ],
            }
        ],
    }


def post_webhook_sync(url: str, payload: Dict[str, Any], timeout: float = 3.0) -> Tuple[str, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "FlowTerm-Alerts/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return "delivered", f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return "failed", f"HTTP {e.code}"
    except Exception as e:
        return "failed", str(e)


class AlertEvaluator:
    def __init__(
        self,
        store: SQLiteFlowStore,
        cooldown_sec: float = 30.0,
        on_inapp_alert: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        webhook_sender: Callable[[str, Dict[str, Any]], Tuple[str, str]] = post_webhook_sync,
    ):
        self.store = store
        self.cooldown_sec = cooldown_sec
        self.on_inapp_alert = on_inapp_alert
        self.webhook_sender = webhook_sender
        # Keyed by (rule_id, contract_id) -> monotonic timestamp of last trigger
        self._last_fired: Dict[Tuple[str, str], float] = {}
        # Keyed by ticker -> last observed GEX regime snapshot
        self._regime_state: Dict[str, Dict[str, Any]] = {}

    async def evaluate_flow(self, flow: Dict[str, Any], user_id: str = DEFAULT_USER_ID) -> List[Dict[str, Any]]:
        rules = self.store.list_alert_rules(user_id=user_id, active_only=True, include_secrets=True)
        if not rules:
            return []

        now = time.monotonic()
        wl_tickers: Optional[List[str]] = None
        triggered: List[Dict[str, Any]] = []

        for rule in rules:
            flt = dict(rule["filter"])
            if flt.get("watchlistOnly"):
                if wl_tickers is None:
                    wl_tickers = self.store.get_user_watchlist_tickers(user_id)
                flt["watchlistTickers"] = wl_tickers

            if not matches_flow_filter(flow, flt):
                continue

            cd_key = (rule["id"], flow["contract_id"])
            last_ts = self._last_fired.get(cd_key)
            if last_ts is not None and (now - last_ts) < self.cooldown_sec:
                continue

            self._last_fired[cd_key] = now
            self.store.mark_alert_triggered(rule["id"])

            event = {
                "rule_id": rule["id"],
                "rule_name": rule["name"],
                "flow": flow,
            }
            triggered.append(event)

            channels = rule.get("channels") or ["push"]
            if "push" in channels:
                self.store.record_alert_delivery(
                    rule["id"], rule["name"], flow["flow_id"], flow["ticker"],
                    flow["contract_id"], float(flow["premium"]), "push", "delivered", "In-app WebSocket"
                )
                if self.on_inapp_alert:
                    await self.on_inapp_alert(event)

            if "webhook" in channels and rule.get("webhook_url"):
                payload = format_discord_payload(rule["name"], flow)
                status, detail = await asyncio.to_thread(self.webhook_sender, rule["webhook_url"], payload)
                self.store.record_alert_delivery(
                    rule["id"], rule["name"], flow["flow_id"], flow["ticker"],
                    flow["contract_id"], float(flow["premium"]), "webhook", status, detail
                )

        return triggered

    def get_regime_states(self) -> Dict[str, Dict[str, Any]]:
        return {k: dict(v) for k, v in self._regime_state.items()}

    async def evaluate_gex_regime(self, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Detect GEX Regime Shifts (Long <-> Short Gamma) and Call/Put Wall breaks."""
        tk = str(profile.get("ticker") or "").upper()
        if not tk:
            return []
        curr_regime = str(profile.get("regime") or "LONG GAMMA")
        spot = float(profile.get("spot") or 0.0)
        flip = float(profile.get("gamma_flip") or 0.0)
        c_wall = float(profile.get("call_wall") or 0.0)
        p_wall = float(profile.get("put_wall") or 0.0)
        net_gex = float(profile.get("net_gex") or 0.0)

        prev = self._regime_state.get(tk)
        self._regime_state[tk] = {
            "ticker": tk,
            "regime": curr_regime,
            "spot": spot,
            "gamma_flip": flip,
            "call_wall": c_wall,
            "put_wall": p_wall,
            "net_gex": net_gex,
        }
        if prev is None:
            return []

        now = time.monotonic()
        fired: List[Dict[str, Any]] = []
        candidates: List[Tuple[str, str, str]] = []

        if prev["regime"] != curr_regime:
            candidates.append((
                "REGIME_SHIFT",
                f"{tk} Regime Shift -> {curr_regime}",
                f"{tk} crossed Gamma Flip (${flip:.2f}) into {curr_regime} (Spot ${spot:.2f}, Net GEX ${net_gex:+.1f}M)",
            ))
        if c_wall > 0 and prev["spot"] < c_wall <= spot:
            candidates.append((
                "CALL_WALL",
                f"{tk} Call Wall Test (${c_wall:.2f})",
                f"{tk} spot (${spot:.2f}) reached/exceeded Call Wall resistance at ${c_wall:.2f}",
            ))
        if p_wall > 0 and prev["spot"] > p_wall >= spot:
            candidates.append((
                "PUT_WALL",
                f"{tk} Put Wall Test (${p_wall:.2f})",
                f"{tk} spot (${spot:.2f}) broke to/below Put Wall support at ${p_wall:.2f}",
            ))

        for kind, title, detail in candidates:
            cd_key = ("REGIME", f"{tk}:{kind}")
            last_ts = self._last_fired.get(cd_key)
            if last_ts is not None and (now - last_ts) < max(self.cooldown_sec, 30.0):
                continue
            self._last_fired[cd_key] = now
            ev = {
                "alert_type": kind,
                "rule_id": "system_regime",
                "rule_name": title,
                "ticker": tk,
                "detail": detail,
                "regime": curr_regime,
                "spot": spot,
                "gamma_flip": flip,
                "call_wall": c_wall,
                "put_wall": p_wall,
                "net_gex": net_gex,
            }
            fired.append(ev)
            self.store.record_alert_delivery(
                "system_regime", title, f"gex_{tk}_{int(now)}", tk,
                f"{tk}_{kind}", abs(net_gex) * 1_000_000.0, "push", "delivered", detail
            )
            if self.on_inapp_alert:
                await self.on_inapp_alert(ev)

        return fired
