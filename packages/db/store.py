"""Local SQLite storage layer with a clean interface for swapping to PostgreSQL/ClickHouse later."""

import hashlib
import json
import math
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from packages.market_data.contracts import OPTION_CHAIN_SNAPSHOT, validate_record
from packages.quant.bsm import calculate_greeks


DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "db" / "sqlite" / "001_core.sql"
DEFAULT_USER_ID = "dev-user"
DEFAULT_WATCHLIST_TICKERS = ["NVDA", "SPY", "TSLA", "COIN"]


class SQLiteFlowStore:
    def __init__(self, db_path: str = "data/dev_flow.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        if db_path != ":memory:":
            jm = self.conn.execute("PRAGMA journal_mode = WAL;").fetchone()
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.journal_mode = str(jm[0]).lower() if jm else "wal"
        else:
            jm = self.conn.execute("PRAGMA journal_mode;").fetchone()
            self.journal_mode = str(jm[0]).lower() if jm else "memory"

    def init_schema(self, schema_path: Path = DEFAULT_SCHEMA_PATH) -> None:
        sql = Path(schema_path).read_text(encoding="utf-8")
        self.conn.executescript(sql)
        self.conn.commit()

    def ensure_dev_defaults(self, user_id: str = DEFAULT_USER_ID) -> str:
        row = self.conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            self.conn.execute(
                "INSERT INTO users (id, email, password_hash, subscriber_type) VALUES (?, ?, ?, ?)",
                (user_id, f"{user_id}@local.dev", "dev_hash", "non_pro"),
            )
        wl = self.conn.execute("SELECT id FROM watchlists WHERE user_id = ? LIMIT 1", (user_id,)).fetchone()
        if not wl:
            wid = str(uuid.uuid4())
            self.conn.execute(
                "INSERT INTO watchlists (id, user_id, name) VALUES (?, ?, ?)",
                (wid, user_id, "Core"),
            )
            for tk in DEFAULT_WATCHLIST_TICKERS:
                self.conn.execute(
                    "INSERT OR IGNORE INTO watchlist_items (watchlist_id, ticker) VALUES (?, ?)",
                    (wid, tk),
                )
        else:
            wid = wl["id"]
        self.conn.execute(
            """INSERT OR IGNORE INTO alert_rules (id, user_id, name, filter_json, channels_json, is_active) VALUES ('system_regime', ?, 'GEX Regime & Wall Alerts', '{}', '["push"]', 0)""",
            (user_id,),
        )
        self.conn.commit()
        return wid

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    # Enriched Flow (local dev replacement for ClickHouse)
    # ------------------------------------------------------------------
    def insert_flow(self, flow: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO enriched_options_flow (
                flow_id, ts_ms, ticker, sector, contract_id, expiry, dte,
                strike, cp, spot, bid, ask, price, size, premium, side,
                trade_type, intent, sentiment, exchange, day_volume,
                open_interest, vol_oi_ratio, unusual_score, fill_count
            ) VALUES (
                :flow_id, :ts_ms, :ticker, :sector, :contract_id, :expiry, :dte,
                :strike, :cp, :spot, :bid, :ask, :price, :size, :premium, :side,
                :trade_type, :intent, :sentiment, :exchange, :day_volume,
                :open_interest, :vol_oi_ratio, :unusual_score, :fill_count
            )
            """,
            flow,
        )
        self.conn.commit()

    def query_flow(
        self,
        ticker: Optional[str] = None,
        cp: Optional[str] = None,
        side: Optional[str] = None,
        trade_type: Optional[str] = None,
        min_prem: float = 0.0,
        min_vol_oi: float = 0.0,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses = ["premium >= ?", "vol_oi_ratio >= ?"]
        params: List[Any] = [min_prem, min_vol_oi]

        if ticker:
            clauses.append("ticker LIKE ?")
            params.append(f"%{ticker.upper()}%")
        if cp and cp != "ALL":
            clauses.append("cp = ?")
            params.append(cp)
        if side and side != "ALL":
            clauses.append("side = ?")
            params.append(side)
        if trade_type and trade_type != "ALL":
            clauses.append("trade_type = ?")
            params.append(trade_type)

        params.append(limit)
        sql = f"""
            SELECT * FROM enriched_options_flow
            WHERE {' AND '.join(clauses)}
            ORDER BY ts_ms DESC
            LIMIT ?
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


    def query_flow_replay(
        self,
        ticker: Optional[str] = None,
        limit: int = 120,
    ) -> List[Dict[str, Any]]:
        if ticker and ticker.upper() != "ALL":
            rows = self.conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM enriched_options_flow
                    WHERE ticker = ?
                    ORDER BY ts_ms DESC
                    LIMIT ?
                ) sub ORDER BY ts_ms ASC
                """,
                (ticker.upper(), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM enriched_options_flow
                    ORDER BY ts_ms DESC
                    LIMIT ?
                ) sub ORDER BY ts_ms ASC
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_flow_stats(self) -> Dict[str, Any]:
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS print_count,
                COALESCE(SUM(CASE WHEN cp = 'CALL' THEN premium ELSE 0 END), 0) AS call_premium,
                COALESCE(SUM(CASE WHEN cp = 'PUT' THEN premium ELSE 0 END), 0) AS put_premium,
                COALESCE(SUM(CASE WHEN sentiment = 'BULL' THEN premium WHEN sentiment = 'BEAR' THEN -premium ELSE 0 END), 0) AS net_bull_premium
            FROM enriched_options_flow
            """
        ).fetchone()
        return dict(row)


    def get_ticker_analytics(self, ticker: Optional[str] = None) -> Dict[str, Any]:
        tk = ticker.strip().upper() if ticker and ticker.strip().upper() != "ALL" else None
        where = "WHERE ticker = ?" if tk else ""
        params = (tk,) if tk else ()

        rows = self.conn.execute(
            f"""
            SELECT ts_ms, ticker, sector, strike, cp, side, spot, premium, sentiment, open_interest, day_volume, dte
            FROM enriched_options_flow
            {where}
            ORDER BY ts_ms ASC
            LIMIT 500
            """,
            params,
        ).fetchall()

        cum_call = 0.0
        cum_put = 0.0
        cum_net = 0.0
        ask_call_cum = 0.0
        ask_put_cum = 0.0
        net_flow_series = []
        strike_map: Dict[float, Dict[str, Any]] = {}
        sector_map: Dict[str, Dict[str, float]] = {}
        latest_spot = 0.0

        for idx, r in enumerate(rows):
            prem = float(r["premium"])
            cp = r["cp"]
            sent = r["sentiment"]
            latest_spot = float(r["spot"])

            if cp == "CALL":
                cum_call += prem
            else:
                cum_put += prem
            if sent == "BULL":
                cum_net += prem
            elif sent == "BEAR":
                cum_net -= prem
            if (r["side"] or "") == "ASK":
                if cp == "CALL":
                    ask_call_cum += prem
                else:
                    ask_put_cum += prem

            if idx % max(1, len(rows) // 30) == 0 or idx == len(rows) - 1:
                net_flow_series.append({
                    "ts_ms": r["ts_ms"],
                    "call_cum": round(cum_call, 2),
                    "put_cum": round(cum_put, 2),
                    "net_cum": round(cum_net, 2),
                    "ask_call_cum": round(ask_call_cum, 2),
                    "ask_put_cum": round(ask_put_cum, 2),
                    "net_ask_delta": round(ask_call_cum - ask_put_cum, 2),
                })

            k = float(r["strike"])
            if k not in strike_map:
                strike_map[k] = {"strike": k, "call_gex": 0.0, "put_gex": 0.0, "net_gex": 0.0, "call_prem": 0.0, "put_prem": 0.0}
            # Approximate dealer GEX contribution scaled by OI & proximity to spot
            dist = abs(k - latest_spot) / max(latest_spot, 1.0)
            gamma_w = max(0.05, 1.0 - min(dist * 5.0, 0.95))
            gex_val = (float(r["open_interest"]) * 100.0 * latest_spot * 0.01 * gamma_w) / 1e6
            if cp == "CALL":
                strike_map[k]["call_gex"] += gex_val
                strike_map[k]["call_prem"] += prem
            else:
                strike_map[k]["put_gex"] -= gex_val
                strike_map[k]["put_prem"] += prem
            strike_map[k]["net_gex"] = strike_map[k]["call_gex"] + strike_map[k]["put_gex"]

            sec = r["sector"] or "Other"
            if sec not in sector_map:
                sector_map[sec] = {"sector": sec, "call_prem": 0.0, "put_prem": 0.0, "net_bull": 0.0}
            if cp == "CALL":
                sector_map[sec]["call_prem"] += prem
            else:
                sector_map[sec]["put_prem"] += prem
            if sent == "BULL":
                sector_map[sec]["net_bull"] += prem
            elif sent == "BEAR":
                sector_map[sec]["net_bull"] -= prem

        gex_by_strike = sorted(strike_map.values(), key=lambda x: x["strike"])
        if len(gex_by_strike) > 16:
            # Keep strikes closest to spot
            gex_by_strike = sorted(
                sorted(gex_by_strike, key=lambda x: abs(x["strike"] - latest_spot))[:16],
                key=lambda x: x["strike"],
            )
        for g in gex_by_strike:
            g["call_gex"] = round(g["call_gex"], 2)
            g["put_gex"] = round(g["put_gex"], 2)
            g["net_gex"] = round(g["net_gex"], 2)

        call_wall = max(gex_by_strike, key=lambda x: x["call_prem"], default=None)
        put_wall = max(gex_by_strike, key=lambda x: x["put_prem"], default=None)
        peak_gex = max(gex_by_strike, key=lambda x: abs(x["net_gex"]), default=None)

        return {
            "ticker": tk or "ALL",
            "spot": latest_spot,
            "print_count": len(rows),
            "summary": {
                "call_premium": round(cum_call, 2),
                "put_premium": round(cum_put, 2),
                "net_bull_premium": round(cum_net, 2),
            },
            "key_levels": {
                "call_wall": call_wall["strike"] if call_wall else None,
                "put_wall": put_wall["strike"] if put_wall else None,
                "peak_gex_strike": peak_gex["strike"] if peak_gex else None,
            },
            "net_flow_series": net_flow_series,
            "gex_by_strike": gex_by_strike,
            "sector_flow": list(sector_map.values()),
        }


    def get_price_with_flow_markers(self, ticker: Optional[str] = None, limit: int = 120) -> Dict[str, Any]:
        tk = ticker.strip().upper() if ticker and ticker.strip().upper() != "ALL" else "NVDA"
        rows = self.conn.execute(
            """
            SELECT ts_ms, ticker, strike, cp, spot, premium, side, trade_type, sentiment
            FROM enriched_options_flow
            WHERE ticker = ?
            ORDER BY ts_ms DESC
            LIMIT ?
            """,
            (tk, limit),
        ).fetchall()
        rows = list(reversed(rows))

        base_spot = float(rows[-1]["spot"]) if rows else 138.40
        now_sec = int((rows[-1]["ts_ms"] // 1000) if rows else 1797266000)
        # Build 40 1-minute candles leading up to now_sec
        candles = []
        price = round(base_spot * 0.992, 2)
        start_sec = now_sec - 39 * 60
        for i in range(40):
            t = start_sec + i * 60
            # Deterministic micro-drift based on index + ticker hash so chart is stable
            drift = (((hash((tk, i)) % 100) - 48) / 100.0) * (base_spot * 0.0025)
            o = round(price, 2)
            c = round(base_spot if i == 39 else max(1.0, o + drift), 2)
            h = round(max(o, c) + abs(drift) * 0.6 + base_spot * 0.0008, 2)
            l = round(min(o, c) - abs(drift) * 0.6 - base_spot * 0.0008, 2)
            candles.append({"time": t, "open": o, "high": h, "low": l, "close": c})
            price = c

        # Map notable flow prints onto candle timestamps
        markers = []
        step = max(1, len(rows) // 14)
        for idx, r in enumerate(rows):
            prem = float(r["premium"])
            if idx % step != 0 and prem < 150_000 and r["trade_type"] != "SWEEP":
                continue
            candle_idx = min(39, max(0, int((idx / max(1, len(rows) - 1)) * 39)))
            t = candles[candle_idx]["time"]
            prem_lbl = f"${prem/1e6:.1f}M" if prem >= 1_000_000 else f"${prem/1e3:.0f}K"
            sent = r["sentiment"]
            markers.append({
                "time": t,
                "position": "belowBar" if sent == "BULL" else "aboveBar" if sent == "BEAR" else "inBar",
                "shape": "arrowUp" if sent == "BULL" else "arrowDown" if sent == "BEAR" else "circle",
                "sentiment": sent,
                "text": f"{int(r['strike'])}{r['cp'][0]} {prem_lbl}",
            })

        # Lightweight Charts requires markers sorted ascending by time
        markers.sort(key=lambda m: m["time"])
        return {
            "ticker": tk,
            "spot": base_spot,
            "candles": candles,
            "markers": markers[:18],
        }


    def get_gex_profile(
        self,
        ticker: Optional[str] = "NVDA",
        dte_scope: str = "ALL",
        strike_limit: int = 25,
        risk_free_rate: float = 0.045,
        div_yield: float = 0.0,
        dealer_convention: str = "standard",
    ) -> Dict[str, Any]:
        tk = (ticker or "NVDA").strip().upper()
        if tk == "ALL":
            tk = "NVDA"

        dte_clause = ""
        if dte_scope == "0DTE":
            dte_clause = "AND dte <= 2"
        elif dte_scope == "1W":
            dte_clause = "AND dte <= 7"
        elif dte_scope == "2W":
            dte_clause = "AND dte <= 14"
        elif dte_scope == "1M":
            dte_clause = "AND dte <= 35"

        rows = self.conn.execute(
            f"""
            SELECT strike, cp, spot, open_interest, day_volume, premium, sentiment, dte, price
            FROM enriched_options_flow
            WHERE ticker = ? {dte_clause}
            ORDER BY ts_ms DESC
            LIMIT 400
            """,
            (tk,),
        ).fetchall()

        # Fallback if no rows in narrow DTE window
        if not rows and dte_clause:
            rows = self.conn.execute(
                """
                SELECT strike, cp, spot, open_interest, day_volume, premium, sentiment, dte, price
                FROM enriched_options_flow
                WHERE ticker = ?
                ORDER BY ts_ms DESC
                LIMIT 200
                """,
                (tk,),
            ).fetchall()

        default_spots = {"GLD": 244.50, "SPY": 604.20, "QQQ": 518.75, "NVDA": 138.40, "TSLA": 412.50, "AAPL": 246.80, "COIN": 312.40}
        spot = float(rows[0]["spot"]) if rows else default_spots.get(tk, 138.40)
        step = 5.0 if spot > 400 else 2.5 if spot > 150 else 1.0
        atm = round(spot / step) * step

        # Aggregate per strike
        strikes_map: Dict[float, Dict[str, float]] = {}
        call_prem_tot = 0.0
        put_prem_tot = 0.0

        for r in rows:
            k = float(r["strike"])
            cp = r["cp"]
            oi = max(10.0, float(r["open_interest"]))
            vol = float(r["day_volume"])
            prem = float(r["premium"])
            dte = max(1.0, float(r["dte"]))
            T = dte / 365.0
            sigma = 0.25 if spot > 350 else 0.42

            if cp == "CALL":
                call_prem_tot += prem
            else:
                put_prem_tot += prem

            if k not in strikes_map:
                strikes_map[k] = {
                    "strike": k,
                    "call_gex": 0.0, "put_gex": 0.0, "net_gex": 0.0,
                    "call_dex": 0.0, "put_dex": 0.0, "net_dex": 0.0,
                    "call_delta": 0.0, "put_delta": 0.0,
                    "call_gamma": 0.0, "put_gamma": 0.0,
                    "vex": 0.0, "chex": 0.0,
                    "call_oi": 0.0, "put_oi": 0.0,
                    "call_vol": 0.0, "put_vol": 0.0,
                    "call_notional": 0.0, "put_notional": 0.0,
                    "iv": round(sigma * 100.0, 1),
                }

            # Use the canonical model for every observed-row BSM sensitivity.
            greeks = calculate_greeks(
                spot=spot,
                strike=k,
                time_to_expiry_years=T,
                volatility=sigma,
                option_type=cp,
                risk_free_rate=risk_free_rate,
                dividend_yield=div_yield,
            )
            gamma = greeks["gamma"]
            delta = greeks["delta"]
            vanna = greeks["vanna"]
            charm = greeks["charm"]

            # Scale to $M dealer exposure
            gex_m = (oi * 100.0 * gamma * spot * spot * 0.01) / 1e6
            dex_m = (oi * 100.0 * abs(delta) * spot) / 1e6
            vex_m = (oi * 100.0 * vanna * spot * 0.01) / 1e6
            chex_m = (oi * 100.0 * charm * spot / 365.0) / 1e6

            entry = strikes_map[k]
            sign = -1.0 if dealer_convention == "inverse" else 1.0
            if cp == "CALL":
                entry["call_gex"] += sign * gex_m
                entry["call_dex"] += sign * dex_m
                entry["call_delta"] = round(delta, 4)
                entry["call_gamma"] = max(entry["call_gamma"], round(gamma, 6))
                entry["call_oi"] += oi
                entry["call_vol"] += vol
                entry["call_notional"] += prem
            else:
                entry["put_gex"] -= sign * gex_m
                entry["put_dex"] -= sign * dex_m
                entry["put_delta"] = round(delta, 4)
                entry["put_gamma"] = max(entry["put_gamma"], round(gamma, 6))
                entry["put_oi"] += oi
                entry["put_vol"] += vol
                entry["put_notional"] += prem
            entry["vex"] += vex_m if cp == "CALL" else -vex_m * 0.6
            entry["chex"] += chex_m if cp == "CALL" else -chex_m * 0.6

        # Ensure a rich ladder of strikes around ATM even on sparse dev DB
        for offset in range(-7, 8):
            k = round(atm + offset * step, 2)
            if k > 0 and k not in strikes_map:
                dist = abs(k - spot) / max(spot, 1.0)
                w = math.exp(-dist * 14.0)
                c_gex = round(8.0 * w * (1.2 if k >= spot else 0.4), 2)
                p_gex = round(-7.5 * w * (1.2 if k <= spot else 0.35), 2)
                strikes_map[k] = {
                    "strike": k,
                    "call_gex": c_gex, "put_gex": p_gex, "net_gex": round(c_gex + p_gex, 2),
                    "call_dex": round(c_gex * 4.2, 2), "put_dex": round(p_gex * 3.8, 2),
                    "call_delta": round(1.0 / (1.0 + math.exp((k - spot) / max(spot * 0.03, 1.0))), 4),
                    "put_delta": round(1.0 / (1.0 + math.exp((k - spot) / max(spot * 0.03, 1.0))) - 1.0, 4),
                    "call_gamma": round(0.035 * w, 6),
                    "put_gamma": round(0.032 * w, 6),
                    "net_dex": round(c_gex * 4.2 + p_gex * 3.8, 2),
                    "vex": round((c_gex + p_gex) * 0.35, 2),
                    "chex": round((c_gex + p_gex) * 0.18, 2),
                    "call_oi": int(1200 * w), "put_oi": int(1050 * w),
                    "call_vol": int(600 * w), "put_vol": int(520 * w),
                    "call_notional": round(c_gex * 1e6, 2), "put_notional": round(abs(p_gex) * 1e6, 2),
                    "iv": round((0.22 + dist * 0.8) * 100, 1),
                }

        ladder = sorted(strikes_map.values(), key=lambda x: abs(x["strike"] - spot))[:strike_limit]
        ladder.sort(key=lambda x: x["strike"])

        for s in ladder:
            s["call_gex"] = round(s["call_gex"], 2)
            s["put_gex"] = round(s["put_gex"], 2)
            s["net_gex"] = round(s["call_gex"] + s["put_gex"], 2)
            s["net_dex"] = round(s["call_dex"] + s["put_dex"], 2)
            s["vex"] = round(s["vex"], 2)
            s["chex"] = round(s["chex"], 2)

        total_call_gex = round(sum(x["call_gex"] for x in ladder), 2)
        total_put_gex = round(sum(x["put_gex"] for x in ladder), 2)
        net_gex = round(total_call_gex + total_put_gex, 2)

        call_walls = sorted(ladder, key=lambda x: x["call_gex"], reverse=True)[:3]
        put_walls = sorted(ladder, key=lambda x: x["put_gex"])[:3]

        # Gamma Flip: strike closest to spot where net_gex crosses 0
        gamma_flip = atm - step
        for i in range(1, len(ladder)):
            if (ladder[i - 1]["net_gex"] <= 0 <= ladder[i]["net_gex"]) or (ladder[i - 1]["net_gex"] >= 0 >= ladder[i]["net_gex"]):
                gamma_flip = ladder[i]["strike"]
                break

        # Max Pain: strike minimizing total intrinsic value across OI
        max_pain = atm
        best_pain = float("inf")
        for cand in ladder:
            k_c = cand["strike"]
            pain = sum(
                max(0.0, k_c - x["strike"]) * x["call_oi"] + max(0.0, x["strike"] - k_c) * x["put_oi"]
                for x in ladder
            )
            if pain < best_pain:
                best_pain = pain
                max_pain = k_c

        regime = "LONG GAMMA" if net_gex >= 0 else "SHORT GAMMA"
        bias = "BULLISH BIAS" if call_prem_tot >= put_prem_tot else "BEARISH BIAS"
        avg_iv = round(sum(x["iv"] for x in ladder) / max(1, len(ladder)), 1)

        # Build 3D Surface Grid (Strikes x DTE buckets)
        dte_buckets = [1, 7, 14, 30, 60]
        surface_strikes = [x["strike"] for x in ladder[::max(1, len(ladder) // 8)]][:8]
        surface_z = []
        for sk in surface_strikes:
            dist = (sk - spot) / max(spot, 1.0)
            row_z = []
            for d_val in dte_buckets:
                # Skewed volatility smile + term structure
                iv_val = avg_iv * (1.0 + 1.8 * dist * dist - 0.35 * dist) * (1.0 + 0.08 * math.sqrt(14.0 / d_val))
                row_z.append(round(iv_val, 2))
            surface_z.append(row_z)

        return {
            "ticker": tk,
            "spot": round(spot, 2),
            "regime": regime,
            "bias": bias,
            "source": "flow_store",
            "methodology": {"model": "Black-Scholes-Merton (European approx.)", "r": risk_free_rate, "q": div_yield, "dealer_convention": dealer_convention, "oi_cadence": "daily"},
            "net_gex": net_gex,
            "net_dex": round(sum(x["net_dex"] for x in ladder), 2),
            "net_gamma": round(sum(x.get("call_gamma", 0.0) + x.get("put_gamma", 0.0) for x in ladder), 4),
            "total_call_gex": total_call_gex,
            "total_put_gex": total_put_gex,
            "gamma_flip": gamma_flip,
            "max_pain": max_pain,
            "avg_iv": avg_iv,
            "expected_move_1sd": round(spot * (avg_iv / 100.0) * math.sqrt(1.0 / 252.0), 2),
            "em_upper": round(spot + spot * (avg_iv / 100.0) * math.sqrt(1.0 / 252.0), 2),
            "em_lower": round(spot - spot * (avg_iv / 100.0) * math.sqrt(1.0 / 252.0), 2),
            "vol_regime": "SUPPRESSED" if avg_iv < 28 else "ELEVATED",
            "call_prem": round(call_prem_tot, 2),
            "put_prem": round(put_prem_tot, 2),
            "call_wall": call_walls[0]["strike"] if call_walls else atm + step,
            "put_wall": put_walls[0]["strike"] if put_walls else atm - step,
            "momentum_trigger": round(atm + step * 0.5, 2),
            "vol_trigger": round(gamma_flip - step * 0.5, 2),
            "call_walls": call_walls,
            "put_walls": put_walls,
            "ladder": ladder,
            "surface": {
                "strikes": surface_strikes,
                "dtes": dte_buckets,
                "z": surface_z,
            },
        }

    # ------------------------------------------------------------------
    # Users, Watchlists, Presets & Alerts (mirrors PostgreSQL tables)
    # ------------------------------------------------------------------
    def create_user(self, email: str, password_hash: str, subscriber_type: str = "non_pro") -> str:
        uid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO users (id, email, password_hash, subscriber_type) VALUES (?, ?, ?, ?)",
            (uid, email, password_hash, subscriber_type),
        )
        self.conn.commit()
        return uid

    def create_watchlist(self, user_id: str, name: str, tickers: Optional[List[str]] = None) -> str:
        wid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO watchlists (id, user_id, name) VALUES (?, ?, ?)",
            (wid, user_id, name),
        )
        for tk in tickers or []:
            self.conn.execute(
                "INSERT OR IGNORE INTO watchlist_items (watchlist_id, ticker) VALUES (?, ?)",
                (wid, tk.upper()),
            )
        self.conn.commit()
        return wid

    def get_watchlist_tickers(self, watchlist_id: str) -> List[str]:
        rows = self.conn.execute(
            "SELECT ticker FROM watchlist_items WHERE watchlist_id = ? ORDER BY ticker ASC",
            (watchlist_id,),
        ).fetchall()
        return [r["ticker"] for r in rows]

    def get_user_watchlist_tickers(self, user_id: str = DEFAULT_USER_ID) -> List[str]:
        wid = self.ensure_dev_defaults(user_id)
        return self.get_watchlist_tickers(wid)

    def add_watchlist_ticker(self, ticker: str, user_id: str = DEFAULT_USER_ID) -> List[str]:
        wid = self.ensure_dev_defaults(user_id)
        tk = ticker.strip().upper()
        if tk:
            self.conn.execute(
                "INSERT OR IGNORE INTO watchlist_items (watchlist_id, ticker) VALUES (?, ?)",
                (wid, tk),
            )
            self.conn.commit()
        return self.get_watchlist_tickers(wid)

    def remove_watchlist_ticker(self, ticker: str, user_id: str = DEFAULT_USER_ID) -> List[str]:
        wid = self.ensure_dev_defaults(user_id)
        self.conn.execute(
            "DELETE FROM watchlist_items WHERE watchlist_id = ? AND ticker = ?",
            (wid, ticker.strip().upper()),
        )
        self.conn.commit()
        return self.get_watchlist_tickers(wid)

    def save_preset(self, user_id: str, name: str, filter_dict: Dict[str, Any]) -> str:
        self.ensure_dev_defaults(user_id)
        pid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO saved_presets (id, user_id, name, filter_json) VALUES (?, ?, ?, ?)",
            (pid, user_id, name.strip(), json.dumps(filter_dict)),
        )
        self.conn.commit()
        return pid

    def list_presets(self, user_id: str = DEFAULT_USER_ID) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, name, filter_json, created_at FROM saved_presets WHERE user_id = ? ORDER BY created_at ASC",
            (user_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "filter": json.loads(r["filter_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_preset(self, preset_id: str, user_id: str = DEFAULT_USER_ID) -> bool:
        cur = self.conn.execute(
            "DELETE FROM saved_presets WHERE id = ? AND user_id = ?",
            (preset_id, user_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def create_alert_rule(
        self,
        user_id: str,
        name: str,
        filter_dict: Dict[str, Any],
        channels: Optional[List[str]] = None,
        webhook_url: Optional[str] = None,
    ) -> str:
        self.ensure_dev_defaults(user_id)
        aid = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO alert_rules (id, user_id, name, filter_json, channels_json, webhook_url_enc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (aid, user_id, name.strip(), json.dumps(filter_dict), json.dumps(channels or ["push"]), webhook_url),
        )
        self.conn.commit()
        return aid

    @staticmethod
    def _mask_webhook(url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        tail = url[-4:] if len(url) > 8 else "****"
        prefix = url.split("/webhooks/")[0] + "/webhooks/" if "/webhooks/" in url else ""
        return f"{prefix}•••{tail}"

    def list_alert_rules(self, user_id: str = DEFAULT_USER_ID, active_only: bool = False, include_secrets: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM alert_rules WHERE user_id = ? AND id != 'system_regime'"
        if active_only:
            sql += " AND is_active = 1"
        sql += " ORDER BY created_at DESC"
        rows = self.conn.execute(sql, (user_id,)).fetchall()
        return [
            {
                "id": r["id"],
                "user_id": r["user_id"],
                "name": r["name"],
                "filter": json.loads(r["filter_json"]),
                "channels": json.loads(r["channels_json"]),
                "webhook_url": r["webhook_url_enc"] if include_secrets else self._mask_webhook(r["webhook_url_enc"]),
                "webhook_configured": bool(r["webhook_url_enc"]),
                "is_active": bool(r["is_active"]),
                "last_triggered_at": r["last_triggered_at"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def toggle_alert_rule(self, rule_id: str, is_active: bool, user_id: str = DEFAULT_USER_ID) -> bool:
        cur = self.conn.execute(
            "UPDATE alert_rules SET is_active = ? WHERE id = ? AND user_id = ?",
            (1 if is_active else 0, rule_id, user_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def delete_alert_rule(self, rule_id: str, user_id: str = DEFAULT_USER_ID) -> bool:
        cur = self.conn.execute(
            "DELETE FROM alert_rules WHERE id = ? AND user_id = ?",
            (rule_id, user_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def mark_alert_triggered(self, rule_id: str) -> None:
        self.conn.execute(
            "UPDATE alert_rules SET last_triggered_at = datetime('now') WHERE id = ?",
            (rule_id,),
        )
        self.conn.commit()

    def record_alert_delivery(
        self,
        rule_id: str,
        rule_name: str,
        flow_id: str,
        ticker: str,
        contract_id: str,
        premium: float,
        channel: str,
        status: str,
        detail: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO alert_deliveries (
                rule_id, rule_name, flow_id, ticker, contract_id, premium, channel, status, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (rule_id, rule_name, flow_id, ticker, contract_id, premium, channel, status, detail),
        )
        self.conn.commit()

    def list_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM alert_deliveries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


    # ------------------------------------------------------------------
    # Trade Journal & Performance Tracker
    # ------------------------------------------------------------------
    def create_journal_entry(
        self,
        ticker: str,
        contract_label: str,
        direction: str,
        qty: int,
        entry_price: float,
        setup_tag: str = "Flow Follow",
        notes: str = "",
        flow_id: Optional[str] = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> str:
        self.ensure_dev_defaults(user_id)
        jid = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO journal_entries (
                id, user_id, flow_id, ticker, contract_label, direction,
                qty, entry_price, status, setup_tag, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """,
            (
                jid, user_id, flow_id, ticker.strip().upper(), contract_label.strip(),
                direction.upper(), int(qty), float(entry_price), setup_tag.strip(), notes.strip()
            ),
        )
        self.conn.commit()
        return jid

    def close_journal_entry(self, entry_id: str, exit_price: float, user_id: str = DEFAULT_USER_ID) -> bool:
        row = self.conn.execute(
            "SELECT direction, qty, entry_price FROM journal_entries WHERE id = ? AND user_id = ?",
            (entry_id, user_id),
        ).fetchone()
        if not row:
            return False
        sign = 1 if row["direction"] == "LONG" else -1
        pnl = round(sign * (float(exit_price) - float(row["entry_price"])) * int(row["qty"]) * 100.0, 2)
        self.conn.execute(
            """
            UPDATE journal_entries
            SET exit_price = ?, status = 'CLOSED', realized_pnl = ?, closed_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            (float(exit_price), pnl, entry_id, user_id),
        )
        self.conn.commit()
        return True

    def delete_journal_entry(self, entry_id: str, user_id: str = DEFAULT_USER_ID) -> bool:
        cur = self.conn.execute(
            "DELETE FROM journal_entries WHERE id = ? AND user_id = ?",
            (entry_id, user_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def list_journal_entries(self, user_id: str = DEFAULT_USER_ID) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM journal_entries WHERE user_id = ? ORDER BY opened_at DESC, rowid DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_journal_stats(self, user_id: str = DEFAULT_USER_ID) -> Dict[str, Any]:
        entries = self.list_journal_entries(user_id)
        closed = [e for e in entries if e["status"] == "CLOSED"]
        wins = [e["realized_pnl"] for e in closed if e["realized_pnl"] > 0]
        losses = [e["realized_pnl"] for e in closed if e["realized_pnl"] < 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
        return {
            "total_trades": len(entries),
            "open_trades": len(entries) - len(closed),
            "closed_trades": len(closed),
            "win_rate": round((len(wins) / len(closed)) * 100.0, 1) if closed else 0.0,
            "total_pnl": round(sum(e["realized_pnl"] for e in closed), 2),
            "avg_win": round(gross_win / len(wins), 2) if wins else 0.0,
            "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
            "profit_factor": profit_factor,
        }


    # ------------------------------------------------------------------
    # Dark Pool & Equity Block Prints
    # ------------------------------------------------------------------
    def insert_dark_pool_print(self, dp: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO dark_pool_prints (
                print_id, ts_ms, ticker, sector, price, size, notional, venue, print_type, side, pct_adv
            ) VALUES (
                :print_id, :ts_ms, :ticker, :sector, :price, :size, :notional, :venue, :print_type, :side, :pct_adv
            )
            """,
            dp,
        )
        self.conn.commit()

    def query_dark_pool_prints(
        self,
        ticker: Optional[str] = None,
        min_notional: float = 0.0,
        limit: int = 80,
    ) -> List[Dict[str, Any]]:
        clauses = ["notional >= ?"]
        params: List[Any] = [min_notional]
        if ticker:
            clauses.append("ticker LIKE ?")
            params.append(f"%{ticker.upper()}%")
        params.append(limit)
        sql = f"""
            SELECT * FROM dark_pool_prints
            WHERE {' AND '.join(clauses)}
            ORDER BY ts_ms DESC
            LIMIT ?
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


    # ------------------------------------------------------------------
    # Customizable Workspace Layouts
    # ------------------------------------------------------------------
    def save_layout(self, name: str, layout_dict: Dict[str, Any], user_id: str = DEFAULT_USER_ID) -> str:
        self.ensure_dev_defaults(user_id)
        lid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO saved_layouts (id, user_id, name, layout_json) VALUES (?, ?, ?, ?)",
            (lid, user_id, name.strip(), json.dumps(layout_dict)),
        )
        self.conn.commit()
        return lid

    def list_layouts(self, user_id: str = DEFAULT_USER_ID) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, name, layout_json, created_at FROM saved_layouts WHERE user_id = ? ORDER BY created_at ASC",
            (user_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "layout": json.loads(r["layout_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_layout(self, layout_id: str, user_id: str = DEFAULT_USER_ID) -> bool:
        cur = self.conn.execute(
            "DELETE FROM saved_layouts WHERE id = ? AND user_id = ?",
            (layout_id, user_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def record_gex_snapshot(self, profile: Dict[str, Any], ts_ms: Optional[int] = None) -> str:
        tk = str(profile.get("ticker") or "NVDA").strip().upper()
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        sid = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO gex_snapshots (id, ticker, ts_ms, spot, net_gex, gamma_flip, call_wall, put_wall, regime, profile_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid,
                tk,
                now_ms,
                float(profile.get("spot", 0.0)),
                float(profile.get("net_gex", 0.0)),
                float(profile.get("gamma_flip", 0.0)),
                float(profile.get("call_wall", 0.0)),
                float(profile.get("put_wall", 0.0)),
                str(profile.get("regime", "LONG GAMMA")),
                json.dumps(profile),
            ),
        )
        # Keep latest 60 snapshots per ticker
        self.conn.execute(
            """
            DELETE FROM gex_snapshots
            WHERE ticker = ? AND id NOT IN (
                SELECT id FROM gex_snapshots WHERE ticker = ? ORDER BY ts_ms DESC LIMIT 60
            )
            """,
            (tk, tk),
        )
        self.conn.commit()
        return sid

    def list_gex_snapshots(self, ticker: str = "NVDA", limit: int = 30) -> List[Dict[str, Any]]:
        tk = (ticker or "NVDA").strip().upper()
        rows = self.conn.execute(
            """
            SELECT id, ticker, ts_ms, spot, net_gex, gamma_flip, call_wall, put_wall, regime, profile_json
            FROM gex_snapshots
            WHERE ticker = ?
            ORDER BY ts_ms DESC
            LIMIT ?
            """,
            (tk, limit),
        ).fetchall()
        out = []
        for r in reversed(rows):
            out.append({
                "id": r["id"],
                "ticker": r["ticker"],
                "ts_ms": r["ts_ms"],
                "spot": r["spot"],
                "net_gex": r["net_gex"],
                "gamma_flip": r["gamma_flip"],
                "call_wall": r["call_wall"],
                "put_wall": r["put_wall"],
                "regime": r["regime"],
                "profile": json.loads(r["profile_json"]),
            })
        return out

    # ------------------------------------------------------------------
    # Option Chain Snapshot Persistence
    # ------------------------------------------------------------------
    def insert_option_chain_snapshot(self, snapshot: Dict[str, Any]) -> bool:
        """Persist one validated option-chain snapshot and its normalized contracts.

        Snapshot IDs are immutable. Replaying an identical ID and payload is a
        no-op; reusing an ID for different content fails rather than overwriting
        previously observed market data.
        """
        record = validate_record(snapshot)
        if record.get("record_type") != OPTION_CHAIN_SNAPSHOT:
            raise ValueError("insert_option_chain_snapshot requires an option_chain_snapshot record")

        contracts = list(record["contracts"])
        contract_ids = [contract["contract_id"] for contract in contracts]
        if len(contract_ids) != len(set(contract_ids)):
            raise ValueError("snapshot contains a duplicate contract_id")

        canonical_payload = json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        payload_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        metadata = {key: value for key, value in record.items() if key != "contracts"}
        metadata_json = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

        contract_rows = []
        for index, contract in enumerate(contracts):
            contract_rows.append((
                index,
                record["snapshot_id"],
                contract["contract_id"],
                contract.get("contract_symbol"),
                contract["expiry"],
                contract.get("dte"),
                contract["strike"],
                str(contract["cp"]).upper(),
                contract.get("last_trade_timestamp_ms"),
                contract.get("last_price"),
                contract.get("bid"),
                contract.get("ask"),
                contract.get("change"),
                contract.get("percent_change"),
                contract.get("volume"),
                contract.get("open_interest"),
                contract.get("implied_volatility"),
                (
                    int(contract["in_the_money"])
                    if contract.get("in_the_money") is not None else None
                ),
                (
                    json.dumps(contract["contract_size"], separators=(",", ":"), allow_nan=False)
                    if contract.get("contract_size") is not None else None
                ),
                contract.get("currency"),
                json.dumps(
                    list(contract.get("quality_flags", [])),
                    separators=(",", ":"), allow_nan=False,
                ),
                (
                    json.dumps(contract["raw_payload"], sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
                    if contract.get("raw_payload") is not None else None
                ),
                json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False),
            ))

        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT OR IGNORE INTO option_chain_snapshots (
                    snapshot_id, ticker, provider, record_type, source_timestamp_ms,
                    received_timestamp_ms, is_synthetic, contract_count,
                    payload_sha256, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["snapshot_id"],
                    record["ticker"].strip().upper(),
                    record["provider"],
                    record["record_type"],
                    record["source_timestamp_ms"],
                    record["received_timestamp_ms"],
                    int(record["is_synthetic"]),
                    len(contracts),
                    payload_sha256,
                    metadata_json,
                ),
            )
            if cursor.rowcount == 0:
                existing = self.conn.execute(
                    "SELECT payload_sha256 FROM option_chain_snapshots WHERE snapshot_id = ?",
                    (record["snapshot_id"],),
                ).fetchone()
                if existing is None:
                    raise RuntimeError("snapshot insert was ignored without an existing snapshot row")
                if existing["payload_sha256"] != payload_sha256:
                    raise ValueError(
                        "snapshot_id already exists with different content; snapshot IDs are immutable"
                    )
                return False

            self.conn.executemany(
                """
                INSERT INTO option_chain_contracts (
                    contract_index, snapshot_id, contract_id, contract_symbol, expiry,
                    dte, strike, cp, last_trade_timestamp_ms, last_price, bid, ask,
                    change, percent_change, volume, open_interest, implied_volatility,
                    in_the_money, contract_size_json, currency, quality_flags_json,
                    raw_payload_json, contract_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                contract_rows,
            )

        return True

    def get_option_chain_snapshot(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        """Return a complete snapshot, or None when its ID is unknown."""
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("snapshot_id must be a non-empty string")
        row = self.conn.execute(
            "SELECT metadata_json FROM option_chain_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if row is None:
            return None

        snapshot = json.loads(row["metadata_json"])
        contract_rows = self.conn.execute(
            """
            SELECT contract_json FROM option_chain_contracts
            WHERE snapshot_id = ?
            ORDER BY contract_index ASC
            """,
            (snapshot_id,),
        ).fetchall()
        snapshot["contracts"] = [json.loads(item["contract_json"]) for item in contract_rows]
        return snapshot

    def list_option_chain_snapshots(
        self,
        ticker: Optional[str] = None,
        limit: int = 20,
        provider: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List complete snapshots newest-first with optional ticker/provider isolation."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if ticker is not None and (not isinstance(ticker, str) or not ticker.strip()):
            raise ValueError("ticker must be a non-empty string when supplied")
        if provider is not None and (not isinstance(provider, str) or not provider.strip()):
            raise ValueError("provider must be a non-empty string when supplied")

        clauses = []
        params: List[Any] = []
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(ticker.strip().upper())
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider.strip())
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        rows = self.conn.execute(
            f"""
            SELECT snapshot_id FROM option_chain_snapshots
            {where_clause}
            ORDER BY received_timestamp_ms DESC, snapshot_id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        return [
            snapshot
            for row in rows
            if (snapshot := self.get_option_chain_snapshot(row["snapshot_id"])) is not None
        ]

    def list_option_chain_snapshots_by_forward_anchor(
        self,
        ticker: str,
        provider: str,
        limit: int = 2000,
        *,
        reference_dte: int = 30,
        max_reference_dte_distance: int = 15,
    ) -> List[Dict[str, Any]]:
        """List the latest option snapshot per forward anchor and mapped horizon.

        The query collapses repeated intraday snapshots before loading normalized
        contract rows. A null anchor is retained once per mapped horizon so the
        model API can also emit current pending forecasts.
        """
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if (
            isinstance(reference_dte, bool)
            or not isinstance(reference_dte, int)
            or not 1 <= reference_dte <= 720
        ):
            raise ValueError("reference_dte must be an integer between 1 and 720")
        if (
            isinstance(max_reference_dte_distance, bool)
            or not isinstance(max_reference_dte_distance, int)
            or not 0 <= max_reference_dte_distance <= 365
        ):
            raise ValueError("max_reference_dte_distance must be an integer between 0 and 365")

        rows = self.conn.execute(
            """
            WITH snapshot_anchors AS (
                SELECT
                    s.snapshot_id,
                    s.received_timestamp_ms,
                    (
                        SELECT CAST(
                            julianday(c.expiry)
                            - julianday(date(s.received_timestamp_ms / 1000.0, 'unixepoch'))
                            AS INTEGER
                        )
                        FROM option_chain_contracts c
                        WHERE c.snapshot_id = s.snapshot_id
                          AND CAST(
                              julianday(c.expiry)
                              - julianday(date(s.received_timestamp_ms / 1000.0, 'unixepoch'))
                              AS INTEGER
                          ) > 0
                          AND ABS(
                              CAST(
                                  julianday(c.expiry)
                                  - julianday(date(s.received_timestamp_ms / 1000.0, 'unixepoch'))
                                  AS INTEGER
                              ) - ?
                          ) <= ?
                        ORDER BY
                            ABS(
                                CAST(
                                    julianday(c.expiry)
                                    - julianday(date(s.received_timestamp_ms / 1000.0, 'unixepoch'))
                                    AS INTEGER
                                ) - ?
                            ),
                            CAST(
                                julianday(c.expiry)
                                - julianday(date(s.received_timestamp_ms / 1000.0, 'unixepoch'))
                                AS INTEGER
                            ),
                            c.expiry
                        LIMIT 1
                    ) AS observed_dte,
                    (
                        SELECT MIN(p.timestamp_ms)
                        FROM market_price_bars p
                        WHERE p.ticker = s.ticker
                          AND p.provider = s.provider
                          AND p.interval = '1d'
                          AND p.timestamp_ms > s.received_timestamp_ms
                    ) AS forward_anchor_timestamp_ms
                FROM option_chain_snapshots s
                WHERE s.ticker = ? AND s.provider = ?
            ),
            horizon_anchors AS (
                SELECT
                    snapshot_id,
                    received_timestamp_ms,
                    forward_anchor_timestamp_ms,
                    CASE
                        WHEN observed_dte IS NOT NULL
                        THEN MAX(2, CAST(ROUND(observed_dte * 252.0 / 365.0) AS INTEGER))
                        ELSE NULL
                    END AS target_sessions
                FROM snapshot_anchors
            ),
            ranked AS (
                SELECT
                    snapshot_id,
                    received_timestamp_ms,
                    forward_anchor_timestamp_ms,
                    target_sessions,
                    ROW_NUMBER() OVER (
                        PARTITION BY forward_anchor_timestamp_ms, target_sessions
                        ORDER BY received_timestamp_ms DESC, snapshot_id DESC
                    ) AS anchor_rank
                FROM horizon_anchors
            )
            SELECT snapshot_id
            FROM ranked
            WHERE anchor_rank = 1
            ORDER BY
                CASE WHEN forward_anchor_timestamp_ms IS NULL THEN 1 ELSE 0 END,
                forward_anchor_timestamp_ms DESC,
                target_sessions,
                received_timestamp_ms DESC,
                snapshot_id DESC
            LIMIT ?
            """,
            (
                reference_dte,
                max_reference_dte_distance,
                reference_dte,
                ticker.strip().upper(),
                provider.strip(),
                limit,
            ),
        ).fetchall()

        return [
            snapshot
            for row in rows
            if (snapshot := self.get_option_chain_snapshot(row["snapshot_id"])) is not None
        ]

    def list_option_contract_history(
        self,
        ticker: str,
        contract_id: str,
        limit: int = 50,
        provider: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List persisted observations for one contract, newest-first.

        The query joins normalized contract rows to their immutable snapshot
        metadata and never reads from or writes to the execution-flow table.
        """
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if not isinstance(contract_id, str) or not contract_id.strip():
            raise ValueError("contract_id must be a non-empty string")
        if provider is not None and (not isinstance(provider, str) or not provider.strip()):
            raise ValueError("provider must be a non-empty string when supplied")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")

        provider_clause = " AND s.provider = ?" if provider is not None else ""
        params = [ticker.strip().upper(), contract_id.strip()]
        if provider is not None:
            params.append(provider.strip())
        params.append(limit)

        rows = self.conn.execute(
            f"""
            SELECT
                s.snapshot_id,
                s.ticker,
                s.provider,
                s.source_timestamp_ms,
                s.received_timestamp_ms,
                c.contract_id,
                c.contract_symbol,
                c.expiry,
                c.dte,
                c.strike,
                c.cp,
                c.last_trade_timestamp_ms,
                c.last_price,
                c.bid,
                c.ask,
                c.volume,
                c.open_interest,
                c.implied_volatility
            FROM option_chain_snapshots AS s
            INNER JOIN option_chain_contracts AS c
                ON c.snapshot_id = s.snapshot_id
            WHERE s.ticker = ? AND c.contract_id = ?{provider_clause}
            ORDER BY s.received_timestamp_ms DESC, s.snapshot_id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Historical Daily Price Bar Persistence
    # ------------------------------------------------------------------
    def upsert_market_price_bars(self, bars: List[Dict[str, Any]]) -> int:
        """Insert or refresh provider daily OHLC bars by immutable source key.

        A provider may restate adjusted history after corporate actions, so an
        existing key is refreshed with the most recently received observation.
        Every row is validated before the transaction begins.
        """
        if not isinstance(bars, list):
            raise ValueError("bars must be a list")
        prepared = []
        for index, bar in enumerate(bars):
            if not isinstance(bar, dict):
                raise ValueError(f"bars[{index}] must be a mapping")
            provider = bar.get("provider")
            ticker = bar.get("ticker")
            interval = bar.get("interval", "1d")
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError(f"bars[{index}].provider must be a non-empty string")
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError(f"bars[{index}].ticker must be a non-empty string")
            if interval != "1d":
                raise ValueError("only daily price bars (interval='1d') are supported")
            timestamp_ms = bar.get("timestamp_ms")
            received_timestamp_ms = bar.get("received_timestamp_ms")
            for name, value in (
                ("timestamp_ms", timestamp_ms),
                ("received_timestamp_ms", received_timestamp_ms),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"bars[{index}].{name} must be a non-negative integer")

            prices = {}
            for name in ("open", "high", "low", "close"):
                value = bar.get(name)
                if isinstance(value, bool) or value is None:
                    raise ValueError(f"bars[{index}].{name} must be finite and positive")
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"bars[{index}].{name} must be finite and positive") from exc
                if not math.isfinite(number) or number <= 0:
                    raise ValueError(f"bars[{index}].{name} must be finite and positive")
                prices[name] = number
            if (
                prices["high"] < max(prices["open"], prices["close"], prices["low"])
                or prices["low"] > min(prices["open"], prices["close"], prices["high"])
            ):
                raise ValueError(f"bars[{index}] has inconsistent OHLC values")

            volume = bar.get("volume")
            if volume is not None and (
                isinstance(volume, bool) or not isinstance(volume, int) or volume < 0
            ):
                raise ValueError(f"bars[{index}].volume must be a non-negative integer or null")
            adjustment_basis = bar.get("adjustment_basis", "unadjusted")
            if adjustment_basis not in {"auto_adjusted", "unadjusted"}:
                raise ValueError("adjustment_basis must be 'auto_adjusted' or 'unadjusted'")
            metadata = bar.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"bars[{index}].metadata must be a mapping")
            metadata_json = json.dumps(
                metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            prepared.append((
                provider.strip(),
                ticker.strip().upper(),
                "1d",
                timestamp_ms,
                received_timestamp_ms,
                prices["open"],
                prices["high"],
                prices["low"],
                prices["close"],
                volume,
                adjustment_basis,
                metadata_json,
            ))

        if not prepared:
            return 0
        keys = [(row[0], row[1], row[2], row[3]) for row in prepared]
        if len(keys) != len(set(keys)):
            raise ValueError("price bar batch contains duplicate provider/ticker/interval/timestamp keys")
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO market_price_bars (
                    provider, ticker, interval, timestamp_ms, received_timestamp_ms,
                    open, high, low, close, volume, adjustment_basis, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, ticker, interval, timestamp_ms) DO UPDATE SET
                    received_timestamp_ms = excluded.received_timestamp_ms,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    adjustment_basis = excluded.adjustment_basis,
                    metadata_json = excluded.metadata_json
                """,
                prepared,
            )
        return len(prepared)

    def list_market_price_providers(
        self, ticker: str, interval: str = "1d"
    ) -> List[str]:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if interval != "1d":
            raise ValueError("only daily price bars (interval='1d') are supported")
        rows = self.conn.execute(
            """
            SELECT DISTINCT provider
            FROM market_price_bars
            WHERE ticker = ? AND interval = ?
            ORDER BY provider
            """,
            (ticker.strip().upper(), interval),
        ).fetchall()
        return [str(row["provider"]) for row in rows]

    def list_market_price_bars(
        self,
        ticker: str,
        *,
        provider: Optional[str] = None,
        interval: str = "1d",
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if provider is not None and (
            not isinstance(provider, str) or not provider.strip()
        ):
            raise ValueError("provider must be a non-empty string when supplied")
        if interval != "1d":
            raise ValueError("only daily price bars (interval='1d') are supported")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 2 <= limit <= 10000:
            raise ValueError("limit must be an integer between 2 and 10000")
        provider_clause = " AND provider = ?" if provider is not None else ""
        params: List[Any] = [ticker.strip().upper(), interval]
        if provider is not None:
            params.append(provider.strip())
        params.append(limit)
        rows = self.conn.execute(
            f"""
            SELECT provider, ticker, interval, timestamp_ms, received_timestamp_ms,
                   open, high, low, close, volume, adjustment_basis, metadata_json
            FROM market_price_bars
            WHERE ticker = ? AND interval = ?{provider_clause}
            ORDER BY timestamp_ms DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        output = []
        for row in reversed(rows):
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            output.append(item)
        return output

    def get_repeat_hitters(self, ticker: Optional[str] = None, limit: int = 15) -> List[Dict[str, Any]]:
        tk = ticker.strip().upper() if ticker and ticker.strip().upper() != "ALL" else None
        where = "WHERE ticker = ?" if tk else ""
        params = (tk, limit) if tk else (limit,)
        rows = self.conn.execute(
            f"""
            SELECT contract_id, ticker, expiry, strike, cp,
                   COUNT(*) AS hit_count,
                   SUM(size) AS total_size,
                   SUM(premium) AS total_premium,
                   MAX(ts_ms) AS last_ts_ms,
                   MAX(unusual_score) AS max_score
            FROM enriched_options_flow
            {where}
            GROUP BY contract_id, ticker, expiry, strike, cp
            HAVING COUNT(*) >= 2
            ORDER BY hit_count DESC, total_premium DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def prune_old_flow(self, max_rows: int = 10000) -> int:
        cur = self.conn.execute(
            """
            DELETE FROM enriched_options_flow
            WHERE flow_id NOT IN (
                SELECT flow_id FROM enriched_options_flow ORDER BY ts_ms DESC LIMIT ?
            )
            """,
            (max_rows,),
        )
        self.conn.execute(
            """
            DELETE FROM dark_pool_prints
            WHERE print_id NOT IN (
                SELECT print_id FROM dark_pool_prints ORDER BY ts_ms DESC LIMIT ?
            )
            """,
            (max_rows,),
        )
        self.conn.commit()
        return cur.rowcount
