#!/usr/bin/env python3
"""Local REST + RFC 6455 WebSocket server wired to SQLiteFlowStore and synthetic OPRA feed."""

import argparse
import asyncio
import base64
import csv
import io
import hashlib
import json
import logging
import random
import struct
import sys
import time
import uuid
from http import HTTPStatus
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from packages.db.store import DEFAULT_USER_ID, SQLiteFlowStore
from services.ingestor.synthetic_opra import EXCHANGES, EXPIRIES, UNIVERSE
from services.ingestor.yfinance_adapter import FUTURES_MAP, YFinanceProvider, convert_profile_to_futures
from packages.market_data.contracts import make_synthetic_event
from packages.market_data.snapshot_intelligence import (
    build_gex_profile_from_snapshot,
    build_option_contract_history,
    classify_snapshot_freshness,
    compare_option_chain_snapshots,
    summarize_snapshot_quality,
)
from packages.quant.vol_surface import build_implied_volatility_surface
from packages.quant.surface_diagnostics import analyze_surface_static_arbitrage
from packages.quant.realized_vol import (
    DEFAULT_WINDOWS,
    build_iv_realized_outcomes,
    build_iv_rv_comparison,
    build_realized_volatility,
)
from packages.quant.vol_evaluation import (
    build_iv_realized_evaluation,
    build_trailing_volatility_baselines,
)
from packages.quant.vol_inference import build_statistical_volatility_inference
from packages.quant.vol_models import build_walk_forward_volatility_models, build_model_forecast_evaluation
from packages.quant.vol_garch import DEFAULT_GARCH_MIN_OBSERVATIONS, DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS
from packages.quant.vol_gjr_garch import DEFAULT_GJR_GARCH_MIN_OBSERVATIONS, DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS
from packages.quant.vol_history import (
    build_contract_iv_history,
    build_historical_volatility_intelligence,
)
from services.alerts.worker import AlertEvaluator
from services.processor.classifier import FlowProcessor
from services.processor.filters import matches_flow_filter as matches_client_filter
from services.api.ask_ai import answer_gex_question

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_MAX_MESSAGE_BYTES = 1_048_576
WS_HEARTBEAT_INTERVAL_SECONDS = 20.0
WS_HEARTBEAT_TIMEOUT_SECONDS = 10.0
WS_WRITE_TIMEOUT_SECONDS = 2.0
WS_CLOSE_TIMEOUT_SECONDS = 1.0
HTTP_WRITER_CLOSE_TIMEOUT_SECONDS = 1.0
EVENT_LOOP_MONITOR_INTERVAL_SECONDS = 0.1
HTTP_SLOW_REQUEST_THRESHOLD_SECONDS = 1.0
logger = logging.getLogger("flowterm.server")


@dataclass(frozen=True)
class WSFrame:
    opcode: int
    payload: bytes
    fin: bool


class WSProtocolError(ValueError):
    def __init__(self, close_code: int, message: str):
        super().__init__(message)
        self.close_code = close_code


def encode_ws_frame(opcode: int, payload: bytes = b"") -> bytes:
    if opcode not in (0x1, 0x8, 0x9, 0xA):
        raise ValueError("Unsupported server WebSocket opcode")
    if opcode >= 0x8 and len(payload) > 125:
        raise ValueError("WebSocket control frames cannot exceed 125 bytes")

    first = 0x80 | opcode
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 126, length)
    else:
        header = struct.pack("!BBQ", first, 127, length)
    return header + payload


def encode_ws_text(payload: str) -> bytes:
    return encode_ws_frame(0x1, payload.encode("utf-8"))


async def read_ws_frame(
    reader: asyncio.StreamReader,
    max_size: int = WS_MAX_MESSAGE_BYTES,
) -> Optional[WSFrame]:
    try:
        header = await reader.readexactly(2)
        fin = bool(header[0] & 0x80)
        if header[0] & 0x70:
            raise WSProtocolError(1002, "Reserved WebSocket bits must be zero")

        opcode = header[0] & 0x0F
        if opcode not in (0x0, 0x1, 0x2, 0x8, 0x9, 0xA):
            raise WSProtocolError(1002, "Unsupported WebSocket opcode")

        masked = bool(header[1] & 0x80)
        if not masked:
            raise WSProtocolError(1002, "Client WebSocket frames must be masked")

        length = header[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
            if length < 126:
                raise WSProtocolError(1002, "Non-canonical WebSocket frame length")
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
            if length < 65536 or length & (1 << 63):
                raise WSProtocolError(1002, "Invalid WebSocket frame length")

        if opcode >= 0x8 and (not fin or length > 125):
            raise WSProtocolError(1002, "Invalid WebSocket control frame")
        if length > max_size:
            raise WSProtocolError(1009, "WebSocket message exceeds the configured size limit")
        if opcode == 0x8 and length == 1:
            raise WSProtocolError(1002, "Invalid WebSocket close payload")

        mask_key = await reader.readexactly(4)
        payload = bytearray(await reader.readexactly(length))
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        # EOF, a reset, or a truncated frame is a disconnect, not an
        # unhandled server callback exception.
        return None

    for index in range(length):
        payload[index] ^= mask_key[index % 4]
    return WSFrame(opcode=opcode, payload=bytes(payload), fin=fin)


@dataclass(eq=False)
class WSClient:
    writer: asyncio.StreamWriter
    filter_cfg: Dict[str, Any] = field(default_factory=dict)
    paused: bool = False
    queued: List[Dict[str, Any]] = field(default_factory=list)
    replay_task: Optional[asyncio.Task] = None
    handler_task: Optional[asyncio.Task] = None
    pending_ping: Optional[bytes] = None
    pending_ping_at: float = 0.0
    closed: bool = False
    _send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def send_frame(self, frame: bytes) -> None:
        async with self._send_lock:
            if self.closed or self.writer.is_closing():
                raise ConnectionError("WebSocket client is closed")
            self.writer.write(frame)
            await asyncio.wait_for(
                self.writer.drain(),
                timeout=WS_WRITE_TIMEOUT_SECONDS,
            )

    async def send_json(self, obj: Dict[str, Any]) -> None:
        await self.send_frame(encode_ws_text(json.dumps(obj)))

    async def send_control(self, opcode: int, payload: bytes = b"") -> None:
        if opcode not in (0x8, 0x9, 0xA):
            raise ValueError("Unsupported WebSocket control opcode")
        await self.send_frame(encode_ws_frame(opcode, payload))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        reason_bytes = reason.encode("utf-8")[:123]
        while reason_bytes:
            try:
                reason_bytes.decode("utf-8")
                break
            except UnicodeDecodeError:
                reason_bytes = reason_bytes[:-1]
        close_payload = struct.pack("!H", code) + reason_bytes

        async with self._send_lock:
            if not self.closed:
                self.closed = True
                try:
                    if not self.writer.is_closing():
                        self.writer.write(encode_ws_frame(0x8, close_payload))
                        await asyncio.wait_for(
                            self.writer.drain(),
                            timeout=WS_CLOSE_TIMEOUT_SECONDS,
                        )
                except (ConnectionError, OSError, asyncio.TimeoutError):
                    pass
                finally:
                    if not self.writer.is_closing():
                        self.writer.close()

        try:
            await asyncio.wait_for(
                self.writer.wait_closed(),
                timeout=WS_CLOSE_TIMEOUT_SECONDS,
            )
        except (ConnectionError, OSError, asyncio.TimeoutError):
            pass


class FlowServer:
    def __init__(self, db_path: str = "data/dev_flow.db", host: str = "127.0.0.1", port: int = 8080, tick_ms: int = 750, feed_mode: str = "synthetic"):
        self.store = SQLiteFlowStore(db_path)
        self.store.init_schema()
        self.store.ensure_dev_defaults()
        self.host = host
        self.port = port
        self.tick_ms = tick_ms
        self.feed_mode = feed_mode
        self.yf_provider = YFinanceProvider() if feed_mode == 'yfinance' else None
        self._gex_yf_provider = self.yf_provider or YFinanceProvider()
        self._yf_idx = 0
        self.yfinance_snapshots_saved = 0
        self.yfinance_snapshot_polls = 0
        self.yfinance_snapshot_errors = 0
        self.last_yfinance_snapshot_ms: Optional[int] = None
        self.last_yfinance_snapshot_ticker: Optional[str] = None
        self.last_yfinance_snapshot_id: Optional[str] = None
        self._snap_tick_counter = 0
        self._seen_snap_tickers: Set[str] = set()
        self.last_feed_ts_ms: int = int(time.time() * 1000)
        self.feed_latency_ms: float = 0.0
        self.feed_errors: int = 0
        self.yfinance_fallbacks: int = 0
        self.feed_is_fallback: bool = False
        self.processor = FlowProcessor()
        self.alerts = AlertEvaluator(self.store, cooldown_sec=30.0, on_inapp_alert=self._broadcast_alert)
        self.clients: Set[WSClient] = set()
        self._server: Optional[asyncio.AbstractServer] = None
        self._feed_task: Optional[asyncio.Task] = None
        self._loop_monitor_task: Optional[asyncio.Task] = None
        self._connection_tasks: Set[asyncio.Task] = set()
        self._running = False
        self.event_loop_lag_ms = 0.0
        self.event_loop_lag_max_ms = 0.0
        self.http_routes_total = 0
        self.http_slow_routes_total = 0
        self.http_last_route_duration_ms = 0.0
        self.http_max_route_duration_ms = 0.0

    async def start(self) -> int:
        self._running = True
        self._server = await asyncio.start_server(self._handle_conn, self.host, self.port)
        actual_port = self._server.sockets[0].getsockname()[1]
        self._feed_task = asyncio.create_task(self._synthetic_feed_loop())
        self._loop_monitor_task = asyncio.create_task(self._monitor_event_loop())
        return actual_port

    async def stop(self) -> None:
        self._running = False
        tasks_to_stop = []
        for attr_name in ("_feed_task", "_loop_monitor_task"):
            task = getattr(self, attr_name)
            setattr(self, attr_name, None)
            if task is not None:
                task.cancel()
                tasks_to_stop.append(task)
        if tasks_to_stop:
            await asyncio.gather(*tasks_to_stop, return_exceptions=True)

        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

        clients = list(self.clients)
        for client in clients:
            await self._drop_ws_client(client, code=1001, reason="server shutdown")

        current_task = asyncio.current_task()
        connection_tasks = [
            task
            for task in self._connection_tasks
            if task is not current_task and not task.done()
        ]
        if connection_tasks:
            _, pending = await asyncio.wait(
                connection_tasks,
                timeout=WS_CLOSE_TIMEOUT_SECONDS,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        self.store.close()

    async def _monitor_event_loop(self) -> None:
        loop = asyncio.get_running_loop()
        interval = EVENT_LOOP_MONITOR_INTERVAL_SECONDS
        deadline = loop.time() + interval
        while self._running:
            await asyncio.sleep(max(0.0, deadline - loop.time()))
            now = loop.time()
            lag_ms = max(0.0, (now - deadline) * 1000.0)
            self.event_loop_lag_ms = round(lag_ms, 2)
            self.event_loop_lag_max_ms = max(self.event_loop_lag_max_ms, self.event_loop_lag_ms)
            deadline = now + interval

    def _record_http_request_duration(self, duration_seconds: float) -> None:
        duration_ms = round(max(0.0, duration_seconds) * 1000.0, 2)
        self.http_routes_total += 1
        self.http_last_route_duration_ms = duration_ms
        self.http_max_route_duration_ms = max(self.http_max_route_duration_ms, duration_ms)
        if duration_seconds >= HTTP_SLOW_REQUEST_THRESHOLD_SECONDS:
            self.http_slow_routes_total += 1
            logger.warning("slow_http_route duration_ms=%.2f", duration_ms)

    @staticmethod
    async def _close_stream_writer(writer: asyncio.StreamWriter) -> None:
        if not writer.is_closing():
            writer.close()
        try:
            await asyncio.wait_for(
                writer.wait_closed(),
                timeout=HTTP_WRITER_CLOSE_TIMEOUT_SECONDS,
            )
        except (ConnectionError, OSError, asyncio.TimeoutError):
            pass

    async def _drop_ws_client(
        self,
        client: WSClient,
        code: int = 1001,
        reason: str = "connection closed",
    ) -> None:
        self.clients.discard(client)
        replay_task = client.replay_task
        client.replay_task = None
        if replay_task is not None and replay_task is not asyncio.current_task():
            if not replay_task.done():
                replay_task.cancel()
            try:
                await replay_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("WebSocket replay task failed during cleanup")
        await client.close(code=code, reason=reason)

    def _generate_one_cluster(self) -> List[Dict[str, Any]]:
        ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        sym = random.choice(UNIVERSE)
        exp_date, dte = random.choice(EXPIRIES)
        cp = random.choice(["CALL", "PUT"])
        step = 5.0 if sym["spot"] > 400 else 2.5
        strike = round((sym["spot"] * (1 + random.uniform(-0.08, 0.08))) / step) * step
        cid = f"{sym['ticker']}_{exp_date}_{strike}_{cp[0]}"

        mid = round(max(0.40, sym["spot"] * 0.025), 2)
        bid = round(mid - 0.06, 2)
        ask = round(mid + 0.06, 2)
        oi = random.randint(250, 5000)
        day_vol = random.randint(100, oi * 3)

        self.processor.update_quote(make_synthetic_event("quote", {
            "ts_ms": ts_ms,
            "contract_id": cid,
            "ticker": sym["ticker"],
            "sector": sym["sector"],
            "spot": sym["spot"],
            "expiry": exp_date,
            "dte": dte,
            "strike": strike,
            "cp": cp,
            "bid": bid,
            "ask": ask,
            "open_interest": oi,
            "day_volume": day_vol,
        }))

        side_px = random.choice([ask, bid, mid])
        if random.random() < 0.45:
            legs = random.randint(2, 4)
            for ex in random.sample(EXCHANGES, legs):
                ts_ms += random.randint(1, 5)
                self.processor.process_trade(make_synthetic_event("trade", {
                    "ts_ms": ts_ms,
                    "contract_id": cid,
                    "price": side_px,
                    "size": random.randint(80, 450),
                    "exchange": ex,
                    "condition": "ISO",
                }))
        else:
            ts_ms += 5
            self.processor.process_trade(make_synthetic_event("trade", {
                "ts_ms": ts_ms,
                "contract_id": cid,
                "price": side_px,
                "size": random.randint(100, 1200),
                "exchange": random.choice(EXCHANGES),
                "condition": "REGULAR",
            }))

        return self.processor.flush_all()

    def _next_yfinance_ticker(self) -> Optional[str]:
        """Select one configured ticker per poll, rotating through the universe."""
        if not self.yf_provider:
            return None
        tickers = getattr(self.yf_provider, "tickers", None)
        if not isinstance(tickers, (list, tuple)) or not tickers:
            return None
        ticker = tickers[self._yf_idx % len(tickers)]
        self._yf_idx = (self._yf_idx + 1) % len(tickers)
        return str(ticker).strip().upper() or None

    async def _ingest_yfinance_snapshot_once(self) -> Optional[Dict[str, Any]]:
        """Fetch and persist one provider snapshot without creating execution events."""
        if not self.yf_provider:
            return None

        ticker = self._next_yfinance_ticker()
        if not ticker:
            return None

        try:
            snapshot = await asyncio.to_thread(
                self.yf_provider.fetch_option_chain_snapshot,
                ticker,
            )
            if snapshot is None:
                return None

            inserted = self.store.insert_option_chain_snapshot(snapshot)
            self.yfinance_snapshot_polls += 1
            if inserted:
                self.yfinance_snapshots_saved += 1
            self.last_yfinance_snapshot_ms = snapshot["received_timestamp_ms"]
            self.last_yfinance_snapshot_ticker = snapshot["ticker"]
            self.last_yfinance_snapshot_id = snapshot["snapshot_id"]
            return snapshot
        except Exception as exc:
            self.yfinance_snapshot_errors += 1
            logger.warning(
                "yfinance_snapshot_ingest_failed ticker=%s error=%s",
                ticker,
                exc,
            )
            return None

    async def _synthetic_feed_loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            if self.feed_mode == "yfinance":
                # Yahoo observations are persisted on the snapshot path. They
                # never become quote/trade events, so the UI event stream stays
                # explicitly marked as a synthetic fallback.
                await self._ingest_yfinance_snapshot_once()
                self.yfinance_fallbacks += 1
                self.feed_is_fallback = True
                flows = self._generate_one_cluster()
            else:
                self.feed_is_fallback = False
                flows = self._generate_one_cluster()
            self.feed_latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.last_feed_ts_ms = int(time.time() * 1000)

            seen_tks = set()
            for flow in flows:
                self.store.insert_flow(flow)
                await self._broadcast_flow(flow)
                await self.alerts.evaluate_flow(flow)
                seen_tks.add(flow["ticker"])
            self._snap_tick_counter += 1
            if self._snap_tick_counter % 200 == 0:
                self.store.prune_old_flow(10000)
            for tk in seen_tks:
                prof = self.store.get_gex_profile(tk)
                await self.alerts.evaluate_gex_regime(prof)
                if tk not in self._seen_snap_tickers or (self._snap_tick_counter % 5 == 0):
                    self._seen_snap_tickers.add(tk)
                    self.store.record_gex_snapshot(prof)
            if random.random() < 0.60:
                dp = self._generate_dark_pool_print(flows)
                self.store.insert_dark_pool_print(dp)
                await self._broadcast_dark_pool(dp)
            sleep_sec = max(self.tick_ms, 2000) / 1000.0 if self.feed_mode == "yfinance" else self.tick_ms / 1000.0
            await asyncio.sleep(sleep_sec)

    async def _run_replay(self, client: WSClient, ticker: Optional[str], speed: float, limit: int) -> None:
        items = self.store.query_flow_replay(ticker=ticker, limit=limit)
        total = len(items)
        delay = max(0.03, 0.35 / max(speed, 0.5))
        try:
            await client.send_json({"type": "replay_started", "total": total, "speed": speed})
            for idx, flow in enumerate(items, start=1):
                if not self._running or client.closed:
                    break
                if matches_client_filter(flow, client.filter_cfg):
                    await client.send_json({
                        "type": "replay_flow",
                        "data": flow,
                        "progress": {"index": idx, "total": total},
                    })
                await asyncio.sleep(delay)
            if not client.closed:
                await client.send_json({"type": "replay_done", "total": total})
        except asyncio.CancelledError:
            raise
        except (ConnectionError, OSError, asyncio.TimeoutError):
            logger.debug("WebSocket replay stopped after client write failure")
        except Exception:
            logger.exception("Unexpected WebSocket replay failure")

    def _generate_dark_pool_print(self, flows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if flows:
            ref = flows[0]
            tk, sector, spot = ref["ticker"], ref["sector"], float(ref["spot"])
        else:
            sym = random.choice(UNIVERSE)
            tk, sector, spot = sym["ticker"], sym["sector"], float(sym["spot"])

        ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        price = round(spot * (1 + random.uniform(-0.0012, 0.0012)), 2)
        size = random.choice([5000, 10000, 18500, 25000, 42000, 75000, 120000])
        notional = round(price * size, 2)
        venue = random.choice(["FINRA ADF", "IEX", "MEMX", "EDGX", "BATS"])
        ptype = "DARK_POOL" if venue == "FINRA ADF" or random.random() < 0.65 else "BLOCK"
        side = random.choice(["ASK", "BID", "MID"])
        return {
            "print_id": str(uuid.uuid4()),
            "ts_ms": ts_ms,
            "ticker": tk,
            "sector": sector,
            "price": price,
            "size": size,
            "notional": notional,
            "venue": venue,
            "print_type": ptype,
            "side": side,
            "pct_adv": round(random.uniform(0.05, 1.85), 2),
        }

    async def _broadcast_dark_pool(self, dp: Dict[str, Any]) -> None:
        dead: List[WSClient] = []
        for client in list(self.clients):
            if client.paused or (client.replay_task and not client.replay_task.done()):
                continue
            try:
                await client.send_json({"type": "dark_pool", "data": dp})
            except (ConnectionError, OSError, asyncio.TimeoutError):
                dead.append(client)
        for client in dead:
            await self._drop_ws_client(client, code=1011, reason="write failed")

    async def _broadcast_alert(self, alert_event: Dict[str, Any]) -> None:
        dead: List[WSClient] = []
        for client in list(self.clients):
            try:
                await client.send_json({"type": "alert", "data": alert_event})
            except (ConnectionError, OSError, asyncio.TimeoutError):
                dead.append(client)
        for client in dead:
            await self._drop_ws_client(client, code=1011, reason="write failed")

    async def _broadcast_flow(self, flow: Dict[str, Any]) -> None:
        dead: List[WSClient] = []
        for client in list(self.clients):
            if client.replay_task and not client.replay_task.done():
                continue
            if not matches_client_filter(flow, client.filter_cfg):
                continue
            if client.paused:
                client.queued.append(flow)
                if len(client.queued) > 500:
                    client.queued.pop(0)
                continue
            try:
                await client.send_json({"type": "flow", "data": flow})
            except (ConnectionError, OSError, asyncio.TimeoutError):
                dead.append(client)
        for client in dead:
            await self._drop_ws_client(client, code=1011, reason="write failed")

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        current_task = asyncio.current_task()
        if current_task is not None:
            self._connection_tasks.add(current_task)
        try:
            await self._handle_conn_inner(reader, writer)
        except (ConnectionError, OSError, asyncio.IncompleteReadError):
            logger.debug("HTTP client disconnected during request or response")
        except Exception:
            logger.exception("Unhandled HTTP connection handler failure")
        finally:
            try:
                await self._close_stream_writer(writer)
            finally:
                if current_task is not None:
                    self._connection_tasks.discard(current_task)

    async def _handle_conn_inner(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
        except Exception:
            writer.close()
            return

        lines = raw_head.decode("utf-8", errors="replace").split("\r\n")
        req_line = lines[0].split(" ")
        if len(req_line) < 2:
            writer.close()
            return
        method, target = req_line[0], req_line[1]

        headers: Dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        parsed = urlparse(target)
        req_origin = headers.get("origin", "")
        allowed_origin = req_origin if req_origin.startswith(("http://127.0.0.1", "http://localhost")) else "http://127.0.0.1"
        if parsed.path == "/ws/flow" and headers.get("upgrade", "").lower() == "websocket":
            if req_origin and not req_origin.startswith(("http://127.0.0.1", "http://localhost")):
                writer.write(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                await writer.drain()
                writer.close()
                return
            try:
                await self._handle_ws(reader, writer, headers)
            except (ConnectionError, OSError, asyncio.IncompleteReadError):
                logger.debug("WebSocket connection ended during handshake")
                writer.close()
            except Exception:
                logger.exception("Unexpected WebSocket connection handler failure")
                writer.close()
            return

        if method == "OPTIONS":
            resp = (
                "HTTP/1.1 204 No Content\r\n"
                f"Access-Control-Allow-Origin: {allowed_origin}\r\n"
                "Access-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8")
            writer.write(resp)
            await writer.drain()
            writer.close()
            return

        if method == "GET" and parsed.path in ("/", "/index.html"):
            index_file = ROOT_DIR / "web" / "index.html"
            if index_file.exists():
                payload = index_file.read_bytes()
                resp = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/html; charset=utf-8\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("utf-8") + payload
                writer.write(resp)
                await writer.drain()
                writer.close()
                return


        if method == "GET" and parsed.path == "/api/v1/flow/export":
            qs = parse_qs(parsed.query)
            fmt = qs.get("format", ["csv"])[0].lower()
            rows = self.store.query_flow(
                ticker=qs.get("ticker", [None])[0],
                cp=qs.get("cp", ["ALL"])[0],
                side=qs.get("side", ["ALL"])[0],
                trade_type=qs.get("trade_type", ["ALL"])[0],
                min_prem=float(qs.get("min_prem", [0])[0]),
                min_vol_oi=float(qs.get("min_vol_oi", [0])[0]),
                limit=int(qs.get("limit", [1000])[0]),
            )
            if fmt == "json":
                payload = json.dumps({"items": rows, "count": len(rows)}, indent=2).encode("utf-8")
                ctype = "application/json; charset=utf-8"
                fname = "opra_flow_export.json"
            else:
                buf = io.StringIO()
                cols = [
                    "flow_id", "ts_ms", "ticker", "sector", "contract_id", "expiry", "dte",
                    "strike", "cp", "spot", "bid", "ask", "price", "size", "premium", "side",
                    "trade_type", "intent", "sentiment", "exchange", "day_volume",
                    "open_interest", "vol_oi_ratio", "unusual_score", "fill_count",
                ]
                w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
                payload = buf.getvalue().encode("utf-8")
                ctype = "text/csv; charset=utf-8"
                fname = "opra_flow_export.csv"

            resp = (
                "HTTP/1.1 200 OK\r\n"
                f"Content-Type: {ctype}\r\n"
                f"Content-Disposition: attachment; filename=\"{fname}\"\r\n"
                f"Access-Control-Allow-Origin: {allowed_origin}\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8") + payload
            writer.write(resp)
            await writer.drain()
            writer.close()
            return

        content_len = int(headers.get("content-length", "0") or 0)
        body = await reader.readexactly(content_len) if content_len > 0 else b""
        route_started = time.perf_counter()
        try:
            status, resp_obj = await self._route_http_async(
                method,
                parsed.path,
                parse_qs(parsed.query),
                body,
            )
        finally:
            self._record_http_request_duration(time.perf_counter() - route_started)

        payload = json.dumps(resp_obj).encode("utf-8")
        try:
            reason = HTTPStatus(status).phrase
        except ValueError:
            reason = "Unknown"
        resp = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Access-Control-Allow-Origin: {allowed_origin}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + payload
        writer.write(resp)
        await writer.drain()
        writer.close()

    def _persisted_yfinance_gex_profile(
        self,
        ticker: str,
        dte_scope: str,
        strike_limit: int,
        risk_free_rate: float,
        div_yield: float,
        dealer_convention: str,
    ) -> tuple[int, Dict[str, Any]]:
        """Build yfinance GEX only from the latest persisted provider snapshot."""
        snapshots = self.store.list_option_chain_snapshots(ticker=ticker, limit=1)
        if not snapshots:
            freshness = classify_snapshot_freshness(None)
            return 503, {
                "error": "No persisted option-chain snapshot is available for this ticker",
                "ticker": ticker,
                "freshness": freshness,
                "quality": summarize_snapshot_quality(None),
            }

        snapshot = snapshots[0]
        freshness = classify_snapshot_freshness(snapshot)
        quality = summarize_snapshot_quality(snapshot)
        if freshness["status"] == "stale":
            return 503, {
                "error": "Latest persisted option-chain snapshot is stale; refresh ingestion before using GEX",
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id"),
                "freshness": freshness,
                "quality": quality,
            }
        if freshness["status"] == "unavailable":
            return 503, {
                "error": "Latest persisted option-chain snapshot has no usable receive timestamp",
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id"),
                "freshness": freshness,
                "quality": quality,
            }

        underlying = snapshot.get("underlying") or {}
        spot = underlying.get("spot")
        if isinstance(spot, bool) or not isinstance(spot, (int, float)) or spot <= 0:
            return 422, {
                "error": "Snapshot has no valid underlying spot; GEX cannot be computed without an observed spot",
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id"),
                "freshness": freshness,
                "quality": quality,
            }
        if quality["greeks_eligible_contracts"] == 0:
            return 422, {
                "error": "Snapshot has no contracts with positive open interest and valid implied volatility",
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id"),
                "freshness": freshness,
                "quality": quality,
            }

        try:
            profile = build_gex_profile_from_snapshot(
                snapshot,
                dte_scope=dte_scope,
                strike_limit=strike_limit,
                r=risk_free_rate,
                q=div_yield,
                dealer_convention=dealer_convention,
            )
        except (TypeError, ValueError) as exc:
            return 400, {"error": str(exc), "ticker": ticker}
        if profile is None:
            return 422, {
                "error": "Snapshot contains no eligible contracts for the requested DTE scope and strike range",
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id"),
                "freshness": freshness,
                "quality": quality,
            }

        profile["freshness"] = freshness
        profile["quality"] = quality
        return 200, profile

    def _convert_persisted_profile_to_futures(
        self,
        profile: Dict[str, Any],
        ticker: str,
        ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        if ticker not in FUTURES_MAP:
            return profile
        if ratio is None:
            ratio = FUTURES_MAP[ticker]["default_ratio"]
        return convert_profile_to_futures(profile, ratio)

    async def _route_http_async(
        self,
        method: str,
        path: str,
        qs: Dict[str, List[str]],
        body: bytes,
    ) -> tuple[int, Dict[str, Any]]:
        """Run provider network I/O off the event loop; keep SQLite access serialized."""
        if method == "GET" and path == "/api/v1/analytics/chart":
            ticker = qs.get("ticker", ["NVDA"])[0]
            chart = self.store.get_price_with_flow_markers(ticker)
            if self.yf_provider:
                try:
                    real = await asyncio.to_thread(
                        self.yf_provider.fetch_candles,
                        chart["ticker"],
                    )
                    if real and real.get("candles"):
                        chart["candles"] = real["candles"]
                        chart["spot"] = real["spot"]
                except Exception:
                    logger.exception("yfinance candle request failed for chart ticker=%s", chart["ticker"])
            return 200, chart

        futures_ticker: Optional[str] = None
        use_futures = False
        if method == "GET" and path == "/api/v1/gex/profile":
            futures_ticker = qs.get("ticker", ["NVDA"])[0].upper()
            use_futures = qs.get(
                "futures",
                ["1" if futures_ticker in ("GLD", "IAU") else "0"],
            )[0] != "0"
        elif method == "GET" and path == "/api/v1/gex/gold":
            futures_ticker = qs.get("ticker", ["GLD"])[0].upper()
            use_futures = qs.get("futures", ["1"])[0] != "0"

        if use_futures and futures_ticker in FUTURES_MAP:
            try:
                futures_ratio = await asyncio.to_thread(
                    self._gex_yf_provider.fetch_futures_ratio,
                    futures_ticker,
                )
            except Exception:
                logger.exception("futures ratio lookup failed for ticker=%s", futures_ticker)
                futures_ratio = FUTURES_MAP[futures_ticker]["default_ratio"]
            return self._route_http(
                method,
                path,
                qs,
                body,
                futures_ratio=futures_ratio,
            )

        return self._route_http(method, path, qs, body)

    def _route_http(
        self,
        method: str,
        path: str,
        qs: Dict[str, List[str]],
        body: bytes,
        *,
        futures_ratio: Optional[float] = None,
    ) -> tuple[int, Dict[str, Any]]:
        if method == "GET" and path == "/health":
            stats = self.store.get_flow_stats()
            age_sec = round(max(0.0, (int(time.time() * 1000) - self.last_feed_ts_ms) / 1000.0), 2)
            return 200, {
                "status": "ok",
                "feed_mode": self.feed_mode,
                "feed_is_fallback": self.feed_is_fallback,
                "feed_stale": age_sec > 15.0,
                "feed_age_sec": age_sec,
                "feed_latency_ms": self.feed_latency_ms,
                "feed_errors": self.feed_errors,
                "yfinance_fallbacks": self.yfinance_fallbacks,
                "yfinance_snapshot_polls": self.yfinance_snapshot_polls,
                "yfinance_snapshots_saved": self.yfinance_snapshots_saved,
                "yfinance_snapshot_errors": self.yfinance_snapshot_errors,
                "last_yfinance_snapshot_ms": self.last_yfinance_snapshot_ms,
                "last_yfinance_snapshot_ticker": self.last_yfinance_snapshot_ticker,
                "last_yfinance_snapshot_id": self.last_yfinance_snapshot_id,
                "last_feed_ts_ms": self.last_feed_ts_ms,
                "sqlite_journal_mode": getattr(self.store, "journal_mode", "unknown"),
                "db": self.store.db_path,
                "ws_clients": len(self.clients),
                "event_loop_lag_ms": self.event_loop_lag_ms,
                "event_loop_lag_max_ms": round(self.event_loop_lag_max_ms, 2),
                "http_routes_total": self.http_routes_total,
                "http_slow_routes_total": self.http_slow_routes_total,
                "http_last_route_duration_ms": self.http_last_route_duration_ms,
                "http_max_route_duration_ms": self.http_max_route_duration_ms,
                "total_prints": stats["print_count"],
            }

        if method == "GET" and path in {
            "/api/v1/market/realized-volatility",
            "/api/v1/options/iv-rv",
            "/api/v1/options/iv-realized-outcomes",
            "/api/v1/options/iv-realized-evaluation",
        }:
            ticker_value = qs.get("ticker", ["NVDA"])[0]
            ticker = ticker_value.strip().upper() if isinstance(ticker_value, str) else ""
            if not ticker:
                return 400, {"error": "ticker must not be empty"}

            provider_value = qs.get("provider", [None])[0]
            provider = None
            if provider_value is not None:
                if not isinstance(provider_value, str) or not provider_value.strip():
                    return 400, {"error": "provider must not be empty"}
                provider = provider_value.strip()

            try:
                price_limit = int(qs.get("price_limit", ["1000"])[0])
                annualization = float(qs.get("annualization_factor", ["252"])[0])
                windows_value = qs.get("windows", [None])[0]
                windows = (
                    DEFAULT_WINDOWS
                    if windows_value is None
                    else tuple(int(value.strip()) for value in windows_value.split(",") if value.strip())
                )
                snapshot_limit = int(qs.get("limit", ["50"])[0])
                risk_free_rate = float(qs.get("r", ["0.045"])[0])
                dividend_yield = float(qs.get("q", ["0.0"])[0])
                max_relative_spread = float(qs.get("max_relative_spread", ["0.50"])[0])
                reference_dte = int(qs.get("reference_dte", ["30"])[0])
                max_reference_dte_distance = int(
                    qs.get("max_reference_dte_distance", ["15"])[0]
                )
                min_history_observations = int(
                    qs.get("min_history_observations", ["20"])[0]
                )
            except (TypeError, ValueError, OverflowError):
                return 400, {
                    "error": "price_limit, annualization_factor, windows, snapshot limit, rates, spread, and tenor parameters must be valid numeric values",
                    "ticker": ticker,
                }

            if not 2 <= price_limit <= 10000:
                return 400, {"error": "price_limit must be an integer between 2 and 10000"}
            if (
                path == "/api/v1/options/iv-realized-evaluation"
                and annualization != 252.0
            ):
                return 400, {
                    "error": "iv-realized-evaluation uses fixed 252-session annualization"
                }

            include_inference = False
            include_models = False
            min_inference_samples = 30
            model_history_limit = 2000
            min_model_training_observations = 252
            min_garch_observations = DEFAULT_GARCH_MIN_OBSERVATIONS
            min_gjr_garch_observations = DEFAULT_GJR_GARCH_MIN_OBSERVATIONS
            if path == "/api/v1/options/iv-realized-evaluation":
                include_value = qs.get("include_inference", ["false"])[0]
                if not isinstance(include_value, str) or include_value.strip().lower() not in {
                    "true", "false", "1", "0"
                }:
                    return 400, {"error": "include_inference must be true or false"}
                include_inference = include_value.strip().lower() in {"true", "1"}
                model_value = qs.get("include_models", ["false"])[0]
                if not isinstance(model_value, str) or model_value.strip().lower() not in {
                    "true", "false", "1", "0"
                }:
                    return 400, {"error": "include_models must be true or false"}
                include_models = model_value.strip().lower() in {"true", "1"}
                if include_inference:
                    try:
                        min_inference_samples = int(qs.get("min_inference_samples", ["30"])[0])
                    except (TypeError, ValueError, OverflowError):
                        return 400, {
                            "error": "min_inference_samples must be an integer between 30 and 500"
                        }
                    if not 30 <= min_inference_samples <= 500:
                        return 400, {
                            "error": "min_inference_samples must be an integer between 30 and 500"
                        }
                if include_models:
                    try:
                        model_history_limit = int(qs.get("model_history_limit", ["2000"])[0])
                        min_model_training_observations = int(
                            qs.get("min_model_training_observations", ["252"])[0]
                        )
                        min_garch_observations = int(
                            qs.get("min_garch_observations", [str(DEFAULT_GARCH_MIN_OBSERVATIONS)])[0]
                        )
                        min_gjr_garch_observations = int(
                            qs.get(
                                "min_gjr_garch_observations",
                                [str(DEFAULT_GJR_GARCH_MIN_OBSERVATIONS)],
                            )[0]
                        )
                    except (TypeError, ValueError, OverflowError):
                        return 400, {
                            "error": "model_history_limit must be 252..10000, min_model_training_observations must be 252..5000, min_garch_observations must be 500..1000, and min_gjr_garch_observations must be 500..1000"
                        }
                    if not 252 <= model_history_limit <= 10000:
                        return 400, {
                            "error": "model_history_limit must be an integer between 252 and 10000"
                        }
                    if not 252 <= min_model_training_observations <= 5000:
                        return 400, {
                            "error": "min_model_training_observations must be an integer between 252 and 5000"
                        }
                    if not DEFAULT_GARCH_MIN_OBSERVATIONS <= min_garch_observations <= DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS:
                        return 400, {
                            "error": "min_garch_observations must be an integer between 500 and 1000"
                        }
                    if not DEFAULT_GJR_GARCH_MIN_OBSERVATIONS <= min_gjr_garch_observations <= DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS:
                        return 400, {
                            "error": "min_gjr_garch_observations must be an integer between 500 and 1000"
                        }
            if path != "/api/v1/market/realized-volatility":
                if not 1 <= snapshot_limit <= 200:
                    return 400, {"error": "limit must be an integer between 1 and 200"}
                if not 1 <= reference_dte <= 720:
                    return 400, {"error": "reference_dte must be between 1 and 720"}
                if not 0 <= max_reference_dte_distance <= 365:
                    return 400, {"error": "max_reference_dte_distance must be between 0 and 365"}
                if not 2 <= min_history_observations <= 500:
                    return 400, {"error": "min_history_observations must be between 2 and 500"}
                if not 0.0 <= max_relative_spread <= 5.0:
                    return 400, {"error": "max_relative_spread must be between 0 and 5"}

            try:
                price_providers = self.store.list_market_price_providers(ticker)
                if path == "/api/v1/market/realized-volatility":
                    available_providers = price_providers
                    option_providers = []
                else:
                    snapshot_headers = self.store.list_option_chain_snapshots(
                        ticker=ticker, limit=200
                    )
                    option_providers = sorted({
                        item.get("provider") for item in snapshot_headers
                        if isinstance(item.get("provider"), str) and item.get("provider")
                    })
                    if provider is None and (
                        len(price_providers) > 1 or len(option_providers) > 1
                    ):
                        return 400, {
                            "error": "Multiple providers are present in the selected price or option history; specify provider to keep observations isolated",
                            "ticker": ticker,
                            "available_price_providers": price_providers,
                            "available_option_providers": option_providers,
                        }
                    available_providers = sorted(set(price_providers) | set(option_providers))

                if provider is None:
                    if len(available_providers) > 1:
                        return 400, {
                            "error": "Price and option observations do not resolve to one provider; specify provider",
                            "ticker": ticker,
                            "available_providers": available_providers,
                        }
                    if not available_providers:
                        return 404, {
                            "error": "No persisted daily price bars are available",
                            "ticker": ticker,
                        }
                    selected_provider = available_providers[0]
                else:
                    selected_provider = provider

                if selected_provider not in price_providers:
                    return 404, {
                        "error": "No persisted daily price bars are available for this ticker and provider",
                        "ticker": ticker,
                        "provider": selected_provider,
                    }
                bars = self.store.list_market_price_bars(
                    ticker,
                    provider=selected_provider,
                    limit=price_limit,
                )
                if path == "/api/v1/market/realized-volatility":
                    realized = build_realized_volatility(
                        bars,
                        ticker=ticker,
                        provider=selected_provider,
                        windows=windows,
                        annualization_factor=annualization,
                    )
                    return 200, realized

                if selected_provider not in option_providers:
                    return 404, {
                        "error": "No persisted option-chain snapshots are available for the selected provider",
                        "ticker": ticker,
                        "provider": selected_provider,
                    }
                snapshots = self.store.list_option_chain_snapshots(
                    ticker=ticker,
                    provider=selected_provider,
                    limit=snapshot_limit,
                )
                if not snapshots:
                    return 404, {
                        "error": "No persisted option-chain snapshots are available for this ticker and provider",
                        "ticker": ticker,
                        "provider": selected_provider,
                    }
                iv_history = build_historical_volatility_intelligence(
                    snapshots,
                    ticker=ticker,
                    provider=selected_provider,
                    risk_free_rate=risk_free_rate,
                    dividend_yield=dividend_yield,
                    reference_dte=reference_dte,
                    max_reference_dte_distance=max_reference_dte_distance,
                    min_history_observations=min_history_observations,
                    max_relative_spread=max_relative_spread,
                )
                if path == "/api/v1/options/iv-rv":
                    latest_reference = iv_history.get("latest", {}).get("reference") or {}
                    observed_dte = latest_reference.get("observed_dte")
                    comparison_windows = set(windows)
                    if isinstance(observed_dte, int) and not isinstance(observed_dte, bool) and observed_dte > 0:
                        comparison_windows.add(max(2, round(observed_dte * 252.0 / 365.0)))
                    realized = build_realized_volatility(
                        bars,
                        ticker=ticker,
                        provider=selected_provider,
                        windows=tuple(sorted(comparison_windows)),
                        annualization_factor=annualization,
                    )
                    comparison = build_iv_rv_comparison(iv_history, realized)
                    comparison["realized_volatility_detail"] = realized
                    comparison["iv_history_observation_count"] = iv_history["observation_count"]
                    return 200, comparison
                forward_outcomes = build_iv_realized_outcomes(iv_history, bars)
                if path == "/api/v1/options/iv-realized-outcomes":
                    return 200, forward_outcomes

                trailing_baselines = build_trailing_volatility_baselines(
                    iv_history,
                    bars,
                    annualization_factor=252.0,
                )
                evaluation = build_iv_realized_evaluation(
                    forward_outcomes,
                    trailing_baselines,
                )
                evaluation["forward_outcomes"] = forward_outcomes
                evaluation["trailing_baselines"] = trailing_baselines
                model_context = None
                if include_models:
                    model_snapshots = self.store.list_option_chain_snapshots_by_forward_anchor(
                        ticker=ticker,
                        provider=selected_provider,
                        limit=model_history_limit,
                        reference_dte=reference_dte,
                        max_reference_dte_distance=max_reference_dte_distance,
                    )
                    model_iv_history = build_historical_volatility_intelligence(
                        model_snapshots,
                        ticker=ticker,
                        provider=selected_provider,
                        risk_free_rate=risk_free_rate,
                        dividend_yield=dividend_yield,
                        reference_dte=reference_dte,
                        max_reference_dte_distance=max_reference_dte_distance,
                        min_history_observations=min_history_observations,
                        max_relative_spread=max_relative_spread,
                    )
                    model_forward_outcomes = build_iv_realized_outcomes(model_iv_history, bars)
                    model_trailing_baselines = build_trailing_volatility_baselines(
                        model_iv_history,
                        bars,
                        annualization_factor=252.0,
                    )
                    model_forecasts = build_walk_forward_volatility_models(
                        model_forward_outcomes,
                        bars,
                        minimum_training_observations=min_model_training_observations,
                        minimum_garch_observations=min_garch_observations,
                        minimum_gjr_garch_observations=min_gjr_garch_observations,
                        annualization_factor=252.0,
                    )
                    model_evaluation = build_model_forecast_evaluation(
                        model_forward_outcomes,
                        model_trailing_baselines,
                        model_forecasts,
                    )
                    evaluation["model_forecasts"] = model_forecasts
                    evaluation["model_evaluation"] = model_evaluation
                    evaluation["model_history"] = {
                        "requested_forward_anchor_limit": model_history_limit,
                        "loaded_anchor_sample_count": len(model_snapshots),
                        "anchor_sampling": "latest option snapshot per persisted provider daily-bar forward anchor and mapped reference-tenor horizon; one latest unanchored snapshot may be retained per horizon for current pending forecasts",
                        "iv_observation_count": model_iv_history.get("observation_count", 0),
                        "minimum_training_observations": min_model_training_observations,
                        "minimum_garch_observations": min_garch_observations,
                        "maximum_garch_estimation_observations": DEFAULT_GARCH_MAX_ESTIMATION_OBSERVATIONS,
                        "minimum_gjr_garch_observations": min_gjr_garch_observations,
                        "maximum_gjr_garch_estimation_observations": DEFAULT_GJR_GARCH_MAX_ESTIMATION_OBSERVATIONS,
                        "training_labels_require_completed_forward_outcomes": True,
                    }
                    model_context = (
                        model_forward_outcomes,
                        model_trailing_baselines,
                        model_forecasts,
                    )
                if include_inference:
                    if model_context is not None:
                        inference_outcomes, inference_baselines, inference_models = model_context
                    else:
                        inference_outcomes, inference_baselines, inference_models = (
                            forward_outcomes,
                            trailing_baselines,
                            None,
                        )
                    evaluation["statistical_inference"] = build_statistical_volatility_inference(
                        inference_outcomes,
                        inference_baselines,
                        bars,
                        min_sample_size=min_inference_samples,
                        model_forecasts=inference_models,
                    )
                return 200, evaluation
            except (TypeError, ValueError) as exc:
                return 400, {"error": str(exc), "ticker": ticker, "provider": provider}

        if method == "GET" and path == "/api/v1/options/volatility-surface":
            ticker_value = qs.get("ticker", ["NVDA"])[0]
            ticker = ticker_value.strip().upper() if isinstance(ticker_value, str) else ""
            if not ticker:
                return 400, {"error": "ticker must not be empty"}

            try:
                risk_free_rate = float(qs.get("r", ["0.045"])[0])
                dividend_yield = float(qs.get("q", ["0.0"])[0])
                max_age_seconds = int(qs.get("max_age_seconds", ["300"])[0])
                max_relative_spread = float(qs.get("max_relative_spread", ["0.50"])[0])
            except (TypeError, ValueError, OverflowError):
                return 400, {
                    "error": "r, q, max_age_seconds, and max_relative_spread must be valid numeric values"
                }

            snapshots = self.store.list_option_chain_snapshots(ticker=ticker, limit=1)
            if not snapshots:
                return 404, {
                    "error": "No persisted option-chain snapshot is available",
                    "ticker": ticker,
                }

            if not 1 <= max_age_seconds <= 86400:
                return 400, {"error": "max_age_seconds must be between 1 and 86400"}

            snapshot = snapshots[0]
            freshness = classify_snapshot_freshness(
                snapshot,
                fresh_max_age_seconds=min(60, max_age_seconds),
                cached_max_age_seconds=max_age_seconds,
            )
            if freshness["status"] in {"stale", "unavailable"}:
                return 503, {
                    "error": "Latest option-chain snapshot is stale or unavailable",
                    "ticker": ticker,
                    "snapshot_id": snapshot.get("snapshot_id"),
                    "freshness": freshness,
                }

            try:
                surface = build_implied_volatility_surface(
                    snapshot,
                    risk_free_rate=risk_free_rate,
                    dividend_yield=dividend_yield,
                    now_ms=int(time.time() * 1000),
                    max_age_seconds=max_age_seconds,
                    max_relative_spread=max_relative_spread,
                )
            except (TypeError, ValueError) as exc:
                message = str(exc)
                if "older than max_age_seconds" in message:
                    status_code = 503
                elif any(
                    field in message
                    for field in ("risk_free_rate", "dividend_yield", "max_age_seconds", "max_relative_spread", "now_ms")
                ):
                    status_code = 400
                else:
                    status_code = 422
                return status_code, {
                    "error": message,
                    "ticker": ticker,
                    "snapshot_id": snapshot.get("snapshot_id"),
                    "freshness": freshness,
                }

            surface["freshness"] = freshness
            surface["static_arbitrage_diagnostics"] = analyze_surface_static_arbitrage(surface)
            return 200, surface

        if method == "GET" and path == "/api/v1/options/quality":
            ticker = (qs.get("ticker", ["NVDA"])[0] or "NVDA").strip().upper()
            snapshots = self.store.list_option_chain_snapshots(ticker=ticker, limit=1)
            snapshot = snapshots[0] if snapshots else None
            return 200, {
                "ticker": ticker,
                "snapshot_id": snapshot.get("snapshot_id") if snapshot else None,
                "freshness": classify_snapshot_freshness(snapshot),
                "quality": summarize_snapshot_quality(snapshot),
            }

        if method == "GET" and path == "/api/v1/options/snapshots/compare":
            ticker = (qs.get("ticker", ["NVDA"])[0] or "NVDA").strip().upper()
            snapshots = self.store.list_option_chain_snapshots(ticker=ticker, limit=2)
            if len(snapshots) < 2:
                return 404, {
                    "error": "At least two persisted snapshots are required for comparison",
                    "ticker": ticker,
                    "available_snapshots": len(snapshots),
                }
            try:
                comparison = compare_option_chain_snapshots(snapshots[1], snapshots[0])
            except ValueError as exc:
                return 400, {"error": str(exc), "ticker": ticker}
            return 200, comparison

        if method == "GET" and path == "/api/v1/options/contracts/history":
            ticker_value = qs.get("ticker", ["NVDA"])[0]
            ticker = ticker_value.strip().upper() if isinstance(ticker_value, str) else ""
            contract_value = qs.get("contract_id", [""])[0]
            contract_id = contract_value.strip() if isinstance(contract_value, str) else ""
            if not ticker:
                return 400, {"error": "ticker must not be empty"}
            if not contract_id:
                return 400, {"error": "contract_id is required"}

            provider_value = qs.get("provider", [None])[0]
            provider = None
            if provider_value is not None:
                if not isinstance(provider_value, str) or not provider_value.strip():
                    return 400, {"error": "provider must not be empty"}
                provider = provider_value.strip()

            try:
                limit = int(qs.get("limit", ["50"])[0])
            except (TypeError, ValueError):
                return 400, {"error": "limit must be an integer between 1 and 100"}
            if not 1 <= limit <= 100:
                return 400, {"error": "limit must be an integer between 1 and 100"}

            try:
                observations = self.store.list_option_contract_history(
                    ticker=ticker,
                    contract_id=contract_id,
                    limit=limit,
                    provider=provider,
                )
                history = build_option_contract_history(observations)
            except (TypeError, ValueError) as exc:
                return 400, {"error": str(exc), "ticker": ticker, "contract_id": contract_id}

            if history is None:
                return 404, {
                    "error": "No persisted history found for this option contract",
                    "ticker": ticker,
                    "contract_id": contract_id,
                }
            return 200, history

        if method == "GET" and path in {
            "/api/v1/options/volatility-surface/history",
            "/api/v1/options/volatility-regime",
            "/api/v1/options/volatility-changes",
        }:
            ticker_value = qs.get("ticker", ["NVDA"])[0]
            ticker = ticker_value.strip().upper() if isinstance(ticker_value, str) else ""
            if not ticker:
                return 400, {"error": "ticker must not be empty"}

            provider_value = qs.get("provider", [None])[0]
            provider = None
            if provider_value is not None:
                if not isinstance(provider_value, str) or not provider_value.strip():
                    return 400, {"error": "provider must not be empty"}
                provider = provider_value.strip()

            try:
                limit = int(qs.get("limit", ["50"])[0])
                risk_free_rate = float(qs.get("r", ["0.045"])[0])
                dividend_yield = float(qs.get("q", ["0.0"])[0])
                max_relative_spread = float(qs.get("max_relative_spread", ["0.50"])[0])
                reference_dte = int(qs.get("reference_dte", ["30"])[0])
                max_reference_dte_distance = int(
                    qs.get("max_reference_dte_distance", ["15"])[0]
                )
                min_history_observations = int(
                    qs.get("min_history_observations", ["20"])[0]
                )
                iv_change_threshold = float(qs.get("iv_change_threshold", ["0.01"])[0])
            except (TypeError, ValueError, OverflowError):
                return 400, {
                    "error": "limit, r, q, max_relative_spread, reference DTE, history minimum, and IV change threshold must be valid numeric values",
                    "ticker": ticker,
                }

            if not 1 <= limit <= 200:
                return 400, {"error": "limit must be an integer between 1 and 200"}
            if path == "/api/v1/options/volatility-changes":
                contract_value = qs.get("contract_id", [""])[0]
                contract_id = contract_value.strip() if isinstance(contract_value, str) else ""
                if not contract_id:
                    return 400, {
                        "error": "contract_id is required for contract-level volatility changes",
                        "ticker": ticker,
                    }

            snapshots = self.store.list_option_chain_snapshots(
                ticker=ticker,
                limit=limit,
                provider=provider,
            )
            if not snapshots:
                return 404, {
                    "error": "No persisted option-chain snapshots are available for this ticker and provider",
                    "ticker": ticker,
                    "provider": provider,
                }

            available_providers = sorted({
                item.get("provider") for item in snapshots
                if isinstance(item.get("provider"), str) and item.get("provider")
            })
            if not available_providers:
                return 400, {
                    "error": "Selected snapshots do not contain a usable provider identity",
                    "ticker": ticker,
                }
            if provider is None and len(available_providers) > 1:
                return 400, {
                    "error": "Multiple providers are present in the selected history; specify provider to keep observations isolated",
                    "ticker": ticker,
                    "available_providers": available_providers,
                }

            if path == "/api/v1/options/volatility-changes":
                try:
                    contract_history = build_contract_iv_history(
                        snapshots,
                        contract_id,
                        ticker=ticker,
                        provider=provider or available_providers[0],
                        risk_free_rate=risk_free_rate,
                        dividend_yield=dividend_yield,
                        max_relative_spread=max_relative_spread,
                    )
                except LookupError as exc:
                    return 404, {"error": str(exc), "ticker": ticker, "contract_id": contract_id}
                except (TypeError, ValueError) as exc:
                    return 400, {"error": str(exc), "ticker": ticker, "contract_id": contract_id}
                return 200, contract_history

            try:
                history = build_historical_volatility_intelligence(
                    snapshots,
                    ticker=ticker,
                    provider=provider or available_providers[0],
                    risk_free_rate=risk_free_rate,
                    dividend_yield=dividend_yield,
                    reference_dte=reference_dte,
                    max_reference_dte_distance=max_reference_dte_distance,
                    min_history_observations=min_history_observations,
                    max_relative_spread=max_relative_spread,
                    iv_change_threshold=iv_change_threshold,
                )
            except (TypeError, ValueError) as exc:
                return 400, {"error": str(exc), "ticker": ticker}

            if path == "/api/v1/options/volatility-surface/history":
                return 200, history

            latest = history["latest"]
            return 200, {
                "schema_version": 1,
                "status": (
                    "available"
                    if latest.get("reference") is not None
                    and latest.get("reference", {}).get("atm_iv") is not None
                    else "insufficient_data"
                ),
                "ticker": history["ticker"],
                "provider": history["provider"],
                "latest_snapshot_id": latest["snapshot_id"],
                "latest_received_timestamp_ms": latest["received_timestamp_ms"],
                "reference_tenor": history["reference_tenor"],
                "reference": latest.get("reference"),
                "regime": latest.get("regime"),
                "historical_observation_count": history["observation_count"],
                "valid_reference_observation_count": history["valid_reference_observation_count"],
                "min_history_observations": history["min_history_observations"],
                "interpretation_warning": history["interpretation_warning"],
            }

        if method == "GET" and path == "/api/v1/options/snapshots":
            snapshot_id = qs.get("snapshot_id", [""])[0].strip()
            if snapshot_id:
                snapshot = self.store.get_option_chain_snapshot(snapshot_id)
                if snapshot is None:
                    return 404, {"error": "Option-chain snapshot not found"}
                return 200, {"snapshot": snapshot}

            ticker = qs.get("ticker", [None])[0]
            try:
                limit = int(qs.get("limit", ["5"])[0])
            except (TypeError, ValueError):
                return 400, {"error": "limit must be an integer between 1 and 20"}
            if not 1 <= limit <= 20:
                return 400, {"error": "limit must be an integer between 1 and 20"}
            if ticker is not None and not ticker.strip():
                return 400, {"error": "ticker must not be empty"}
            items = self.store.list_option_chain_snapshots(ticker=ticker, limit=limit)
            return 200, {"items": items, "count": len(items)}

        if method == "GET" and path == "/api/v1/flow/recent":
            rows = self.store.query_flow(
                ticker=qs.get("ticker", [None])[0],
                cp=qs.get("cp", ["ALL"])[0],
                side=qs.get("side", ["ALL"])[0],
                trade_type=qs.get("trade_type", ["ALL"])[0],
                min_prem=float(qs.get("min_prem", [0])[0]),
                min_vol_oi=float(qs.get("min_vol_oi", [0])[0]),
                limit=int(qs.get("limit", [100])[0]),
            )
            return 200, {"items": rows, "count": len(rows)}



        if method == "GET" and path == "/api/v1/analytics/chart":
            tk = qs.get("ticker", ["NVDA"])[0]
            chart = self.store.get_price_with_flow_markers(tk)
            return 200, chart


        if method == "GET" and path == "/api/v1/gex/profile":
            tk = qs.get("ticker", ["NVDA"])[0].upper()
            dte_scope = qs.get("dte", ["ALL"])[0]
            strikes_lim = int(qs.get("strikes", [25])[0])
            src = qs.get("source", [""])[0].lower()
            conv = qs.get("convention", ["standard"])[0].lower()
            if conv not in ("standard", "inverse"):
                conv = "standard"
            r_rate = float(qs.get("r", ["0.045"])[0])
            q_yield = float(qs.get("q", ["0.0"])[0])
            use_futures = qs.get("futures", ["1" if tk in ("GLD", "IAU") else "0"])[0] != "0"
            if src == "yfinance" or self.feed_mode == "yfinance":
                status, yf_prof = self._persisted_yfinance_gex_profile(
                    tk, dte_scope, strikes_lim, r_rate, q_yield, conv
                )
                if status != 200:
                    return status, yf_prof
                if use_futures:
                    yf_prof = self._convert_persisted_profile_to_futures(yf_prof, tk, ratio=futures_ratio)
                return 200, yf_prof
            prof = self.store.get_gex_profile(
                tk, dte_scope=dte_scope, strike_limit=strikes_lim, risk_free_rate=r_rate, div_yield=q_yield, dealer_convention=conv
            )
            if use_futures and tk in FUTURES_MAP:
                ratio = futures_ratio if futures_ratio is not None else FUTURES_MAP[tk]["default_ratio"]
                prof = convert_profile_to_futures(prof, ratio)
            return 200, prof

        if method == "GET" and path == "/api/v1/gex/snapshots":
            tk = qs.get("ticker", ["NVDA"])[0].upper()
            lim = int(qs.get("limit", [30])[0])
            return 200, {"ticker": tk, "snapshots": self.store.list_gex_snapshots(tk, limit=lim)}

        if method == "POST" and path == "/api/v1/gex/snapshots":
            data = json.loads(body.decode("utf-8") or "{}")
            tk = (data.get("ticker") or "NVDA").strip().upper()
            dte_scope = (data.get("dte") or "ALL").strip().upper()
            prof = self.store.get_gex_profile(tk, dte_scope=dte_scope)
            sid = self.store.record_gex_snapshot(prof)
            return 201, {"id": sid, "ticker": tk, "snapshots": self.store.list_gex_snapshots(tk, limit=30)}

        if method == "GET" and path == "/api/v1/gex/gold":
            tk = qs.get("ticker", ["GLD"])[0].upper()
            dte_scope = qs.get("dte", ["ALL"])[0]
            strikes_lim = int(qs.get("strikes", [25])[0])
            use_futures = qs.get("futures", ["1"])[0] != "0"
            status, yf_prof = self._persisted_yfinance_gex_profile(
                tk, dte_scope, strikes_lim, 0.045, 0.0, "standard"
            )
            if status != 200:
                return status, yf_prof
            if use_futures:
                yf_prof = self._convert_persisted_profile_to_futures(yf_prof, tk, ratio=futures_ratio)
            return 200, yf_prof

        if method == "POST" and path == "/api/v1/gex/ask":
            data = json.loads(body.decode("utf-8") or "{}")
            question = (data.get("question") or "").strip()
            if not question:
                return 400, {"error": "Question is required"}
            tk = (data.get("ticker") or "NVDA").strip().upper()
            dte_scope = (data.get("dte") or "ALL").strip().upper()
            return 200, answer_gex_question(self.store, question, ticker=tk, dte_scope=dte_scope)

        if method == "GET" and path == "/api/v1/analytics":
            tk = qs.get("ticker", [None])[0]
            return 200, self.store.get_ticker_analytics(tk)

        if method == "GET" and path == "/api/v1/flow/repeats":
            tk = qs.get("ticker", [None])[0]
            lim = int(qs.get("limit", [15])[0])
            items = self.store.get_repeat_hitters(ticker=tk, limit=lim)
            return 200, {"items": items, "count": len(items)}

        if method == "GET" and path == "/api/v1/flow/stats":
            return 200, self.store.get_flow_stats()

        # Persistent Watchlist endpoints
        if method == "GET" and path == "/api/v1/watchlists":
            tickers = self.store.get_user_watchlist_tickers(DEFAULT_USER_ID)
            return 200, {"tickers": tickers}

        if method == "POST" and path == "/api/v1/watchlists/items":
            data = json.loads(body.decode("utf-8") or "{}")
            tickers = self.store.add_watchlist_ticker(data.get("ticker", ""), DEFAULT_USER_ID)
            return 200, {"tickers": tickers}

        if method == "DELETE" and path == "/api/v1/watchlists/items":
            tk = qs.get("ticker", [""])[0]
            tickers = self.store.remove_watchlist_ticker(tk, DEFAULT_USER_ID)
            return 200, {"tickers": tickers}

        if method == "POST" and path == "/api/v1/watchlists":
            data = json.loads(body.decode("utf-8") or "{}")
            uid = data.get("user_id") or DEFAULT_USER_ID
            wid = self.store.create_watchlist(uid, data.get("name", "Default"), data.get("tickers", []))
            return 201, {"watchlist_id": wid, "user_id": uid, "tickers": self.store.get_watchlist_tickers(wid)}

        # Persistent Saved Presets endpoints
        if method == "GET" and path == "/api/v1/presets":
            return 200, {"presets": self.store.list_presets(DEFAULT_USER_ID)}

        if method == "POST" and path == "/api/v1/presets":
            data = json.loads(body.decode("utf-8") or "{}")
            name = (data.get("name") or "").strip()
            flt = data.get("filter") or {}
            if not name:
                return 400, {"error": "Preset name is required"}
            pid = self.store.save_preset(DEFAULT_USER_ID, name, flt)
            return 201, {"id": pid, "presets": self.store.list_presets(DEFAULT_USER_ID)}

        if method == "DELETE" and path == "/api/v1/presets":
            pid = qs.get("id", [""])[0]
            self.store.delete_preset(pid, DEFAULT_USER_ID)
            return 200, {"presets": self.store.list_presets(DEFAULT_USER_ID)}


        # Alert Rules & Deliveries endpoints
        if method == "GET" and path == "/api/v1/alerts/regime-status":
            return 200, {"regimes": self.alerts.get_regime_states()}

        if method == "GET" and path == "/api/v1/alerts":
            return 200, {
                "rules": self.store.list_alert_rules(DEFAULT_USER_ID),
                "deliveries": self.store.list_recent_alerts(limit=40),
            }

        if method == "POST" and path == "/api/v1/alerts":
            data = json.loads(body.decode("utf-8") or "{}")
            name = (data.get("name") or "").strip()
            if not name:
                return 400, {"error": "Alert name is required"}
            rid = self.store.create_alert_rule(
                DEFAULT_USER_ID,
                name,
                data.get("filter") or {},
                channels=data.get("channels") or ["push"],
                webhook_url=data.get("webhook_url") or None,
            )
            return 201, {
                "id": rid,
                "rules": self.store.list_alert_rules(DEFAULT_USER_ID),
            }

        if method == "PATCH" and path == "/api/v1/alerts":
            data = json.loads(body.decode("utf-8") or "{}")
            self.store.toggle_alert_rule(data.get("id", ""), bool(data.get("is_active", True)), DEFAULT_USER_ID)
            return 200, {"rules": self.store.list_alert_rules(DEFAULT_USER_ID)}

        if method == "DELETE" and path == "/api/v1/alerts":
            rid = qs.get("id", [""])[0]
            self.store.delete_alert_rule(rid, DEFAULT_USER_ID)
            return 200, {"rules": self.store.list_alert_rules(DEFAULT_USER_ID)}


        # Trade Journal & Performance endpoints
        if method == "GET" and path == "/api/v1/journal":
            return 200, {
                "entries": self.store.list_journal_entries(DEFAULT_USER_ID),
                "stats": self.store.get_journal_stats(DEFAULT_USER_ID),
            }

        if method == "POST" and path == "/api/v1/journal":
            data = json.loads(body.decode("utf-8") or "{}")
            tk = (data.get("ticker") or "").strip()
            lbl = (data.get("contract_label") or "").strip()
            if not tk or not lbl:
                return 400, {"error": "ticker and contract_label are required"}
            jid = self.store.create_journal_entry(
                ticker=tk,
                contract_label=lbl,
                direction=data.get("direction", "LONG"),
                qty=int(data.get("qty", 1)),
                entry_price=float(data.get("entry_price", 0.0)),
                setup_tag=data.get("setup_tag", "Flow Follow"),
                notes=data.get("notes", ""),
                flow_id=data.get("flow_id"),
                user_id=DEFAULT_USER_ID,
            )
            return 201, {
                "id": jid,
                "entries": self.store.list_journal_entries(DEFAULT_USER_ID),
                "stats": self.store.get_journal_stats(DEFAULT_USER_ID),
            }

        if method == "PATCH" and path == "/api/v1/journal":
            data = json.loads(body.decode("utf-8") or "{}")
            ok = self.store.close_journal_entry(data.get("id", ""), float(data.get("exit_price", 0.0)), DEFAULT_USER_ID)
            if not ok:
                return 404, {"error": "Journal entry not found"}
            return 200, {
                "entries": self.store.list_journal_entries(DEFAULT_USER_ID),
                "stats": self.store.get_journal_stats(DEFAULT_USER_ID),
            }

        if method == "DELETE" and path == "/api/v1/journal":
            jid = qs.get("id", [""])[0]
            self.store.delete_journal_entry(jid, DEFAULT_USER_ID)
            return 200, {
                "entries": self.store.list_journal_entries(DEFAULT_USER_ID),
                "stats": self.store.get_journal_stats(DEFAULT_USER_ID),
            }


        if method == "GET" and path == "/api/v1/darkpool/recent":
            rows = self.store.query_dark_pool_prints(
                ticker=qs.get("ticker", [None])[0],
                min_notional=float(qs.get("min_notional", [0])[0]),
                limit=int(qs.get("limit", [80])[0]),
            )
            return 200, {"items": rows, "count": len(rows)}


        # Customizable Workspace Layouts endpoints
        if method == "GET" and path == "/api/v1/layouts":
            return 200, {"layouts": self.store.list_layouts(DEFAULT_USER_ID)}

        if method == "POST" and path == "/api/v1/layouts":
            data = json.loads(body.decode("utf-8") or "{}")
            name = (data.get("name") or "").strip()
            if not name:
                return 400, {"error": "Layout name is required"}
            lid = self.store.save_layout(name, data.get("layout") or {}, DEFAULT_USER_ID)
            return 201, {"id": lid, "layouts": self.store.list_layouts(DEFAULT_USER_ID)}

        if method == "DELETE" and path == "/api/v1/layouts":
            lid = qs.get("id", [""])[0]
            self.store.delete_layout(lid, DEFAULT_USER_ID)
            return 200, {"layouts": self.store.list_layouts(DEFAULT_USER_ID)}

        return 404, {"error": "Not found"}

    async def _handle_ws(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, headers: Dict[str, str]) -> None:
        key = headers.get("sec-websocket-key", "")
        if not key or headers.get("sec-websocket-version") != "13":
            writer.write(
                b"HTTP/1.1 400 Bad Request\r\n"
                b"Connection: close\r\n"
                b"Content-Length: 0\r\n\r\n"
            )
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                pass
            writer.close()
            return

        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("utf-8")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("utf-8")
        writer.write(handshake)
        await writer.drain()

        client = WSClient(writer=writer, handler_task=asyncio.current_task())
        self.clients.add(client)
        fragment_opcode: Optional[int] = None
        fragment_payload = bytearray()

        try:
            snapshot = self.store.query_flow(limit=60)
            await client.send_json({"type": "snapshot", "items": snapshot})
            dp_snapshot = self.store.query_dark_pool_prints(limit=40)
            await client.send_json({"type": "dp_snapshot", "items": dp_snapshot})

            last_ping_at = time.monotonic()
            while self._running and not client.closed:
                now = time.monotonic()
                if client.pending_ping is None:
                    until_ping = WS_HEARTBEAT_INTERVAL_SECONDS - (now - last_ping_at)
                    read_timeout = max(0.01, until_ping)
                else:
                    until_pong_timeout = (
                        WS_HEARTBEAT_TIMEOUT_SECONDS - (now - client.pending_ping_at)
                    )
                    if until_pong_timeout <= 0:
                        logger.debug("WebSocket heartbeat timed out")
                        break
                    read_timeout = until_pong_timeout

                try:
                    frame = await asyncio.wait_for(
                        read_ws_frame(reader),
                        timeout=read_timeout,
                    )
                except asyncio.TimeoutError:
                    if client.pending_ping is not None:
                        logger.debug("WebSocket client did not answer heartbeat ping")
                        break
                    ping_payload = uuid.uuid4().bytes[:8]
                    await client.send_control(0x9, ping_payload)
                    client.pending_ping = ping_payload
                    client.pending_ping_at = time.monotonic()
                    continue

                if frame is None:
                    break

                if frame.opcode == 0x8:
                    await client.close(code=1000, reason="client closed")
                    break
                if frame.opcode == 0x9:
                    await client.send_control(0xA, frame.payload)
                    continue
                if frame.opcode == 0xA:
                    if client.pending_ping == frame.payload:
                        client.pending_ping = None
                        client.pending_ping_at = 0.0
                        last_ping_at = time.monotonic()
                    continue

                if frame.opcode == 0x0:
                    if fragment_opcode is None:
                        raise WSProtocolError(1002, "Unexpected WebSocket continuation frame")
                    fragment_payload.extend(frame.payload)
                    if len(fragment_payload) > WS_MAX_MESSAGE_BYTES:
                        raise WSProtocolError(1009, "WebSocket message exceeds the configured size limit")
                    if not frame.fin:
                        continue
                    message_opcode = fragment_opcode
                    message_payload = bytes(fragment_payload)
                    fragment_opcode = None
                    fragment_payload.clear()
                else:
                    if fragment_opcode is not None:
                        raise WSProtocolError(1002, "New data frame received before fragmented message ended")
                    if frame.fin:
                        message_opcode = frame.opcode
                        message_payload = frame.payload
                    else:
                        fragment_opcode = frame.opcode
                        fragment_payload.extend(frame.payload)
                        continue

                if message_opcode == 0x2:
                    await client.close(code=1003, reason="binary messages are not supported")
                    break
                if message_opcode != 0x1:
                    raise WSProtocolError(1002, "Invalid WebSocket data frame")

                try:
                    msg_text = message_payload.decode("utf-8")
                except UnicodeDecodeError:
                    await client.close(code=1007, reason="invalid UTF-8 message")
                    break

                try:
                    cmd = json.loads(msg_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue

                action = cmd.get("action")
                if action == "set_filter":
                    flt = cmd.get("filter") or {}
                    if not isinstance(flt, dict):
                        continue
                    flt = dict(flt)
                    if flt.get("watchlistOnly"):
                        flt["watchlistTickers"] = self.store.get_user_watchlist_tickers(DEFAULT_USER_ID)
                    client.filter_cfg = flt
                    await client.send_json({"type": "filter_ack", "filter": client.filter_cfg})

                    # Re-send filtered snapshot from SQLite so historical rows match server-side filter.
                    recent = self.store.query_flow(limit=250)
                    filtered_snap = [f for f in recent if matches_client_filter(f, client.filter_cfg)][:80]
                    await client.send_json({"type": "snapshot", "items": filtered_snap})
                elif action == "pause":
                    client.paused = True
                    await client.send_json({"type": "paused", "paused": True})
                elif action == "resume":
                    client.paused = False
                    flushed = client.queued[:]
                    client.queued.clear()
                    await client.send_json({"type": "resumed", "queued_count": len(flushed), "items": flushed})
                elif action == "start_replay":
                    if client.replay_task and not client.replay_task.done():
                        client.replay_task.cancel()
                        try:
                            await client.replay_task
                        except asyncio.CancelledError:
                            pass
                    speed = float(cmd.get("speed", 2.0) or 2.0)
                    ticker = cmd.get("ticker")
                    limit = int(cmd.get("limit", 80) or 80)
                    client.replay_task = asyncio.create_task(self._run_replay(client, ticker, speed, limit))
                elif action == "stop_replay":
                    if client.replay_task and not client.replay_task.done():
                        client.replay_task.cancel()
                        try:
                            await client.replay_task
                        except asyncio.CancelledError:
                            pass
                    client.replay_task = None
                    snap = self.store.query_flow(limit=60)
                    filtered_snap = [f for f in snap if matches_client_filter(f, client.filter_cfg)]
                    await client.send_json({"type": "replay_stopped", "items": filtered_snap})
        except WSProtocolError as exc:
            logger.debug("Closing WebSocket client after protocol error: %s", exc)
            await client.close(code=exc.close_code, reason=str(exc))
        except (ConnectionError, OSError, asyncio.TimeoutError):
            logger.debug("WebSocket client disconnected or stopped reading")
        except Exception:
            logger.exception("Unexpected WebSocket session error")
            await client.close(code=1011, reason="internal server error")
        finally:
            await self._drop_ws_client(client, code=1001, reason="connection closed")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Local REST + WebSocket Flow Server")
    parser.add_argument("--db", default="data/dev_flow.db", help="SQLite DB path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tick-ms", type=int, default=750)
    parser.add_argument("--feed", choices=["synthetic", "yfinance"], default="synthetic", help="Data feed source")
    args = parser.parse_args()

    srv = FlowServer(db_path=args.db, host=args.host, port=args.port, tick_ms=args.tick_ms, feed_mode=args.feed)
    port = await srv.start()
    print(f"FlowServer listening on http://{args.host}:{port} (WS: ws://{args.host}:{port}/ws/flow) | DB: {args.db} | Feed: {args.feed}")
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        await srv.stop()


if __name__ == "__main__":
    asyncio.run(main())
