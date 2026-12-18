import asyncio
import base64
import json
import os
import struct
import time
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone

from services.api.server import FlowServer
from packages.quant.bsm import price_option


def encode_client_ws_text(text: str) -> bytes:
    data = text.encode("utf-8")
    mask = os.urandom(4)
    n = len(data)
    if n < 126:
        hdr = struct.pack("!BB", 0x81, 0x80 | n)
    else:
        hdr = struct.pack("!BBH", 0x81, 0x80 | 126, n)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return hdr + mask + masked


async def read_server_ws_text(reader: asyncio.StreamReader) -> dict:
    hdr = await reader.readexactly(2)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    payload = await reader.readexactly(length)
    return json.loads(payload.decode("utf-8"))


class TestFlowServer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.srv = FlowServer(db_path=":memory:", host="127.0.0.1", port=0, tick_ms=50)
        self.port = await self.srv.start()
        await asyncio.sleep(0.18)  # allow a few synthetic OPRA clusters to persist

    async def asyncTearDown(self):
        await self.srv.stop()

    async def test_rest_health_recent_and_stats(self):
        def fetch_json(path):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, health = await asyncio.to_thread(fetch_json, "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertGreater(health["total_prints"], 0)

        status, recent = await asyncio.to_thread(fetch_json, "/api/v1/flow/recent?limit=10")
        self.assertEqual(status, 200)
        self.assertGreater(len(recent["items"]), 0)

        status, stats = await asyncio.to_thread(fetch_json, "/api/v1/flow/stats")
        self.assertEqual(status, 200)
        self.assertGreater(stats["print_count"], 0)

    async def test_websocket_snapshot_filter_and_pause_resume(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            "GET /ws/flow HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("utf-8")
        writer.write(req)
        await writer.drain()

        handshake = await reader.readuntil(b"\r\n\r\n")
        self.assertIn(b"101 Switching Protocols", handshake)

        snap = await read_server_ws_text(reader)
        self.assertEqual(snap["type"], "snapshot")
        self.assertGreater(len(snap["items"]), 0)

        # Send server-side filter + pause
        writer.write(encode_client_ws_text(json.dumps({"action": "set_filter", "filter": {"minPrem": 1}})))
        writer.write(encode_client_ws_text(json.dumps({"action": "pause"})))
        await writer.drain()

        got_ack = False
        got_paused = False
        for _ in range(10):
            msg = await asyncio.wait_for(read_server_ws_text(reader), timeout=2.0)
            if msg["type"] == "filter_ack":
                got_ack = True
            elif msg["type"] == "paused":
                got_paused = True
                break
        self.assertTrue(got_ack and got_paused)

        await asyncio.sleep(0.12)
        writer.write(encode_client_ws_text(json.dumps({"action": "resume"})))
        await writer.drain()
        resumed = None
        for _ in range(10):
            msg = await asyncio.wait_for(read_server_ws_text(reader), timeout=2.0)
            if msg["type"] == "resumed":
                resumed = msg
                break
        self.assertIsNotNone(resumed)
        self.assertEqual(resumed["type"], "resumed")
        self.assertGreaterEqual(resumed["queued_count"], 1)

        writer.close()


    async def test_watchlists_presets_and_root_html(self):
        def req_json(path, method="GET", body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data else {}
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if resp.headers.get("Content-Type", "").startswith("application/json") else raw)

        status, html = await asyncio.to_thread(req_json, "/")
        self.assertEqual(status, 200)
        self.assertIn("FLOW", html)

        status, wl = await asyncio.to_thread(req_json, "/api/v1/watchlists/items", "POST", {"ticker": "AMD"})
        self.assertEqual(status, 200)
        self.assertIn("AMD", wl["tickers"])

        status, wl = await asyncio.to_thread(req_json, "/api/v1/watchlists/items?ticker=AMD", "DELETE")
        self.assertEqual(status, 200)
        self.assertNotIn("AMD", wl["tickers"])

        status, pr = await asyncio.to_thread(req_json, "/api/v1/presets", "POST", {"name": "Whales", "filter": {"minPrem": 250000}})
        self.assertEqual(status, 201)
        self.assertEqual(len(pr["presets"]), 1)
        pid = pr["id"]

        status, pr2 = await asyncio.to_thread(req_json, f"/api/v1/presets?id={pid}", "DELETE")
        self.assertEqual(status, 200)
        self.assertEqual(len(pr2["presets"]), 0)


    async def test_analytics_endpoint(self):
        def fetch_analytics():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/analytics?ticker=ALL") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(fetch_analytics)
        self.assertEqual(status, 200)
        self.assertIn("net_flow_series", data)
        self.assertIn("gex_by_strike", data)
        self.assertIn("sector_flow", data)


    async def test_export_csv_and_json(self):
        def fetch_raw(path):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")

        st_csv, ct_csv, body_csv = await asyncio.to_thread(fetch_raw, "/api/v1/flow/export?format=csv")
        self.assertEqual(st_csv, 200)
        self.assertIn("text/csv", ct_csv)
        self.assertIn("flow_id,ts_ms,ticker", body_csv)

        st_json, ct_json, body_json = await asyncio.to_thread(fetch_raw, "/api/v1/flow/export?format=json")
        self.assertEqual(st_json, 200)
        self.assertIn("application/json", ct_json)
        self.assertGreater(json.loads(body_json)["count"], 0)


    async def test_analytics_chart_endpoint(self):
        def fetch_chart():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/analytics/chart?ticker=NVDA") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(fetch_chart)
        self.assertEqual(status, 200)
        self.assertEqual(data["ticker"], "NVDA")
        self.assertEqual(len(data["candles"]), 40)


    async def test_journal_endpoints(self):
        def req_json(path, method="GET", body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data else {}
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st, created = await asyncio.to_thread(req_json, "/api/v1/journal", "POST", {
            "ticker": "NVDA", "contract_label": "140C 12/18", "direction": "LONG", "qty": 1, "entry_price": 4.0
        })
        self.assertEqual(st, 201)
        jid = created["id"]

        st, closed = await asyncio.to_thread(req_json, "/api/v1/journal", "PATCH", {"id": jid, "exit_price": 5.25})
        self.assertEqual(st, 200)
        self.assertEqual(closed["stats"]["total_pnl"], 125.0)


    async def test_darkpool_endpoint(self):
        def fetch_dp():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/darkpool/recent?limit=20") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(fetch_dp)
        self.assertEqual(status, 200)
        self.assertIn("items", data)


    async def test_layouts_endpoints(self):
        def req_json(path, method="GET", body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data else {}
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st, created = await asyncio.to_thread(req_json, "/api/v1/layouts", "POST", {
            "name": "Scalp Desk", "layout": {"panels": [{"type": "tape", "span": 1}]}
        })
        self.assertEqual(st, 201)
        self.assertEqual(len(created["layouts"]), 1)
        lid = created["id"]

        st, after_del = await asyncio.to_thread(req_json, f"/api/v1/layouts?id={lid}", "DELETE")
        self.assertEqual(st, 200)
        self.assertEqual(len(after_del["layouts"]), 0)


    async def test_gex_profile_endpoint(self):
        def fetch_gex():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/gex/profile?ticker=NVDA&dte=ALL&strikes=15") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(fetch_gex)
        self.assertEqual(status, 200)
        self.assertEqual(data["ticker"], "NVDA")
        self.assertIn("call_walls", data)
        self.assertIn("put_walls", data)
        self.assertIn("surface", data)


    async def test_gex_ask_endpoint(self):
        def post_ask():
            data = json.dumps({
                "question": "What happens if NVDA tests $145 before close?",
                "ticker": "NVDA",
                "dte": "ALL",
            }).encode("utf-8")
            r = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/v1/gex/ask",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(post_ask)
        self.assertEqual(status, 200)
        self.assertEqual(data["ticker"], "NVDA")
        self.assertIn("$145.00", data["answer"])
        self.assertIn("metrics", data)


    async def test_gold_gex_endpoint(self):
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=10)).strftime("%Y-%m-%d")
        snapshot = self._make_option_chain_snapshot(
            ticker="GLD",
            snapshot_id=f"yfinance:GLD:{int(time.time() * 1000)}:gold-test",
            received_timestamp_ms=int(time.time() * 1000),
            underlying={"spot": 244.5, "source_timestamp_ms": None},
            contracts=[
                {
                    "contract_id": "GLD-C-245",
                    "expiry": expiry,
                    "strike": 245.0,
                    "cp": "CALL",
                    "bid": 3.1,
                    "ask": 3.3,
                    "last_price": 3.2,
                    "volume": 900,
                    "open_interest": 4500,
                    "implied_volatility": 0.19,
                },
                {
                    "contract_id": "GLD-P-240",
                    "expiry": expiry,
                    "strike": 240.0,
                    "cp": "PUT",
                    "bid": 1.9,
                    "ask": 2.1,
                    "last_price": 2.0,
                    "volume": 750,
                    "open_interest": 3800,
                    "implied_volatility": 0.21,
                },
            ],
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        class DeterministicFuturesRatio:
            @staticmethod
            def fetch_futures_ratio(ticker):
                return 10.86

        self.srv._gex_yf_provider = DeterministicFuturesRatio()

        def fetch_gold():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/gex/gold?ticker=GLD&dte=ALL&strikes=15") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, data = await asyncio.to_thread(fetch_gold)
        self.assertEqual(status, 200)
        self.assertEqual(data["ticker"], "GLD")
        self.assertIn("net_gamma", data)
        self.assertIn("net_dex", data)
        self.assertGreater(len(data["ladder"]), 0)
        self.assertIn("call_delta", data["ladder"][0])
        self.assertIn("call_gamma", data["ladder"][0])
        self.assertTrue(data["futures_converted"])
        self.assertEqual(data["futures_symbol"], "GC=F")
        self.assertGreater(data["spot"], 1000.0)


    async def test_spy_qqq_futures_and_regime_status(self):
        class DeterministicFuturesRatio:
            ratios = {"SPY": 10.02, "QQQ": 41.25}

            def fetch_futures_ratio(self, ticker):
                return self.ratios[ticker]

        # Keep this integration test deterministic and independent of Yahoo availability.
        self.srv._gex_yf_provider = DeterministicFuturesRatio()

        def fetch(path):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st1, spy_fut = await asyncio.to_thread(fetch, "/api/v1/gex/profile?ticker=SPY&futures=1")
        self.assertEqual(st1, 200)
        self.assertTrue(spy_fut["futures_converted"])
        self.assertEqual(spy_fut["futures_symbol"], "ES=F")
        self.assertGreater(spy_fut["spot"], 3000.0)

        st2, qqq_fut = await asyncio.to_thread(fetch, "/api/v1/gex/profile?ticker=QQQ&futures=1")
        self.assertEqual(st2, 200)
        self.assertTrue(qqq_fut["futures_converted"])
        self.assertEqual(qqq_fut["futures_symbol"], "NQ=F")
        self.assertGreater(qqq_fut["spot"], 10000.0)

        st3, reg = await asyncio.to_thread(fetch, "/api/v1/alerts/regime-status")
        self.assertEqual(st3, 200)
        self.assertIn("regimes", reg)


    async def test_gex_snapshots_endpoint(self):
        def req_json(path, method="GET", body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data else {}
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st1, created = await asyncio.to_thread(req_json, "/api/v1/gex/snapshots", "POST", {"ticker": "NVDA", "dte": "ALL"})
        self.assertEqual(st1, 201)
        self.assertGreaterEqual(len(created["snapshots"]), 1)

        st2, fetched = await asyncio.to_thread(req_json, "/api/v1/gex/snapshots?ticker=NVDA&limit=10")
        self.assertEqual(st2, 200)
        self.assertGreaterEqual(len(fetched["snapshots"]), 1)
        self.assertIn("profile", fetched["snapshots"][0])


    async def test_flow_repeats_endpoint(self):
        def fetch():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/flow/repeats?limit=10") as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st, data = await asyncio.to_thread(fetch)
        self.assertEqual(st, 200)
        self.assertIn("items", data)


    async def test_health_observability_and_alert_secret_masking(self):
        def req_json(path, method="GET", body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data else {}
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st, h = await asyncio.to_thread(req_json, "/health")
        self.assertEqual(st, 200)
        self.assertIn("sqlite_journal_mode", h)
        self.assertIn("feed_latency_ms", h)
        self.assertIn("feed_errors", h)
        self.assertIn("feed_stale", h)
        self.assertIn("yfinance_snapshot_polls", h)
        self.assertIn("yfinance_snapshots_saved", h)
        self.assertIn("yfinance_snapshot_errors", h)

        await asyncio.to_thread(req_json, "/api/v1/alerts", "POST", {
            "name": "Webhook Test", "filter": {"minPrem": 50000},
            "channels": ["webhook"], "webhook_url": "https://discord.com/api/webhooks/111/mysecret4321"
        })
        st_a, alerts = await asyncio.to_thread(req_json, "/api/v1/alerts")
        self.assertEqual(st_a, 200)
        rule = alerts["rules"][0]
        self.assertTrue(rule["webhook_configured"])
        self.assertNotIn("mysecret4321", rule["webhook_url"])
        self.assertIn("4321", rule["webhook_url"])

        st_g, gex_inv = await asyncio.to_thread(req_json, "/api/v1/gex/profile?ticker=NVDA&convention=inverse")
        self.assertEqual(st_g, 200)
        self.assertEqual(gex_inv["methodology"]["dealer_convention"], "inverse")


    @staticmethod
    def _make_option_chain_snapshot(
        ticker="NVDA",
        snapshot_id=None,
        received_timestamp_ms=1000,
        contracts=None,
        underlying=None,
    ):
        return {
            "provider": "yfinance",
            "record_type": "option_chain_snapshot",
            "source_timestamp_ms": None,
            "received_timestamp_ms": received_timestamp_ms,
            "snapshot_id": snapshot_id or f"yfinance:{ticker}:{received_timestamp_ms}:test",
            "ticker": ticker,
            "expirations": ["2026-12-25"],
            "contracts": list(contracts or []),
            "underlying": underlying,
            "is_synthetic": False,
            "quality_flags": [],
        }

    async def test_yfinance_snapshot_ingestion_persists_without_flow_events(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")

        class StubProvider:
            tickers = ["NVDA"]

            def __init__(self, snapshot):
                self.snapshot = snapshot
                self.calls = []

            def fetch_option_chain_snapshot(self, ticker):
                self.calls.append(ticker)
                return self.snapshot

        snapshot = self._make_option_chain_snapshot()
        provider = StubProvider(snapshot)
        probe.yf_provider = provider
        try:
            first = await probe._ingest_yfinance_snapshot_once()
            second = await probe._ingest_yfinance_snapshot_once()

            self.assertEqual(first, snapshot)
            self.assertEqual(second, snapshot)
            self.assertEqual(provider.calls, ["NVDA", "NVDA"])
            self.assertEqual(probe.yfinance_snapshot_polls, 2)
            self.assertEqual(probe.yfinance_snapshots_saved, 1)
            self.assertEqual(probe.yfinance_snapshot_errors, 0)
            self.assertEqual(probe.last_yfinance_snapshot_ticker, "NVDA")
            self.assertEqual(probe.last_yfinance_snapshot_id, snapshot["snapshot_id"])
            self.assertEqual(
                probe.store.get_option_chain_snapshot(snapshot["snapshot_id"]),
                snapshot,
            )
            self.assertEqual(probe.store.query_flow(limit=10), [])
        finally:
            probe.store.close()

    async def test_yfinance_snapshot_ingestion_rotates_tickers(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")

        class StubProvider:
            tickers = ["NVDA", "SPY"]

            def __init__(self):
                self.calls = []

            def fetch_option_chain_snapshot(self, ticker):
                self.calls.append(ticker)
                return TestFlowServer._make_option_chain_snapshot(
                    ticker=ticker,
                    snapshot_id=f"yfinance:{ticker}:1000:test",
                )

        provider = StubProvider()
        probe.yf_provider = provider
        try:
            await probe._ingest_yfinance_snapshot_once()
            await probe._ingest_yfinance_snapshot_once()

            self.assertEqual(provider.calls, ["NVDA", "SPY"])
            self.assertEqual(probe.yfinance_snapshots_saved, 2)
            self.assertEqual(
                len(probe.store.list_option_chain_snapshots(limit=10)),
                2,
            )
        finally:
            probe.store.close()

    async def test_yfinance_feed_loop_keeps_execution_stream_marked_as_fallback(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")
        snapshot = self._make_option_chain_snapshot()

        class StubProvider:
            tickers = ["NVDA"]

            def fetch_option_chain_snapshot(self, ticker):
                return snapshot

        probe.yf_provider = StubProvider()
        probe._generate_one_cluster = lambda: []
        probe._running = True
        task = asyncio.create_task(probe._synthetic_feed_loop())
        try:
            for _ in range(100):
                if probe.yfinance_snapshots_saved:
                    break
                await asyncio.sleep(0.01)

            self.assertEqual(probe.yfinance_snapshots_saved, 1)
            self.assertEqual(probe.yfinance_fallbacks, 1)
            self.assertTrue(probe.feed_is_fallback)
            self.assertEqual(probe.store.query_flow(limit=10), [])
        finally:
            probe._running = False
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            probe.store.close()

    async def test_yfinance_snapshot_ingestion_records_provider_errors(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")

        class FailingProvider:
            tickers = ["NVDA"]

            def fetch_option_chain_snapshot(self, ticker):
                raise RuntimeError("provider unavailable")

        probe.yf_provider = FailingProvider()
        try:
            result = await probe._ingest_yfinance_snapshot_once()

            self.assertIsNone(result)
            self.assertEqual(probe.yfinance_snapshot_errors, 1)
            self.assertEqual(probe.yfinance_snapshots_saved, 0)
            self.assertEqual(probe.store.list_option_chain_snapshots(limit=10), [])
        finally:
            probe.store.close()

    async def test_option_chain_snapshot_rest_endpoint(self):
        snapshot = self._make_option_chain_snapshot()
        other = self._make_option_chain_snapshot(
            ticker="SPY",
            snapshot_id="yfinance:SPY:1000:test",
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)
        self.srv.store.insert_option_chain_snapshot(other)

        status, listing = self.srv._route_http(
            "GET",
            "/api/v1/options/snapshots",
            {"ticker": ["NVDA"], "limit": ["5"]},
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["items"][0]["snapshot_id"], snapshot["snapshot_id"])

        status, fetched = self.srv._route_http(
            "GET",
            "/api/v1/options/snapshots",
            {"snapshot_id": [snapshot["snapshot_id"]]},
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(fetched["snapshot"], snapshot)

        status, invalid = self.srv._route_http(
            "GET",
            "/api/v1/options/snapshots",
            {"limit": ["not-an-integer"]},
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("error", invalid)

        status, missing = self.srv._route_http(
            "GET",
            "/api/v1/options/snapshots",
            {"snapshot_id": ["unknown"]},
            b"",
        )
        self.assertEqual(status, 404)
        self.assertIn("error", missing)



    async def test_implied_volatility_surface_endpoint_uses_midpoint_quotes(self):
        now_ms = int(time.time() * 1000)
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=28)).isoformat()
        midpoint = price_option(
            138.4, 138.0, 28 / 365.0, 0.28, "CALL", 0.045, 0.0
        )
        snapshot = self._make_option_chain_snapshot(
            ticker="NVDA",
            received_timestamp_ms=now_ms,
            contracts=[{
                "contract_id": "NVDA-C-138",
                "expiry": expiry,
                "dte": 28,
                "strike": 138.0,
                "cp": "CALL",
                "bid": midpoint * 0.99,
                "ask": midpoint * 1.01,
                "last_price": midpoint,
                "last_trade_timestamp_ms": now_ms - 60_000,
                "volume": 100,
                "open_interest": 500,
                "implied_volatility": 0.32,
            }],
            underlying={"spot": 138.4, "source_timestamp_ms": now_ms - 30_000},
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        status, surface = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface",
            {"ticker": ["NVDA"], "r": ["0.045"], "q": ["0.0"]},
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(surface["status"], "available")
        self.assertEqual(surface["snapshot_id"], snapshot["snapshot_id"])
        self.assertEqual(surface["summary"]["included_contract_count"], 1)
        self.assertAlmostEqual(surface["points"][0]["midpoint_iv"], 0.28, places=5)
        self.assertAlmostEqual(surface["points"][0]["vendor_iv"], 0.32, places=8)
        self.assertFalse(surface["source_quote_timestamp_available"])
        self.assertEqual(surface["freshness"]["status"], "fresh")

    async def test_surface_endpoint_attaches_static_arbitrage_diagnostics(self):
        now_ms = int(time.time() * 1000)
        spot = 138.4
        contracts = []
        for days in (28, 56):
            expiry = (datetime.now(timezone.utc).date() + timedelta(days=days)).isoformat()
            for strike in (spot * 0.95, spot, spot * 1.05):
                for cp in ("CALL", "PUT"):
                    midpoint = price_option(
                        spot, strike, days / 365.0, 0.25, cp, 0.045, 0.0
                    )
                    contracts.append({
                        "contract_id": f"NVDA:{expiry}:{strike:.4f}:{cp}",
                        "expiry": expiry,
                        "dte": days,
                        "strike": strike,
                        "cp": cp,
                        "bid": midpoint * 0.995,
                        "ask": midpoint * 1.005,
                        "last_price": midpoint,
                        "last_trade_timestamp_ms": now_ms - 30_000,
                        "volume": 100,
                        "open_interest": 500,
                        "implied_volatility": 0.25,
                    })
        snapshot = self._make_option_chain_snapshot(
            ticker="NVDA",
            received_timestamp_ms=now_ms,
            contracts=contracts,
            underlying={"spot": spot, "source_timestamp_ms": now_ms - 20_000},
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        status, surface = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface",
            {"ticker": ["NVDA"], "r": ["0.045"], "q": ["0.0"]},
            b"",
        )

        self.assertEqual(status, 200)
        diagnostics = surface["static_arbitrage_diagnostics"]
        self.assertEqual(diagnostics["status"], "pass")
        self.assertFalse(diagnostics["interpolation_used"])
        self.assertFalse(diagnostics["surface_modified"])
        self.assertEqual(
            diagnostics["checks"]["call_price_monotonicity"]["violation_count"], 0
        )
        self.assertEqual(
            diagnostics["checks"]["butterfly_convexity"]["violation_count"], 0
        )
        self.assertEqual(
            diagnostics["checks"]["put_call_parity"]["violation_count"], 0
        )
        self.assertEqual(
            diagnostics["checks"]["calendar_total_variance"]["violation_count"], 0
        )

    async def test_implied_volatility_surface_endpoint_honors_custom_snapshot_age(self):
        now_ms = int(time.time() * 1000)
        snapshot = self._make_option_chain_snapshot(
            ticker="NVDA",
            received_timestamp_ms=now_ms - 400_000,
            contracts=[],
            underlying={"spot": 138.4, "source_timestamp_ms": None},
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface",
            {"ticker": ["NVDA"], "max_age_seconds": ["600"]},
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(result["freshness"]["status"], "cached")
        self.assertEqual(result["status"], "unavailable")
        self.assertAlmostEqual(result["snapshot_age_seconds"], 400.0, places=1)

    async def test_implied_volatility_surface_endpoint_rejects_stale_snapshot(self):
        now_ms = int(time.time() * 1000)
        snapshot = self._make_option_chain_snapshot(
            ticker="NVDA",
            received_timestamp_ms=now_ms - 301_000,
            contracts=[],
            underlying={"spot": 138.4, "source_timestamp_ms": None},
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface",
            {"ticker": ["NVDA"]},
            b"",
        )

        self.assertEqual(status, 503)
        self.assertIn("stale", result["error"])

    async def test_implied_volatility_surface_endpoint_validates_query_parameters(self):
        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface",
            {"ticker": ["NVDA"], "r": ["not-a-number"]},
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("numeric", result["error"])

    def _make_historical_iv_snapshots(self, *, count=3, provider="yfinance"):
        now_ms = int(time.time() * 1000)
        today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
        expiry = (today + timedelta(days=62)).isoformat()
        snapshots = []
        for index, volatility in enumerate((0.24, 0.26, 0.29)[:count]):
            received_ms = now_ms - (count - index - 1) * 86_400_000
            dte = (datetime.fromisoformat(expiry).date() - datetime.fromtimestamp(
                received_ms / 1000.0, tz=timezone.utc
            ).date()).days
            contracts = []
            for strike in (90.0, 100.0, 110.0):
                for cp in ("CALL", "PUT"):
                    midpoint = price_option(
                        100.0, strike, dte / 365.0, volatility, cp, 0.045, 0.0
                    )
                    contracts.append({
                        "contract_id": f"NVDA:{expiry}:{strike}:{cp}",
                        "expiry": expiry,
                        "dte": dte,
                        "strike": strike,
                        "cp": cp,
                        "bid": max(0.001, midpoint - 0.01),
                        "ask": midpoint + 0.01,
                        "last_price": midpoint,
                        "last_trade_timestamp_ms": received_ms - 30_000,
                        "volume": 100,
                        "open_interest": 500,
                        "implied_volatility": volatility + 0.02,
                    })
            snapshot = self._make_option_chain_snapshot(
                ticker="NVDA",
                snapshot_id=f"{provider}:NVDA:history:{index}:{received_ms}",
                received_timestamp_ms=received_ms,
                contracts=contracts,
                underlying={"spot": 100.0, "source_timestamp_ms": received_ms - 20_000},
            )
            snapshot["provider"] = provider
            snapshot["expirations"] = [expiry]
            snapshots.append(snapshot)
        return snapshots

    async def test_historical_volatility_surface_history_uses_snapshot_receive_dates(self):
        snapshots = self._make_historical_iv_snapshots()
        for snapshot in reversed(snapshots):
            self.srv.store.insert_option_chain_snapshot(snapshot)

        status, history = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface/history",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "limit": ["10"],
                "reference_dte": ["60"],
                "max_reference_dte_distance": ["5"],
                "min_history_observations": ["2"],
            },
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(history["observation_count"], 3)
        self.assertEqual(history["provider"], "yfinance")
        self.assertEqual(
            [item["snapshot_id"] for item in history["observations"]],
            [item["snapshot_id"] for item in snapshots],
        )
        self.assertEqual(
            [item["reference"]["observed_dte"] for item in history["observations"]],
            [64, 63, 62],
        )
        self.assertEqual(history["latest"]["reference"]["historical_percentile"], 100.0)
        self.assertEqual(history["latest"]["regime"]["volatility"], "elevated_volatility")

    async def test_volatility_regime_endpoint_reports_descriptive_current_regime(self):
        snapshots = self._make_historical_iv_snapshots()
        for snapshot in snapshots:
            self.srv.store.insert_option_chain_snapshot(snapshot)

        status, regime = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-regime",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "limit": ["10"],
                "reference_dte": ["60"],
                "max_reference_dte_distance": ["5"],
                "min_history_observations": ["2"],
            },
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(regime["latest_snapshot_id"], snapshots[-1]["snapshot_id"])
        self.assertEqual(regime["regime"]["iv_trend"], "rising")
        self.assertEqual(regime["regime"]["volatility"], "elevated_volatility")
        self.assertEqual(regime["reference"]["historical_percentile"], 100.0)

    async def test_contract_volatility_changes_endpoint_tracks_same_contract(self):
        snapshots = self._make_historical_iv_snapshots()
        for snapshot in snapshots:
            self.srv.store.insert_option_chain_snapshot(snapshot)
        contract_id = snapshots[0]["contracts"][2]["contract_id"]

        status, changes = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-changes",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "contract_id": [contract_id],
                "limit": ["10"],
            },
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(changes["contract_id"], contract_id)
        self.assertEqual(changes["included_observation_count"], 3)
        self.assertEqual(len(changes["changes"]), 2)
        self.assertAlmostEqual(changes["changes"][-1]["midpoint_iv_change"], 0.03, places=5)

    async def test_historical_volatility_api_requires_provider_when_sources_are_mixed(self):
        yahoo_snapshot = self._make_historical_iv_snapshots(count=1)[0]
        other_snapshot = self._make_historical_iv_snapshots(count=1, provider="other")[0]
        other_snapshot["snapshot_id"] = "other:NVDA:separate-history"
        other_snapshot["received_timestamp_ms"] += 1
        self.srv.store.insert_option_chain_snapshot(yahoo_snapshot)
        self.srv.store.insert_option_chain_snapshot(other_snapshot)

        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/volatility-surface/history",
            {"ticker": ["NVDA"], "limit": ["10"]},
            b"",
        )

        self.assertEqual(status, 400)
        self.assertIn("specify provider", result["error"])
        self.assertEqual(set(result["available_providers"]), {"yfinance", "other"})

    def _make_daily_price_bars(self, *, ticker="NVDA", provider="yfinance", count=70):
        now_ms = int(time.time() * 1000)
        start_ms = now_ms - count * 86_400_000
        bars = []
        previous = 100.0
        for index in range(count):
            close = 100.0 + index * 0.12 + (index % 4) * 0.08
            opening = previous
            bars.append({
                "provider": provider,
                "ticker": ticker,
                "interval": "1d",
                "timestamp_ms": start_ms + index * 86_400_000,
                "received_timestamp_ms": start_ms + (index + 1) * 86_400_000,
                "open": opening,
                "high": max(opening, close) * 1.01,
                "low": min(opening, close) * 0.99,
                "close": close,
                "volume": 1000 + index,
                "adjustment_basis": "auto_adjusted",
            })
            previous = close
        return bars

    async def test_realized_volatility_endpoint_uses_persisted_provider_bars(self):
        bars = self._make_daily_price_bars(count=12)
        self.srv.store.upsert_market_price_bars(bars)
        status, result = self.srv._route_http(
            "GET",
            "/api/v1/market/realized-volatility",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "windows": ["5,10"],
                "price_limit": ["100"],
            },
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["provider"], "yfinance")
        self.assertEqual(result["adjustment_basis"], "auto_adjusted")
        self.assertEqual(result["windows"][0]["close_to_close"]["status"], "available")
        self.assertEqual(result["windows"][1]["close_to_close"]["status"], "available")

    async def test_realized_volatility_endpoint_requires_provider_when_price_sources_are_mixed(self):
        yahoo = self._make_daily_price_bars(provider="yfinance", count=5)
        other = self._make_daily_price_bars(provider="other", count=5)
        self.srv.store.upsert_market_price_bars(yahoo)
        self.srv.store.upsert_market_price_bars(other)
        status, result = self.srv._route_http(
            "GET",
            "/api/v1/market/realized-volatility",
            {"ticker": ["NVDA"]},
            b"",
        )
        self.assertEqual(status, 400)
        self.assertIn("provider", result["error"])

    async def test_iv_rv_endpoint_matches_the_observed_option_tenor(self):
        for snapshot in self._make_historical_iv_snapshots(count=3):
            self.srv.store.insert_option_chain_snapshot(snapshot)
        self.srv.store.upsert_market_price_bars(self._make_daily_price_bars(count=70))

        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/iv-rv",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "limit": ["10"],
                "reference_dte": ["60"],
                "max_reference_dte_distance": ["5"],
                "min_history_observations": ["2"],
                "price_limit": ["100"],
            },
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["horizon"]["observed_option_dte"], 62)
        self.assertEqual(result["horizon"]["mapped_trading_sessions"], 43)
        self.assertIsNotNone(result["iv_minus_trailing_rv"])
        self.assertEqual(result["realized_volatility"]["window_sessions"], 43)

    async def test_iv_realized_outcomes_leave_unmatured_windows_pending(self):
        for snapshot in self._make_historical_iv_snapshots(count=3):
            self.srv.store.insert_option_chain_snapshot(snapshot)
        self.srv.store.upsert_market_price_bars(self._make_daily_price_bars(count=70))

        status, result = self.srv._route_http(
            "GET",
            "/api/v1/options/iv-realized-outcomes",
            {
                "ticker": ["NVDA"],
                "provider": ["yfinance"],
                "limit": ["10"],
                "reference_dte": ["60"],
                "max_reference_dte_distance": ["5"],
                "min_history_observations": ["2"],
                "price_limit": ["100"],
            },
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["matured_count"], 0)
        self.assertGreater(result["pending_count"], 0)
        self.assertTrue(all(item["status"] == "pending" for item in result["outcomes"]))

    async def test_option_chain_quality_endpoint_reports_missing_fields_and_freshness(self):
        now_ms = int(time.time() * 1000)
        contracts = [
            {
                "contract_id": "NVDA-C-140",
                "expiry": "2027-01-15",
                "strike": 140.0,
                "cp": "CALL",
                "bid": 4.0,
                "ask": 4.2,
                "last_price": 4.1,
                "volume": 100,
                "open_interest": 500,
                "implied_volatility": 0.30,
            },
            {
                "contract_id": "NVDA-P-135",
                "expiry": "2027-01-15",
                "strike": 135.0,
                "cp": "PUT",
                "bid": None,
                "ask": 3.0,
                "last_price": None,
                "volume": None,
                "open_interest": None,
                "implied_volatility": None,
            },
        ]
        snapshot = self._make_option_chain_snapshot(
            received_timestamp_ms=now_ms,
            contracts=contracts,
            underlying={"spot": 138.4, "source_timestamp_ms": None},
        )
        self.srv.store.insert_option_chain_snapshot(snapshot)

        status, report = self.srv._route_http(
            "GET",
            "/api/v1/options/quality",
            {"ticker": ["NVDA"]},
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(report["freshness"]["status"], "fresh")
        self.assertEqual(report["quality"]["status"], "partial")
        self.assertEqual(report["quality"]["contract_count"], 2)
        self.assertEqual(report["quality"]["missing_counts"]["bid"], 1)
        self.assertEqual(report["quality"]["missing_counts"]["volume"], 1)
        self.assertEqual(report["quality"]["missing_counts"]["open_interest"], 1)
        self.assertEqual(report["quality"]["missing_counts"]["implied_volatility"], 1)
        self.assertEqual(report["quality"]["greeks_eligible_contracts"], 1)

    async def test_option_chain_comparison_endpoint_compares_only_observed_values(self):
        now_ms = int(time.time() * 1000)
        old_contract = {
            "contract_id": "NVDA-C-140",
            "expiry": "2027-01-15",
            "strike": 140.0,
            "cp": "CALL",
            "bid": 4.0,
            "ask": 4.2,
            "last_price": 4.1,
            "volume": None,
            "open_interest": 500,
            "implied_volatility": 0.30,
        }
        new_contract = {
            **old_contract,
            "bid": 4.1,
            "ask": 4.3,
            "last_price": None,
            "volume": 120,
            "open_interest": 550,
            "implied_volatility": 0.32,
        }
        previous = self._make_option_chain_snapshot(
            snapshot_id="yfinance:NVDA:previous",
            received_timestamp_ms=now_ms - 5000,
            contracts=[old_contract],
        )
        current = self._make_option_chain_snapshot(
            snapshot_id="yfinance:NVDA:current",
            received_timestamp_ms=now_ms,
            contracts=[new_contract],
        )
        self.srv.store.insert_option_chain_snapshot(previous)
        self.srv.store.insert_option_chain_snapshot(current)

        status, comparison = self.srv._route_http(
            "GET",
            "/api/v1/options/snapshots/compare",
            {"ticker": ["NVDA"]},
            b"",
        )
        self.assertEqual(status, 200)
        self.assertEqual(comparison["matched_contracts"], 1)
        self.assertEqual(comparison["changed_contract_count"], 1)
        fields = comparison["changes"][0]["fields"]
        self.assertEqual(fields["open_interest"]["change"], 50.0)
        self.assertAlmostEqual(fields["implied_volatility"]["change"], 0.02)
        self.assertFalse(fields["volume"]["comparable"])
        self.assertIsNone(fields["volume"]["change"])
        self.assertFalse(fields["last_price"]["comparable"])
        self.assertIsNone(fields["last_price"]["change"])

    async def test_option_contract_history_endpoint_returns_chronological_ticker_scoped_values(self):
        now_ms = int(time.time() * 1000)

        def make_contract(open_interest, volume, implied_volatility):
            return {
                "contract_id": "NVDA-C-140",
                "contract_symbol": "NVDA271217C00140000",
                "expiry": "2027-12-17",
                "dte": 364,
                "strike": 140.0,
                "cp": "CALL",
                "bid": 4.0,
                "ask": 4.2,
                "last_price": 4.1,
                "volume": volume,
                "open_interest": open_interest,
                "implied_volatility": implied_volatility,
            }

        older = self._make_option_chain_snapshot(
            snapshot_id="yfinance:NVDA:history-old",
            received_timestamp_ms=now_ms - 5_000,
            contracts=[make_contract(100, 20, 0.20)],
        )
        newer = self._make_option_chain_snapshot(
            snapshot_id="yfinance:NVDA:history-new",
            received_timestamp_ms=now_ms,
            contracts=[make_contract(150, 35, 0.25)],
        )
        other_ticker = self._make_option_chain_snapshot(
            ticker="SPY",
            snapshot_id="yfinance:SPY:history",
            received_timestamp_ms=now_ms + 1,
            contracts=[make_contract(999, 999, 0.99)],
        )
        other_provider = self._make_option_chain_snapshot(
            snapshot_id="other-provider:NVDA:history",
            received_timestamp_ms=now_ms + 2,
            contracts=[make_contract(999, 999, 0.99)],
        )
        other_provider["provider"] = "another-provider"

        # Insert in a deliberately non-chronological order.
        self.srv.store.insert_option_chain_snapshot(newer)
        self.srv.store.insert_option_chain_snapshot(other_ticker)
        self.srv.store.insert_option_chain_snapshot(older)
        self.srv.store.insert_option_chain_snapshot(other_provider)

        status, history = self.srv._route_http(
            "GET",
            "/api/v1/options/contracts/history",
            {
                "ticker": ["nvda"],
                "contract_id": ["NVDA-C-140"],
                "provider": ["yfinance"],
                "limit": ["10"],
            },
            b"",
        )

        self.assertEqual(status, 200)
        self.assertEqual(history["ticker"], "NVDA")
        self.assertEqual(history["provider"], "yfinance")
        self.assertEqual(history["contract_id"], "NVDA-C-140")
        self.assertEqual(history["observation_count"], 2)
        self.assertEqual(
            [point["snapshot_id"] for point in history["observations"]],
            ["yfinance:NVDA:history-old", "yfinance:NVDA:history-new"],
        )
        self.assertEqual(history["fields"]["open_interest"]["change"], 50.0)
        self.assertEqual(history["fields"]["volume"]["change"], 15.0)
        self.assertAlmostEqual(history["fields"]["implied_volatility"]["change"], 0.05)

        mixed_provider_status, mixed_provider = self.srv._route_http(
            "GET",
            "/api/v1/options/contracts/history",
            {"ticker": ["NVDA"], "contract_id": ["NVDA-C-140"]},
            b"",
        )
        self.assertEqual(mixed_provider_status, 400)
        self.assertIn("same ticker, contract, and provider", mixed_provider["error"])

        missing_id_status, missing_id = self.srv._route_http(
            "GET",
            "/api/v1/options/contracts/history",
            {"ticker": ["NVDA"]},
            b"",
        )
        self.assertEqual(missing_id_status, 400)
        self.assertIn("contract_id", missing_id["error"])

        invalid_limit_status, invalid_limit = self.srv._route_http(
            "GET",
            "/api/v1/options/contracts/history",
            {"ticker": ["NVDA"], "contract_id": ["NVDA-C-140"], "limit": ["101"]},
            b"",
        )
        self.assertEqual(invalid_limit_status, 400)
        self.assertIn("limit", invalid_limit["error"])

        missing_history_status, missing_history = self.srv._route_http(
            "GET",
            "/api/v1/options/contracts/history",
            {"ticker": ["NVDA"], "contract_id": ["NVDA-C-999"]},
            b"",
        )
        self.assertEqual(missing_history_status, 404)
        self.assertIn("No persisted history", missing_history["error"])

    async def test_yfinance_gex_profile_uses_persisted_snapshot_without_refetching(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")
        now_ms = int(time.time() * 1000)
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=10)).strftime("%Y-%m-%d")
        snapshot = self._make_option_chain_snapshot(
            received_timestamp_ms=now_ms,
            underlying={"spot": 138.4, "source_timestamp_ms": None},
            contracts=[
                {
                    "contract_id": "NVDA-C-140",
                    "expiry": expiry,
                    "strike": 140.0,
                    "cp": "CALL",
                    "bid": 4.0,
                    "ask": 4.2,
                    "last_price": 4.1,
                    "volume": 1200,
                    "open_interest": 500,
                    "implied_volatility": 0.31,
                },
                {
                    "contract_id": "NVDA-P-135",
                    "expiry": expiry,
                    "strike": 135.0,
                    "cp": "PUT",
                    "bid": 2.8,
                    "ask": 3.0,
                    "last_price": 2.9,
                    "volume": 800,
                    "open_interest": 600,
                    "implied_volatility": 0.28,
                },
            ],
        )

        class RefetchForbidden:
            def fetch_option_chain_greeks(self, *args, **kwargs):
                raise AssertionError("GEX must not refetch a provider option chain")

        probe._gex_yf_provider = RefetchForbidden()
        try:
            probe.store.insert_option_chain_snapshot(snapshot)
            status, profile = probe._route_http(
                "GET",
                "/api/v1/gex/profile",
                {"ticker": ["NVDA"], "source": ["yfinance"]},
                b"",
            )
            self.assertEqual(status, 200)
            self.assertEqual(profile["source_snapshot_id"], snapshot["snapshot_id"])
            self.assertEqual(profile["source"], "persisted_yfinance_snapshot")
            self.assertEqual(profile["freshness"]["status"], "fresh")
            self.assertEqual(profile["quality"]["greeks_eligible_contracts"], 2)
            self.assertEqual(profile["eligible_contract_count"], 2)
            self.assertIn("interpretation_warning", profile)
        finally:
            probe.store.close()

    async def test_yfinance_gex_rejects_stale_or_incomplete_persisted_snapshots(self):
        now_ms = int(time.time() * 1000)
        stale_probe = FlowServer(db_path=":memory:", feed_mode="yfinance")
        stale = self._make_option_chain_snapshot(
            received_timestamp_ms=now_ms - 301_000,
        )
        try:
            stale_probe.store.insert_option_chain_snapshot(stale)
            status, result = stale_probe._route_http(
                "GET",
                "/api/v1/gex/profile",
                {"ticker": ["NVDA"]},
                b"",
            )
            self.assertEqual(status, 503)
            self.assertEqual(result["freshness"]["status"], "stale")
        finally:
            stale_probe.store.close()

        incomplete_probe = FlowServer(db_path=":memory:", feed_mode="yfinance")
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=10)).strftime("%Y-%m-%d")
        incomplete = self._make_option_chain_snapshot(
            received_timestamp_ms=now_ms,
            underlying={"spot": 138.4, "source_timestamp_ms": None},
            contracts=[{
                "contract_id": "NVDA-C-140",
                "expiry": expiry,
                "strike": 140.0,
                "cp": "CALL",
                "bid": None,
                "ask": None,
                "last_price": None,
                "volume": None,
                "open_interest": None,
                "implied_volatility": None,
            }],
        )
        try:
            incomplete_probe.store.insert_option_chain_snapshot(incomplete)
            status, result = incomplete_probe._route_http(
                "GET",
                "/api/v1/gex/profile",
                {"ticker": ["NVDA"]},
                b"",
            )
            self.assertEqual(status, 422)
            self.assertEqual(result["quality"]["greeks_eligible_contracts"], 0)
        finally:
            incomplete_probe.store.close()


if __name__ == "__main__":
    unittest.main()
