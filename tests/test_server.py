import asyncio
import base64
import json
import os
import struct
import unittest
import urllib.request

from services.api.server import FlowServer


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


    def test_yfinance_poll_does_not_route_snapshots_into_classifier(self):
        probe = FlowServer(db_path=":memory:", feed_mode="yfinance")
        probe.yf_provider = object()
        try:
            self.assertEqual(probe._poll_yfinance_cluster(), [])
            self.assertEqual(probe.feed_errors, 0)
        finally:
            probe.store.close()



if __name__ == "__main__":
    unittest.main()
