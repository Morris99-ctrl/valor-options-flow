import asyncio
import json
import unittest

from services.api.server import FlowServer


async def run_while_provider_is_blocked(awaitable, provider_started, provider_release):
    task = asyncio.create_task(awaitable)
    try:
        started = await asyncio.wait_for(
            asyncio.to_thread(provider_started.wait, 1.0),
            timeout=1.5,
        )
        if not started:
            raise AssertionError("Provider worker did not start")

        loop_tick = asyncio.Event()
        asyncio.get_running_loop().call_soon(loop_tick.set)
        await asyncio.wait_for(loop_tick.wait(), timeout=0.5)
        if task.done():
            raise AssertionError("Provider request finished before the event-loop responsiveness probe")
    except BaseException:
        provider_release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise

    provider_release.set()
    return await task


async def http_get_json(port: int, path: str):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(request)
        await writer.drain()
        header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=1.0)
        lines = header.decode("ascii").split("\r\n")
        status_line = lines[0]
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length", "0"))
        body = await asyncio.wait_for(reader.readexactly(length), timeout=1.0)
        return status_line, json.loads(body.decode("utf-8")), reader
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, OSError):
            pass


class TestEventLoopPerformance(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = FlowServer(
            db_path=":memory:",
            host="127.0.0.1",
            port=0,
            tick_ms=1000,
        )

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_futures_ratio_provider_io_does_not_block_event_loop(self):
        import threading

        provider_started = threading.Event()
        provider_release = threading.Event()

        class SlowFuturesProvider:
            def __init__(self):
                self.calls = []

            def fetch_futures_ratio(self, ticker):
                self.calls.append(ticker)
                provider_started.set()
                if not provider_release.wait(timeout=2.0):
                    raise TimeoutError("Test did not release futures provider worker")
                return {"SPY": 10.02, "QQQ": 41.25}[ticker]

        provider = SlowFuturesProvider()
        self.server._gex_yf_provider = provider

        status, profile = await run_while_provider_is_blocked(
            self.server._route_http_async(
                "GET",
                "/api/v1/gex/profile",
                {"ticker": ["SPY"], "futures": ["1"]},
                b"",
            ),
            provider_started,
            provider_release,
        )

        self.assertEqual(status, 200)
        self.assertTrue(profile["futures_converted"])
        self.assertEqual(profile["futures_symbol"], "ES=F")
        self.assertEqual(provider.calls, ["SPY"])

    async def test_yfinance_chart_provider_io_does_not_block_event_loop(self):
        import threading

        provider_started = threading.Event()
        provider_release = threading.Event()

        class SlowCandleProvider:
            def fetch_candles(self, ticker):
                provider_started.set()
                if not provider_release.wait(timeout=2.0):
                    raise TimeoutError("Test did not release candle provider worker")
                return {
                    "ticker": ticker,
                    "spot": 123.45,
                    "candles": [{"time": 1, "open": 1, "high": 2, "low": 1, "close": 2}],
                }

        self.server.yf_provider = SlowCandleProvider()
        status, chart = await run_while_provider_is_blocked(
            self.server._route_http_async(
                "GET",
                "/api/v1/analytics/chart",
                {"ticker": ["NVDA"]},
                b"",
            ),
            provider_started,
            provider_release,
        )

        self.assertEqual(status, 200)
        self.assertEqual(chart["spot"], 123.45)
        self.assertEqual(chart["candles"][0]["time"], 1)

    async def test_http_metrics_event_loop_health_and_writer_cleanup(self):
        port = await self.server.start()

        status_line, missing, reader = await http_get_json(port, "/does-not-exist")
        self.assertEqual(status_line, "HTTP/1.1 404 Not Found")
        self.assertEqual(missing["error"], "Not found")
        eof = await asyncio.wait_for(reader.read(), timeout=1.0)
        self.assertEqual(eof, b"")

        health_line, health, health_reader = await http_get_json(port, "/health")
        self.assertEqual(health_line, "HTTP/1.1 200 OK")
        self.assertIn("event_loop_lag_ms", health)
        self.assertIn("event_loop_lag_max_ms", health)
        self.assertEqual(health["http_routes_total"], 1)
        self.assertGreaterEqual(health["http_last_route_duration_ms"], 0.0)
        self.assertGreaterEqual(health["http_max_route_duration_ms"], health["http_last_route_duration_ms"])
        self.assertIsNotNone(self.server._loop_monitor_task)
        self.assertFalse(self.server._loop_monitor_task.done())
        self.assertEqual(await asyncio.wait_for(health_reader.read(), timeout=1.0), b"")
