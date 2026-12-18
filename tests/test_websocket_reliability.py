import asyncio
import base64
import json
import os
import struct
import unittest
from unittest.mock import patch

from services.api.server import (
    FlowServer,
    WS_MAX_MESSAGE_BYTES,
    WSProtocolError,
    read_ws_frame,
)


def encode_client_frame(opcode: int, payload: bytes = b"", fin: bool = True) -> bytes:
    mask = os.urandom(4)
    first = (0x80 if fin else 0x00) | opcode
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, 0x80 | length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 0x80 | 126, length)
    else:
        header = struct.pack("!BBQ", first, 0x80 | 127, length)
    masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
    return header + mask + masked


async def read_server_frame(reader: asyncio.StreamReader):
    header = await reader.readexactly(2)
    opcode = header[0] & 0x0F
    masked = bool(header[1] & 0x80)
    if masked:
        raise AssertionError("Server frames must not be masked")
    length = header[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    return opcode, await reader.readexactly(length)


async def read_until_opcode(reader: asyncio.StreamReader, expected_opcode: int, timeout: float = 1.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        frame = await asyncio.wait_for(read_server_frame(reader), timeout=remaining)
        if frame[0] == expected_opcode:
            return frame


async def connect_websocket(port: int):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        "GET /ws/flow HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("utf-8")
    writer.write(request)
    await writer.drain()
    handshake = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=1.0)
    if b"101 Switching Protocols" not in handshake:
        raise AssertionError(f"Unexpected WebSocket handshake: {handshake!r}")
    received_types = set()
    deadline = asyncio.get_running_loop().time() + 1.5
    while received_types != {"snapshot", "dp_snapshot"}:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AssertionError("Did not receive both initial WebSocket snapshots")
        opcode, payload = await asyncio.wait_for(
            read_server_frame(reader),
            timeout=remaining,
        )
        if opcode != 0x1:
            raise AssertionError(f"Expected text snapshot, received opcode {opcode}")
        message = json.loads(payload.decode("utf-8"))
        if message.get("type") in ("snapshot", "dp_snapshot"):
            received_types.add(message["type"])
    return reader, writer


async def wait_for_client_removal(server: FlowServer, client, timeout: float = 1.5):
    deadline = asyncio.get_running_loop().time() + timeout
    while client in server.clients and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)


async def wait_for_condition(predicate, timeout: float = 0.5):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate() and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.005)


async def close_writer(writer: asyncio.StreamWriter):
    writer.close()
    try:
        await writer.wait_closed()
    except (ConnectionError, OSError):
        pass


class TestWebSocketReliability(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = FlowServer(
            db_path=":memory:",
            host="127.0.0.1",
            port=0,
            tick_ms=1000,
        )
        self.port = await self.server.start()

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_client_ping_receives_matching_pong(self):
        reader, writer = await connect_websocket(self.port)
        try:
            payload = b"client-heartbeat"
            writer.write(encode_client_frame(0x9, payload))
            await writer.drain()
            opcode, response = await read_until_opcode(reader, 0xA, timeout=1.0)
            self.assertEqual(opcode, 0xA)
            self.assertEqual(response, payload)
        finally:
            await close_writer(writer)

    async def test_fragmented_text_command_is_reassembled(self):
        reader, writer = await connect_websocket(self.port)
        try:
            writer.write(encode_client_frame(0x1, b'{"action":', fin=False))
            writer.write(encode_client_frame(0x0, b'"pause"}', fin=True))
            await writer.drain()

            found_paused = False
            for _ in range(5):
                opcode, payload = await asyncio.wait_for(read_server_frame(reader), timeout=1.0)
                self.assertEqual(opcode, 0x1)
                message = json.loads(payload.decode("utf-8"))
                if message.get("type") == "paused":
                    found_paused = True
                    self.assertTrue(message["paused"])
                    break
            self.assertTrue(found_paused)
        finally:
            await close_writer(writer)

    async def test_heartbeat_accepts_matching_pong_and_drops_silent_client(self):
        with (
            patch("services.api.server.WS_HEARTBEAT_INTERVAL_SECONDS", 0.5),
            patch("services.api.server.WS_HEARTBEAT_TIMEOUT_SECONDS", 0.15),
        ):
            reader, writer = await connect_websocket(self.port)
            client = next(iter(self.server.clients))
            try:
                opcode, ping_payload = await read_until_opcode(reader, 0x9, timeout=1.0)
                self.assertEqual(opcode, 0x9)
                self.assertEqual(len(ping_payload), 8)

                writer.write(encode_client_frame(0xA, ping_payload))
                await writer.drain()
                await wait_for_condition(lambda: client.pending_ping is None, timeout=0.2)
                self.assertIsNone(client.pending_ping)

                await wait_for_client_removal(self.server, client, timeout=1.0)
                self.assertNotIn(client, self.server.clients)
            finally:
                await close_writer(writer)

    async def test_abrupt_tcp_reset_removes_client_and_cancels_replay(self):
        _, writer = await connect_websocket(self.port)
        client = next(iter(self.server.clients))
        replay_task = asyncio.create_task(asyncio.sleep(60))
        client.replay_task = replay_task

        writer.transport.abort()
        await wait_for_client_removal(self.server, client)
        self.assertNotIn(client, self.server.clients)
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(replay_task, timeout=1.0)
        self.assertTrue(replay_task.cancelled())

    async def test_client_close_frame_is_acknowledged_and_cleaned_up(self):
        reader, writer = await connect_websocket(self.port)
        client = next(iter(self.server.clients))
        try:
            writer.write(encode_client_frame(0x8, struct.pack("!H", 1000)))
            await writer.drain()
            opcode, payload = await read_until_opcode(reader, 0x8, timeout=1.0)
            self.assertEqual(opcode, 0x8)
            self.assertGreaterEqual(len(payload), 2)
            self.assertEqual(struct.unpack("!H", payload[:2])[0], 1000)

            await wait_for_client_removal(self.server, client)
            self.assertNotIn(client, self.server.clients)
        finally:
            await close_writer(writer)


class TestWebSocketFrameValidation(unittest.IsolatedAsyncioTestCase):
    async def test_unmasked_client_frame_is_rejected(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b"\x81\x01x")
        with self.assertRaises(WSProtocolError) as raised:
            await read_ws_frame(reader)
        self.assertEqual(raised.exception.close_code, 1002)

    async def test_oversized_frame_is_rejected_before_payload_read(self):
        reader = asyncio.StreamReader()
        reader.feed_data(
            struct.pack(
                "!BBQ",
                0x81,
                0x80 | 127,
                WS_MAX_MESSAGE_BYTES + 1,
            )
        )
        with self.assertRaises(WSProtocolError) as raised:
            await read_ws_frame(reader)
        self.assertEqual(raised.exception.close_code, 1009)
