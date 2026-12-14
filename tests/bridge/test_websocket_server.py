from __future__ import annotations

import asyncio
import base64
from functools import partial
import json
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
import pytest

from src.bridge.websocket_server import (
    WebSocketBridge,
    bridge_server,
    attach_websocket_bridge,
)

JOB_A = "a" * 32
JOB_B = "b" * 32
ORIGIN = "http://localhost:5173"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """Provide authenticated loopback clients and explicit owned-job lookup."""
    monkeypatch.setenv("PIPELINE_ENV", "development")
    monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")
    monkeypatch.setenv("API_AUTH_REQUIRED", "true")
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.setenv("API_TOKENS", json.dumps({"token-a": "alice", "token-b": "bob"}))
    monkeypatch.setenv("CORS_ORIGINS", ORIGIN)

    def authorize(job_id: str, owner_id: str) -> None:
        if {JOB_A: "alice", JOB_B: "bob"}.get(job_id) != owner_id:
            raise HTTPException(403, "Not owned")

    app = FastAPI()
    attach_websocket_bridge(app, authorize)
    with TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 50000)
    ) as test_client:
        yield test_client
    assert not bridge_server.active_connections


class TestBridgeEndpoint:
    """Authenticate before accept and enforce owner/job scope on the real route."""

    @pytest.mark.parametrize(
        "headers,job,code",
        [
            ({"Origin": ORIGIN}, JOB_A, 4401),
            (
                {"Authorization": "Bearer token-a", "Origin": "https://evil.example"},
                JOB_A,
                4403,
            ),
            ({"Authorization": "Bearer token-a"}, JOB_A, 4403),
            ({"Authorization": "Bearer token-a", "Origin": ORIGIN}, JOB_B, 4403),
            ({"Authorization": "Bearer token-a", "Origin": ORIGIN}, "bad", 4400),
        ],
    )
    def test_reject_before_accept(
        self, client: TestClient, headers: dict[str, str], job: str, code: int
    ) -> None:
        with pytest.raises(WebSocketDisconnect) as error:
            with client.websocket_connect(
                f"ws://localhost/ws/bridge?job_id={job}", headers=headers
            ):
                pytest.fail("Rejected request was accepted")
        assert error.value.code == code
        assert not bridge_server.active_connections

    def test_ping_and_scoped_helpers(self, client: TestClient) -> None:
        headers = {"Authorization": "Bearer token-a", "Origin": ORIGIN}
        with client.websocket_connect(
            f"ws://localhost/ws/bridge?job_id={JOB_A}", headers=headers
        ) as socket:
            socket.send_json({"type": "ping"})
            assert socket.receive_json()["active_clients"] == 1
            for method, args, expected in [
                (bridge_server.broadcast_note_onset, (2.5, 1, 5), "note_onset"),
                (
                    bridge_server.broadcast_section_marker,
                    (12.0, "Chorus"),
                    "section_marker",
                ),
                (
                    bridge_server.broadcast_playback_state,
                    (45.0, True),
                    "playback_state",
                ),
            ]:
                client.portal.call(
                    partial(method, *args, owner_id="alice", job_id=JOB_A)
                )
                assert socket.receive_json()["type"] == expected

    def test_browser_protocol_does_not_echo_secret(self, client: TestClient) -> None:
        encoded = base64.urlsafe_b64encode(b"token-a").decode().rstrip("=")
        with client.websocket_connect(
            f"ws://localhost/ws/bridge?job_id={JOB_A}",
            headers={"Origin": ORIGIN},
            subprotocols=["feedback.v1", "bearer." + encoded],
        ) as socket:
            assert socket.accepted_subprotocol == "feedback.v1"
            socket.send_json({"type": "ping"})
            assert socket.receive_json()["type"] == "pong"

    def test_no_cross_owner_or_job_broadcast(self, client: TestClient) -> None:
        with client.websocket_connect(
            f"ws://localhost/ws/bridge?job_id={JOB_A}",
            headers={"Authorization": "Bearer token-a", "Origin": ORIGIN},
        ) as alice:
            with client.websocket_connect(
                f"ws://localhost/ws/bridge?job_id={JOB_B}",
                headers={"Authorization": "Bearer token-b", "Origin": ORIGIN},
            ) as bob:
                client.portal.call(
                    partial(
                        bridge_server.broadcast,
                        {"type": "private"},
                        owner_id="alice",
                        job_id=JOB_A,
                    )
                )
                assert alice.receive_json()["type"] == "private"
                bob.send_json({"type": "ping"})
                assert bob.receive_json()["type"] == "pong"
                client.portal.call(
                    partial(
                        bridge_server.broadcast,
                        {"type": "wrong-job"},
                        owner_id="alice",
                        job_id=JOB_B,
                    )
                )
                alice.send_json({"type": "ping"})
                assert alice.receive_json()["type"] == "pong"


class FakeSocket:
    """Model cancellable ASGI I/O for deadline and slot-lifetime tests."""

    def __init__(self, *, slow: bool = False) -> None:
        self.slow = slow
        self.accepted = asyncio.Event()
        self.sending = asyncio.Event()
        self.sent: asyncio.Queue[str] = asyncio.Queue()
        self.inbound: asyncio.Queue[str] = asyncio.Queue()
        self.closed: int | None = None

    async def accept(self, **kwargs: Any) -> None:
        self.accepted.set()

    async def send_text(self, payload: str) -> None:
        self.sending.set()
        if self.slow:
            await asyncio.Event().wait()
        await self.sent.put(payload)

    async def receive_text(self) -> str:
        return await self.inbound.get()

    async def close(self, code: int) -> None:
        self.closed = code


class TestBridgeResources:
    """Bound slow sends, queues, connection slots, terminal and idle lifetimes."""

    @pytest.mark.asyncio
    async def test_slow_writer_does_not_delay_fast_client(self) -> None:
        hub = WebSocketBridge(send_timeout=0.15)
        slow, fast = FakeSocket(slow=True), FakeSocket()
        sessions = [
            asyncio.create_task(hub.serve(socket, owner_id="alice", job_id=JOB_A))
            for socket in (slow, fast)
        ]
        await asyncio.gather(slow.accepted.wait(), fast.accepted.wait())
        await hub.broadcast({"type": "note"}, owner_id="alice", job_id=JOB_A)
        assert (
            json.loads(await asyncio.wait_for(fast.sent.get(), 0.1))["type"] == "note"
        )
        await asyncio.wait_for(sessions[0], 0.5)
        assert slow.closed == 1013
        assert fast in hub.active_connections
        await hub.broadcast({"type": "completed"}, owner_id="alice", job_id=JOB_A)
        await asyncio.wait_for(sessions[1], 0.5)
        assert fast.closed == 1000
        assert not hub.active_connections

    @pytest.mark.asyncio
    async def test_queue_overflow_disconnects_and_releases_slot(self) -> None:
        hub = WebSocketBridge(queue_size=1, send_timeout=1)
        socket = FakeSocket(slow=True)
        session = asyncio.create_task(hub.serve(socket, owner_id="alice", job_id=JOB_A))
        await socket.accepted.wait()
        await hub.broadcast({"type": "first"}, owner_id="alice", job_id=JOB_A)
        await socket.sending.wait()
        await hub.broadcast({"type": "second"}, owner_id="alice", job_id=JOB_A)
        await hub.broadcast({"type": "overflow"}, owner_id="alice", job_id=JOB_A)
        await asyncio.wait_for(session, 0.5)
        assert socket.closed == 1013
        assert not hub.active_connections

    @pytest.mark.asyncio
    @pytest.mark.parametrize("per_owner", [True, False])
    async def test_connection_limits_before_accept(self, per_owner: bool) -> None:
        hub = WebSocketBridge(max_connections=2 if per_owner else 1, max_per_owner=1)
        first, second = FakeSocket(), FakeSocket()
        session = asyncio.create_task(hub.serve(first, owner_id="alice", job_id=JOB_A))
        await first.accepted.wait()
        await hub.serve(second, owner_id="alice" if per_owner else "bob", job_id=JOB_B)
        assert not second.accepted.is_set()
        assert second.closed == 1013
        await hub.shutdown()
        await session
        assert not hub.active_connections

    @pytest.mark.asyncio
    async def test_idle_and_cancellation_cleanup(self) -> None:
        hub = WebSocketBridge(idle_timeout=0.01)
        idle = FakeSocket()
        await asyncio.wait_for(hub.serve(idle, owner_id="alice", job_id=JOB_A), 0.5)
        assert idle.closed == 1001
        active = FakeSocket()
        session = asyncio.create_task(hub.serve(active, owner_id="alice", job_id=JOB_A))
        await active.accepted.wait()
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)
        assert not hub.active_connections

    @pytest.mark.asyncio
    async def test_oversize_inbound_and_outbound_are_bounded(self) -> None:
        hub = WebSocketBridge(max_message_bytes=20)
        socket = FakeSocket()
        session = asyncio.create_task(hub.serve(socket, owner_id="alice", job_id=JOB_A))
        await socket.accepted.wait()
        await socket.inbound.put("x" * 21)
        await asyncio.wait_for(session, 0.5)
        assert socket.closed == 1009
        with pytest.raises(ValueError, match="size limit"):
            await hub.broadcast({"large": "x" * 21}, owner_id="alice", job_id=JOB_A)
