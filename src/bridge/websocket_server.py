from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any

import anyio
from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from src.api.auth import websocket_principal


@dataclass
class _Connection:
    owner_id: str
    job_id: str
    queue: asyncio.Queue[tuple[str, bool]]
    last_activity: float
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    stop_code: int = 1013


class WebSocketBridge:
    """Deliver scoped events through bounded independent connection writers."""

    def __init__(
        self,
        *,
        max_connections: int = 64,
        max_per_owner: int = 8,
        queue_size: int = 32,
        send_timeout: float = 5.0,
        idle_timeout: float = 60.0,
        max_message_bytes: int = 65536,
    ) -> None:
        for value in (max_connections, max_per_owner, queue_size, max_message_bytes):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Socket resource limits must be positive integers")
        for value in (send_timeout, idle_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Socket deadlines must be finite and positive")
        self.max_connections = max_connections
        self.max_per_owner = max_per_owner
        self.queue_size = queue_size
        self.send_timeout = send_timeout
        self.idle_timeout = idle_timeout
        self.max_message_bytes = max_message_bytes
        self._connections: dict[WebSocket, _Connection] = {}

    @property
    def active_connections(self) -> set[WebSocket]:
        """Return a snapshot of occupied slots, including pending closes."""
        return set(self._connections)

    def _enqueue(
        self, connection: _Connection, payload: str, terminal: bool = False
    ) -> None:
        if connection.stop.is_set():
            return
        try:
            connection.queue.put_nowait((payload, terminal))
        except asyncio.QueueFull:
            connection.stop.set()

    async def _read(self, websocket: WebSocket, connection: _Connection) -> int:
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(), self.idle_timeout
                )
            except TimeoutError:
                if time.monotonic() - connection.last_activity >= self.idle_timeout:
                    return 1001
                continue
            connection.last_activity = time.monotonic()
            if len(data.encode("utf-8")) > self.max_message_bytes:
                return 1009
            try:
                message = json.loads(data)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("type") == "ping":
                count = sum(
                    item.owner_id == connection.owner_id
                    and item.job_id == connection.job_id
                    for item in self._connections.values()
                )
                self._enqueue(
                    connection,
                    json.dumps(
                        {
                            "type": "pong",
                            "server_time": time.time(),
                            "active_clients": count,
                        }
                    ),
                )

    async def _write(self, websocket: WebSocket, connection: _Connection) -> int:
        while True:
            payload, terminal = await connection.queue.get()
            await asyncio.wait_for(websocket.send_text(payload), self.send_timeout)
            connection.last_activity = time.monotonic()
            if terminal:
                return 1000

    async def serve(
        self,
        websocket: WebSocket,
        *,
        owner_id: str,
        job_id: str,
        protocol: str | None = None,
        initial: dict[str, Any] | None = None,
        terminal: bool = False,
    ) -> None:
        """Reserve capacity and own reader/writer cleanup for an authorized socket."""
        if not owner_id or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("An authenticated owner and canonical job ID are required")
        owner_count = sum(
            item.owner_id == owner_id for item in self._connections.values()
        )
        if (
            len(self._connections) >= self.max_connections
            or owner_count >= self.max_per_owner
        ):
            with suppress(TimeoutError, RuntimeError):
                await asyncio.wait_for(websocket.close(code=1013), self.send_timeout)
            return
        connection = _Connection(
            owner_id, job_id, asyncio.Queue(self.queue_size), time.monotonic()
        )
        self._connections[websocket] = connection
        tasks: list[asyncio.Task[Any]] = []
        code = 1000
        try:
            if initial is not None:
                payload = json.dumps(initial)
                if len(payload.encode("utf-8")) > self.max_message_bytes:
                    code = 1009
                    return
                self._enqueue(connection, payload, terminal)
            await asyncio.wait_for(
                websocket.accept(subprotocol=protocol), self.send_timeout
            )
            reader = asyncio.create_task(self._read(websocket, connection))
            writer = asyncio.create_task(self._write(websocket, connection))
            stopped = asyncio.create_task(connection.stop.wait())
            tasks = [reader, writer, stopped]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            code = (
                connection.stop_code
                if stopped in done
                else next(task.result() for task in (reader, writer) if task in done)
            )
        except WebSocketDisconnect:
            code = 1000
        except TimeoutError:
            code = 1013
        except (RuntimeError, KeyError):
            code = 1011
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    with suppress(TimeoutError, RuntimeError, WebSocketDisconnect):
                        await asyncio.wait_for(
                            websocket.close(code=code), self.send_timeout
                        )
            finally:
                self._connections.pop(websocket, None)
                connection.finished.set()

    async def broadcast(
        self, message: dict[str, Any], *, owner_id: str, job_id: str
    ) -> None:
        """Queue an event only for the given owner/job without waiting on clients."""
        payload = json.dumps(message)
        if len(payload.encode("utf-8")) > self.max_message_bytes:
            raise ValueError("WebSocket event exceeds the message size limit")
        terminal = message.get("type") in {
            "completed",
            "failed",
            "cancelled",
            "pipeline_complete",
            "pipeline_error",
            "pipeline_cancelled",
        }
        for connection in list(self._connections.values()):
            if connection.owner_id == owner_id and connection.job_id == job_id:
                self._enqueue(connection, payload, terminal)

    async def broadcast_note_onset(
        self,
        time_stamp: float,
        string: int,
        fret: int,
        sustain: float = 0.0,
        confidence: float = 1.0,
        *,
        owner_id: str,
        job_id: str,
    ) -> None:
        """Queue a guitar onset for one authorized owner/job scope."""
        await self.broadcast(
            {
                "type": "note_onset",
                "data": {
                    "time": float(time_stamp),
                    "string": int(string),
                    "fret": int(fret),
                    "sustain": float(sustain),
                    "confidence": float(confidence),
                },
            },
            owner_id=owner_id,
            job_id=job_id,
        )

    async def broadcast_section_marker(
        self, time_stamp: float, name: str, *, owner_id: str, job_id: str
    ) -> None:
        """Queue an arrangement section for one authorized owner/job scope."""
        await self.broadcast(
            {
                "type": "section_marker",
                "data": {"time": float(time_stamp), "name": str(name)},
            },
            owner_id=owner_id,
            job_id=job_id,
        )

    async def broadcast_playback_state(
        self,
        time_stamp: float,
        is_playing: bool,
        stem_states: dict[str, Any] | None = None,
        *,
        owner_id: str,
        job_id: str,
    ) -> None:
        """Queue playback state for one authorized owner/job scope."""
        await self.broadcast(
            {
                "type": "playback_state",
                "data": {
                    "time": float(time_stamp),
                    "is_playing": bool(is_playing),
                    "stem_states": stem_states or {},
                },
            },
            owner_id=owner_id,
            job_id=job_id,
        )

    async def shutdown(self) -> None:
        """Close sessions and wait for their bounded cleanup."""
        connections = list(self._connections.values())
        for connection in connections:
            connection.stop_code = 1001
            connection.stop.set()
        if connections:
            await asyncio.wait_for(
                asyncio.gather(*(item.finished.wait() for item in connections)),
                self.send_timeout + 1,
            )


bridge_server = WebSocketBridge()
router = APIRouter(prefix="/ws", tags=["bridge"])


@router.websocket("/bridge")
async def websocket_bridge_endpoint(websocket: WebSocket) -> None:
    """Authenticate and authorize an owned job before accepting a bridge client."""
    try:
        owner_id, protocol = websocket_principal(websocket)
        job_id = websocket.query_params.get("job_id", "")
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise HTTPException(400, "A canonical job_id is required")
        authorize = getattr(websocket.app.state, "bridge_authorize_job", None)
        if authorize is None:
            raise HTTPException(503, "Job authorization is unavailable")
        state = authorize(job_id, owner_id)
    except (HTTPException, RuntimeError) as exc:
        await websocket.close(
            code=4000 + (exc.status_code if isinstance(exc, HTTPException) else 503)
        )
        return
    terminal = getattr(state, "status", None) in {"COMPLETED", "FAILED", "CANCELLED"}
    await bridge_server.serve(
        websocket,
        owner_id=owner_id,
        job_id=job_id,
        protocol=protocol,
        terminal=terminal,
        initial={"type": state.status.lower()} if terminal else None,
    )


def attach_websocket_bridge(
    app: FastAPI, authorize_job: Callable[[str, str], object] | None = None
) -> None:
    """Attach the bridge with an explicit owned-job authorizer; absent means deny."""
    app.state.bridge_authorize_job = authorize_job
    app.include_router(router)
