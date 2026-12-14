from __future__ import annotations

import asyncio
import math
import time

from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class _BodyRejected(MultiPartException):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status


class RequestBodyLimit:
    """Bound HTTP bytes before multipart parsing and close rejected spools."""

    def __init__(
        self, app: ASGIApp, max_bytes: int, timeout_sec: float = 300.0
    ) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise ValueError("Request byte limit must be a positive integer")
        if (
            isinstance(timeout_sec, bool)
            or not math.isfinite(timeout_sec)
            or timeout_sec <= 0
        ):
            raise ValueError("Request deadline must be finite and positive")
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_sec = timeout_sec

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Count streamed bytes without buffering or trusting Content-Length."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        lengths = [
            value
            for name, value in scope["headers"]
            if name.lower() == b"content-length"
        ]
        rejection: _BodyRejected | None = None
        if lengths:
            if len(lengths) != 1 or not lengths[0].isdigit():
                rejection = _BodyRejected(400, "Invalid Content-Length")
            elif len(lengths[0]) > 20 or int(lengths[0]) > self.max_bytes:
                rejection = _BodyRejected(413, "Request body exceeds byte limit")
        if rejection is not None:
            await self._respond(rejection, scope, receive, send)
            return
        consumed = 0
        deadline = time.monotonic() + self.timeout_sec
        started = False
        body_complete = False
        replacement_sent = False
        cancellation: asyncio.CancelledError | None = None

        async def limited_receive() -> Message:
            nonlocal consumed, rejection, cancellation, body_complete
            if rejection is not None:
                raise rejection
            if body_complete or started:
                return await receive()
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise TimeoutError
                message = await asyncio.wait_for(receive(), timeout=remaining)
            except TimeoutError:
                rejection = _BodyRejected(408, "Request body deadline exceeded")
                raise rejection from None
            except asyncio.CancelledError as exc:
                cancellation = exc
                rejection = _BodyRejected(400, "Request body cancelled")
                raise rejection from None
            if message["type"] == "http.disconnect":
                rejection = _BodyRejected(400, "Request body disconnected")
                raise rejection
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.max_bytes:
                    rejection = _BodyRejected(413, "Request body exceeds byte limit")
                    raise rejection
                if not message.get("more_body", False):
                    body_complete = True
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started, replacement_sent
            if cancellation is not None:
                return
            if rejection is not None:
                if not replacement_sent:
                    if started:
                        raise rejection
                    await self._respond(rejection, scope, receive, send)
                    replacement_sent = True
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyRejected as error:
            if started:
                raise
            if not replacement_sent and cancellation is None:
                await self._respond(error, scope, receive, send)
        finally:
            if cancellation is not None:
                raise cancellation

    @staticmethod
    async def _respond(
        error: _BodyRejected, scope: Scope, receive: Receive, send: Send
    ) -> None:
        response = JSONResponse(
            {"detail": error.message},
            status_code=error.status,
            headers={"Connection": "close"} if scope.get("http_version") != "2" else {},
        )
        await response(scope, receive, send)
